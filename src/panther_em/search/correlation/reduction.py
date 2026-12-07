"""The reduction: iRFFT over the in-plane angle, moments and the running maximum.

Per pixel block the correlation loop hands every (GEMM sub-batch, hypothesis batch)
spectrum ``C`` (``F`` angular frequencies of ``P_g`` pixels x ``N_b`` hypotheses) to
a :class:`BlockStats`, which recovers the ``n_psi`` in-plane angles by an inverse real
FFT and keeps, per pixel, the first two moment sums over every ``(hypothesis, psi)``
and the maximum with its hypothesis and angle -- never the correlogram itself. After
the block's last batch :meth:`BlockStats.finalize_into` writes the maps (mip, mean,
variance, z-score, best hypothesis, best psi).

Two implementations of one interface:

* :class:`LeanBlockStats` -- CUDA, ``n_psi`` in ``{128, 256, 512}``: the register-
  resident kernel (:mod:`.kernels`) reads the spectrum in the contraction's native
  ``(F, P, N)`` layout and adds each batch's moments and its packed
  ``(value, index)`` maximum straight into the block's buffers; no per-batch
  Python-side work, so the block loop can be captured as one CUDA graph. The
  packed maximum is decoded once per block.
* :class:`TorchBlockStats` -- the reference, on any device and shape: an explicit
  ``torch.fft.irfft``, the moments from Parseval and an argmax per batch.

Inside :func:`emit_entries` they become :class:`FusedEmittingBlockStats` (the fused
kernel appends every correlation above the pixel's floor to a device-side
:class:`EntryBuffer`; graph-capturable, one host sync per block) and
:class:`EmittingBlockStats` (the reference: the correlogram is materialised and
compared per batch).

Both reverse the psi axis of the argmax (the correlogram is ``irfft(C)``, not
``irfft(conj C)``) and report the hypothesis as the batch's virtual offset plus its
index within the batch.
"""

from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from panther_em.search.correlation.kernels import fused_kernel_loader
from panther_em.search.correlation.kernels.packed import (
    decode_argmax_packed,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from panther_em.search.correlation.contraction import Spectrum
    from panther_em.search.hypotheses import HypBatch


# --------------------------------------------------------------------------- #
# The reference reduction of one batch
# --------------------------------------------------------------------------- #


def hermitian_spectrum(spectrum: torch.Tensor, n_psi: int) -> tuple[torch.Tensor, bool]:
    """``(spectrum, nyquist)``: complex64 with real-valued DC (and a Nyquist) bin."""
    spectrum = spectrum.to(torch.complex64)
    n_freq = spectrum.shape[-1]
    nyquist = n_psi % 2 == 0 and n_freq == n_psi // 2 + 1
    stop = n_freq - 1 if nyquist and n_freq > 1 else n_freq
    parts = [spectrum[..., :1].real.to(torch.complex64), spectrum[..., 1:stop]]

    if stop < n_freq:
        parts.append(spectrum[..., stop:].real.to(torch.complex64))

    return torch.cat(parts, dim=-1), nyquist


def max_spectrum(
    spectrum: torch.Tensor, n_psi: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(vmax, amax)`` of :func:`reduce_spectrum` without the moment sums."""
    corr = torch.fft.irfft(
        hermitian_spectrum(spectrum, n_psi)[0], n=n_psi, dim=-1, norm="forward"
    )
    vmax, amax = corr.reshape(corr.shape[0], -1).max(dim=1)

    return vmax, amax


def reduce_spectrum(
    spectrum: torch.Tensor, n_psi: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Per-pixel reduction of one batch's angular spectrum.

    Parameters
    ----------
    spectrum : torch.Tensor
        ``(P, N, F)`` complex rfft-form angular spectrum ``C`` of ``N`` hypotheses.
    n_psi : int
        In-plane angles recovered by ``irfft(C, n=n_psi, norm="forward")``.

    Returns
    -------
    tuple of torch.Tensor
        ``(s1, s2, vmax, amax)``, each ``(P,)``: the first and second moment sums
        over the batch's ``N * n_psi`` correlations, their maximum and its flat index
        into the ``(N, n_psi)`` grid (``hyp = amax // n_psi``, ``psi = amax % n_psi``).

    Notes
    -----
    The moments come from the spectrum by Parseval (``F <= n_psi // 2 + 1`` bins
    instead of ``n_psi`` samples): ``s1 = n_psi \sum Re C_0``,
    ``s2 = n_psi \sum (C_0^2 + 2 \sum_{k>0} |C_k|^2)``, with a Nyquist bin counted
    once and by its real part.

    The correlogram is real: the DC bin and a Nyquist bin enter by their real parts
    only (as in the fused kernel). Their imaginary parts are dropped here explicitly
    because cuFFT's complex-to-real transform leaves them undefined: with a nonzero
    imaginary Nyquist part its output depends on the batch shape (up to 4 % on the
    maximum).
    """
    s1, s2, corr = moments_and_correlogram(spectrum, n_psi)
    vmax, amax = corr.reshape(corr.shape[0], -1).max(dim=1)
    return s1, s2, vmax, amax


def moments_and_correlogram(
    spectrum: torch.Tensor, n_psi: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(s1, s2, corr)``: :func:`reduce_spectrum`'s moment sums and the ``(P, N,
    n_psi)`` correlogram itself (psi axis not yet reversed)."""
    spectrum, nyquist = hermitian_spectrum(spectrum, n_psi)
    corr = torch.fft.irfft(spectrum, n=n_psi, dim=-1, norm="forward")

    re, im = spectrum.real, spectrum.imag
    dc_real = re[..., 0]
    power = re * re + im * im  # |C|^2, (P, N, F)

    s1 = n_psi * dc_real.sum(dim=1)
    per_hyp = n_psi * (dc_real * dc_real + 2.0 * power[..., 1:].sum(dim=2))
    if nyquist:
        # the Nyquist bin is real and not doubled: replace its 2 |C|^2 by Re(C)^2
        per_hyp = per_hyp - n_psi * (2.0 * power[..., -1] - re[..., -1] * re[..., -1])
    s2 = per_hyp.sum(dim=1)
    return s1, s2, corr


# --------------------------------------------------------------------------- #
# Block statistics
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SpectrumSpec:
    """What a pass's spectra look like; decides which reduction applies.

    Attributes
    ----------
    dtype : torch.dtype
        complex64 or complex32 spectrum.
    n_freq : int
        ``F = k_stop`` angular frequencies.
    n_psi : int
        In-plane samples recovered by the inverse FFT.
    gemm_pixels : int
        Pixels per contraction (``P_g``).
    n_sub : int
        GEMM sub-batches per block (``block_pixels / gemm_pixels``).
    hyp_batch : int
        Hypotheses per contraction.
    n_virtual : int
        Hypotheses enumerated per pixel (all defocus planes x selected templates).
    device : torch.device
        Compute device.
    """

    dtype: torch.dtype
    n_freq: int
    n_psi: int
    gemm_pixels: int
    n_sub: int
    hyp_batch: int
    n_virtual: int
    device: torch.device


class BlockStats(ABC):
    """Per-pixel moments and maximum of one block over every hypothesis batch.

    Parameters
    ----------
    n_sub : int
        GEMM sub-batches per block.
    gemm_pixels : int
        Pixels per sub-batch.
    n_psi : int
        In-plane samples.
    device : torch.device
        Where the state lives.

    Attributes
    ----------
    corr_sum, corr_sum2 : torch.Tensor
        ``(n_sub * gemm_pixels,)`` float32 first and second moment sums.
    n_evaluated : int
        ``(hypothesis, psi)`` pairs every pixel of the block has seen.
    """

    #: Whether the reduction runs on the fused kernel (and the loop may be graphed).
    fused: bool = False

    def __init__(
        self, *, n_sub: int, gemm_pixels: int, n_psi: int, device: torch.device
    ) -> None:
        self.n_sub = int(n_sub)
        self.gemm_pixels = int(gemm_pixels)
        self.n_psi = int(n_psi)
        self.device = torch.device(device)
        n = self.n_sub * self.gemm_pixels
        self.corr_sum = torch.zeros(n, device=self.device, dtype=torch.float32)
        self.corr_sum2 = torch.zeros(n, device=self.device, dtype=torch.float32)
        self.n_evaluated = 0

    def rows(self, sub: int) -> slice:
        """The block rows of GEMM sub-batch ``sub``."""
        return slice(sub * self.gemm_pixels, (sub + 1) * self.gemm_pixels)

    @torch.no_grad()
    def clear(self) -> None:
        """Reset for a new block (in place: a captured loop holds the buffers)."""
        self.corr_sum.zero_()
        self.corr_sum2.zero_()
        self._clear_best()
        self.n_evaluated = 0

    @torch.no_grad()
    def consume(self, spectrum: Spectrum, batch: HypBatch, sub: int) -> None:
        """Reduce one hypothesis batch's spectrum into sub-batch ``sub``'s rows."""
        self._consume(spectrum, batch, self.rows(sub))
        if sub == 0:  # every sub-batch sees the same hypotheses
            self.n_evaluated += batch.size * self.n_psi

    def note_replayed(self, n_evaluated: int) -> None:
        """Set the evaluation count after a CUDA-graph replay (no Python ran)."""
        self.n_evaluated = int(n_evaluated)

    def needs_rerun(self) -> bool:
        """After a block's loop: whether it lost output and must run again.

        Only an emitting reduction whose entry buffer overflowed says so; it has then
        grown the buffer, and the rerun (which starts with :meth:`clear`) is exact.
        """
        return False

    @torch.no_grad()
    def finalize_into(
        self, outs: Mapping[str, torch.Tensor], start: int, n_valid: int
    ) -> None:
        """Write the block's maps into rows ``[start, start + n_valid)`` of ``outs``.

        Keys: ``mip``, ``mean``, ``variance``, ``zscore``, ``best_index``, ``best_psi``.
        """
        best, best_hyp, best_psi = self._best()
        n = max(self.n_evaluated, 1)
        mean = self.corr_sum / n
        variance = (self.corr_sum2 / n - mean * mean).clamp_min_(0.0)
        zscore = (best - mean) / variance.sqrt().clamp_min(1e-12)
        maps = {
            "mip": best,
            "mean": mean,
            "variance": variance,
            "zscore": zscore,
            "best_index": best_hyp,
            "best_psi": best_psi,
        }
        for key, value in maps.items():
            target = outs[key]
            target[start : start + n_valid] = value[:n_valid].to(
                target.device, target.dtype
            )

    @abstractmethod
    def _clear_best(self) -> None:
        """Reset the running maximum."""

    @abstractmethod
    def _consume(self, spectrum: Spectrum, batch: HypBatch, rows: slice) -> None:
        """Accumulate one batch into ``rows`` of the block."""

    @abstractmethod
    def _best(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(value, virtual hypothesis id, psi index)`` of every row's maximum."""


class TorchBlockStats(BlockStats):
    """The reference reduction: ``irfft``, Parseval moments and argmax per batch."""

    def __init__(
        self, *, n_sub: int, gemm_pixels: int, n_psi: int, device: torch.device
    ) -> None:
        super().__init__(
            n_sub=n_sub, gemm_pixels=gemm_pixels, n_psi=n_psi, device=device
        )
        n = self.n_sub * self.gemm_pixels
        self.best_corr = torch.full((n,), float("-inf"), device=self.device)
        self.best_hypothesis = torch.full(
            (n,), -1, device=self.device, dtype=torch.long
        )
        self.best_psi = torch.full((n,), -1, device=self.device, dtype=torch.long)

    def _clear_best(self) -> None:
        self.best_corr.fill_(float("-inf"))
        self.best_hypothesis.fill_(-1)
        self.best_psi.fill_(-1)

    def _consume(self, spectrum: Spectrum, batch: HypBatch, rows: slice) -> None:
        n_psi = self.n_psi
        s1, s2, vmax, amax = reduce_spectrum(spectrum.pnf(), n_psi)
        self.corr_sum[rows] += s1
        self.corr_sum2[rows] += s2
        best = self.best_corr[rows]
        improved = vmax > best
        hyp = batch.virtual_offset + torch.div(amax, n_psi, rounding_mode="floor")
        psi = (n_psi - amax % n_psi) % n_psi  # irfft(C), not irfft(conj C)
        torch.where(improved, vmax, best, out=best)
        best_hyp = self.best_hypothesis[rows]
        torch.where(improved, hyp, best_hyp, out=best_hyp)
        best_psi = self.best_psi[rows]
        torch.where(improved, psi, best_psi, out=best_psi)

    def _best(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.best_corr, self.best_hypothesis, self.best_psi


class LeanBlockStats(BlockStats):
    """The fused kernel accumulates every batch in-kernel into the block's buffers.

    The kernel adds each batch's moment sums to :attr:`corr_sum` /
    :attr:`corr_sum2` and merges its packed ``(value, (offset + q) * n_psi + psi)``
    maximum into :attr:`best_packed` by ``atomicMax``; :meth:`finalize_into` decodes
    the packed maximum once per block.
    """

    fused = True

    def __init__(
        self, *, n_sub: int, gemm_pixels: int, n_psi: int, device: torch.device
    ) -> None:
        super().__init__(
            n_sub=n_sub, gemm_pixels=gemm_pixels, n_psi=n_psi, device=device
        )
        sentinel = fused_kernel_loader.lean_sentinel_packed()
        if sentinel is None:
            raise RuntimeError("the fused iRFFT + statistics kernel is unavailable")
        self.sentinel = sentinel
        n = self.n_sub * self.gemm_pixels
        self.best_packed = torch.full(
            (n,), sentinel, device=self.device, dtype=torch.int64
        )

    def _clear_best(self) -> None:
        self.best_packed.fill_(self.sentinel)

    def _consume(self, spectrum: Spectrum, batch: HypBatch, rows: slice) -> None:
        ran = fused_kernel_loader.lean_irfft_stats_transposed(
            spectrum.native,
            self.n_psi,
            decode=False,
            hyp_offset=batch.virtual_offset,
            outs=[self.corr_sum[rows], self.corr_sum2[rows], self.best_packed[rows]],
        )
        if ran is None:
            raise RuntimeError(
                f"the fused kernel rejected a ({spectrum.native.dtype}, "
                f"{tuple(spectrum.native.shape)}) spectrum at n_psi={self.n_psi}"
            )

    def _best(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        value, flat = decode_argmax_packed(self.best_packed)
        n_psi = self.n_psi
        hyp = torch.div(flat, n_psi, rounding_mode="floor")
        psi = (n_psi - flat % n_psi) % n_psi
        return value, hyp, psi


# --------------------------------------------------------------------------- #
# Entry emission: every correlation above a z cut, not only the maximum
# --------------------------------------------------------------------------- #


@dataclass
class EmittedEntries:
    """Correlations with per-pixel z >= ``z_cut`` collected by :func:`emit_entries`.

    Every array is 1-D and aligned; ``column`` is the stage's compact pixel order
    (``StageResult.pixel_index[column]`` is the flat pixel id), ``virtual`` the
    plan's virtual hypothesis id, ``psi`` the in-plane index (already reversed like
    the maps' ``best_psi``), ``value`` the raw correlation and ``mean``/``std`` that
    pixel's moments over every (hypothesis, psi) of the stage.
    """

    z_cut: float
    margin: float = 0.5
    normalize: str = "stage"
    #: added to emitted columns: the runner's position of the current band in the
    #: stage's concatenated (compact) pixel order
    column_offset: int = 0
    chunks: list[dict[str, torch.Tensor]] | None = None

    def __post_init__(self) -> None:
        self.chunks = []

    def add(self, **arrays: torch.Tensor) -> None:
        assert self.chunks is not None
        self.chunks.append({k: v.detach().cpu() for k, v in arrays.items()})

    def gather(self) -> dict[str, torch.Tensor]:
        """Every chunk concatenated (empty arrays when nothing was emitted)."""
        assert self.chunks is not None
        keys = ("column", "virtual", "psi", "value", "z", "mean", "std")
        if not self.chunks:
            return {k: torch.empty(0) for k in keys}
        return {k: torch.cat([c[k] for c in self.chunks]) for k in keys}

    @property
    def n_entries(self) -> int:
        assert self.chunks is not None
        return sum(int(c["value"].numel()) for c in self.chunks)


_EMIT: EmittedEntries | None = None


def emission_active() -> bool:
    """Whether passes planned now must emit entries."""
    return _EMIT is not None


def emission_sink() -> EmittedEntries | None:
    """The active :func:`emit_entries` sink, if any."""
    return _EMIT


@contextlib.contextmanager
def emit_entries(
    z_cut: float, margin: float = 0.5, normalize: str = "stage"
) -> Iterator[EmittedEntries]:
    """Collect every correlation with per-pixel z >= ``z_cut`` from the passes run
    inside the context (the correlation table of a 2DTM search).

    Passes planned inside the context reduce on the fused kernel where it applies
    (:class:`FusedEmittingBlockStats`; the reference :class:`EmittingBlockStats`
    otherwise, e.g. on CPU or with ``Tuning(use_fused_kernel=False)``); emitting
    loops are cached apart from plain ones.

    ``normalize="stage"``: z over the pass's own hypotheses. Each batch keeps
    correlations above ``mean + (z_cut - margin) sd`` of the pixel's moments so far;
    the block's exact moments then apply the cut.

    ``normalize="all"``: each pixel's mean and sd over EVERY template of the
    searcher's weights (all planes, all psi), in closed form (:mod:`.moments`), while
    the pass correlates only its own hypotheses -- an angular restriction then limits
    what may be detected, not what z is measured against (Leopard-EM's default). The
    maps' mean, variance and z-score use the same moments, known before the block
    runs, so the cut applies directly.
    """
    if normalize not in ("stage", "all"):
        raise ValueError(f"normalize must be 'stage' or 'all', not {normalize!r}")
    global _EMIT
    previous, _EMIT = _EMIT, EmittedEntries(
        z_cut=float(z_cut), margin=float(margin), normalize=normalize
    )
    try:
        yield _EMIT
    finally:
        _EMIT = previous


class EmittingBlockStats(TorchBlockStats):
    """:class:`TorchBlockStats` that also emits entries above a z cut."""

    def __init__(
        self,
        *,
        n_sub: int,
        gemm_pixels: int,
        n_psi: int,
        device: torch.device,
        sink: EmittedEntries,
    ) -> None:
        super().__init__(
            n_sub=n_sub, gemm_pixels=gemm_pixels, n_psi=n_psi, device=device
        )
        self._sink = sink
        self.seen = torch.zeros(self.n_sub, dtype=torch.float64)
        self.buffer: list[tuple[torch.Tensor, ...]] = []
        #: ``(mean, sd)`` of the block's rows over a wider template set, set by the
        #: correlator before each block when the sink normalises over every template
        self.external: tuple[torch.Tensor, torch.Tensor] | None = None

    def set_external_moments(
        self, mean: torch.Tensor, variance: torch.Tensor, n_valid: int
    ) -> None:
        """Use these ``(n_valid,)`` moments for this block (padding rows never emit)."""
        n = self.n_sub * self.gemm_pixels
        m = torch.zeros(n, device=self.device, dtype=torch.float32)
        sd = torch.full((n,), float("inf"), device=self.device, dtype=torch.float32)
        m[:n_valid] = mean[:n_valid]
        sd[:n_valid] = variance[:n_valid].clamp_min(0.0).sqrt().clamp_min(1e-12)
        self.external = (m, sd)

    @property
    def sink(self) -> EmittedEntries:
        return _EMIT if _EMIT is not None else self._sink

    def _clear_best(self) -> None:
        super()._clear_best()
        self.seen.zero_()
        self.buffer.clear()

    def _consume(self, spectrum: Spectrum, batch: HypBatch, rows: slice) -> None:
        n_psi = self.n_psi
        s1, s2, corr = moments_and_correlogram(spectrum.pnf(), n_psi)
        self.corr_sum[rows] += s1
        self.corr_sum2[rows] += s2
        flat = corr.reshape(corr.shape[0], -1)
        vmax, amax = flat.max(dim=1)
        best = self.best_corr[rows]
        improved = vmax > best
        hyp = batch.virtual_offset + torch.div(amax, n_psi, rounding_mode="floor")
        psi = (n_psi - amax % n_psi) % n_psi
        torch.where(improved, vmax, best, out=best)
        best_hyp = self.best_hypothesis[rows]
        torch.where(improved, hyp, best_hyp, out=best_hyp)
        best_psi = self.best_psi[rows]
        torch.where(improved, psi, best_psi, out=best_psi)

        if self.external is not None:  # exact moments, known up front
            mean, sd = (v[rows] for v in self.external)
            floor = mean + self.sink.z_cut * sd
        else:  # the pixel's moments so far, less a margin
            sub = rows.start // self.gemm_pixels
            self.seen[sub] += batch.size * n_psi
            n = float(self.seen[sub])
            mean = self.corr_sum[rows] / n
            sd = (self.corr_sum2[rows] / n - mean * mean).clamp_min(0.0).sqrt()
            floor = mean + (self.sink.z_cut - self.sink.margin) * sd
        hit = (corr >= floor[:, None, None]).nonzero()
        if hit.numel():
            p, q, a = hit.unbind(1)
            self.buffer.append(
                (
                    p + rows.start,
                    batch.virtual_offset + q,
                    (n_psi - a) % n_psi,
                    corr[p, q, a],
                )
            )

    @torch.no_grad()
    def finalize_into(
        self, outs: Mapping[str, torch.Tensor], start: int, n_valid: int
    ) -> None:
        super().finalize_into(outs, start, n_valid)
        if self.external is not None:
            mean, sd = self.external
            best = self.best_corr[:n_valid]
            for key, value in (
                ("mean", mean[:n_valid]),
                ("variance", sd[:n_valid] ** 2),
                ("zscore", (best - mean[:n_valid]) / sd[:n_valid]),
            ):
                target = outs[key]
                target[start : start + n_valid] = value.to(target.device, target.dtype)
        else:
            n = max(self.n_evaluated, 1)
            mean = self.corr_sum / n
            sd = (self.corr_sum2 / n - mean * mean).clamp_min(0.0).sqrt().clamp_min(1e-12)
        self.external = None
        if not self.buffer:
            return
        row, virtual, psi, value = (torch.cat(c) for c in zip(*self.buffer))
        self.buffer.clear()
        _add_entries(self.sink, row, virtual, psi, value, mean, sd, start, n_valid)


def _add_entries(
    sink: EmittedEntries,
    row: torch.Tensor,
    virtual: torch.Tensor,
    psi: torch.Tensor,
    value: torch.Tensor,
    mean: torch.Tensor,
    sd: torch.Tensor,
    start: int,
    n_valid: int,
) -> None:
    """Hand a block's candidate correlations to ``sink``.

    Kept: those of valid rows (``row < n_valid``) with
    ``z = (value - mean[row]) / sd[row] >= sink.z_cut``.
    """
    z = (value - mean[row]) / sd[row]
    keep = (z >= sink.z_cut) & (row < n_valid)
    if bool(keep.any()):
        row = row[keep]
        sink.add(
            column=row + start + sink.column_offset,
            virtual=virtual[keep],
            psi=psi[keep],
            value=value[keep],
            z=z[keep],
            mean=mean[row],
            std=sd[row],
        )


class EntryBuffer:
    """Device-side append buffer the emitting kernel writes records into.

    ``state`` is the kernel's ``EmitSink``: int64 words ``[count, capacity, keys_ptr,
    values_ptr]``. The kernel reads capacity and pointers when it runs, so
    :meth:`grow` swaps in larger buffers without re-capturing a graph that holds
    ``state``; :meth:`reset` (zeroing the counter) is a device op a graph captures.

    Parameters
    ----------
    capacity : int
        Records the buffers hold initially.
    device : torch.device
        A CUDA device.
    """

    def __init__(self, capacity: int, device: torch.device) -> None:
        self.device = torch.device(device)
        self.state = torch.zeros(4, dtype=torch.int64, device=self.device)
        self.keys = torch.empty(0, dtype=torch.int64, device=self.device)
        self.values = torch.empty(0, dtype=torch.float32, device=self.device)
        self._allocate(int(capacity))

    @property
    def capacity(self) -> int:
        """Records the buffers hold."""
        return int(self.keys.numel())

    def _allocate(self, capacity: int) -> None:
        self.keys = torch.empty(capacity, dtype=torch.int64, device=self.device)
        self.values = torch.empty(capacity, dtype=torch.float32, device=self.device)
        words = torch.tensor(
            [0, capacity, self.keys.data_ptr(), self.values.data_ptr()],
            dtype=torch.int64,
        )
        self.state.copy_(words)  # host -> device, ordered on the current stream

    def reset(self) -> None:
        """Zero the record counter (in place; captured by a graph)."""
        self.state[:1].zero_()

    def count(self) -> int:
        """Records the kernel asked to append since :meth:`reset` (host sync)."""
        return int(self.state[0].item())

    def grow(self, needed: int) -> None:
        """Room for at least ``needed`` records (and some headroom).

        Drops the contents. The device keeps using the old buffers until the work
        queued on it before this call has run (the stream orders the swap).
        """
        capacity = self.capacity
        while capacity < needed:
            capacity *= 2
        self._allocate(max(capacity, needed + needed // 2))

    def records(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The first ``n`` records' ``(keys, values)`` (views)."""
        return self.keys[:n], self.values[:n]


class FusedEmittingBlockStats(LeanBlockStats):
    """:class:`LeanBlockStats` whose kernel also emits entries.

    Every correlation at or above the pixel's floor ``mean + z_cut * sd`` goes into an
    :class:`EntryBuffer`. The floor comes from the block's exact moments
    (:meth:`set_external_moments`, called before the block runs); the kernel compares in
    registers and appends the rare hits through an atomic counter, so the block loop has
    no host sync and is captured as a CUDA graph like the plain fused loop. After the
    loop, :meth:`needs_rerun` reads the counter once (the block's one host sync) and
    grows the buffer when it overflowed; :meth:`finalize_into` writes the maps (moments
    from the external ones, as :class:`EmittingBlockStats`) and hands the records,
    sorted by (row, hypothesis, psi), to the sink.

    Parameters
    ----------
    capacity : int, optional
        Initial records of the buffer (default: 32 per block row, at least 2**16).
    """

    def __init__(
        self,
        *,
        n_sub: int,
        gemm_pixels: int,
        n_psi: int,
        device: torch.device,
        sink: EmittedEntries,
        capacity: int | None = None,
    ) -> None:
        super().__init__(
            n_sub=n_sub, gemm_pixels=gemm_pixels, n_psi=n_psi, device=device
        )
        self._sink = sink
        n = self.n_sub * self.gemm_pixels
        self.ext_mean = torch.zeros(n, device=self.device, dtype=torch.float32)
        self.ext_sd = torch.full((n,), float("inf"), device=self.device)
        #: the per-row floor the kernel reads (+inf: the row never emits)
        self.floor = torch.full((n,), float("inf"), device=self.device)
        self.external_set = False
        self.entries = EntryBuffer(
            capacity if capacity is not None else max(2**16, 32 * n), self.device
        )
        self._n_records: int | None = None

    @property
    def sink(self) -> EmittedEntries:
        """The active :func:`emit_entries` sink (the one at construction outside)."""
        return _EMIT if _EMIT is not None else self._sink

    def set_external_moments(
        self, mean: torch.Tensor, variance: torch.Tensor, n_valid: int
    ) -> None:
        """Use these ``(n_valid,)`` moments for this block.

        Written in place: a captured loop reads the floor buffer. Padding rows never
        emit.
        """
        self.ext_mean.zero_()
        self.ext_sd.fill_(float("inf"))
        self.ext_mean[:n_valid] = mean[:n_valid]
        sd = variance[:n_valid].clamp_min(0.0).sqrt().clamp_min(1e-12)
        self.ext_sd[:n_valid] = sd
        self.floor.fill_(float("inf"))
        # the reference's floor, operation for operation
        self.floor[:n_valid] = (
            self.ext_mean[:n_valid] + self.sink.z_cut * self.ext_sd[:n_valid]
        )
        self.external_set = True

    def _clear_best(self) -> None:
        super()._clear_best()
        self.entries.reset()
        self._n_records = None

    def _consume(self, spectrum: Spectrum, batch: HypBatch, rows: slice) -> None:
        ok = fused_kernel_loader.lean_irfft_emit_transposed(
            spectrum.native,
            self.n_psi,
            hyp_offset=batch.virtual_offset,
            outs=[self.corr_sum[rows], self.corr_sum2[rows], self.best_packed[rows]],
            floor=self.floor[rows],
            sink=self.entries.state,
            row_offset=rows.start,
        )
        if not ok:
            raise RuntimeError(
                f"the fused emitting kernel rejected a ({spectrum.native.dtype}, "
                f"{tuple(spectrum.native.shape)}) spectrum at n_psi={self.n_psi}"
            )

    def needs_rerun(self) -> bool:
        """Read the record count (the block's host sync); grow on overflow."""
        count = self.entries.count()
        if count > self.entries.capacity:
            self.entries.grow(count)
            self._n_records = None
            return True
        self._n_records = count
        return False

    @torch.no_grad()
    def finalize_into(
        self, outs: Mapping[str, torch.Tensor], start: int, n_valid: int
    ) -> None:
        """The maps with the external moments, then the block's entries."""
        if not self.external_set:
            raise RuntimeError(
                "fused entry emission needs the block's moments before it runs "
                "(set_external_moments)"
            )
        super().finalize_into(outs, start, n_valid)
        mean, sd = self.ext_mean, self.ext_sd
        best = self._best()[0][:n_valid]
        for key, value in (
            ("mean", mean[:n_valid]),
            ("variance", sd[:n_valid] ** 2),
            ("zscore", (best - mean[:n_valid]) / sd[:n_valid]),
        ):
            target = outs[key]
            target[start : start + n_valid] = value.to(target.device, target.dtype)
        self.external_set = False
        # the count needs_rerun() read for this block (a graph replay runs no Python,
        # so it is consumed here and never carried over to the next block)
        n = self.entries.count() if self._n_records is None else self._n_records
        self._n_records = None
        if n > self.entries.capacity:
            raise RuntimeError(
                f"the entry buffer overflowed ({n} > {self.entries.capacity} "
                "records): rerun the block after needs_rerun()"
            )
        if n == 0:
            return
        keys, value = self.entries.records(n)
        keys, order = torch.sort(keys)  # deterministic order; keys are unique
        value = value[order]
        row = keys >> 32
        flat = keys & 0xFFFFFFFF
        n_psi = self.n_psi
        virtual = torch.div(flat, n_psi, rounding_mode="floor")
        psi = (n_psi - flat % n_psi) % n_psi  # irfft(C), not irfft(conj C)
        _add_entries(self.sink, row, virtual, psi, value, mean, sd, start, n_valid)


def fused_stats_supported(spec: SpectrumSpec) -> bool:
    """Whether a pass with ``spec`` reduces on the fused kernel.

    True when the spectrum is a CUDA complex64/complex32 tensor, ``(n_psi, n_freq)``
    is covered by the register-resident kernel, the packed index
    ``n_virtual * n_psi`` fits 32 bits and the extension compiled.
    """
    return bool(
        spec.device.type == "cuda"
        and spec.dtype in (torch.complex64, torch.complex32)
        and fused_kernel_loader.lean_supported(spec.n_psi, spec.n_freq)
        and spec.n_virtual * spec.n_psi < 2**32
        and fused_kernel_loader.lean_sentinel_packed() is not None
    )


def make_block_stats(spec: SpectrumSpec, *, fused: bool) -> BlockStats:
    """A fresh block accumulator for ``spec`` (the fused kernel when ``fused``).

    Inside :func:`emit_entries` an emitting one.
    """
    if _EMIT is not None:
        emitting: type[FusedEmittingBlockStats | EmittingBlockStats] = (
            FusedEmittingBlockStats if fused else EmittingBlockStats
        )
        return emitting(
            n_sub=spec.n_sub,
            gemm_pixels=spec.gemm_pixels,
            n_psi=spec.n_psi,
            device=spec.device,
            sink=_EMIT,
        )
    cls: type[BlockStats] = LeanBlockStats if fused else TorchBlockStats
    return cls(
        n_sub=spec.n_sub,
        gemm_pixels=spec.gemm_pixels,
        n_psi=spec.n_psi,
        device=spec.device,
    )
