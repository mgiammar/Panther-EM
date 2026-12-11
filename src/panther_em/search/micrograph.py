"""Prepared micrograph for SVD-based search including power and CTF noise-model curves.

- the search image ``x``: the micrograph under ``W_avg * C_i^2``, normalized to have
  zero mean and unit variance.
- ``noise (D, F)``: the ring mean of ``|x^ * CTF_d|^2 / (H W)`` per CTF plane.
- ``signal (D, F)``: the ring mean of ``CTF_d^2 * C_i^2``.
- ``level (H, W)``: the relative local noise level, the mean over the template's
  support disk at every pixel of the image flattened by its own noise curve inside
  the band (mean 1).
- ``mask (H, W)``: optional, the pixels a particle center may lie on; only those
  are searched.
- ``hypothesis_scale (D, N)``: optional, the factor every ``(plane, template row)``
  hypothesis's correlation is multiplied by (after-CTF noise normalization,
  :mod:`panther_em.search.normalization`).
- ``psi_modulation (D, N, 9)``: optional, its in-plane (psi) modulation: each psi
  sample of a hypothesis is further multiplied by ``m(i)`` before the maximum
  (:func:`panther_em.search.normalization.psi_modulation`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import h5py
import torch

from panther_em._hdf5 import check_format, create_dataset, write_format
from panther_em.filters.curves import curve_to_grid
from panther_em.search.correlation.reduction import PSI_MOD_ROWS

if TYPE_CHECKING:
    from pathlib import Path

    from panther_em.approximation.errors import PerSpatialFrequencyErrorTable
    from panther_em.filters.whitening import WhiteningFilter

# Fraction of the in-band mean noise power the level map's flattening is floored at
# (keeps near-empty rings from being amplified).
FLATTEN_FLOOR = 0.05

# Band grid values above which a frequency counts as in band.
IN_BAND = 1e-3


def disk_mean(values: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """Mean of ``values (H, W)`` over the support disk centered at every pixel."""
    h, w = int(values.shape[-2]), int(values.shape[-1])
    k_h, k_w = int(support.shape[0]), int(support.shape[1])
    full = (h + k_h - 1, w + k_w - 1)

    kernel = support.to(values.dtype) / support.sum()
    kernel_spectrum = torch.fft.rfft2(kernel, s=full)
    numerator = torch.fft.irfft2(
        torch.fft.rfft2(values, s=full) * kernel_spectrum, s=full
    )
    denominator = torch.fft.irfft2(
        torch.fft.rfft2(torch.ones_like(values), s=full) * kernel_spectrum, s=full
    )

    # Windowed re-centering to per-pixel
    r0, c0 = k_h // 2, k_w // 2  # the support's center, the FFT center
    window = (slice(r0, r0 + h), slice(c0, c0 + w))

    mean: torch.Tensor = numerator[window] / denominator[window].clamp_min(1e-12)
    return mean


@dataclass(frozen=True, eq=False)
class Micrograph:
    """One micrograph's search image, CTF planes and noise-model curves.

    Build with :meth:`prepare` (or :meth:`load` a saved one); the constructor only
    validates.

    Parameters
    ----------
    name : str
        The micrograph's name in the :class:`~panther_em.filters.WhiteningFilter`.
    image : torch.Tensor
        ``(H, W)`` float32 search image (the micrograph under ``W_avg * C_i^2``, zero
        mean, unit variance).
    ctf : torch.Tensor
        ``(D, H, W // 2 + 1)`` float32 CTF planes in rfft layout, on ``image``'s device.
    frequencies : torch.Tensor
        ``(F,)`` float32 CPU axis of the curves (the error tables' axis).
    noise, signal : torch.Tensor
        ``(D, F)`` float64 CPU noise power and signal weight per plane and ring.
    level : torch.Tensor
        ``(H, W)`` float32 CPU relative noise level (mean 1).
    pixel_size : float
        Angstrom per pixel, for the B-factor envelope of the signal weight.
    mask : torch.Tensor, optional
        ``(H, W)`` bool CPU mask in image coordinates: ``True`` where a particle center
        may lie. Only those pixels are searched (the search grid's position ``(r, c)``
        is the box centered on image pixel ``(r + kH // 2, c + kW // 2)``). THe other
        positions are labeled ``MASKED``. ``None`` (default) searches every position.
        A mask over search positions instead of image pixels may be supported later.
    hypothesis_scale : torch.Tensor, optional
        ``(D, N)`` float64 CPU factor (finite, positive) of every ``(plane, template
        row)`` hypothesis: the search multiplies that hypothesis's correlation by it
        and the threshold test its noise variances by its square. Set by
        :func:`panther_em.search.normalization.normalize`; ``None`` (default) leaves
        every hypothesis unscaled.
    psi_modulation : torch.Tensor, optional
        ``(D, N, 9)`` float64 CPU coefficients ``(m_0, a_1, b_1, ..., a_4, b_4)`` of
        every hypothesis's psi modulation ``m(i)`` (needs ``hypothesis_scale``): the
        search multiplies psi sample ``i`` by ``hypothesis_scale * m(i)`` before the
        maximum and the moments by ``hypothesis_scale`` alone; the threshold test
        takes the largest factor. Set by
        :func:`panther_em.search.normalization.normalize` with ``psi_harmonics > 0``.
    """

    name: str
    image: torch.Tensor
    ctf: torch.Tensor
    frequencies: torch.Tensor
    noise: torch.Tensor
    signal: torch.Tensor
    level: torch.Tensor
    pixel_size: float
    mask: torch.Tensor | None = None
    hypothesis_scale: torch.Tensor | None = None
    psi_modulation: torch.Tensor | None = None

    def __post_init__(self) -> None:
        """Validate (never coerce); see :meth:`prepare`."""
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")

        x = self.image
        if x.dim() != 2 or x.dtype is not torch.float32:
            raise ValueError("image must be a float32 (H, W) tensor")
        h, w = int(x.shape[0]), int(x.shape[1])

        c = self.ctf
        if c.dim() != 3 or c.dtype is not torch.float32 or c.shape[0] < 1:
            raise ValueError("ctf must be a float32 (D, H, W // 2 + 1) tensor, D >= 1")
        if tuple(c.shape[1:]) != (h, w // 2 + 1):
            raise ValueError(
                f"ctf planes must be ({h}, {w // 2 + 1}) for a {(h, w)} image, got "
                f"{tuple(c.shape[1:])}"
            )
        if c.device != x.device:
            raise ValueError("ctf must be on the image's device")

        f = self.frequencies
        if f.dim() != 1 or f.dtype is not torch.float32 or f.device.type != "cpu":
            raise ValueError("frequencies must be a 1-D float32 CPU tensor")
        if f.numel() < 2 or not bool(torch.all(f[1:] > f[:-1])):
            raise ValueError("frequencies must increase over at least two bins")

        n_planes, n_bins = int(c.shape[0]), int(f.numel())
        for label, t in (("noise", self.noise), ("signal", self.signal)):
            if (
                tuple(t.shape) != (n_planes, n_bins)
                or t.dtype is not torch.float64
                or t.device.type != "cpu"
            ):
                raise ValueError(
                    f"{label} must be a float64 CPU ({n_planes}, {n_bins}) tensor"
                )
            if not bool(torch.isfinite(t).all()) or bool((t < 0).any()):
                raise ValueError(f"{label} must be finite and non-negative")

        lv = self.level
        if (
            tuple(lv.shape) != (h, w)
            or lv.dtype is not torch.float32
            or lv.device.type != "cpu"
        ):
            raise ValueError(f"level must be a float32 CPU {(h, w)} tensor")
        if not bool(torch.isfinite(lv).all()) or bool((lv <= 0).any()):
            raise ValueError("level must be finite and positive")

        if not self.pixel_size > 0.0:
            raise ValueError("pixel_size must be positive")

        m = self.mask
        if m is not None and (
            tuple(m.shape) != (h, w)
            or m.dtype is not torch.bool
            or m.device.type != "cpu"
        ):
            raise ValueError(f"mask must be a bool CPU {(h, w)} tensor")

        hs = self.hypothesis_scale
        if hs is not None:
            if (
                hs.dim() != 2
                or int(hs.shape[0]) != n_planes
                or hs.dtype is not torch.float64
                or hs.device.type != "cpu"
            ):
                raise ValueError(
                    f"hypothesis_scale must be a float64 CPU ({n_planes}, N) tensor"
                )
            if not bool(torch.isfinite(hs).all()) or bool((hs <= 0).any()):
                raise ValueError("hypothesis_scale must be finite and positive")

        pm = self.psi_modulation
        if pm is not None:
            if hs is None:
                raise ValueError("psi_modulation needs hypothesis_scale")
            if (
                pm.dim() != 3
                or tuple(pm.shape[:2]) != tuple(hs.shape)
                or int(pm.shape[2]) != PSI_MOD_ROWS
                or pm.dtype is not torch.float64
                or pm.device.type != "cpu"
            ):
                raise ValueError(
                    f"psi_modulation must be a float64 CPU {(*hs.shape, PSI_MOD_ROWS)} "
                    "tensor"
                )
            if not bool(torch.isfinite(pm).all()):
                raise ValueError("psi_modulation must be finite")

    @classmethod
    def prepare(
        cls,
        raw: torch.Tensor,
        name: str,
        whitening: WhiteningFilter,
        ctf: torch.Tensor,
        table: PerSpatialFrequencyErrorTable,
        *,
        pixel_size: float,
        mask: torch.Tensor | None = None,
    ) -> Micrograph:
        """Whiten one micrograph and estimate its noise-model curves and level map.

        Parameters
        ----------
        raw : torch.Tensor
            ``(H, W)`` real micrograph, pre-processed exactly as the images the
            whitening filter was built from (checked).
        name : str
            Key reference into ``whitening`` for the micrograph's correction filters.
        whitening : WhiteningFilter
            ``W_avg`` across dataset, the micrograph's ``C_i`` and the band.
        ctf : torch.Tensor
            ``(D, H, W // 2 + 1)`` real CTF planes in rfft layout.
        table : PerSpatialFrequencyErrorTable
            An error table of the template along its spatial  frequency axis. Carries
            the curves, its support disk the level map.
        pixel_size : float
            Angstrom per pixel.
        mask : torch.Tensor, optional
            ``(H, W)`` bool mask for pixels with a valid a particle center.

        Returns
        -------
        Micrograph
            Image and CTF planes on the micrograph's device; curves and map on the CPU.
        """
        if raw.dim() != 2 or raw.is_complex():
            raise ValueError(
                f"the micrograph must be a real (H, W) tensor, got {tuple(raw.shape)}"
            )

        if ctf.is_complex():
            raise ValueError("ctf planes must be real")

        h, w = int(raw.shape[0]), int(raw.shape[1])

        if ctf.dim() != 3 or tuple(ctf.shape[1:]) != (h, w // 2 + 1):
            raise ValueError(
                f"ctf planes must be (D, {h}, {w // 2 + 1}) for a {(h, w)} micrograph, "
                f"got {tuple(ctf.shape)}"
            )

        whitening.check_template_filter(table.template_filter)
        whitening.check_image(name, raw)

        device = raw.device
        shape = (h, w)
        ctf = ctf.to(device=device, dtype=torch.float32)
        freq = table.frequencies

        # Prepare image with W_avg * C_i^2, then set mean zero, variance one.
        filtered = torch.fft.irfft2(
            torch.fft.rfft2(raw.to(torch.float32))
            * whitening.image_filter(name, shape, device),
            s=shape,
        )
        image = (filtered - filtered.mean()) / filtered.std()
        spectrum = torch.fft.rfft2(image)

        # full-grid ring means on the table's axis (bins shared by every micrograph)
        bins = table.image_bins(shape, device)

        def ring_mean(values: torch.Tensor) -> torch.Tensor:
            return bins.ring_mean(values[None].to(torch.float64))[0].cpu()

        power = spectrum.abs().square().to(torch.float64)
        correction = whitening.correction_grid(name, shape, device).square()
        n_planes = int(ctf.shape[0])
        noise = torch.empty((n_planes, freq.numel()), dtype=torch.float64)
        signal = torch.empty_like(noise)
        for d in range(n_planes):
            ctf2 = ctf[d].square()
            noise[d] = ring_mean(power * ctf2) / float(h * w)
            signal[d] = ring_mean(ctf2 * correction)

        image_noise = ring_mean(power) / float(h * w)  # the unfiltered image's curve
        level = _level_map(spectrum, image_noise, freq, table.support, whitening, shape)

        return cls(
            str(name),
            image,
            ctf,
            freq,
            noise,
            signal,
            level,
            float(pixel_size),
            mask=None if mask is None else mask.to("cpu"),
        )

    def with_mask(self, mask: torch.Tensor | None) -> Micrograph:
        """A copy searched under ``mask`` (``(H, W)`` bool, moved to the CPU)."""
        return replace(self, mask=None if mask is None else mask.to("cpu"))

    def to(self, device: torch.device | str) -> Micrograph:
        """A copy with image and CTF planes on ``device`` (curves and mask stay)."""
        return replace(self, image=self.image.to(device), ctf=self.ctf.to(device))

    # -- sizes -----------------------------------------------------------------

    @property
    def image_shape(self) -> tuple[int, int]:
        """``(H, W)``."""
        return int(self.image.shape[0]), int(self.image.shape[1])

    @property
    def n_defocus(self) -> int:
        """CTF planes ``D``."""
        return int(self.ctf.shape[0])

    @property
    def n_bins(self) -> int:
        """``F``."""
        return int(self.frequencies.numel())

    # -- I/O -------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Write to HDF5, so a micrograph is prepared once per dataset."""
        with h5py.File(path, "w") as f:
            write_format(f, "micrograph")
            f.attrs["name"] = self.name
            f.attrs["pixel_size"] = self.pixel_size
            for field in ("image", "ctf", "frequencies", "noise", "signal", "level"):
                f[field] = getattr(self, field).cpu().numpy()
            if self.mask is not None:
                create_dataset(f, "mask", self.mask.numpy())
            if self.hypothesis_scale is not None:
                create_dataset(f, "hypothesis_scale", self.hypothesis_scale.numpy())
            if self.psi_modulation is not None:
                create_dataset(f, "psi_modulation", self.psi_modulation.numpy())

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str = "cpu") -> Micrograph:
        """Read a file written by :meth:`save`; image and CTF planes on ``device``."""
        with h5py.File(path, "r") as f:
            check_format(f, "micrograph", path)

            def read(field: str) -> torch.Tensor:
                return torch.from_numpy(f[field][()])

            name = f.attrs["name"]
            micrograph = cls(
                name=name.decode() if isinstance(name, bytes) else str(name),
                image=read("image"),
                ctf=read("ctf"),
                frequencies=read("frequencies"),
                noise=read("noise"),
                signal=read("signal"),
                level=read("level"),
                pixel_size=float(f.attrs["pixel_size"]),
                mask=read("mask") if "mask" in f else None,
                hypothesis_scale=(
                    read("hypothesis_scale") if "hypothesis_scale" in f else None
                ),
                psi_modulation=(
                    read("psi_modulation") if "psi_modulation" in f else None
                ),
            )
        return micrograph.to(device)


def _level_map(
    spectrum: torch.Tensor,
    noise: torch.Tensor,
    frequencies: torch.Tensor,
    support: torch.Tensor,
    whitening: WhiteningFilter,
    shape: tuple[int, int],
) -> torch.Tensor:
    """``(H, W)`` relative local noise level of the search image (mean 1, CPU).

    Notes
    -----
    The image (``spectrum``, its rfft) is flattened inside the band by
    ``band / sqrt(max(S, floor * mean_band S))`` with ``S`` its own noise curve
    ``noise (F,)``, squared, and averaged over the support disk at every pixel.
    """
    device = spectrum.device
    s_grid = curve_to_grid(noise.to(torch.float32), frequencies, shape, device=device)
    band = whitening.band_grid(shape, device)
    s_band = s_grid[band > IN_BAND].mean()
    flatten = band / torch.sqrt(s_grid.clamp_min(FLATTEN_FLOOR * s_band))
    flat = torch.fft.irfft2(spectrum * flatten, s=shape)
    local = disk_mean(flat.square(), support.to(device))
    local = local.clamp_min(torch.finfo(torch.float32).tiny)
    return (local / local.mean()).to(torch.float32).cpu()
