"""Fused entry emission: the emitting kernel and :class:`FusedEmittingBlockStats`.

- the emitting kernel's moments and packed maximum are the plain kernel's, bit for
  bit; its records are the correlations at or above each pixel's floor (to rounding
  at the floor), with the right keys and values, at every ``n_psi``, for complex64
  and complex32 spectra, over several hypothesis tiles;
- an overflowing buffer reports it, keeps a prefix, and after growing (same device
  words, so a captured graph stays valid) a rerun is complete;
- :class:`FusedEmittingBlockStats` against the reference :class:`EmittingBlockStats`
  and a dense correlogram over batches, sub-batches and padding rows, eagerly and
  replayed from a CUDA graph through a buffer overflow;
- an emitting search stage on CUDA: the fused (graphed) path, the reference path and
  the dense correlogram agree;
- on CPU: the selection of the reference reduction and the buffer's bookkeeping.
"""

from __future__ import annotations

import warnings
from dataclasses import replace

import pytest
import torch
from test_emission import emitted
from test_reduction import _batches, correlogram, native_spectrum
from test_search import _image

from panther_em.search.config import ExecutionConfig, Tuning
from panther_em.search.correlation import Spectrum
from panther_em.search.correlation.contraction import BatchShape
from panther_em.search.correlation.kernels import fused_kernel_loader
from panther_em.search.correlation.reduction import (
    EmittingBlockStats,
    EntryBuffer,
    FusedEmittingBlockStats,
    SpectrumSpec,
    emit_entries,
    make_block_stats,
)
from panther_em.search.images import SearchImages
from panther_em.search.searcher import Searcher
from panther_em.search.stage import Stage
from panther_em.search.template import Template

CUDA = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA, reason="requires a CUDA device")
pytestmark = pytest.mark.filterwarnings(
    "ignore:ComplexHalf support is experimental",
    "ignore:.*__array_wrap__ must accept.*:DeprecationWarning",
    "ignore:.*__array__ implementation doesn't accept.*:DeprecationWarning",
)
MAP_KEYS = ("mip", "mean", "variance", "zscore", "best_index", "best_psi")


@pytest.fixture
def lean():
    if not CUDA:
        pytest.skip("requires a CUDA device")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if fused_kernel_loader._try_compile() is None:
            pytest.skip("the lean kernel did not compile")


def _fresh_state(p, device="cuda"):
    sentinel = fused_kernel_loader.lean_sentinel_packed()
    return [
        torch.zeros(p, device=device),
        torch.zeros(p, device=device),
        torch.full((p,), sentinel, dtype=torch.int64, device=device),
    ]


def _decode(keys, values, n_psi, hyp_offset, row_offset):
    row = (keys >> 32) - row_offset
    flat = keys & 0xFFFFFFFF
    return {
        (int(r), int(f // n_psi) - hyp_offset, int(f % n_psi)): float(v)
        for r, f, v in zip(row.cpu(), flat.cpu(), values.cpu(), strict=True)
    }


def _expected(corr, floor, tol):
    """``{(p, q, a)}`` with ``corr >= floor[p]`` (irfft-order psi), and the set within
    ``tol`` of the floor (either side; float32 rounding may put it on either)."""
    f = floor.double().cpu()[:, None, None]
    sure = {tuple(t) for t in (corr >= f + tol).nonzero().tolist()}
    edge = {tuple(t) for t in ((corr - f).abs() < tol).nonzero().tolist()}
    return sure, edge


def _floors(corr, quantile=0.995):
    """Per-pixel floors selecting about ``1 - quantile`` of each pixel's samples; the
    first pixel never emits, the second emits everything."""
    floor = torch.quantile(corr.reshape(corr.shape[0], -1).float(), quantile, dim=1)
    floor[0] = float("inf")
    floor[1] = float("-inf")
    return floor.cuda()


# --------------------------------------------------------------------------- #
# The kernel
# --------------------------------------------------------------------------- #


@requires_cuda
@pytest.mark.parametrize("q", [32, 70])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex32])
@pytest.mark.parametrize(
    ("n_psi", "n_freq"), [(128, 33), (128, 65), (256, 129), (512, 200)]
)
def test_emit_kernel_matches_the_plain_kernel_and_the_correlogram(
    lean, n_psi, n_freq, dtype, q
):
    p, hyp_offset, row_offset = 12, 5, 3
    native = native_spectrum(n_freq, p, q, device="cuda", seed=n_psi + q, dtype=dtype)
    corr = correlogram(
        native.to(torch.complex64).permute(1, 2, 0), n_psi
    )  # (P, Q, psi)
    floor = _floors(corr)

    plain = _fresh_state(p)
    fused_kernel_loader.lean_irfft_stats_transposed(
        native, n_psi, decode=False, hyp_offset=hyp_offset, outs=plain
    )
    outs = _fresh_state(p)
    buf = EntryBuffer(p * q * n_psi, torch.device("cuda"))
    assert fused_kernel_loader.lean_irfft_emit_transposed(
        native,
        n_psi,
        hyp_offset=hyp_offset,
        outs=outs,
        floor=floor,
        sink=buf.state,
        row_offset=row_offset,
    )
    # the same moments and maximum as the plain kernel (a single hypothesis tile adds
    # each pixel's sums once, so they are bitwise equal; several tiles add atomically)
    assert torch.equal(outs[2], plain[2])
    if q <= 128 // (n_psi // 128):  # one tile of PAIRS = 128 / (n_psi / 128)
        assert torch.equal(outs[0], plain[0]) and torch.equal(outs[1], plain[1])
    else:
        torch.testing.assert_close(outs[0], plain[0], rtol=1e-6, atol=1e-5)
        torch.testing.assert_close(outs[1], plain[1], rtol=1e-6, atol=1e-5)

    n = buf.count()
    assert n <= buf.capacity
    keys, values = buf.records(n)
    assert torch.unique(keys).numel() == n
    got = _decode(keys, values, n_psi, hyp_offset, row_offset)
    sure, edge = _expected(corr, floor, tol=1e-4)
    assert len(sure) > q * n_psi  # pixel 1 emits everything, the others some
    assert sure <= set(got) and not (set(got) - sure - edge)
    assert not any(k[0] == 0 for k in got)  # +inf floor
    want = torch.tensor([corr[k] for k in got], dtype=torch.float64)
    torch.testing.assert_close(
        torch.tensor(list(got.values()), dtype=torch.float64),
        want,
        rtol=1e-4,
        atol=1e-4,
    )


@requires_cuda
def test_emit_kernel_overflow_is_detected_and_a_grown_rerun_is_complete(lean):
    n_psi, n_freq, p, q = 256, 65, 6, 40
    native = native_spectrum(n_freq, p, q, device="cuda", seed=11)
    corr = correlogram(native.permute(1, 2, 0), n_psi)
    floor = _floors(corr, quantile=0.99)
    floor[1] = float("inf")
    buf = EntryBuffer(16, torch.device("cuda"))
    state = buf.state

    def run():
        buf.reset()
        assert fused_kernel_loader.lean_irfft_emit_transposed(
            native, n_psi, hyp_offset=0, outs=_fresh_state(p), floor=floor, sink=state
        )
        return buf.count()

    count = run()
    sure, edge = _expected(corr, floor, tol=1e-4)
    assert count > 16 and count >= len(sure)
    prefix = _decode(*buf.records(16), n_psi, 0, 0)
    assert len(prefix) == 16 and set(prefix) <= sure | edge
    buf.grow(count)
    assert buf.capacity >= count and buf.state is state  # same words: graphs stay valid
    assert run() == count
    got = _decode(*buf.records(count), n_psi, 0, 0)
    assert sure <= set(got) and not (set(got) - sure - edge)


# --------------------------------------------------------------------------- #
# Block statistics
# --------------------------------------------------------------------------- #


def _block_case(n_psi, dtype, n_sub=2, gemm=8, sizes=(12, 12, 5)):
    n_freq = n_psi // 4 + 1
    batches = _batches(sum(sizes), sizes)
    spectra = [
        [
            native_spectrum(
                n_freq, gemm, b.size, device="cuda", seed=31 * s + i, dtype=dtype
            )
            for i, b in enumerate(batches)
        ]
        for s in range(n_sub)
    ]
    corr = torch.cat(
        [
            torch.cat(
                [
                    correlogram(x.to(torch.complex64).permute(1, 2, 0), n_psi)
                    for x in per_sub
                ],
                dim=1,
            )
            for per_sub in spectra
        ]
    )  # (rows, N, n_psi), irfft-order psi
    return batches, spectra, corr


def _outs(n):
    return {
        key: torch.empty(
            n, dtype=torch.long if key.startswith("best") else torch.float32
        )
        for key in MAP_KEYS
    }


def _drive(stats, batches, spectra, mean, variance, n_valid):
    """One block through ``stats`` (eager), finalized into fresh maps."""
    stats.set_external_moments(mean, variance, n_valid)
    stats.clear()
    for sub, per_sub in enumerate(spectra):
        for batch, native in zip(batches, per_sub, strict=True):
            stats.consume(Spectrum(native), batch, sub)
    while stats.needs_rerun():
        stats.clear()
        for sub, per_sub in enumerate(spectra):
            for batch, native in zip(batches, per_sub, strict=True):
                stats.consume(Spectrum(native), batch, sub)
    outs = _outs(stats.n_sub * stats.gemm_pixels)
    stats.finalize_into(outs, 0, n_valid)
    return outs


def _entries(sink):
    e = sink.gather()
    return {
        (int(c), int(v), int(p)): (float(val), float(z))
        for c, v, p, val, z in zip(
            e["column"], e["virtual"], e["psi"], e["value"], e["z"], strict=True
        )
    }


def _truth(corr, mean, sd, n_valid, z_cut, tol=1e-3):
    """Dense entries ``{(row, hyp, maps' psi)}`` with z >= z_cut (and the edge set)."""
    n_psi = corr.shape[-1]
    z = (corr[:n_valid] - mean[:n_valid, None, None].double()) / sd[
        :n_valid, None, None
    ]
    psi = lambda a: (n_psi - a) % n_psi  # noqa: E731
    sure = {(r, h, psi(a)) for r, h, a in (z >= z_cut + tol).nonzero().tolist()}
    edge = {(r, h, psi(a)) for r, h, a in ((z - z_cut).abs() < tol).nonzero().tolist()}
    return sure, edge


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex32])
@pytest.mark.parametrize("n_psi", [128, 256, 512])
def test_fused_emitting_stats_match_the_reference(lean, n_psi, dtype):
    """Entries, maps and moments of the fused path equal the reference's, against
    exact external moments; padding rows (past n_valid) never emit."""
    batches, spectra, corr = _block_case(n_psi, dtype)
    rows = corr.shape[0]
    flat = corr.reshape(rows, -1)
    mean, variance = (
        flat.mean(1).float().cuda(),
        flat.var(1, unbiased=False).float().cuda(),
    )
    n_valid, z_cut = rows - 3, 3.0
    device = torch.device("cuda")
    kw = {"n_sub": 2, "gemm_pixels": 8, "n_psi": n_psi, "device": device}
    results = []
    for cls in (FusedEmittingBlockStats, EmittingBlockStats):
        with emit_entries(z_cut, normalize="all") as sink:
            stats = cls(**kw, sink=sink)
            outs = _drive(stats, batches, spectra, mean, variance, n_valid)
        results.append((outs, _entries(sink), stats))
    (f_outs, f_ent, f_stats), (r_outs, r_ent, _) = results
    assert f_stats.fused and isinstance(f_stats.floor, torch.Tensor)
    sure, edge = _truth(corr, mean.cpu(), variance.sqrt().cpu(), n_valid, z_cut)
    assert sure, "the cut must select something"
    for ent in (f_ent, r_ent):
        assert sure <= set(ent) and not (set(ent) - sure - edge)
    common = sorted(set(f_ent) & set(r_ent))
    assert len(common) >= len(sure)
    tol = 1e-4 if dtype is torch.complex64 else 1e-3
    torch.testing.assert_close(
        torch.tensor([f_ent[k] for k in common]),
        torch.tensor([r_ent[k] for k in common]),
        rtol=tol,
        atol=tol,
    )
    for key in ("mip", "mean", "variance", "zscore"):
        torch.testing.assert_close(
            f_outs[key][:n_valid], r_outs[key][:n_valid], rtol=tol, atol=tol
        )
    # the moment sums are LeanBlockStats' (corr_sum, corr_sum2 accumulate as usual)
    torch.testing.assert_close(
        f_stats.corr_sum[:n_valid].cpu().double(),
        flat[:n_valid].sum(1),
        rtol=1e-3,
        atol=1e-2,
    )


@requires_cuda
def test_fused_emitting_stats_replay_from_a_cuda_graph_through_an_overflow(lean):
    """Captured once with a tiny buffer: replays grow it (no re-capture) and give the
    eager result, block after block with new floors."""
    n_psi, dtype = 256, torch.complex32
    batches, spectra, corr = _block_case(n_psi, dtype)
    rows = corr.shape[0]
    flat = corr.reshape(rows, -1)
    mean, variance = (
        flat.mean(1).float().cuda(),
        flat.var(1, unbiased=False).float().cuda(),
    )
    device = torch.device("cuda")
    kw = {"n_sub": 2, "gemm_pixels": 8, "n_psi": n_psi, "device": device}

    with emit_entries(2.5, normalize="all") as sink:
        eager = FusedEmittingBlockStats(**kw, sink=sink)
        want_maps = _drive(eager, batches, spectra, mean, variance, rows)
    want = _entries(sink)
    assert len(want) > 64

    with emit_entries(2.5, normalize="all") as sink:
        stats = FusedEmittingBlockStats(**kw, sink=sink, capacity=8)

        def body():
            stats.clear()
            for sub, per_sub in enumerate(spectra):
                for batch, native in zip(batches, per_sub, strict=True):
                    stats.consume(Spectrum(native), batch, sub)

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            body()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()
        for block in range(2):
            stats.set_external_moments(mean, variance, rows)
            graph.replay()
            stats.note_replayed(sum(b.size for b in batches) * n_psi)
            reruns = 0
            while stats.needs_rerun():
                graph.replay()
                reruns += 1
            assert reruns == (1 if block == 0 else 0)
            outs = _outs(rows)
            stats.finalize_into(outs, 0, rows)
            for key in MAP_KEYS:
                torch.testing.assert_close(outs[key], want_maps[key])
        got = sink.gather()
    assert stats.entries.capacity >= len(want)
    half = len(got["value"]) // 2
    assert half == len(want)
    for part in (slice(0, half), slice(half, None)):
        e = {k: v[part] for k, v in got.items()}
        keys = {
            (int(c), int(v), int(p)): (float(val), float(z))
            for c, v, p, val, z in zip(
                e["column"], e["virtual"], e["psi"], e["value"], e["z"], strict=True
            )
        }
        assert keys == want


# --------------------------------------------------------------------------- #
# A search stage
# --------------------------------------------------------------------------- #


@requires_cuda
@pytest.mark.parametrize(
    ("normalize", "precision"), [("stage", "fp32"), ("all", "fp16")]
)
def test_emitting_stage_fused_equals_reference_on_cuda(
    lean, synthetic_result, normalize, precision
):
    """The fused path (graph-captured loop) emits what the reference emits.

    fp32 direct featurization: with the default fp16 operands the features (so the
    moments and every z) vary run to run at ~1e-4, on either path.
    """
    template = Template(synthetic_result(n_orientations=6), device="cuda")
    image = _image(h=44, w=40, seed=8).cuda()
    stage = Stage.create(
        [(0, 0, 4, 3)],
        precision=precision,
        n_psi=128,
        orientations=torch.tensor([0, 2, 3, 5]),
    )
    base = ExecutionConfig(
        direct_precision="fp32",
        tuning=Tuning(batch=BatchShape(16, 8), cell_chunk=4),
    )
    runs = {}
    for name, tuning in (
        ("fused", base.tuning),
        (
            "reference",
            replace(base.tuning, use_fused_kernel=False, use_cuda_graph=False),
        ),
    ):
        searcher = Searcher(template, [stage], execution=replace(base, tuning=tuning))
        session = searcher.session(SearchImages.single(image))
        with emit_entries(2.5, normalize=normalize) as sink:
            result = next(iter(session))
        loops = list(searcher.correlator.loops.values())
        assert loops and all(loop.stats.fused == (name == "fused") for loop in loops)
        if name == "fused":
            assert all(loop.graph is not None for loop in loops)
        got, e = emitted(sink, result.pixel_index)
        runs[name] = (got, e, result)
    (f_got, f_e, f_res), (r_got, r_e, r_res) = runs["fused"], runs["reference"]
    assert r_got, "the cut must select something"
    z_f = dict(zip(*_keyed(f_e, f_res), strict=True))
    z_r = dict(zip(*_keyed(r_e, r_res), strict=True))
    # identical up to entries within float rounding of the cut
    for k in f_got ^ r_got:
        z = z_f.get(k, z_r.get(k))
        assert abs(z - 2.5) < 1e-5, (k, z)
    common = sorted(f_got & r_got)
    assert len(common) >= 0.99 * len(r_got)
    torch.testing.assert_close(
        torch.tensor([z_f[k] for k in common]),
        torch.tensor([z_r[k] for k in common]),
        rtol=1e-5,
        atol=1e-5,
    )
    for key in ("mip", "mean", "variance", "zscore"):
        torch.testing.assert_close(
            getattr(f_res.maps, key).cpu(),
            getattr(r_res.maps, key).cpu(),
            rtol=1e-4,
            atol=1e-4,
        )


def _keyed(e, result):
    pix = result.pixel_index.cpu()[e["column"].long()]
    keys = [
        (int(p), int(t), int(s))
        for p, t, s in zip(pix, e["virtual"].long(), e["psi"].long(), strict=True)
    ]
    return keys, e["z"].tolist()


# --------------------------------------------------------------------------- #
# CPU
# --------------------------------------------------------------------------- #


def test_emission_selects_the_reference_reduction_when_not_fused():
    spec = SpectrumSpec(torch.complex64, 17, 128, 8, 2, 4, 12, torch.device("cpu"))
    with emit_entries(3.0):
        assert isinstance(make_block_stats(spec, fused=False), EmittingBlockStats)


def test_entry_buffer_bookkeeping():
    buf = EntryBuffer(4, torch.device("cpu"))
    state = buf.state
    assert buf.capacity == 4 and buf.count() == 0
    assert state[1].item() == 4 and state[2].item() == buf.keys.data_ptr()
    assert state[3].item() == buf.values.data_ptr()
    state[0] = 9  # as the kernel would after 9 appends
    assert buf.count() == 9
    buf.grow(9)
    assert buf.state is state and buf.capacity >= 9 and buf.count() == 0
    assert state[1].item() == buf.capacity and state[2].item() == buf.keys.data_ptr()
    state[0] = 3
    buf.reset()
    assert buf.count() == 0
