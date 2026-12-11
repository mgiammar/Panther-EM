"""Psi-resolved after-CTF normalization (``psi_harmonics``).

An astigmatic CTF, and the micrograph's own anisotropic spectrum, give each in-plane
rotation of a template its own noise variance. The model (harmonics ``2 psi .. 2J psi``
of the noise power against the template rows' power), the split of the factor into a
psi-RMS scale and a modulation, and every reduction that applies the modulation (the
reference and fused dense loops, the local pass) are checked here; the model against
the variance measured over every position of a synthetic micrograph.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch
from conftest import requires_cuda
from noise_case import PIXEL_SIZE, SHAPE, noise_case
from test_correlator import _fill_store, _reference_corr
from test_local import CASES, _pass
from test_normalization import (  # noqa: F401
    _dense,
    _random_scale,
    _scaled_local_reference,
    pipeline,
)
from torch_grid_utils.fftfreq_grid import fftfreq_grid

from panther_em.approximation.errors import reconstruction_power_harmonics
from panther_em.managers import SearchConfig, search
from panther_em.search import Micrograph, ThresholdTest
from panther_em.search.config import Tuning
from panther_em.search.correlation import Correlator, LocalWork, LoopPlan
from panther_em.search.correlation.contraction import BatchShape
from panther_em.search.correlation.reduction import PSI_MOD_ROWS
from panther_em.search.featurization.direct_featurization import DirectFeaturization
from panther_em.search.hypotheses import HypothesisSpace
from panther_em.search.normalization import (
    PSI_SAMPLE_SIGN,
    evaluate_modulation,
    hypothesis_variance,
    noise_harmonics,
    normalize,
    psi_modulation,
    psi_variance,
    template_power,
)
from panther_em.search.planning import DeviceInfo, plan_memory
from panther_em.search.stage import Stage
from panther_em.search.weights import WeightSource

pytestmark = [
    pytest.mark.filterwarnings("ignore::DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:ComplexHalf support is experimental"),
]

RECT = (0, 0, 8, 6)
N_PSI = 64


def astigmatic_ctf(shape=SHAPE, n=3, astig=0.1, angle=0.5):
    """CTF-like planes ``cos(a r^2 (1 + astig cos 2(phi - angle)) + 0.1)``."""
    r = fftfreq_grid(image_shape=shape, rfft=True, fftshift=False, norm=True)
    ky = torch.fft.fftfreq(shape[0])[:, None]
    kx = torch.fft.rfftfreq(shape[1])[None, :]
    phi = torch.atan2(ky, kx)
    a = 1 + astig * torch.cos(2 * (phi - angle))
    return torch.stack([torch.cos((60 + 40 * d) * r**2 * a + 0.1) for d in range(n)])


@pytest.fixture(scope="module")
def astig_case():
    """The noise case's template and micrograph ``m2`` under astigmatic CTF planes."""
    from noise_case import micrographs

    case = noise_case()
    table = case.table([RECT])
    mic = Micrograph.prepare(
        dict(micrographs())["m2"],
        "m2",
        case.whitening,
        astigmatic_ctf(astig=0.1).float(),
        table,
        pixel_size=PIXEL_SIZE,
    )
    power_h = reconstruction_power_harmonics(
        case.template.reconstructor, table.rectangles, pad=table.pad, n_harmonics=4
    )
    return case, table, mic, power_h


def _random_modulation(n_defocus, n_templates, seed, amplitude=0.15):
    """``(D, N, 9)`` float64 coefficients: ``m_0`` near 1, harmonics <= amplitude."""
    gen = torch.Generator().manual_seed(seed)
    m = amplitude * (
        2
        * torch.rand(
            n_defocus, n_templates, PSI_MOD_ROWS, generator=gen, dtype=torch.float64
        )
        - 1
    )
    m[..., 0] = 1 + 0.5 * m[..., 0]
    return m


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #


def test_harmonic_zero_is_the_ring_model(astig_case):
    _, table, mic, power_h = astig_case
    torch.testing.assert_close(
        power_h[0].real,
        table.reconstruction_autocorr.to(torch.float64),
        rtol=1e-5,
        atol=0,
    )
    noise_h = noise_harmonics(mic, table, 4)
    torch.testing.assert_close(noise_h[:, 0].real, mic.noise, rtol=1e-10, atol=0)
    e = psi_variance(noise_h, power_h, N_PSI)
    torch.testing.assert_close(
        e.mean(-1),
        hypothesis_variance(mic.noise, template_power(table)),
        rtol=1e-5,
        atol=0,
    )


def _measured_variance(case, table, mic):
    """``(D, N, n_psi)`` variance of every hypothesis over every position of ``mic``."""
    template = case.template
    shape = tuple(mic.image.shape)
    planes = torch.stack(
        [torch.fft.irfft2(torch.fft.rfft2(mic.image) * c, s=shape) for c in mic.ctf]
    )
    feat = DirectFeaturization(template.reconstructor, RECT, precision="fp32")
    kh, kw = feat.box_shape
    rows, cols = torch.meshgrid(
        torch.arange(shape[0] - kh + 1), torch.arange(shape[1] - kw + 1), indexing="ij"
    )
    rows, cols = rows.reshape(-1), cols.reshape(-1)
    n_cells = RECT[2] * RECT[3]
    y = torch.zeros(len(planes), n_cells, rows.numel(), dtype=torch.complex64)
    for chunk in feat.chunks(planes, rows, cols):
        y[chunk.plane, chunk.cells, chunk.columns] = chunk.values
    w = WeightSource(template.result, "cpu").block(RECT)  # (N, K, M)
    c = torch.einsum(
        "dkmp,nkm->pdnk", y.reshape(len(planes), RECT[2], RECT[3], -1), w.conj()
    )
    c[..., 0] = c[..., 0].real
    corr = torch.fft.irfft(c, n=N_PSI, dim=-1, norm="forward")  # (P, D, N, psi)
    return corr.var(dim=0, unbiased=False).to(torch.float64)


def _anisotropic_images(n, seed=100):
    """``n`` zero-mean unit-variance images whose expected power is anisotropic:
    ``1 + 0.4 cos 2(phi - 0.7) + 0.2 cos 4(phi + 0.3)`` (one image's periodogram is
    speckle-dominated at this size; the model is for its expectation)."""
    ky = torch.fft.fftfreq(SHAPE[0])[:, None]
    kx = torch.fft.rfftfreq(SHAPE[1])[None, :]
    phi = torch.atan2(ky, kx)
    env = (
        1 + 0.4 * torch.cos(2 * (phi - 0.7)) + 0.2 * torch.cos(4 * (phi + 0.3))
    ).sqrt()
    out = []
    for s in range(n):
        x = torch.randn(SHAPE, generator=torch.Generator().manual_seed(seed + s))
        x = torch.fft.irfft2(torch.fft.rfft2(x) * env, s=SHAPE)
        out.append(((x - x.mean()) / x.std()).float())
    return out


@pytest.mark.parametrize("n_harmonics", [2, 4])
def test_psi_variance_predicts_the_measured_variance(
    astig_case, monkeypatch, n_harmonics
):
    """Over an ensemble of anisotropic images under an astigmatic CTF, the model's psi
    profile matches the variance over every position, with the sample sign as set
    (the flipped sign does not): the noise and the template powers enter as their
    angular harmonics, the correlogram's sample i as an in-plane turn."""
    case, table, mic, power_h = astig_case
    images = _anisotropic_images(8)
    measured = 0
    noise_h = 0
    for x in images:
        m = replace(mic, image=x)
        measured = measured + _measured_variance(case, table, m) / len(images)
        noise_h = noise_h + noise_harmonics(m, table, n_harmonics) / len(images)
    r_meas = measured / measured.mean(-1, keepdim=True) - 1
    corr, ratio = {}, {}
    for sign in (PSI_SAMPLE_SIGN, -PSI_SAMPLE_SIGN):
        monkeypatch.setattr("panther_em.search.normalization.PSI_SAMPLE_SIGN", sign)
        e = psi_variance(noise_h, power_h[: n_harmonics + 1], N_PSI)
        r = e / e.mean(-1, keepdim=True) - 1
        corr[sign] = float(
            (r * r_meas).mean() / (r.square().mean() * r_meas.square().mean()).sqrt()
        )
        ratio[sign] = float(r.square().mean().sqrt() / r_meas.square().mean().sqrt())
    assert float(r_meas.square().mean().sqrt()) > 0.05  # the case is anisotropic
    assert corr[PSI_SAMPLE_SIGN] > 0.9
    assert corr[-PSI_SAMPLE_SIGN] < 0.6
    assert 0.8 < ratio[PSI_SAMPLE_SIGN] < 1.2


def test_psi_modulation_splits_the_factor():
    gen = torch.Generator().manual_seed(0)
    theta = 2 * torch.pi * torch.arange(N_PSI, dtype=torch.float64) / N_PSI
    amp = 0.1 * torch.rand(3, 7, 2, generator=gen, dtype=torch.float64)
    phase = 6.0 * torch.rand(3, 7, 2, generator=gen, dtype=torch.float64)
    base = 1 + torch.rand(3, 7, 1, generator=gen, dtype=torch.float64)
    e = base * (
        1
        + amp[..., :1] * torch.cos(2 * theta + phase[..., :1])
        + amp[..., 1:] * torch.cos(4 * theta + phase[..., 1:])
    )
    scale, mod, peak = psi_modulation(e, 4)
    f = (e / e.mean()).rsqrt()
    torch.testing.assert_close(scale, f.square().mean(-1).sqrt())
    m = evaluate_modulation(mod, N_PSI)
    torch.testing.assert_close(scale[..., None] * m, f, rtol=2e-4, atol=0)
    torch.testing.assert_close(peak, scale * m.amax(-1))
    with pytest.raises(ValueError, match="positive"):
        psi_modulation(-e, 2)
    with pytest.raises(ValueError, match="samples"):
        psi_modulation(e[..., :8], 4)


def test_normalize_resolves_psi(astig_case, tmp_path):
    _, table, mic, power_h = astig_case
    plain, _ = normalize(mic, table)
    scaled, report = normalize(mic, table, power_harmonics=power_h[:3])
    assert scaled.psi_modulation.shape == (*plain.hypothesis_scale.shape, PSI_MOD_ROWS)
    assert bool((scaled.psi_modulation[..., 5:] == 0).all())  # J = 2: rows 5.. unused
    assert report["psi_harmonics"] == 2
    assert report["psi_variance_rel_sd_rms"] > 0.02
    assert report["psi_peak_over_scale_max"] > 1
    # the psi-RMS scale is close to the ring scale (equal to second order)
    torch.testing.assert_close(
        scaled.hypothesis_scale, plain.hypothesis_scale, rtol=0.02, atol=0
    )
    scaled.save(tmp_path / "m.h5")
    assert torch.equal(
        Micrograph.load(tmp_path / "m.h5").psi_modulation, scaled.psi_modulation
    )
    with pytest.raises(ValueError, match="needs hypothesis_scale"):
        Micrograph(**{**vars(mic), "psi_modulation": scaled.psi_modulation})
    with pytest.raises(ValueError, match="float64 CPU"):
        Micrograph(**{**vars(scaled), "psi_modulation": scaled.psi_modulation.float()})
    with pytest.raises(ValueError, match="harmonics"):
        normalize(mic, table, power_harmonics=power_h[:1])


def test_threshold_test_takes_the_largest_factor(astig_case):
    _, table, mic, power_h = astig_case
    scaled, _ = normalize(mic, table, power_harmonics=power_h)
    test = ThresholdTest(table)
    ring = test.scales(Micrograph(**{**vars(scaled), "psi_modulation": None}))
    psi = test.scales(scaled)
    peak = evaluate_modulation(scaled.psi_modulation, 64).amax(-1)
    torch.testing.assert_close(psi.q_kept, ring.q_kept * peak.square())
    torch.testing.assert_close(psi.lam, ring.lam)


# --------------------------------------------------------------------------- #
# The reductions
# --------------------------------------------------------------------------- #


def _modulated_reference(result, spec, features, hyps, n_psi, scale, modulation):
    """Maximum of ``s m(i) c(i)``; moments of ``s c`` (the reductions' contract)."""
    corr = _reference_corr(result, spec, features, hyps, n_psi)  # (P, D, N, psi)
    corr = corr * hyps.select(scale).to(corr.dtype)[None, :, :, None]
    m = evaluate_modulation(hyps.select(modulation), n_psi).to(corr.dtype)
    flat_m = (corr * m[None]).reshape(corr.shape[0], -1)
    mip, amax = flat_m.max(dim=1)
    flat = corr.reshape(corr.shape[0], -1)
    mean = flat.mean(dim=1)
    var = (flat**2).mean(dim=1) - mean**2
    return mip, mean, var, amax // n_psi, (n_psi - amax % n_psi) % n_psi


def _run(
    ctx, spec, store, space, *, fused, graph, template_ids=None, scale, modulation
):
    memory = plan_memory(
        DeviceInfo.probe(ctx.device),
        spec,
        n_pixels=store.n_pixels,
        space=space,
        template_ids=template_ids,
        tuning=Tuning(
            batch=BatchShape(4, 4),
            block_pixels=store.block_pixels,
            use_cuda_graph=graph,
            use_fused_kernel=fused,
        ),
    )
    plan = LoopPlan.create(spec, store, memory)
    return plan, ctx.run(store, plan, scale=scale, modulation=modulation)


@pytest.mark.parametrize("template_ids", [None, torch.tensor([0, 2, 3, 5, 7])])
def test_modulated_dense_loop_matches_the_reference(synthetic_result, template_ids):
    result = synthetic_result(n_orientations=8)
    space = HypothesisSpace.from_result(result, n_defocus=3)
    spec = Stage.create([(0, 0, 4, 3), (0, 3, 2, 2)], n_psi=16)
    store, features = _fill_store(result, spec, 3, 8, "cpu")
    ctx = Correlator("cpu", WeightSource(result, "cpu"))
    scale = _random_scale(3, space.n_templates, 3)
    mod = _random_modulation(3, space.n_templates, 4)
    plan, maps = _run(
        ctx,
        spec,
        store,
        space,
        fused=False,
        graph=False,
        template_ids=template_ids,
        scale=scale,
        modulation=mod,
    )
    mip, mean, var, best_virtual, best_psi = _modulated_reference(
        result, spec, features, plan.hyps, 16, scale, mod
    )
    tol = {"rtol": 1e-4, "atol": 1e-4}
    torch.testing.assert_close(maps.mip.cpu(), mip, **tol)
    torch.testing.assert_close(maps.mean.cpu(), mean, **tol)
    torch.testing.assert_close(maps.variance.cpu(), var, **tol)
    assert torch.equal(maps.best_virtual.cpu(), best_virtual)
    assert torch.equal(maps.best_psi.cpu(), best_psi)
    assert (plan.signature, True) in ctx.loops


@requires_cuda
@pytest.mark.parametrize("precision", ["fp32", "fp16"])
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("n_psi", [128, 256])
def test_modulated_fused_loop_matches_the_reference(
    synthetic_result, precision, graph, n_psi
):
    device = torch.device("cuda")
    result = synthetic_result(n_orientations=8)
    space = HypothesisSpace.from_result(result, n_defocus=2)
    spec = Stage.create([(0, 0, 4, 3), (0, 3, 2, 2)], precision=precision, n_psi=n_psi)
    store, features = _fill_store(result, spec, 2, 8, device)
    ctx = Correlator(device, WeightSource(result, device))
    tol = (
        {"rtol": 1e-4, "atol": 1e-4}
        if precision == "fp32"
        else {"rtol": 2e-2, "atol": 5e-2}
    )
    # two image sets through one (captured) modulated loop: the buffers follow
    for seed in (4, 5):
        scale = _random_scale(2, space.n_templates, seed)
        mod = _random_modulation(2, space.n_templates, seed + 10)
        plan, maps = _run(
            ctx,
            spec,
            store,
            space,
            fused=True,
            graph=graph,
            scale=scale,
            modulation=mod,
        )
        assert plan.fused
        assert (ctx.loops[(plan.signature, True)].graph is not None) == graph
        mip, mean, var, best_virtual, best_psi = _modulated_reference(
            result, spec, features, plan.hyps, n_psi, scale, mod
        )
        torch.testing.assert_close(maps.mip.cpu(), mip, **tol)
        torch.testing.assert_close(maps.mean.cpu(), mean, **tol)
        torch.testing.assert_close(maps.variance.cpu(), var, **tol)
        if precision == "fp32":
            assert torch.equal(maps.best_virtual.cpu(), best_virtual)
            assert torch.equal(maps.best_psi.cpu(), best_psi)
    assert len(ctx.loops) == 1


@requires_cuda
def test_identity_modulation_reproduces_the_unmodulated_kernel(synthetic_result):
    device = torch.device("cuda")
    result = synthetic_result(n_orientations=8)
    space = HypothesisSpace.from_result(result, n_defocus=2)
    spec = Stage.create([(0, 0, 4, 3)], precision="fp32", n_psi=256)
    store, _ = _fill_store(result, spec, 2, 8, device)
    ctx = Correlator(device, WeightSource(result, device))
    scale = _random_scale(2, space.n_templates, 8)
    _, plain = _dense(ctx, spec, store, space, fused=True, graph=False, scale=scale)
    ident = torch.zeros(2, space.n_templates, PSI_MOD_ROWS, dtype=torch.float64)
    ident[..., 0] = 1.0
    _, unit = _run(
        ctx, spec, store, space, fused=True, graph=False, scale=scale, modulation=ident
    )
    for name in ("mip", "mean", "variance", "best_virtual", "best_psi"):
        assert torch.equal(getattr(plain, name), getattr(unit, name))
    assert len(ctx.loops) == 2  # the modulated loop is its own


@pytest.mark.parametrize(("rects", "n_psi", "orientations"), CASES)
def test_modulated_local_correlation_matches_brute_force(
    synthetic_result, rects, n_psi, orientations
):
    template, plan, store = _pass(
        synthetic_result, rects, n_psi, orientations=orientations
    )
    space = plan.hyps.space
    scale = _random_scale(space.n_defocus, space.n_templates, 7)
    mod = _random_modulation(space.n_defocus, space.n_templates, 9)
    gen = torch.Generator().manual_seed(3)
    n_sel = plan.hyps.n_selected
    work = LocalWork(
        cells=torch.randint(0, 4, (store.n_pixels,), generator=gen),
        rows=torch.randint(0, n_sel, (4, 3), generator=gen),
    )
    correlator = Correlator("cpu", template.weights)
    maps = correlator.run_local(
        store, plan, work, chunk_bytes=1 << 30, scale=scale, modulation=mod
    )
    m = evaluate_modulation(plan.hyps.select(mod), n_psi)  # (D_sel, N_sel, psi)
    ref = _modulated_local_reference(
        template, plan, store, work, plan.hyps.select(scale), m
    )
    torch.testing.assert_close(
        maps.mip, torch.tensor([r[0] for r in ref]), rtol=1e-5, atol=1e-5
    )
    assert maps.best_virtual.tolist() == [r[1] for r in ref]
    assert maps.best_psi.tolist() == [r[2] for r in ref]
    # the moments are the psi-RMS scale's
    full = correlator.run(store, plan, scale=scale)
    torch.testing.assert_close(maps.variance, full.variance, rtol=2e-4, atol=0)


def _modulated_local_reference(template, plan, store, work, selected, m):
    """:func:`_scaled_local_reference` with each sample also multiplied by ``m``."""
    hyps = plan.hyps
    n_psi, f = plan.stage.n_psi, plan.n_freq
    us = template.weights.us.to(torch.complex64)
    rows = hyps.template_rows(us.device)
    from conftest import read_group

    out = []
    for p in range(store.n_pixels):
        j = work.rows[int(work.cells[p])]
        w = us[rows[j]]
        c = torch.zeros(hyps.n_defocus_selected, j.numel(), f, dtype=torch.complex64)
        for rect in plan.layout.rectangles:
            k0, m0, ke, me = rect
            group = store.group(rect)
            for d in range(hyps.n_defocus_selected):
                y = read_group(store, group, d)[p]
                c[d, :, k0 : k0 + ke] += torch.einsum(
                    "km,wkm->wk", y, w[:, k0 : k0 + ke, m0 : m0 + me].conj()
                )
        c[..., 0] = c[..., 0].real
        if n_psi % 2 == 0 and f == n_psi // 2 + 1:
            c[..., -1] = c[..., -1].real
        corr = torch.fft.irfft(c, n=n_psi, dim=-1, norm="forward")
        corr = corr * selected[:, j].to(corr.dtype)[:, :, None] * m[:, j].to(corr.dtype)
        value, flat = corr.reshape(-1).max(dim=0)
        d, rest = divmod(int(flat), j.numel() * n_psi)
        slot, raw = divmod(rest, n_psi)
        out.append(
            (float(value), d * hyps.n_selected + int(j[slot]), (n_psi - raw) % n_psi)
        )
    return out


# --------------------------------------------------------------------------- #
# The program
# --------------------------------------------------------------------------- #


def test_psi_harmonics_needs_after_ctf(pipeline):  # noqa: F811
    _, out = pipeline
    config = SearchConfig.from_yaml(out / "search.yaml")
    assert config.psi_harmonics == 0
    data = config.model_dump()
    data.update(psi_harmonics=2, normalization="before_ctf")
    with pytest.raises(ValueError, match="after_ctf"):
        SearchConfig.model_validate(data)
    data.update(psi_harmonics=5, normalization="after_ctf")
    with pytest.raises(ValueError):
        SearchConfig.model_validate(data)


def test_psi_resolved_search(pipeline, tmp_path):  # noqa: F811
    module, out = pipeline
    base = SearchConfig.from_yaml(out / "search.yaml")
    config = base.model_copy(update={"output_dir": tmp_path, "psi_harmonics": 2})
    state = search._Run(config)
    assert state.power_harmonics is not None
    assert tuple(state.power_harmonics.shape[:2]) == (
        3,
        state.template.space.n_templates,
    )
    micrograph = state.micrograph(config.micrographs[0])
    assert micrograph.psi_modulation is not None
    state.release()
    done = search.run(config)
    assert sorted(done) == list(module.NAMES)
    summary = json.loads((tmp_path / "search_summary.json").read_text())
    for name in module.NAMES:
        record = summary[name]["normalization"]
        assert record["psi_harmonics"] == 2
        assert record["psi_variance_rel_sd_rms"] >= 0
