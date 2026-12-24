"""search.planes: one image per defocus plane, at the ordinary sum's noise level."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch
from noise_case import BOX
from tilt_case import (
    OFFSETS,
    PIXEL_SIZE,
    RADIUS,
    RECT,
    SHAPE,
    movie,
    particle,
    planes_ctf,
    structure,
    template_case,
)

from panther_em.approximation import compute_errors
from panther_em.approximation.errors import RadialBins
from panther_em.filters.curves import curve_to_grid
from panther_em.search import (
    Micrograph,
    PlaneImages,
    Searcher,
    SearchImages,
    Stage,
)
from panther_em.search import planes as planes_module
from panther_em.search.planes import centered_disk

N_PLANES = len(OFFSETS)


def prepare(image, case) -> Micrograph:
    whitening, _, _, table = case
    return Micrograph.prepare(
        image, "m", whitening, planes_ctf(), table, pixel_size=PIXEL_SIZE
    )


def with_planes(micrograph, images, case) -> Micrograph:
    table = case[3]
    weight = curve_to_grid(table.template_spectrum.float(), table.frequencies, SHAPE)
    planes = PlaneImages(
        lambda d: micrograph.preparation(images[d]),
        len(images),
        weight,
        centered_disk(RADIUS),
    )
    return replace(micrograph, planes=planes)


def search(micrograph, case, **stage):
    stages = [Stage.create([RECT], n_psi=64, **stage)]
    return Searcher(case[2], stages, n_defocus=N_PLANES).run(micrograph)


def test_centered_disk():
    disk = centered_disk(2.5)
    assert disk.shape == (5, 5) and disk.dtype is torch.bool
    assert disk.tolist()[0] == [False, True, True, True, False]  # 2^2 + 1 <= 6.25


def test_template_spectrum_is_the_exact_templates_rms():
    """From the tables' cross-spectra, against the exact templates' own power."""
    _, volume, template, table = template_case(movie(1).ordinary)
    exact = compute_errors(volume, template.reconstructor, [RECT])
    padded = (table.pad * BOX, table.pad * BOX)
    counts = RadialBins.create(padded, table.frequencies, dtype=torch.float64).counts
    want = exact.template_spectrum.mean(0) / counts  # sums over rings -> ring means
    torch.testing.assert_close(
        table.template_spectrum.square(), want, rtol=1e-3, atol=1e-6 * float(want.max())
    )


def test_identical_images_give_the_ordinary_search():
    m = movie(3, layers=[(0.0, 4.0 * structure(3))])
    case = template_case(m.ordinary)
    ordinary = prepare(m.ordinary, case)
    same = with_planes(ordinary, [m.ordinary] * N_PLANES, case)
    a, b = search(ordinary, case).to_numpy(), search(same, case).to_numpy()
    assert a.keys() == b.keys()
    for name in a:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)
    assert same.planes.noise_scale == dict.fromkeys(range(N_PLANES), 1.0)


@pytest.mark.parametrize("seed", [1, 2])
def test_particle_in_a_tilting_specimen(seed):
    """Off the mean depth: the right planes beat the ordinary sum, the reversed lose."""
    top_left, plane = (60, 70), 2
    image = particle(template_case(movie(seed).ordinary)[1], plane, top_left)
    m = movie(seed, layers=[(0.0, 4.0 * structure(seed)), (OFFSETS[plane], 15 * image)])
    case = template_case(m.ordinary)
    ordinary = prepare(m.ordinary, case)
    r, c = top_left
    z = {}
    for name, images in (
        ("ordinary", None),
        ("right", m.planes()),
        ("reversed", m.planes(-1.0)),
    ):
        searched = with_planes(ordinary, images, case) if images else ordinary
        result = search(searched, case)
        z[name] = float(result.zscore[0, r - 2 : r + 3, c - 2 : c + 3].max())
        if name == "right":
            assert int(result.zscore[0].argmax()) == r * result.zscore.shape[-1] + c
            assert int(result.decode()["defocus_index"][0, r, c]) == plane
    assert z["right"] > z["ordinary"] + 1.0
    assert z["reversed"] < z["ordinary"] - 1.0


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_background_scores_do_not_rise(sign, monkeypatch):
    """Noise and structure only: smeared structure raises z unless noise is matched."""
    m = movie(11, layers=[(0.0, 3.0 * structure(11))])
    case = template_case(m.ordinary)
    ordinary = prepare(m.ordinary, case)
    z0 = search(ordinary, case).zscore[0].mean()

    def rise() -> float:
        searched = with_planes(ordinary, m.planes(sign), case)
        return float(search(searched, case).zscore[0].mean() - z0)

    matched = rise()
    monkeypatch.setattr(planes_module, "NOISE_SCALE_LIMITS", (1.0, 1.0))
    unmatched = rise()
    assert unmatched > 0.03  # the effect is there to correct
    assert abs(matched) < 0.4 * unmatched


def test_noise_scale_is_local_and_limited():
    m = movie(5)
    case = template_case(m.ordinary)
    ordinary = prepare(m.ordinary, case)
    ctf = ordinary.ctf[1]
    plain = torch.fft.irfft2(torch.fft.rfft2(ordinary.image) * ctf, s=SHAPE)

    weaker = m.ordinary.clone()
    weaker[:, :80] *= 0.9
    planes = with_planes(ordinary, [weaker] * N_PLANES, case).planes
    got = planes.filtered(1, ordinary.image, ctf)
    unscaled = torch.fft.irfft2(torch.fft.rfft2(planes.load(1)) * ctf, s=SHAPE)
    want, before, after = (
        planes._local_power(torch.fft.rfft2(x), SHAPE) for x in (plain, unscaled, got)
    )
    left, right = (before / want)[:, 20:60], (before / want)[:, 100:140]
    assert float(left.median()) == pytest.approx(0.81, abs=0.02)
    assert float(right.median()) == pytest.approx(1.0, abs=0.02)
    # each region by its own factor: what the templates see is level again
    for half in (slice(20, 60), slice(100, 140)):
        ratio = (after / want)[:, half]
        assert float((ratio - 1).abs().max()) < 0.02

    far = [m.ordinary * f for f in (0.5, 1.0, 2.0)]  # 1.25 x 0.5 and 0.8 x 2
    planes = with_planes(ordinary, far, case).planes
    for d, want in enumerate((0.625, 1.0, 1.6)):
        got = planes.filtered(d, ordinary.image, ctf)
        torch.testing.assert_close(got, want * plain, rtol=1e-3, atol=1e-3)
    assert planes.noise_scale == pytest.approx({0: 1.25, 1: 1.0, 2: 0.8})


def test_empty_regions_stay_finite():
    m = movie(6)
    case = template_case(m.ordinary)
    ordinary = prepare(m.ordinary, case)
    empty = ordinary.image.clone()
    empty[:60] = 0.0
    planes = PlaneImages(
        lambda _: empty, 1, torch.ones(SHAPE[0], SHAPE[1] // 2 + 1), centered_disk(5)
    )
    out = planes.filtered(0, empty, torch.ones(SHAPE[0], SHAPE[1] // 2 + 1))
    assert bool(torch.isfinite(out).all())
    torch.testing.assert_close(out, empty, atol=1e-4, rtol=1e-4)


def test_images_are_made_when_needed_and_once():
    m = movie(4)
    case = template_case(m.ordinary)
    ordinary = prepare(m.ordinary, case)
    loaded = []

    def load(d):
        loaded.append(d)
        return ordinary.image

    planes = replace(
        with_planes(ordinary, [m.ordinary] * N_PLANES, case).planes, load=load
    )
    images = SearchImages.single(ordinary.image, filters=ordinary.ctf)
    images = replace(images, planes=planes)
    assert loaded == []
    images.filtered_planes(0, [2], "cpu")
    assert loaded == [2]
    images.filtered_planes(0, [0, 2], "cpu")
    assert loaded == [2, 0]
    # a stage on some planes loads only those
    searched = replace(ordinary, planes=replace(planes))
    loaded.clear()
    search(searched, case, planes=[1])
    assert loaded == [1]


def test_validation():
    m = movie(4)
    case = template_case(m.ordinary)
    ordinary = prepare(m.ordinary, case)
    weight = torch.ones(SHAPE[0], SHAPE[1] // 2 + 1)
    disk = centered_disk(5)
    two = PlaneImages(lambda _: ordinary.image, 2, weight, disk)
    with pytest.raises(ValueError, match="2 plane images for 3"):
        replace(ordinary, planes=two)
    with pytest.raises(ValueError, match="2 plane images for 3"):
        SearchImages(ordinary.image[None], filters=ordinary.ctf, planes=two)
    with pytest.raises(ValueError, match="one image and its CTF"):
        SearchImages(ordinary.image[None], planes=two)
    with pytest.raises(ValueError, match="no image for plane 2"):
        two.filtered(2, ordinary.image, ordinary.ctf[0])
    small = PlaneImages(lambda _: ordinary.image[1:], 1, weight, disk)
    with pytest.raises(ValueError, match="the ordinary sum"):
        small.filtered(0, ordinary.image, ordinary.ctf[0])
    with pytest.raises(ValueError, match="n_planes"):
        PlaneImages(lambda _: ordinary.image, 0, weight, disk)
    with pytest.raises(ValueError, match="bool"):
        PlaneImages(lambda _: ordinary.image, 1, weight, disk.float())


def test_planes_are_not_saved(tmp_path):
    m = movie(4)
    case = template_case(m.ordinary)
    searched = with_planes(prepare(m.ordinary, case), [m.ordinary] * N_PLANES, case)
    searched.save(tmp_path / "m.h5")
    loaded = Micrograph.load(tmp_path / "m.h5")
    assert loaded.planes is None and loaded.preparation is None
    assert torch.equal(loaded.image, searched.image)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_matches_cpu():
    m = movie(3, layers=[(0.0, 4.0 * structure(3))])
    case = template_case(m.ordinary)
    ordinary = prepare(m.ordinary, case)
    searched = with_planes(ordinary, m.planes(), case)
    cpu = SearchImages.single(ordinary.image, filters=ordinary.ctf)
    want = replace(cpu, planes=searched.planes).filtered_planes(0, [0, 2], "cpu")
    got = replace(cpu, planes=searched.planes).filtered_planes(0, [0, 2], "cuda")
    torch.testing.assert_close(got.cpu(), want, rtol=1e-3, atol=1e-3)
