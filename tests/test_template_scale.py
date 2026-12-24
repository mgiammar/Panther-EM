"""search.stretch: a template whose size changes with the exposure."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch
from noise_case import BOX, PIXEL_SIZE, colored, decompose, noise_case
from tilt_case import RADIUS, RECT, SHAPE, planes_ctf

from panther_em.approximation import Reconstructor, compute_error_tables
from panther_em.coordinates import SpiralPolarTransform
from panther_em.decomposition import PolarProjectionDecomposer
from panther_em.decomposition.projections import (
    generate_projection_batch,
    precompute_volume_dft,
)
from panther_em.filters import WhiteningFilter
from panther_em.filters.curves import curve_to_grid, frequency_axis
from panther_em.search import Micrograph, PlaneImages, Searcher, Stage
from panther_em.search.featurization import DirectFeaturization, FFTFeaturization
from panther_em.search.planes import centered_disk
from panther_em.search.stretch import (
    SCALE_STEP,
    TemplateStretch,
    resampling_matrix,
    scale_groups,
)

FULL = (0, 0, 17, 6)


def blobs(percent: float = 0.0, box: int = BOX) -> np.ndarray:
    """``V((1 + percent / 100) x)`` of a fixed volume ``V`` of Gaussian blobs."""
    rng = np.random.default_rng(4)
    f = 1.0 + percent / 100.0
    axis = np.arange(box) - box // 2
    x = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1) * f
    volume = np.zeros((box,) * 3)
    for _ in range(30):
        center = rng.normal(size=3)
        center *= 6.0 * rng.random() ** (1 / 3) / np.linalg.norm(center)
        volume += np.exp(-((x - center) ** 2).sum(-1) / (2 * 1.3**2)) * rng.random()
    return volume.astype(np.float32)


def projection(volume: np.ndarray, row: int = 2) -> torch.Tensor:
    """The projection of template row ``row`` (the orientations of ``decompose``)."""
    dft, edge, pad = precompute_volume_dft(torch.as_tensor(volume))
    phi, theta = np.linspace(0.0, 300.0, 6), np.linspace(10.0, 80.0, 6)
    angles = [torch.tensor([float(a[row])]) for a in (phi, theta)]
    out = generate_projection_batch(dft, edge, pad, *angles, torch.zeros(1))[0]
    return out.float()


def smooth_whitening() -> WhiteningFilter:
    """The whitening of a smooth spectrum, as a large micrograph measures it."""
    f = frequency_axis(600)
    spectrum = 0.2 + torch.exp(-((f / 0.15) ** 2))
    return WhiteningFilter(f, spectrum[None], ("m",), 0.35, 0.05)


def filtered(image: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    return torch.fft.irfft2(torch.fft.rfft2(image) * grid, s=image.shape[-2:])


# --------------------------------------------------------------------------- #
# Groups and resampling
# --------------------------------------------------------------------------- #


def test_scale_groups():
    percent = [0.02 - 0.024 * e for e in range(50)]
    weight = [1.0 / (e + 1) for e in range(50)]
    groups, means = scale_groups(percent, weight)
    assert [i for group in groups for i in group] == list(range(50))  # consecutive
    assert len(groups) == 6  # 1.176 % in steps of at most 0.2
    for group, mean in zip(groups, means, strict=True):
        members = [percent[i] for i in group]
        assert max(members) - min(members) <= SCALE_STEP + 1e-9
        assert min(members) <= mean <= max(members)
    assert means[0] > np.mean([percent[i] for i in groups[0]])  # by weight
    assert scale_groups([0.0] * 4, [0.25] * 4) == ([[0, 1, 2, 3]], [0.0])
    assert scale_groups([0.3, 0.3], [0.0, 0.0]) == ([[0, 1]], [0.3])


@pytest.mark.parametrize("n", [48, 49])
@pytest.mark.parametrize("percent", [-3.0, 0.0, 2.0])
def test_resampling_matrix(n, percent):
    x = torch.arange(n, dtype=torch.float64) - n // 2

    def f(r):
        return torch.exp(-((r - 1.7) ** 2) / 18) * torch.cos(1.1 * r)

    want = f((1 + percent / 100) * x).float()
    matrix = resampling_matrix(n, percent)
    torch.testing.assert_close(matrix @ f(x).float(), want, atol=2e-4, rtol=0)
    middle = resampling_matrix(n, percent, 40)
    start = n // 2 - 20
    torch.testing.assert_close(middle, matrix[start : start + 40, start : start + 40])


# --------------------------------------------------------------------------- #
# The stretched kernels
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("percent", [-4.0, -1.0, 1.0, 4.0])
def test_stretched_template_is_the_projection_of_the_scaled_volume(percent):
    """``D * (R K)`` summed with the row's weights, against a real projection."""
    whitening, n = smooth_whitening(), 2 * BOX  # room for the whitened tails
    box = (n, n)
    grid = whitening.template_filter(box)
    # every component on a fine polar grid, so that only the size is off
    result = PolarProjectionDecomposer(
        blobs(box=n),
        np.linspace(0.0, 300.0, 6, dtype=np.float32),
        np.linspace(10.0, 80.0, 6, dtype=np.float32),
        coordinate_transform=SpiralPolarTransform.from_image(
            image_shape=box, num_angle=192, num_radius=96
        ),
        fourier_filters=grid[None],
    ).do_decomposition(eig_max=6, normalize_projections=True, svd_method="dense")
    row = Reconstructor(result).reconstruct(2)

    def error(image, truth):
        """Relative, after the best factor (the size also sets the strength)."""
        a, b = image.flatten(), truth.flatten()
        a, b = a - a.mean(), b - b.mean()
        return float((a * (a @ b) / (a @ a) - b).norm() / b.norm())

    unscaled = filtered(projection(blobs(box=n)), grid)
    truth = filtered(projection(blobs(percent, n)), grid)

    def stretched(image, percent=percent):
        image = image.to(torch.complex64)[None]
        own = TemplateStretch.create([percent], box, n).kernels(image, 0)[0].real
        return filtered(own, whitening.stretch_filter(box, percent))

    # an exact template: V((1 + s) x) projects to P((1 + s) r) / (1 + s)
    change = (1 + percent / 100) * truth - unscaled
    assert float((stretched(unscaled) - unscaled - change).norm()) < 0.08 * float(
        change.norm()
    )
    # the decomposition's: as close to the truth as it was before the stretch
    truncation = error(row.real, unscaled)
    assert truncation < 0.07
    assert error(stretched(row), truth) < 1.1 * truncation
    # without the stretch, or with the reverse, it is further off
    assert error(stretched(row), truth) < error(row.real, truth)
    assert error(row.real, truth) < error(stretched(row, -percent), truth)


def test_stretch_filter_is_the_ratio_of_the_whitening():
    whitening = noise_case().whitening
    assert bool((whitening.stretch_filter(SHAPE, 0.0) == 1).all())
    # on an axis: k and k / (1 + s) both on the grid
    line = whitening.template_filter((2, 1000))[0]
    ratio = whitening.stretch_filter((2, 1000), 25.0)[0]
    k = torch.arange(50, 300, 5)
    torch.testing.assert_close(
        ratio[k], line[k] / line[k * 4 // 5], rtol=2e-2, atol=1e-3
    )
    assert bool((whitening.stretch_filter((2, 1000), -2.0)[0, 405:] == 0).all())


@pytest.mark.parametrize("engine", ["fft", "adjoint", "planar"])
@pytest.mark.parametrize("radius", [BOX, 7.0])
def test_engines_add_the_groups_features(engine, radius):
    reconstructor = noise_case().template.reconstructor
    percent = [1.5, 0.0, -2.0]
    stretch = TemplateStretch.create(percent, (BOX, BOX), radius)
    groups = torch.stack([colored((60, 64), 30 + g) for g in range(3)])
    rows, cols = torch.tensor([0, 3, 17, 36]), torch.tensor([40, 5, 5, 21])
    if engine == "fft":
        engine = FFTFeaturization(reconstructor, FULL, cell_chunk=7)
    else:
        engine = DirectFeaturization(reconstructor, FULL, contraction=engine)
    kernels = reconstructor.kernels(engine.cells)
    want = torch.zeros(len(kernels), 4, dtype=torch.complex64)
    for p, (r, c) in enumerate(zip(rows.tolist(), cols.tolist(), strict=True)):
        for g in range(3):
            box = groups[g, r : r + BOX, c : c + BOX].to(torch.complex64)
            own = stretch.kernels(kernels, g)
            want[:, p] += (own.conj() * box).sum((1, 2))
    got = torch.empty_like(want)
    for chunk in engine.stretched_chunks(groups, stretch, rows, cols):
        assert chunk.plane == 0
        got[chunk.cells, chunk.columns] = chunk.values
    scale = float(want.abs().max())
    torch.testing.assert_close(got, want, rtol=0, atol=2e-4 * scale)

    # one size: the ordinary features of the sum
    same = TemplateStretch.create([0.0] * 3, (BOX, BOX), radius)
    for chunk in engine.stretched_chunks(groups, same, rows, cols):
        got[chunk.cells, chunk.columns] = chunk.values
    ordinary = engine.featurize(groups.sum(0)[None], rows, cols)[0]
    torch.testing.assert_close(got, ordinary, rtol=0, atol=2e-5 * scale)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("engine", ["fft", "direct"])
def test_cuda_engines_match_cpu(engine):
    groups = torch.stack([colored((60, 64), 30 + g) for g in range(3)])
    rows, cols = torch.tensor([0, 3, 17, 36]), torch.tensor([40, 5, 5, 21])
    result = noise_case().template.result
    found = []
    for device in ("cpu", "cuda"):
        reconstructor = Reconstructor(result, device=device)
        stretch = TemplateStretch.create([1.5, 0.0, -2.0], (BOX, BOX), 7.0, device)
        made = (
            FFTFeaturization(reconstructor, FULL)
            if engine == "fft"
            else DirectFeaturization(reconstructor, FULL)
        )
        out = torch.empty(made.n_cells, 4, dtype=torch.complex64)
        for chunk in made.stretched_chunks(groups.to(device), stretch, rows, cols):
            out[chunk.cells, chunk.columns] = chunk.values.cpu()
        found.append(out)
    scale = float(found[0].abs().max())
    torch.testing.assert_close(found[1], found[0], rtol=0, atol=2e-3 * scale)


# --------------------------------------------------------------------------- #
# In a search
# --------------------------------------------------------------------------- #

PLANE, TOP_LEFT = 1, (60, 70)


def growing_movie(seed: int, percent: list[float], amplitude: float) -> torch.Tensor:
    """Frame groups that show the particle at their own size."""
    groups = []
    for g, p in enumerate(percent):
        own = projection(blobs(p))
        canvas = torch.zeros(SHAPE)
        r, c = TOP_LEFT
        canvas[r : r + BOX, c : c + BOX] = own - own.mean()
        canvas = filtered(canvas, planes_ctf()[PLANE]) * amplitude / len(percent)
        groups.append(colored(SHAPE, 500 * seed + g) + canvas)
    return torch.stack(groups)


def score(groups, percent, stages=1):
    """z at the particle; ``percent=None`` searches the sum with one template."""
    total = groups.sum(0)
    whitening = WhiteningFilter.from_images(
        [("m", total)], band_cutoff=0.35, band_falloff=0.05
    )
    volume, template = decompose(whitening.template_filter((BOX, BOX))[None], blobs())
    table = compute_error_tables(volume, template.reconstructor, [RECT], whitening)
    micrograph = Micrograph.prepare(
        total, "m", whitening, planes_ctf(), table, pixel_size=PIXEL_SIZE
    )
    prepare, loaded = micrograph.preparation, []

    def load_groups(d):
        loaded.append(d)
        return torch.stack([prepare(g) for g in groups])

    planes = PlaneImages(
        lambda _: prepare(total),
        3,
        curve_to_grid(table.template_spectrum.float(), table.frequencies, SHAPE),
        centered_disk(RADIUS),
    )
    if percent is not None:
        planes = replace(
            planes,
            stretch=TemplateStretch.create(percent, (BOX, BOX), RADIUS),
            load_groups=load_groups,
            group_filter=lambda g: whitening.stretch_filter(SHAPE, percent[g]),
        )
    searcher = Searcher(
        template,
        [Stage.create([RECT], n_psi=64) for _ in range(stages)],
        n_defocus=3,
        keep_stage_results=True,
    )
    result = searcher.run(replace(micrograph, planes=planes))
    r, c = TOP_LEFT
    z = float(result.zscore[0, r - 1 : r + 2, c - 1 : c + 2].max())
    return z, result, loaded


@pytest.mark.parametrize("seed", [1, 2])
def test_the_right_sizes_score_higher(seed):
    """Sizes over an exaggerated range, right, ignored and reversed."""
    percent = [24.0, 12.0, 0.0, -12.0, -24.0]
    groups = growing_movie(seed, percent, 6.0)
    right, result, _ = score(groups, percent)
    one = score(groups, None)[0]
    reversed_ = score(groups, percent[::-1])[0]
    assert right > one + 0.3
    assert reversed_ < one - 0.3
    r, c = TOP_LEFT
    assert int(result.zscore[0].argmax()) == r * result.zscore.shape[-1] + c


def test_zero_scale_is_the_search_without():
    groups = growing_movie(3, [0.0] * 3, 6.0)
    _, a, _ = score(groups, None)
    _, b, _ = score(groups, [0.0] * 3)
    torch.testing.assert_close(a.zscore, b.zscore, atol=2e-3, rtol=0)


def test_only_the_last_stage_stretches():
    percent = [24.0, 0.0, -24.0]
    groups = growing_movie(3, percent, 6.0)
    _, plain, loaded = score(groups, None, stages=2)
    assert loaded == []
    _, result, loaded = score(groups, percent, stages=2)
    assert loaded == [0, 1, 2]
    first, last = (r.maps.mip for r in result.stage_results)
    assert torch.equal(first, plain.stage_results[0].maps.mip)
    assert not torch.allclose(last, plain.stage_results[1].maps.mip, atol=1e-3)


def test_validation():
    weight, disk = torch.ones(8, 5), centered_disk(2)
    stretch = TemplateStretch.create([1.0], (8, 8), 2)
    with pytest.raises(ValueError, match="go together"):
        PlaneImages(lambda _: weight, 1, weight, disk, stretch=stretch)
    planes = PlaneImages(lambda _: weight, 1, weight, disk)
    with pytest.raises(ValueError, match="no frame groups"):
        planes.filtered_groups(0, torch.ones(8, 8), weight)
    planes = PlaneImages(
        lambda _: weight,
        1,
        weight,
        disk,
        stretch=stretch,
        load_groups=lambda _: torch.ones(2, 8, 8),
        group_filter=lambda _: weight,
    )
    with pytest.raises(ValueError, match="expected"):
        planes.filtered_groups(0, torch.ones(8, 8), weight)
