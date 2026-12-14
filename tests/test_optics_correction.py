"""Micrograph-side correction of a magnification matrix and odd aberrations.

The ground truth is the forward model of Leopard-EM / PICASSO: a projection's
spectrum resampled by torch-fourier-slice's ``transform_slice_2d`` with the matrix,
times torch-ctf's complex CTF with the odd Zernikes, both on the detector grid.
Particles rendered that way into a detector micrograph and corrected by
:class:`OpticsCorrection` must match the same particles rendered undistorted at
``c + A (x - c)`` under the search-frame CTF (``ctf_planes`` with
``ctf_transform``); every other convention (matrix or phase the other way) must not.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from panther_em.filters import OpticsCorrection, ctf_planes

torch_fourier_slice = pytest.importorskip("torch_fourier_slice")
torch_ctf = pytest.importorskip("torch_ctf")

N, H = 96, 384  # particle box, micrograph
PIX = 1.0
DEFOCUS, ASTIG, ANGLE = 6000.0, 400.0, 30.0
A = np.array([[1.04, 0.02], [-0.01, 0.97]])
ODD = {"Z31c": 40.0, "Z31s": -25.0}  # ~1 rad of coma at 3 A


def _particle() -> torch.Tensor:
    """An asymmetric, band-limited test projection centred at N // 2."""
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[:N, :N].astype(np.float64)
    img = np.zeros((N, N))
    for _ in range(40):
        cy, cx = rng.uniform(N * 0.2, N * 0.8, 2)
        s = rng.uniform(0.6, 1.5)
        r2 = (yy - cy) ** 2 + (xx - cx) ** 2
        img += rng.uniform(0.3, 1.0) * np.exp(-r2 / (2 * s * s))
    img -= img.mean()
    return torch.as_tensor(img, dtype=torch.float32)


def _detector_ctf(shape, transform=None, odd=None):
    coeffs = None if odd is None else {k: torch.tensor(v) for k, v in odd.items()}
    return torch_ctf.calculate_ctf_2d(
        defocus=DEFOCUS * 1e-4,
        astigmatism=ASTIG / 2 * 1e-4,
        astigmatism_angle=ANGLE,
        voltage=300.0,
        spherical_aberration=2.7,
        amplitude_contrast=0.07,
        phase_shift=0.0,
        pixel_size=PIX,
        image_shape=shape,
        rfft=True,
        fftshift=False,
        odd_zernike_coeffs=coeffs,
        transform_matrix=transform,
    ).reshape(shape[0], shape[1] // 2 + 1)


def _picasso_projection(p: torch.Tensor) -> torch.Tensor:
    """PICASSO's model particle (projection-only matrix, complex detector CTF)."""
    spec = torch.fft.fftshift(torch.fft.rfft2(torch.fft.ifftshift(p)), dim=(-2,))
    spec = torch_fourier_slice.transform_slice_2d(
        projection_image_dfts=spec[None],
        rfft_shape=(N, N // 2 + 1),
        stack_shape=(1,),
        transform_matrix=torch.as_tensor(A, dtype=torch.float32),
    )[0]
    spec = torch.fft.ifftshift(spec, dim=(-2,)) * _detector_ctf((N, N), odd=ODD)
    return torch.fft.fftshift(torch.fft.irfft2(spec, s=(N, N)))


def _place(box: torch.Tensor, centres: np.ndarray) -> torch.Tensor:
    """Sum of ``box`` with its pixel N // 2 at each (sub-pixel) centre, on (H, H)."""
    out = torch.zeros((H, H), dtype=torch.float64)
    ky = torch.fft.fftfreq(H, dtype=torch.float64)[:, None]
    kx = torch.fft.rfftfreq(H, dtype=torch.float64)[None]
    for cy, cx in centres:
        iy, ix = int(np.floor(cy)), int(np.floor(cx))
        tile = torch.zeros((H, H), dtype=torch.float64)
        tile[iy - N // 2 : iy - N // 2 + N, ix - N // 2 : ix - N // 2 + N] = box
        f = torch.fft.rfft2(tile) * torch.exp(
            -2j * np.pi * (ky * (cy - iy) + kx * (cx - ix))
        )
        out += torch.fft.irfft2(f, s=(H, H))
    return out.to(torch.float32)


def _ncc(a: torch.Tensor, b: torch.Tensor, margin: int = 16) -> float:
    a = a[margin:-margin, margin:-margin].double()
    b = b[margin:-margin, margin:-margin].double()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / torch.sqrt((a * a).sum() * (b * b).sum()))


def _search_frame_reference(p, centres, ctf_transform):
    ref = _place(p, centres)
    plane = ctf_planes(
        (H, H),
        [DEFOCUS],
        pixel_size=PIX,
        astigmatism=ASTIG / 2,
        astigmatism_angle=ANGLE,
        transform_matrix=ctf_transform,
    )[0]
    return torch.fft.irfft2(torch.fft.rfft2(ref) * plane, s=(H, H))


@pytest.fixture(scope="module")
def scene():
    p = _particle()
    rng = np.random.default_rng(2)
    detector_centres = rng.uniform(N * 0.75, H - N * 0.75, (6, 2))
    micrograph = _place(_picasso_projection(p), detector_centres)
    return p, detector_centres, micrograph


def _correct(micrograph, mag, odd):
    corr = OpticsCorrection.create(mag_matrix=mag, odd_zernikes=odd, pixel_size=PIX)
    return corr, corr.apply(micrograph)


def test_matches_forward_model_and_rejects_other_conventions(scene):
    p, x, micrograph = scene
    corr, corrected = _correct(micrograph, A, ODD)
    y = corr.to_search(x, (H, H))
    good = _ncc(corrected, _search_frame_reference(p, y, corr.ctf_transform))
    assert good > 0.95  # 0.969: transform_slice_2d interpolates the spectrum bilinearly

    inv = np.linalg.inv(A)
    wrong = {
        "matrix inverted": _correct(micrograph, inv, ODD),
        "odd phase flipped": _correct(micrograph, A, {k: -v for k, v in ODD.items()}),
    }
    for name, (c, img) in wrong.items():
        ref = _search_frame_reference(p, c.to_search(x, (H, H)), c.ctf_transform)
        assert _ncc(img, ref) < good - 0.05, name
    # the right image with the CTF transformed the other way
    ref = _search_frame_reference(p, y, torch.as_tensor(A, dtype=torch.float32))
    assert _ncc(corrected, ref) < good - 0.02
    # no correction at all
    plain = _search_frame_reference(p, x, None)
    assert _ncc(micrograph, plain) < good - 0.05


def test_positions_round_trip():
    corr = OpticsCorrection.create(mag_matrix=A, odd_zernikes=None, pixel_size=PIX)
    pos = np.array([[0.0, 0.0], [100.5, 300.25], [383.0, 7.0]])
    back = corr.to_detector(corr.to_search(pos, (H, H)), (H, H))
    np.testing.assert_allclose(back, pos, atol=1e-9)


def test_identity_is_no_correction():
    assert (
        OpticsCorrection.create(
            mag_matrix=[1, 0, 0, 1], odd_zernikes={"Z31c": 0.0}, pixel_size=1.0
        )
        is None
    )


def test_odd_factor_is_a_pure_phase():
    from panther_em.filters.optics import odd_aberration_factor

    f = odd_aberration_factor((64, 64), ODD, pixel_size=PIX)
    torch.testing.assert_close(f.abs(), torch.ones_like(f.abs()), rtol=0, atol=1e-5)


@pytest.mark.parametrize(
    ("matrix", "defocus"),
    [
        (A, (6200.0, 5800.0, ANGLE)),
        (A, (9000.0, 8000.0, 75.0)),
        (
            np.array([[0.99814, -0.00291], [-0.00268, 0.99884]]),
            (12832.0, 11373.0, -17.3),
        ),
        (np.array([[1.0, 0.0], [0.0, 1.0]]) * 1.003, (12000.0, 12000.0, 0.0)),
    ],
)
def test_search_frame_ctf_is_the_transformed_ctf(matrix, defocus):
    """The search frame's CTF without a transform: torch-ctf's at ``A^T k``, exactly."""
    corr = OpticsCorrection(matrix, None, pixel_size=1.045)
    du, dv, angle = defocus

    def ctf(u, v, a, cs, transform=None, even=None):
        return torch_ctf.calculate_ctf_2d(
            defocus=(u + v) / 2 * 1e-4,
            astigmatism=(u - v) / 2 * 1e-4,
            astigmatism_angle=a,
            voltage=300.0,
            spherical_aberration=cs,
            amplitude_contrast=0.07,
            phase_shift=0.0,
            pixel_size=1.045,
            image_shape=(192, 192),
            rfft=True,
            fftshift=False,
            even_zernike_coeffs=even,
            transform_matrix=transform,
        )

    reference = ctf(du, dv, angle, 2.7, corr.ctf_transform)
    s = corr.search_frame_ctf(du, dv, angle)
    assert s["defocus_u"] >= s["defocus_v"]  # Leopard-EM takes |du - dv| / 2
    assert abs(s["astigmatism_angle"] - angle) <= 90.0
    converted = ctf(
        s["defocus_u"],
        s["defocus_v"],
        s["astigmatism_angle"],
        s["spherical_aberration"],
        even=s["even_zernikes"],
    )
    torch.testing.assert_close(converted, reference, atol=5e-4, rtol=0)
    if not np.allclose(matrix, np.eye(2)):
        plain = ctf(du, dv, angle, 2.7)
        assert float((plain - reference).abs().max()) > 0.1


def test_search_frame_ctf_without_matrix_is_the_input():
    corr = OpticsCorrection(
        None, {"Z31c": 1.0}, pixel_size=1.0, spherical_aberration=2.7
    )
    assert corr.search_frame_ctf(100.0, 90.0, 10.0) == {
        "defocus_u": 100.0,
        "defocus_v": 90.0,
        "astigmatism_angle": 10.0,
        "spherical_aberration": 2.7,
        "even_zernikes": None,
    }
