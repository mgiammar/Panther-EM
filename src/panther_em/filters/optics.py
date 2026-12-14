"""Detector-frame optics the search corrects on the micrograph, not on the template.

Two dataset-level optical parameters do not fit the template side of the search:

* an **odd (antisymmetric) aberration** -- beam tilt / axial coma (``Z31c``,
  ``Z31s``) and trefoil (``Z33c``, ``Z33s``), torch-ctf's odd Zernikes. torch-ctf's
  real CTF is then ``sin(chi_s(k)) exp(i chi_a(k))`` (``-sin`` before torch-ctf 0.7;
  the odd factor is the same in both), complex. The search applies its real CTF
  planes to the micrograph instead of the template (exact for a real filter); a
  complex CTF moves there as its conjugate. ``chi_a`` does not depend on defocus, so
  the micrograph is multiplied once by ``exp(-i chi_a)`` (a pure phase: power
  spectrum, noise curves and calibration are unchanged) and every plane stays real.
  In the weak-phase approximation this is the whole effect of the odd terms.
* an **anisotropic magnification** ``A`` -- the real-space ``(2, 2)`` matrix (yx
  order) that Leopard-EM and PICASSO apply to each template projection about its
  box centre: through torch-grid-utils' ``transform_fftfreq_grid`` the projection's
  spectrum is sampled at ``A^-T k``, i.e. a projection ``p`` appears on the detector
  as ``p(A x)``. The template decomposition cannot carry ``A``: it represents every
  in-plane rotation of a projection by angular Fourier modes, and a distortion fixed
  to the detector does not commute with in-plane rotation. Instead the micrograph is
  resampled once into the *search frame*,
  ``s(y) = d(c + A^-1 (y - c))`` (``c`` the image centre), where every particle is
  undistorted and sits at ``y = c + A (x - c)`` for its detector position ``x``. The
  CTF -- fitted on the detector image -- is the detector-frame CTF evaluated at
  ``A^T k`` there, which is torch-ctf's ``transform_matrix=A^-1``
  (:attr:`OpticsCorrection.ctf_transform`).

Order in :meth:`OpticsCorrection.apply`: the odd-aberration phase on the detector
grid, then the resampling (2x Fourier oversampling, then a 5th-order spline: >= 0.999
of the exact transfer up to Nyquist at any sub-pixel offset). The search's maps are in
the search frame; :meth:`to_detector` maps positions back.

A refinement can work in the search frame too (:mod:`~panther_em.managers.export`):
on the corrected micrograph, with no matrix and no odd terms, a real CTF and the
search's own pixel lattice. Its CTF is the search's, the detector CTF at ``A^T k``;
:meth:`OpticsCorrection.search_frame_ctf` writes it as plain (untransformed)
defocus, astigmatism and Cs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Mapping

ODD_ZERNIKES = ("Z31c", "Z31s", "Z33c", "Z33s")
SPLINE_ORDER = 5
OVERSAMPLE = 2


def wavelength(voltage: float) -> float:
    """Relativistic electron wavelength (Angstrom) at ``voltage`` kV."""
    volts = float(voltage) * 1e3
    # h / sqrt(2 m e V (1 + e V / (2 m c^2))), in Angstrom
    return 12.2642598 / np.sqrt(volts * (1.0 + 0.97846918e-6 * volts))


def fourier_upsample(image: np.ndarray, factor: int) -> np.ndarray:
    """``image`` sampled ``factor`` times finer, by zero-padding its spectrum.

    Sample ``factor * j`` of the result is sample ``j`` of ``image``. Nyquist rows and
    columns of an even size are split evenly between the two signs, so the result
    stays real; the image is treated as periodic.
    """
    h, w = image.shape
    x = np.fft.rfft2(image)
    big_h, big_w = factor * h, factor * w
    y = np.zeros((big_h, big_w // 2 + 1), dtype=x.dtype)
    if w % 2 == 0:
        x[:, w // 2] *= 0.5  # +-w/2 share the Nyquist column
    pos = (h + 1) // 2  # rows 0 .. pos-1 are non-negative frequencies
    y[:pos, : w // 2 + 1] = x[:pos]
    y[big_h - (h - pos) :, : w // 2 + 1] = x[pos:]
    if h % 2 == 0:  # row -h/2 is also +h/2
        y[h // 2, : w // 2 + 1] = 0.5 * x[h // 2]
        y[big_h - h // 2, : w // 2 + 1] *= 0.5
    return np.fft.irfft2(y, s=(big_h, big_w)) * factor * factor


def odd_aberration_factor(
    shape: tuple[int, int],
    odd_zernikes: Mapping[str, float],
    *,
    pixel_size: float,
    voltage: float = 300.0,
    spherical_aberration: float = 2.7,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """``exp(-i chi_a(k))`` on the ``(H, W // 2 + 1)`` rfft grid of an ``(H, W)`` image.

    The conjugate of the odd factor ``exp(i chi_a)`` that torch-ctf's *real* CTF
    carries (``sin(chi_s) exp(i chi_a)``; Leopard-EM and PICASSO filter templates
    with it). It is taken as the ratio of two real CTFs, with and without the odd
    terms, evaluated where ``chi_s`` is a constant 90 degrees (no defocus, spherical
    aberration or amplitude contrast; a 90 degree phase shift), so the even part is
    ``+-1`` everywhere and the ratio is exact under either torch-ctf sign. The complex
    CTF is not used: torch-ctf 0.7 changed its odd phase (``exp(-i (chi_s - chi_a))``,
    was ``exp(-i (chi_s + chi_a))``) while the real CTF's stayed the same.
    ``spherical_aberration`` is kept for the signature; the coefficients are
    radians at 1 / Angstrom^3 and need no Cs or wavelength.
    """
    from torch_ctf import calculate_ctf_2d

    unknown = set(odd_zernikes) - set(ODD_ZERNIKES)
    if unknown:
        raise ValueError(f"unknown odd Zernikes {sorted(unknown)}; use {ODD_ZERNIKES}")
    common = {
        "defocus": 0.0,
        "astigmatism": 0.0,
        "astigmatism_angle": 0.0,
        "voltage": voltage,
        "spherical_aberration": 0.0,
        "amplitude_contrast": 0.0,
        "phase_shift": 90.0,
        "pixel_size": pixel_size,
        "image_shape": (int(shape[0]), int(shape[1])),
        "rfft": True,
        "fftshift": False,
    }
    coeffs = {
        k: torch.tensor(float(v), dtype=torch.float64) for k, v in odd_zernikes.items()
    }
    with_odd = calculate_ctf_2d(**common, odd_zernike_coeffs=coeffs)
    even = calculate_ctf_2d(**common)
    if not torch.allclose(even.abs(), torch.ones_like(even.abs()), atol=1e-4):
        raise RuntimeError("torch-ctf's even CTF at a 90 degree phase shift is not +-1")
    factor = (with_odd / even).conj().reshape(shape[0], shape[1] // 2 + 1)
    return factor.to(device=device, dtype=torch.complex64)


@dataclass(frozen=True)
class OpticsCorrection:
    """The micrograph-side correction of a magnification matrix and odd aberrations.

    Parameters
    ----------
    mag_matrix : np.ndarray or None
        ``(2, 2)`` real-space matrix ``A`` (yx), Leopard-EM's / PICASSO's
        ``mag_matrix`` (applied to the projection). ``None``: none.
    odd_zernikes : dict or None
        torch-ctf odd Zernike coefficients (``Z31c``, ``Z31s``, ``Z33c``, ``Z33s``;
        radians at 1 / Angstrom^3). ``None``: none.
    pixel_size, voltage, spherical_aberration : float
        Angstrom / px, kV, mm.
    """

    mag_matrix: np.ndarray | None
    odd_zernikes: dict[str, float] | None
    pixel_size: float
    voltage: float = 300.0
    spherical_aberration: float = 2.7

    @classmethod
    def create(
        cls,
        *,
        mag_matrix: list[float] | np.ndarray | None,
        odd_zernikes: Mapping[str, float] | None,
        pixel_size: float,
        voltage: float = 300.0,
        spherical_aberration: float = 2.7,
    ) -> OpticsCorrection | None:
        """The correction, or ``None`` when there is nothing to correct."""
        matrix = None
        if mag_matrix is not None:
            matrix = np.asarray(mag_matrix, dtype=np.float64).reshape(2, 2)
            if not np.all(np.isfinite(matrix)) or abs(np.linalg.det(matrix)) < 1e-6:
                raise ValueError(f"mag_matrix must be finite and invertible: {matrix}")
            if np.allclose(matrix, np.eye(2), rtol=0.0, atol=1e-12):
                matrix = None
        zern = None
        if odd_zernikes:
            zern = {k: float(v) for k, v in odd_zernikes.items() if float(v) != 0.0}
            zern = zern or None
        if matrix is None and zern is None:
            return None
        return cls(
            matrix, zern, float(pixel_size), float(voltage), float(spherical_aberration)
        )

    # -- geometry --------------------------------------------------------------

    @staticmethod
    def centre(shape: tuple[int, int]) -> np.ndarray:
        """``c``: the image centre (yx, pixels) the resampling is about."""
        return (np.asarray(shape, dtype=np.float64) - 1.0) / 2.0

    @property
    def ctf_transform(self) -> torch.Tensor | None:
        """torch-ctf's ``transform_matrix`` of the CTF in the search frame: ``A^-1``."""
        if self.mag_matrix is None:
            return None
        return torch.as_tensor(np.linalg.inv(self.mag_matrix), dtype=torch.float32)

    def to_search(self, pos_yx: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        """Detector positions ``x`` (``(N, 2)``, yx) in the search frame.

        ``c + A (x - c)``, ``c`` the :meth:`centre`; :meth:`to_detector` inverts it.
        """
        pos = np.asarray(pos_yx, dtype=np.float64).reshape(-1, 2)
        if self.mag_matrix is None:
            return pos.copy()
        c = self.centre(shape)
        return c + (pos - c) @ self.mag_matrix.T

    def to_detector(self, pos_yx: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        """Search-frame positions ``y`` -> detector ``c + A^-1 (y - c)``."""
        pos = np.asarray(pos_yx, dtype=np.float64).reshape(-1, 2)
        if self.mag_matrix is None:
            return pos.copy()
        c = self.centre(shape)
        return c + (pos - c) @ np.linalg.inv(self.mag_matrix).T

    # -- CTF -------------------------------------------------------------------

    def search_frame_ctf(
        self,
        defocus_u: float,
        defocus_v: float,
        astigmatism_angle: float,
    ) -> dict[str, Any]:
        """The search frame's CTF as plain (untransformed) torch-ctf parameters.

        The search evaluates the detector-frame CTF at ``A^T k``
        (:attr:`ctf_transform`); with ``M = A A^T``, ``|A^T k|^2 = k^T M k``.

        * The defocus term ``k^T D k`` becomes ``k^T (A D A^T) k``: a new defocus,
          astigmatism and angle, exactly (torch-ctf's convention: ``angle`` puts
          ``defocus_u`` along x, positive towards +y, ``D = du u u^T + dv v v^T``
          in yx; ``defocus_u >= defocus_v`` is kept, as Leopard-EM needs).
        * The Cs term ``c (k^T M k)^2`` (``c = pi / 2 Cs lambda^3``) is
          ``c rho^4 (m + P cos 2t + Q sin 2t)^2`` with ``m = tr M / 2``,
          ``P = (M_xx - M_yy) / 2``, ``Q = M_xy`` and ``t`` the angle from x: an
          isotropic Cs ``Cs (m^2 + (P^2 + Q^2) / 2)`` plus torch-ctf's even Zernikes
          ``Z42c = 2 c m P``, ``Z42s = 2 c m Q``, ``Z44c = c (P^2 - Q^2) / 2`` and
          ``Z44s = c P Q`` (radians at 1 / Angstrom^4), exactly. Without them, a
          0.6 % anisotropy of ``M`` would leave ~0.2 rad of Cs phase at Nyquist
          (1 A / px).

        Without a matrix, the detector parameters come back unchanged and the
        Zernikes are ``None``.

        Parameters
        ----------
        defocus_u, defocus_v : float
            Detector-frame defocus, Angstrom.
        astigmatism_angle : float
            Degrees.

        Returns
        -------
        dict
            ``defocus_u``, ``defocus_v`` (Angstrom), ``astigmatism_angle``
            (degrees; the one nearest the input's, mod 180),
            ``spherical_aberration`` (mm) and ``even_zernikes``.
        """
        du, dv, angle = float(defocus_u), float(defocus_v), float(astigmatism_angle)
        if self.mag_matrix is None:
            return {
                "defocus_u": du,
                "defocus_v": dv,
                "astigmatism_angle": angle,
                "spherical_aberration": self.spherical_aberration,
                "even_zernikes": None,
            }
        a = self.mag_matrix
        theta = np.deg2rad(angle)
        u = np.array([np.sin(theta), np.cos(theta)])  # yx
        v = np.array([np.cos(theta), -np.sin(theta)])
        values, vectors = np.linalg.eigh(
            a @ (du * np.outer(u, u) + dv * np.outer(v, v)) @ a.T
        )
        j = int(np.argmax(values)) if du >= dv else int(np.argmin(values))
        axis = vectors[:, j]
        out_angle = float(np.rad2deg(np.arctan2(axis[0], axis[1])))
        out_angle += 180.0 * round((angle - out_angle) / 180.0)

        m_yx = a @ a.T
        mean = float(np.trace(m_yx)) / 2.0
        p = float(m_yx[1, 1] - m_yx[0, 0]) / 2.0  # (M_xx - M_yy) / 2
        q = float(m_yx[0, 1])
        cs_angstrom = self.spherical_aberration * 1e7
        c = np.pi / 2.0 * cs_angstrom * wavelength(self.voltage) ** 3
        return {
            "defocus_u": float(values[j]),
            "defocus_v": float(values[1 - j]),
            "astigmatism_angle": out_angle,
            "spherical_aberration": self.spherical_aberration
            * (mean**2 + (p * p + q * q) / 2.0),
            "even_zernikes": {
                "Z42c": float(2.0 * c * mean * p),
                "Z42s": float(2.0 * c * mean * q),
                "Z44c": float(c * (p * p - q * q) / 2.0),
                "Z44s": float(c * p * q),
            },
        }

    # -- images ----------------------------------------------------------------

    def _resample(self, image: np.ndarray, order: int) -> np.ndarray:
        """``s(y) = image(c + A^-1 (y - c))``.

        With ``order > 1`` the image is first upsampled ``OVERSAMPLE`` times by
        zero-padding its spectrum (exact for a band-limited image) and the spline is
        evaluated on that grid: a spline straight on the micrograph attenuates
        high frequencies by an amount that depends on each pixel's fractional
        offset, which cost 2DTM ~0.6 % of z on average (2.7 % at half-pixel offsets).
        """
        from scipy import ndimage

        assert self.mag_matrix is not None
        inv = np.linalg.inv(self.mag_matrix)
        c = self.centre(image.shape)
        f = OVERSAMPLE if order > 1 else 1
        source = fourier_upsample(image, f) if f > 1 else image
        return ndimage.affine_transform(
            source,
            f * inv,
            offset=f * (c - inv @ c),
            output_shape=image.shape,
            order=order,
            mode="reflect",
            prefilter=order > 1,
        )

    def apply(self, image: torch.Tensor) -> torch.Tensor:
        """The detector-frame ``(H, W)`` image in the search frame, corrected.

        The odd-aberration phase on the detector grid, then the resampling; returned
        on ``image``'s device and dtype.
        """
        h, w = int(image.shape[-2]), int(image.shape[-1])
        out = image
        if self.odd_zernikes is not None:
            factor = odd_aberration_factor(
                (h, w),
                self.odd_zernikes,
                pixel_size=self.pixel_size,
                voltage=self.voltage,
                spherical_aberration=self.spherical_aberration,
                device=image.device,
            )
            out = torch.fft.irfft2(
                torch.fft.rfft2(out.to(torch.float32)) * factor, s=(h, w)
            ).to(image.dtype)
        if self.mag_matrix is not None:
            data = out.detach().to("cpu", torch.float64).numpy()
            out = torch.from_numpy(self._resample(data, SPLINE_ORDER)).to(
                device=image.device, dtype=image.dtype
            )
        return out

    def mask_to_search(self, mask: torch.Tensor) -> torch.Tensor:
        """A detector-frame bool mask in the search frame (nearest neighbour)."""
        if self.mag_matrix is None:
            return mask
        data = mask.to("cpu").numpy().astype(np.float32)
        return torch.from_numpy(self._resample(data, 0) > 0.5)
