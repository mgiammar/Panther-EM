r"""Point-group symmetry of a template: the asymmetric unit of its orientations.

A template with point-group symmetry :math:`G` projects identically at :math:`|G|`
orientations, so a search needs only one orientation of each set, the asymmetric
unit, and its null counts only those hypotheses.

Convention (Leopard-EM's, through roma and torch-so3; cisTEM's ranges):

* ZYZ Euler angles :math:`(\phi, \theta, \psi)`, :math:`R = R_z(\phi) R_y(\theta)
  R_z(\psi)`. A projection samples the volume at :math:`R p` (``p`` in the image
  plane), so the view direction in the volume frame is :math:`R e_z`, at polar angle
  :math:`\theta` and azimuth :math:`\phi`. Volume arrays are ``(z, y, x)``.
* A symmetry :math:`g` of the volume (:math:`V(g x) = V(x)`) makes :math:`R` and
  :math:`g R` the same template: the group acts on the view direction
  :math:`(\phi, \theta)` and the in-plane angle :math:`\psi` keeps its full range.
* ``Cn``: the n-fold axis along z, :math:`g = R_z(360 k / n)`.
* ``Dn``: also n two-fold axes perpendicular to z, one along x:
  :math:`R_z(360 k / n) R_x(180)`.
* The asymmetric unit (``torch_so3.get_symmetry_ranges``, which Leopard-EM's
  ``OrientationSearchConfig.symmetry`` uses): :math:`\phi \in [0, 360 / n)`,
  :math:`\theta \in [0, 180]` (Cn) or :math:`[0, 90]` (Dn), every :math:`\psi`. On
  the Dn equator (:math:`\theta = 90`) a two-fold pairs :math:`\phi` with
  :math:`-\phi`, so only :math:`\phi \in [0, 180 / n]` is kept there.

On a HEALPix grid the unit is the set of pixels whose centres lie in it
(:func:`asymmetric_unit`). When ``n`` divides ``4 nside`` (C2, C4, D2, D4) the grid is
invariant under the group and the unit holds exactly ``12 nside^2 / |G|`` pixels; for
other ``n`` (C3, D3, ...) the wedge edges cut pixel rings, the unit holds up to about
1 % more, and the largest gap along the edges is up to ~20 % wider than the grid's own.

A template is symmetric about these axes only if its model was placed so.
:func:`symmetry_correlations` checks it (the volume against its symmetry-rotated
copies) and :func:`find_symmetry_frame` finds the rotation that puts the axes there.

T, O and I are not supported (search them as C1 or a cyclic or dihedral subgroup).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import healpy as hp
import numpy as np
import roma
import torch
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree

__all__ = [
    "MATE_MODES",
    "MIN_SYMMETRY_CORRELATION",
    "PointGroup",
    "SymmetryFrame",
    "align_volume",
    "asymmetric_unit",
    "canonical_orientations",
    "find_symmetry_frame",
    "mate_mode",
    "mate_orientations",
    "pixel_mates",
    "symmetrise_volume",
    "symmetry_correlations",
    "turned_volume",
]

MATE_MODES = ("none", "pose", "template")
"""How every symmetry mate ``g R`` of a pose is refined (:func:`mate_mode`):

* ``"none"``: only the search's own mate, ``R``;
* ``"pose"``: the template at the pose ``g R``. Refinement's offsets compose on the
  left, ``Delta g R``, which for a symmetric template is ``R`` refined on the turned
  grid ``g^-1 Delta g``: the mates also sample a denser grid;
* ``"template"``: the turned template ``V_g(y) = V(g y)`` (:func:`turned_volume`) at
  the pose ``R``. Its projection at ``R`` is the template's at ``g R``, and the
  offsets give ``g Delta R``: for a symmetric template every mate repeats the
  search mate's refinement, so only the template's asymmetry separates them.
"""

MIN_SYMMETRY_CORRELATION = 0.9
"""Smallest correlation of a template with each symmetry-rotated copy of itself
(:func:`symmetry_correlations`) at which it counts as symmetric about the
convention's axes."""

_TOL_DEG = 1e-6


@dataclass(frozen=True)
class PointGroup:
    """A cyclic (``Cn``) or dihedral (``Dn``) point group in the search convention.

    Parameters
    ----------
    kind : {"C", "D"}
        Cyclic or dihedral.
    n : int
        Order of the principal (z) axis, ``>= 1``.
    """

    kind: str
    n: int

    def __post_init__(self) -> None:
        """Validate the kind and order."""
        if self.kind not in ("C", "D"):
            raise ValueError(f"point group kind must be 'C' or 'D', got {self.kind!r}")
        if int(self.n) < 1:
            raise ValueError(f"point group order must be >= 1, got {self.n}")

    @classmethod
    def parse(cls, symmetry: str | PointGroup | None) -> PointGroup:
        """``"C1"``, ``"c3"``, ``"D2"``, ... (as Leopard-EM's ``symmetry``)."""
        if isinstance(symmetry, PointGroup):
            return symmetry
        if symmetry is None:
            return cls("C", 1)
        match = re.fullmatch(r"\s*([A-Za-z])(\d*)\s*", str(symmetry))
        if match is None:
            raise ValueError(f"invalid symmetry {symmetry!r}; expected e.g. C1, C2, D3")
        kind = match.group(1).upper()
        if kind in ("T", "O", "I"):
            raise ValueError(
                f"symmetry {symmetry!r}: tetrahedral, octahedral and icosahedral "
                "groups are not supported; search as C1 or a cyclic/dihedral subgroup"
            )
        if kind not in ("C", "D") or not match.group(2):
            raise ValueError(f"invalid symmetry {symmetry!r}; expected e.g. C1, C2, D3")
        return cls(kind, int(match.group(2)))

    @property
    def name(self) -> str:
        """``"C3"``, ``"D2"``, ..."""
        return f"{self.kind}{self.n}"

    @property
    def order(self) -> int:
        """``|G|``: ``n`` (Cn) or ``2 n`` (Dn)."""
        return self.n if self.kind == "C" else 2 * self.n

    @property
    def is_trivial(self) -> bool:
        """Whether this is C1."""
        return self.order == 1

    @property
    def phi_max(self) -> float:
        """Upper (exclusive) bound of the unit's ``phi``, degrees."""
        return 360.0 / self.n

    @property
    def theta_max(self) -> float:
        """Upper (inclusive) bound of the unit's ``theta``, degrees."""
        return 180.0 if self.kind == "C" else 90.0

    def matrices(self, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """``(|G|, 3, 3)`` rotation matrices on ``(x, y, z)``, the identity first."""
        out = []
        flips = (False,) if self.kind == "C" else (False, True)
        for flip in flips:
            for k in range(self.n):
                a = 2.0 * math.pi * k / self.n
                c, s = math.cos(a), math.sin(a)
                rz = torch.tensor(
                    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64
                )
                if flip:
                    rz = rz @ torch.diag(
                        torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64)
                    )
                out.append(rz)
        return torch.stack(out).to(dtype)

    def element_names(self) -> list[str]:
        """A label per element of :meth:`matrices` (e.g. ``"z 120"``, ``"2-fold 60"``).

        A two-fold's label is its axis' azimuth in the xy plane, degrees.
        """
        names = [f"z {360.0 * k / self.n:g}" for k in range(self.n)]
        if self.kind == "D":
            names += [f"2-fold {180.0 * k / self.n:g}" for k in range(self.n)]
        return names

    def in_unit(
        self,
        phi_deg: np.ndarray | torch.Tensor,
        theta_deg: np.ndarray | torch.Tensor,
        tol_deg: float = _TOL_DEG,
    ) -> np.ndarray:
        """Whether view directions ``(phi, theta)`` (degrees) lie in the unit."""
        phi = np.asarray(_numpy(phi_deg), dtype=np.float64) % 360.0
        theta = np.asarray(_numpy(theta_deg), dtype=np.float64)
        phi = np.where(phi > 360.0 - tol_deg, phi - 360.0, phi)
        keep: np.ndarray = (phi >= -tol_deg) & (phi < self.phi_max - tol_deg)
        if self.kind == "D":
            equator = np.abs(theta - 90.0) <= tol_deg
            keep &= (theta < 90.0 - tol_deg) | (
                equator & (phi <= self.phi_max / 2.0 + tol_deg)
            )
        return keep


def _numpy(values: Any) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().numpy()
    return np.asarray(values)


def _pixel_angles(nside: int) -> tuple[np.ndarray, np.ndarray]:
    """``(phi_deg, theta_deg)`` float64 of every NESTED pixel centre at ``nside``."""
    theta, phi = hp.pix2ang(int(nside), np.arange(12 * int(nside) ** 2), nest=True)
    return np.degrees(phi), np.degrees(theta)


def asymmetric_unit(nside: int, symmetry: str | PointGroup | None) -> np.ndarray:
    """Sorted NESTED ids of the HEALPix pixels at ``nside`` in the group's unit.

    Every pixel whose centre lies in the unit (:meth:`PointGroup.in_unit`); all
    ``12 nside^2`` for C1.
    """
    group = PointGroup.parse(symmetry)
    phi, theta = _pixel_angles(nside)
    if group.is_trivial:
        return np.arange(phi.size, dtype=np.int64)
    ids: np.ndarray = np.nonzero(group.in_unit(phi, theta))[0].astype(np.int64)
    return ids


def _unit_vectors(phi_deg: np.ndarray, theta_deg: np.ndarray) -> np.ndarray:
    phi, theta = np.radians(phi_deg), np.radians(theta_deg)
    return np.stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], -1
    )


def pixel_mates(
    nside: int, present: np.ndarray, symmetry: str | PointGroup | None
) -> np.ndarray:
    """Each pixel's symmetry mate among ``present`` pixels (``-1`` = none).

    For every NESTED pixel at ``nside``: itself when it is in ``present``; otherwise,
    for a non-trivial group, the present pixel whose centre is nearest to any of its
    centre's symmetry images (exact when the grid is invariant under the group);
    ``-1`` for C1.

    Returns
    -------
    numpy.ndarray
        ``(12 nside^2,)`` int64 pixel ids.
    """
    group = PointGroup.parse(symmetry)
    npix = 12 * int(nside) ** 2
    present = np.unique(np.asarray(present, dtype=np.int64))
    mates = np.full(npix, -1, dtype=np.int64)
    mates[present] = present
    if group.is_trivial or present.size == 0:
        return mates
    missing = np.nonzero(mates < 0)[0]
    phi, theta = _pixel_angles(nside)
    vec = _unit_vectors(phi, theta)
    tree = cKDTree(vec[present])
    best = np.full(missing.size, np.inf)
    owner = np.zeros(missing.size, dtype=np.int64)
    for g in group.matrices().numpy()[1:]:
        dist, idx = tree.query(vec[missing] @ g.T)
        better = dist < best
        best[better] = dist[better]
        owner[better] = idx[better]
    mates[missing] = present[owner]
    return mates


def canonical_orientations(
    phi_deg: np.ndarray | torch.Tensor,
    theta_deg: np.ndarray | torch.Tensor,
    psi_deg: np.ndarray | torch.Tensor,
    symmetry: str | PointGroup | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each ZYZ ``(phi, theta, psi)``'s symmetry-equivalent orientation in the unit.

    For each orientation ``R`` the element ``g`` that puts ``g R``'s view direction in
    the unit (the first, on the unit's edges), and ``g R``'s Euler angles: ``phi`` in
    ``[0, 360 / n)``, ``psi`` in ``[0, 360)``, degrees, float64.
    """
    group = PointGroup.parse(symmetry)
    phi = np.asarray(_numpy(phi_deg), dtype=np.float64).reshape(-1)
    theta = np.asarray(_numpy(theta_deg), dtype=np.float64).reshape(-1)
    psi = np.asarray(_numpy(psi_deg), dtype=np.float64).reshape(-1)
    if not phi.shape == theta.shape == psi.shape:
        raise ValueError("phi, theta and psi must have the same size")
    angles = torch.from_numpy(np.stack([phi, theta, psi], -1))
    rot = roma.euler_to_rotmat("ZYZ", angles, degrees=True)  # (N, 3, 3)
    cand = group.matrices()[None] @ rot[:, None]  # (N, G, 3, 3)
    view = cand[..., :, 2].numpy()  # g R e_z
    v_theta = np.degrees(np.arccos(np.clip(view[..., 2], -1.0, 1.0)))
    v_phi = np.degrees(np.arctan2(view[..., 1], view[..., 0])) % 360.0
    v_phi = np.where(v_phi > 360.0 - 1e-9, 0.0, v_phi)
    # distance outside the unit (0 inside): the first element at the minimum
    outside = np.maximum(0.0, v_phi - (group.phi_max - _TOL_DEG))
    outside = outside + np.maximum(0.0, v_theta - group.theta_max)
    if group.kind == "D":
        equator = np.abs(v_theta - 90.0) <= _TOL_DEG
        outside = outside + np.where(
            equator, np.maximum(0.0, v_phi - group.phi_max / 2.0), 0.0
        )
    choice = np.argmin(outside, axis=1)
    chosen = cand[torch.arange(cand.shape[0]), torch.from_numpy(choice)]
    euler = roma.rotmat_to_euler("ZYZ", chosen, degrees=True).numpy()
    rows = np.arange(phi.size)
    out_theta = v_theta[rows, choice]
    out_phi = v_phi[rows, choice]
    # roma's psi; recomputed with the view's phi so that phi + psi is kept at poles
    out_psi = (euler[:, 2] + (euler[:, 0] - out_phi)) % 360.0
    degenerate = np.abs(np.sin(np.radians(out_theta))) < 1e-9
    out_psi = np.where(degenerate, out_psi, euler[:, 2] % 360.0)
    return out_phi, out_theta, out_psi


def mate_orientations(
    phi_deg: np.ndarray | torch.Tensor,
    theta_deg: np.ndarray | torch.Tensor,
    psi_deg: np.ndarray | torch.Tensor,
    symmetry: str | PointGroup | None,
) -> np.ndarray:
    """ZYZ Euler angles of every symmetry mate ``g R`` of each orientation ``R``.

    For an exactly symmetric template every mate projects the same; a template that
    is only approximately symmetric (an atomic model's non-crystallographic axes, a
    flexible domain) scores each mate differently, and a search of the asymmetric
    unit scores only one of them. Mate ``j`` is ``g_j R`` with ``g_j`` the
    ``j``-th of :meth:`PointGroup.matrices` (``j = 0`` the identity, ``R`` itself).

    Returns
    -------
    numpy.ndarray
        ``(N, |G|, 3)`` float64 ``(phi, theta, psi)``, degrees (roma's ranges); mate
        0 is the input orientation.
    """
    group = PointGroup.parse(symmetry)
    phi = np.asarray(_numpy(phi_deg), dtype=np.float64).reshape(-1)
    theta = np.asarray(_numpy(theta_deg), dtype=np.float64).reshape(-1)
    psi = np.asarray(_numpy(psi_deg), dtype=np.float64).reshape(-1)
    if not phi.shape == theta.shape == psi.shape:
        raise ValueError("phi, theta and psi must have the same size")
    angles = torch.from_numpy(np.stack([phi, theta, psi], -1))
    rot = roma.euler_to_rotmat("ZYZ", angles, degrees=True)  # (N, 3, 3)
    mates = group.matrices()[None] @ rot[:, None]  # (N, G, 3, 3): g R
    out = roma.rotmat_to_euler("ZYZ", mates, degrees=True).numpy()
    out[:, 0] = np.stack([phi, theta, psi], -1)  # the identity exactly as given
    return out


# --------------------------------------------------------------------------- #
# Is the template symmetric about the convention's axes?
# --------------------------------------------------------------------------- #


def _downsample(volume: torch.Tensor, size: int) -> torch.Tensor:
    """Fourier-crop a cubic ``(d, d, d)`` volume to ``(size,) * 3`` (centre kept)."""
    d = int(volume.shape[-1])
    if size >= d:
        return volume
    spec = torch.fft.rfftn(volume, dim=(-3, -2, -1))
    half = size // 2
    keep = torch.cat([torch.arange(half), torch.arange(d - half, d)]).to(volume.device)
    spec = spec.index_select(0, keep).index_select(1, keep)[:, :, : half + 1]
    out: torch.Tensor = torch.fft.irfftn(spec, s=(size,) * 3, dim=(-3, -2, -1))
    return out * (size / d) ** 3


def _grid(size: int, device: torch.device) -> torch.Tensor:
    """``(size^3, 3)`` float64 voxel positions ``(x, y, z)`` about the centre."""
    c = size // 2
    ax = torch.arange(size, device=device, dtype=torch.float64) - c
    z, y, x = torch.meshgrid(ax, ax, ax, indexing="ij")
    return torch.stack([x, y, z], -1).reshape(-1, 3)


def _rotated(volume: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """``V(g x)`` on the same grid (trilinear; rotation about the box centre)."""
    size = int(volume.shape[-1])
    pos = _grid(size, volume.device) @ rotation.to(volume.device, torch.float64).T
    c = size // 2
    norm = ((pos + c) * 2.0 / (size - 1) - 1.0).to(volume.dtype)
    grid = norm.reshape(1, size, size, size, 3)
    out = torch.nn.functional.grid_sample(
        volume[None, None], grid, mode="bilinear", align_corners=True
    )
    return out[0, 0]


def _sphere(size: int, device: torch.device) -> torch.Tensor:
    r = _grid(size, device).norm(dim=-1).reshape(size, size, size)
    inside: torch.Tensor = r <= (size // 2 - 1)
    return inside


def _corr(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> float:
    a, b = a[mask], b[mask]
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-30))


def _prepare(
    volume: torch.Tensor | np.ndarray, size: int, device: torch.device | str
) -> torch.Tensor:
    vol = torch.from_numpy(np.array(volume, dtype=np.float32)).to(device)
    if vol.dim() != 3 or len(set(vol.shape)) != 1:
        raise ValueError(f"volume must be cubic, got {tuple(vol.shape)}")
    size = min(int(size), int(vol.shape[-1]))
    return _downsample(vol, size - size % 2)


def symmetry_correlations(
    volume: torch.Tensor | np.ndarray,
    symmetry: str | PointGroup | None,
    *,
    size: int = 96,
    rotation: torch.Tensor | np.ndarray | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Correlation of the volume with each of its symmetry-rotated copies.

    Each non-identity element ``g`` of the group (axes in the convention's frame):
    the Pearson correlation of ``V(x)`` and ``V(g x)`` inside the box's inscribed
    sphere, on the volume Fourier-cropped to ``size`` voxels a side. A volume
    symmetric about the convention's axes gives ~1 for every element (at least
    :data:`MIN_SYMMETRY_CORRELATION`).

    Parameters
    ----------
    volume : torch.Tensor or numpy.ndarray
        ``(d, d, d)`` template volume, ``(z, y, x)``.
    symmetry : str or PointGroup
        The group (``"C2"``, ``"D3"``, ...).
    size : int
        Side of the cropped volume. Default 96.
    rotation : torch.Tensor or numpy.ndarray, optional
        ``(3, 3)`` ``Q``: check ``V(Q x)`` instead (a frame from
        :func:`find_symmetry_frame`).
    device : torch.device or str
        Where the volume is cropped and resampled.

    Returns
    -------
    dict
        Element label (:meth:`PointGroup.element_names`) to correlation.
    """
    group = PointGroup.parse(symmetry)
    vol = _prepare(volume, size, device)
    if rotation is not None:
        vol = _rotated(vol, torch.as_tensor(np.asarray(rotation), dtype=torch.float64))
    mask = _sphere(int(vol.shape[-1]), vol.device)
    names = group.element_names()
    return {
        name: _corr(vol, _rotated(vol, g), mask)
        for name, g in zip(names[1:], group.matrices()[1:], strict=True)
    }


def symmetrise_volume(
    volume: torch.Tensor | np.ndarray,
    symmetry: str | PointGroup | None,
    *,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """The volume averaged over its group: ``mean_g V(g x)``, about the box centre.

    The group acts about the convention's axes, so the volume must already be in its
    symmetry frame (:func:`find_symmetry_frame`). Elements that map the grid onto
    itself (every two-fold and four-fold about z, x or y) are exact; others (C3, D3,
    ...) are resampled trilinearly. Voxels mapped from outside the box read zero.

    Returns
    -------
    numpy.ndarray
        ``(d, d, d)`` float32.
    """
    group = PointGroup.parse(symmetry)
    vol = torch.from_numpy(np.array(volume, dtype=np.float64)).to(device)
    if vol.dim() != 3 or len(set(vol.shape)) != 1:
        raise ValueError(f"volume must be cubic, got {tuple(vol.shape)}")
    identity = torch.eye(3, dtype=torch.float64)
    total = torch.zeros_like(vol)
    for g in group.matrices():
        total += vol if torch.equal(g, identity) else _rotated(vol, g)
    out: np.ndarray = (total / group.order).cpu().numpy().astype(np.float32)
    return out


def turned_volume(
    volume: torch.Tensor | np.ndarray,
    rotation: torch.Tensor | np.ndarray,
    *,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """``V_g(y) = V(g y)`` about the box centre, ``g`` a ``(3, 3)`` rotation on xyz.

    Projected at ``R``, ``V_g`` gives the volume's projection at ``g R`` (the
    ``"template"`` mate mode, :data:`MATE_MODES`). Exact for rotations that permute
    the grid (two- and four-folds about the axes); trilinear otherwise; voxels mapped
    from outside the box read zero.

    Returns
    -------
    numpy.ndarray
        ``(d, d, d)`` float32.
    """
    vol = torch.from_numpy(np.array(volume, dtype=np.float64)).to(device)
    if vol.dim() != 3 or len(set(vol.shape)) != 1:
        raise ValueError(f"volume must be cubic, got {tuple(vol.shape)}")
    g = torch.as_tensor(np.asarray(rotation), dtype=torch.float64)
    if torch.equal(g, torch.eye(3, dtype=torch.float64)):
        return vol.cpu().numpy().astype(np.float32)
    out: np.ndarray = _rotated(vol, g).cpu().numpy().astype(np.float32)
    return out


def mate_mode(value: str | bool | None) -> str:
    """A :data:`MATE_MODES` name; ``True`` means ``"pose"``, ``False`` ``"none"``."""
    if value is None or value is False:
        return "none"
    if value is True:
        return "pose"
    name = str(value).strip().lower()
    if name not in MATE_MODES:
        raise ValueError(
            f"mates must be one of {MATE_MODES} (or a bool), got {value!r}"
        )
    return name


def _axis_rotation(axis: np.ndarray, angle: float) -> torch.Tensor:
    vec = torch.as_tensor(np.asarray(axis, np.float64) * angle)
    out: torch.Tensor = roma.rotvec_to_rotmat(vec)
    return out


def _perpendicular(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors completing ``axis`` to a right-handed frame."""
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = helper - axis * (helper @ axis)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(axis, e1)


@dataclass(frozen=True)
class SymmetryFrame:
    """Where a template's symmetry axes are (:func:`find_symmetry_frame`).

    ``rotation`` is ``Q`` with the n-fold axis ``Q e_z`` and (Dn) a two-fold ``Q e_x``,
    so ``V(Q x)`` (:func:`align_volume`) is symmetric in the convention's frame; the
    atomic model's coordinates map to that frame by ``Q^T`` (about the centre the
    volume was simulated on).
    """

    symmetry: str
    rotation: np.ndarray
    correlations: dict[str, float]

    @property
    def n_fold_axis(self) -> np.ndarray:
        """``(x, y, z)`` of the n-fold axis in the volume's frame."""
        return np.asarray(self.rotation[:, 2])

    @property
    def tilt_deg(self) -> float:
        """Angle between the n-fold axis and z, degrees."""
        return float(np.degrees(np.arccos(np.clip(abs(self.rotation[2, 2]), 0, 1))))

    def as_dict(self) -> dict[str, Any]:
        """JSON record."""
        euler = roma.rotmat_to_euler(
            "ZYZ", torch.as_tensor(self.rotation), degrees=True
        ).tolist()
        return {
            "symmetry": self.symmetry,
            "rotation": np.asarray(self.rotation).tolist(),
            "rotation_zyz_deg": euler,
            "n_fold_axis": self.n_fold_axis.tolist(),
            "n_fold_tilt_deg": self.tilt_deg,
            "correlations": self.correlations,
        }


def find_symmetry_frame(
    volume: torch.Tensor | np.ndarray,
    symmetry: str | PointGroup | None,
    *,
    size: int = 64,
    device: torch.device | str = "cpu",
) -> SymmetryFrame:
    """Find the rotation that puts a template's symmetry axes on z (and x).

    The n-fold axis starts from each principal axis of the volume's positive density
    and is refined to the largest mean correlation with the n-fold-rotated copies
    (Nelder-Mead over the axis direction). For Dn the two-fold is the best direction
    perpendicular to it (a 1-degree scan, then refined). On the volume Fourier-cropped
    to ``size`` voxels a side; the axes go through the box centre.

    Returns
    -------
    SymmetryFrame
        The rotation ``Q`` and the per-element correlations of ``V(Q x)``.
    """
    group = PointGroup.parse(symmetry)
    if group.is_trivial:
        return SymmetryFrame(group.name, np.eye(3), {})
    vol = _prepare(volume, size, device)
    side = int(vol.shape[-1])
    mask = _sphere(side, vol.device)

    def corr_with(rot: torch.Tensor) -> float:
        return _corr(vol, _rotated(vol, rot), mask)

    # principal axes of the positive density about the box centre
    pos = _grid(side, vol.device)
    w = (vol.clamp_min(0.0) * mask).reshape(-1).to(torch.float64)
    second = (pos * w[:, None]).T @ pos / w.sum()
    _, axes = torch.linalg.eigh(second)
    starts = [axes[:, i].cpu().numpy() for i in range(3)]

    def direction(base: np.ndarray, params: np.ndarray) -> np.ndarray:
        e1, e2 = _perpendicular(base)
        v = base + params[0] * e1 + params[1] * e2
        return np.asarray(v / np.linalg.norm(v))

    # the principal axis' order (D1: its lone two-fold, which goes on x)
    order = group.n if group.n > 1 else 2

    def n_fold_score(axis: np.ndarray) -> float:
        return float(
            np.mean(
                [
                    corr_with(_axis_rotation(axis, 2.0 * math.pi * k / order))
                    for k in range(1, order)
                ]
            )
        )

    best_axis, best_score = starts[2], -np.inf
    for start in starts:
        fit = minimize(
            lambda p, s=start: -n_fold_score(direction(s, p)),
            np.zeros(2),
            method="Nelder-Mead",
            options={"initial_simplex": [[0, 0], [0.05, 0], [0, 0.05]], "xatol": 1e-4},
        )
        if -fit.fun > best_score:
            best_score, best_axis = -fit.fun, direction(start, fit.x)
    axis = np.asarray(best_axis)

    e1, e2 = _perpendicular(axis)
    if group.kind == "D" and group.n == 1:
        # the two-fold on x, z the direction perpendicular to it closest to z
        x_axis = axis
        axis = np.array([0.0, 0.0, 1.0]) - x_axis * x_axis[2]
        if np.linalg.norm(axis) < 1e-6:
            axis = _perpendicular(x_axis)[0]
        axis = axis / np.linalg.norm(axis)
    elif group.kind == "D":

        def two_fold(beta: float) -> float:
            b = math.cos(beta) * e1 + math.sin(beta) * e2
            return corr_with(_axis_rotation(b, math.pi))

        span = math.pi / group.n
        betas = np.arange(0.0, span, math.radians(1.0))
        scores = [two_fold(b) for b in betas]
        b0 = float(betas[int(np.argmax(scores))])
        fit = minimize_scalar(
            lambda b: -two_fold(b),
            bounds=(b0 - math.radians(1.0), b0 + math.radians(1.0)),
            method="bounded",
        )
        beta = float(fit.x)
        x_axis = math.cos(beta) * e1 + math.sin(beta) * e2
    else:
        # Cn: x is free; take the frame closest to the identity
        x_axis = np.array([1.0, 0.0, 0.0]) - axis * axis[0]
        if np.linalg.norm(x_axis) < 1e-6:
            x_axis = e1
        x_axis /= np.linalg.norm(x_axis)
    if axis[2] < 0:  # the n-fold axis' sign is free: keep z up
        axis = -axis
        if group.kind == "C":
            x_axis = x_axis - axis * (x_axis @ axis)
            x_axis /= np.linalg.norm(x_axis)
        else:
            x_axis = -x_axis  # stays a two-fold; keeps the frame right-handed
    q = np.stack([x_axis, np.cross(axis, x_axis), axis], axis=1)
    correlations = symmetry_correlations(
        volume, group, size=size, rotation=q, device=device
    )
    return SymmetryFrame(group.name, q, correlations)


def align_volume(
    volume: torch.Tensor | np.ndarray,
    rotation: torch.Tensor | np.ndarray,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """``V(Q x)`` at full size (trilinear), e.g. a template on its symmetry frame.

    Resampling blurs the volume slightly; re-simulating the model rotated by ``Q^T``
    is better for a production template.
    """
    vol = torch.from_numpy(np.array(volume, dtype=np.float32)).to(device)
    q = torch.as_tensor(np.asarray(rotation), dtype=torch.float64)
    out: np.ndarray = _rotated(vol, q).cpu().numpy()
    return out
