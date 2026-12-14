"""Orientation grids: HEALPix out-of-plane orientations and uniform in-plane angles.

A template's out-of-plane orientations are HEALPix pixel centers in NESTED order
(:func:`healpix_orientations`), so that an orientation's index is its pixel id and a
coarser sampling level is a stride over the ids (:func:`healpix_level_ids`). The
in-plane angle ``psi`` is sampled uniformly (:func:`psi_degrees`).

* :func:`healpix_orientations` -- ``(phi, theta)`` of every pixel at ``nside`` (or of
  a point group's asymmetric unit, :mod:`panther_em.symmetry`).
* :func:`healpix_ipix` -- recognize arbitrary orientations as HEALPix pixel centers.
* :func:`healpix_level_ids` -- the orientations of a coarser sampling level.
* :func:`level_rows` -- the orientation standing for each pixel of a sampling level
  (through the symmetry for pixels outside an asymmetric unit).
* :func:`ring_neighborhoods` -- each pixel's neighbors out to a number of rings.
* :func:`psi_degrees` -- uniform in-plane angles.
"""

from __future__ import annotations

import healpy as hp
import numpy as np
import torch

# PEP 810: make this a `lazy import` once requires-python >= 3.15 (~0.4 s import).
from torch_so3.hierarchical_s2_grid import HierarchicalS2Grid

from panther_em.symmetry import PointGroup, asymmetric_unit, pixel_mates

__all__ = [
    "healpix_ipix",
    "healpix_level_ids",
    "healpix_orientations",
    "level_rows",
    "psi_degrees",
    "ring_neighborhoods",
]


def psi_degrees(n_psi: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Uniformly spaced in-plane angles in degrees, ``(n_psi,)`` float32."""
    return 360.0 * torch.arange(n_psi, device=device, dtype=torch.float32) / n_psi


def healpix_orientations(
    nside: int, symmetry: str | PointGroup | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """``(phi_deg, theta_deg)`` of the HEALPix pixels at ``nside``, NESTED order.

    Float32, in the argument order of ``PolarProjectionDecomposer``. Every pixel
    (orientation index == NESTED pixel id) by default; with a ``symmetry``
    (``"C2"``, ``"D3"``, ...), only the pixels of its asymmetric unit
    (:func:`~panther_em.symmetry.asymmetric_unit`), in ascending pixel id.
    """
    theta, phi = HierarchicalS2Grid(nside, 1).get_level_orientations(0)
    ids = asymmetric_unit(nside, symmetry)
    return phi[ids].astype(np.float32), theta[ids].astype(np.float32)


def _unit_vectors(theta_deg: np.ndarray, phi_deg: np.ndarray) -> np.ndarray:
    theta, phi = np.radians(theta_deg), np.radians(phi_deg)
    return np.stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], -1
    )


def _as_float64(values: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=np.float64).reshape(-1)


def healpix_ipix(
    phi_deg: np.ndarray | torch.Tensor,
    theta_deg: np.ndarray | torch.Tensor,
    *,
    tol_deg: float = 1e-3,
    max_nside: int = 4096,
) -> tuple[int, np.ndarray] | None:
    """``(nside, ipix)`` when the orientations are HEALPix pixel centers.

    The smallest ``nside`` whose NESTED pixel centers coincide with every orientation
    (within ``tol_deg``, all distinct) wins; ``None`` when there is none.

    Parameters
    ----------
    phi_deg, theta_deg : numpy.ndarray or torch.Tensor
        ``(O,)`` orientation angles in degrees.
    tol_deg : float
        Largest allowed angle between an orientation and its pixel center.
    max_nside : int
        Largest ``nside`` tried (powers of two from 1).
    """
    phi = _as_float64(phi_deg)
    theta = _as_float64(theta_deg)
    if phi.shape != theta.shape:
        raise ValueError(
            f"phi_deg and theta_deg differ in shape: {phi.shape} vs {theta.shape}"
        )
    vec = _unit_vectors(theta, phi)
    nside = 1
    while nside <= max_nside:
        grid = HierarchicalS2Grid(nside, 1)
        if grid.get_level(0).npix >= phi.size:
            ipix = grid.index_from_angle(theta, phi, level=0)
            if np.unique(ipix).size == ipix.size:
                t2, p2 = grid.angle_from_index(ipix, level=0)
                cos = np.clip((vec * _unit_vectors(t2, p2)).sum(-1), -1.0, 1.0)
                if np.degrees(np.arccos(cos)).max() <= tol_deg:
                    return nside, np.asarray(ipix, dtype=np.int64)
        nside *= 2
    return None


def _representatives(ipix: np.ndarray, level: int) -> tuple[np.ndarray, np.ndarray]:
    """``(cells, rows)``: the coarser pixels holding an orientation, and their rows.

    Each cell's row is its orientation with the smallest pixel id (its first NESTED
    child on a whole grid).
    """
    if level < 0:
        raise ValueError("level must be >= 0")
    ipix = np.asarray(ipix, dtype=np.int64)
    order = np.argsort(ipix, kind="stable")
    cells, first = np.unique(ipix[order] >> (2 * int(level)), return_index=True)
    return cells, order[first]


def healpix_level_ids(ipix: np.ndarray, level: int) -> torch.Tensor:
    """Orientation ids forming a sampling ``level`` HEALPix levels coarser.

    One orientation per coarser pixel that holds any: the one with the smallest
    pixel id (on a whole grid, the coarser pixel's first NESTED child). Sorted.
    """
    _, rows = _representatives(ipix, level)
    return torch.from_numpy(np.sort(rows).astype(np.int64))


def level_rows(
    nside: int,
    ipix: np.ndarray,
    level: int,
    symmetry: str | PointGroup | None = None,
) -> np.ndarray:
    """The orientation row standing for every pixel of a sampling level.

    Parameters
    ----------
    nside : int
        The template's HEALPix grid.
    ipix : numpy.ndarray
        Its orientations' NESTED pixel ids (:func:`healpix_ipix`).
    level : int
        Sampling level (``nside >> level`` pixels a side of a base pixel).
    symmetry : str or PointGroup, optional
        The template's point group. A level pixel without an orientation stands for
        its symmetry mate's (:func:`~panther_em.symmetry.pixel_mates`); without a
        symmetry it has none.

    Returns
    -------
    numpy.ndarray
        ``(12 (nside >> level)^2,)`` int64: the :func:`healpix_level_ids` row of each
        level pixel, or ``-1``.
    """
    nside_l = int(nside) >> int(level)
    if nside_l < 1 or nside_l << int(level) != int(nside):
        raise ValueError(f"level {level} is beyond the nside-{nside} grid")
    cells, rows = _representatives(ipix, level)
    out = np.full(12 * nside_l**2, -1, dtype=np.int64)
    out[cells] = rows
    mates = pixel_mates(nside_l, cells, symmetry)
    has = mates >= 0
    out[has] = out[mates[has]]
    return out


def unique_rows(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row sorted unique non-negative values of a 2-D array (``-1`` = absent).

    Parameters
    ----------
    values : numpy.ndarray
        ``(N, M)`` int64 array of values, where ``-1`` marks absent values.

    Returns
    -------
    table : numpy.ndarray
        ``(N, W)`` int64 array of each row's distinct values in ascending order, padded
        by repeating the first value.
    counts : numpy.ndarray
        ``(N,)`` int64 array of each row's distinct value count (0 = no value).
    """
    big = np.iinfo(np.int64).max
    s = np.sort(np.where(values < 0, big, values), axis=1)
    dup = np.zeros_like(s, dtype=bool)
    dup[:, 1:] = s[:, 1:] == s[:, :-1]
    s = np.sort(np.where(dup, big, s), axis=1)
    counts = (s != big).sum(axis=1)
    width = max(1, int(counts.max()))
    s = s[:, :width]
    first = np.where(counts > 0, s[:, 0], -1)
    return np.where(s == big, first[:, None], s), counts


def ring_neighborhoods(nside: int, rings: int) -> np.ndarray:
    """Every NESTED pixel's neighbors out to ``rings`` rings at ``nside``.

    Returns
    -------
    numpy.ndarray
        ``(12 nside^2, W)`` int64 pixel ids of each pixel's neighborhood (itself
        included) in ascending order, padded by repeating the first id.
    """
    if rings < 0:
        raise ValueError("rings must be >= 0")
    npix = 12 * int(nside) ** 2
    ring = np.arange(npix, dtype=np.int64)[:, None]
    for _ in range(int(rings)):
        # healpy spells it this way
        nb = hp.get_all_neighbours(int(nside), ring.reshape(-1), nest=True)
        nb = np.asarray(nb, dtype=np.int64).T.reshape(npix, -1)
        ring, _ = unique_rows(np.concatenate([ring, nb], axis=1))
    return ring
