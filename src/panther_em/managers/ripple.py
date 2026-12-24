"""RIPPLE interface: the files its frame alignment writes for a search.

The programs exchange plain files and do not import each other. Another program that
writes the same layout (a particle subtraction, say) works as well.

* :func:`plane_files` reads a ``<name>_planes.csv``: one sum of the movie per defocus
  plane, each corrected for the motion at that plane's depth. Columns: ``file`` (an MRC
  next to the table), ``defocus`` (absolute, Angstroms), ``defocus_offset`` and
  ``largest_displacement``; the last two are not read.
* :func:`frame_groups` reads a sum split into groups of frames (an MRC stack) and the
  ``<name>_groups.csv`` next to it: ``exposure_start``, ``exposure_end`` and ``weight``
  (the group's share of the sum). The groups add up to the sum.
* :func:`displacement` reads a ``<movie>_depth_motion.json``: where a particle at each
  depth is in each group.
* :func:`template_scale` reads a ``template_scale.json``: the particles' size against
  the template's, in each group.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import mrcfile
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

DEFOCUS_TOLERANCE = 1.0
"""Angstroms between a searched plane and the image made for it (RIPPLE's own planes
are at least this far apart)."""


def stack_shape(path: Path) -> tuple[int, int, int]:
    """``(n, H, W)`` of an MRC file, from its header."""
    with mrcfile.open(path, header_only=True, permissive=True) as mrc:
        nz, ny, nx = (int(mrc.header[k]) for k in ("nz", "ny", "nx"))
    return nz, ny, nx


def image_shape(path: Path) -> tuple[int, int]:
    """``(H, W)`` of a 2-D MRC image, from its header."""
    nz, ny, nx = stack_shape(path)
    if nz != 1:
        raise ValueError(f"'{path}' is not a 2-D image: {nz} sections")
    return ny, nx


def plane_files(
    table: Path, defocus: Sequence[float], shape: tuple[int, int]
) -> list[Path]:
    """The image of each searched plane, in order; raises unless every one fits.

    Parameters
    ----------
    table : Path
        The ``<name>_planes.csv``.
    defocus : sequence of float
        Absolute defocus of each searched plane, Angstroms. The table may hold more.
    shape : tuple[int, int]
        ``(H, W)`` of the micrograph, which every image must have.
    """
    rows = pd.read_csv(table, dtype={"file": str})
    missing = {"file", "defocus"} - set(rows.columns)
    if missing:
        raise ValueError(f"'{table}' has no column {sorted(missing)}")
    found = rows["defocus"].to_numpy(dtype=float)
    if not np.isfinite(found).all() or not len(found):
        raise ValueError(f"'{table}' must give the defocus of every image")
    files = []
    for value in defocus:
        near = np.flatnonzero(np.abs(found - value) <= DEFOCUS_TOLERANCE)
        if len(near) != 1:
            problem = "no image" if not len(near) else f"{len(near)} images"
            raise ValueError(
                f"'{table}' has {problem} for the plane at defocus {value:.1f} A; it "
                f"holds {', '.join(f'{v:.1f}' for v in found)}. Make the plane images "
                "with the search's defocus and defocus_offsets"
            )
        path = table.parent / rows["file"].iloc[int(near[0])]
        if not path.is_file():
            raise FileNotFoundError(f"'{path}', listed in '{table}', does not exist")
        if image_shape(path) != shape:
            raise ValueError(
                f"'{path}' is {image_shape(path)}, the micrograph {shape}: a plane "
                "image must be a sum of the same movie at the same size"
            )
        files.append(path)
    return files


# --------------------------------------------------------------------------- #
# Frame groups
# --------------------------------------------------------------------------- #

EXPOSURE_SLACK = 0.05
"""Fraction of a fitted exposure range that a group may lie outside of it."""


@dataclass(frozen=True, eq=False)
class FrameGroups:
    """A movie's sum in groups of frames.

    Parameters
    ----------
    path : Path
        MRC stack, one image per group.
    start, end : np.ndarray
        ``(g,)`` exposure at the start and the end of each group, e-/A^2.
    weight : np.ndarray
        ``(g,)`` each group's share of the sum, summing to 1.
    """

    path: Path
    start: np.ndarray
    end: np.ndarray
    weight: np.ndarray

    @property
    def exposure(self) -> np.ndarray:
        """``(g,)`` mid exposure of each group."""
        return np.asarray((self.start + self.end) / 2)


def frame_groups(path: Path, shape: tuple[int, int]) -> FrameGroups:
    """The group sums at ``path`` and their table; raises unless they fit ``shape``."""
    table = path.with_name(f"{path.stem}_groups.csv")
    rows = pd.read_csv(table)
    columns = ("exposure_start", "exposure_end", "weight")
    missing = set(columns) - set(rows.columns)
    if missing:
        raise ValueError(f"'{table}' has no column {sorted(missing)}")
    start, end, weight = (rows[c].to_numpy(dtype=float) for c in columns)
    if not np.isfinite([start, end, weight]).all() or not len(rows):
        raise ValueError(f"'{table}' must give every group's exposure and weight")
    if (weight < 0).any() or not weight.sum() > 0:
        raise ValueError(f"'{table}': the weights must be shares of the sum")
    if stack_shape(path) != (len(rows), *shape):
        raise ValueError(
            f"'{path}' is {stack_shape(path)}, expected {(len(rows), *shape)}: one "
            f"image per row of '{table.name}', at the micrograph's size"
        )
    return FrameGroups(path, start, end, weight / weight.sum())


def _read_json(path: Path, kind: str) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != kind:
        raise ValueError(f"'{path}' is not a {kind} file")
    if data["version"] > 1:
        raise ValueError(f"'{path}' has version {data['version']}; this reads 1")
    return data


def _check_range(
    path: Path, first: float, last: float, start: float, end: float
) -> None:
    slack = EXPOSURE_SLACK * (last - first)
    if start < first - slack or end > last + slack:
        raise ValueError(
            f"the frame groups' exposure, {start:g} to {end:g} e-/A^2, is outside "
            f"that of '{path}', {first:g} to {last:g}"
        )


def displacement(
    path: Path, defocus: Sequence[float], groups: FrameGroups
) -> np.ndarray:
    """``(D, g, 2)`` displacement (y, x) of a particle at each defocus, in Angstroms.

    A particle at ``p`` in the sum is at ``p + displacement`` in the group:
    ``shift + gradient * (defocus - reference_defocus)``, natural cubic splines of the
    exposure (linear outside their knots), centered so that no depth moves as a whole
    under the groups' weights.
    """
    data = _read_json(path, "ripple_depth_motion")
    _check_range(
        path,
        float(data["exposure_start"][0]),
        float(data["exposure_end"][-1]),
        float(groups.start.min()),
        float(groups.end.max()),
    )
    spline = data["spline"]
    knots = np.asarray(spline["exposure"], dtype=float)
    inside = np.clip(groups.exposure, knots[0], knots[-1])

    def curve(name: str) -> np.ndarray:
        values = np.stack([np.asarray(spline[f"{name}_{a}"], float) for a in "yx"], 1)
        f = CubicSpline(knots, values, bc_type="natural")
        beyond = (groups.exposure - inside)[:, None]
        return np.asarray(f(inside) + beyond * f(inside, 1))

    depth = np.asarray(defocus, dtype=float) - float(data["reference_defocus"])
    out = curve("shift")[None] + depth[:, None, None] * curve("gradient")[None]
    return np.asarray(out - np.einsum("g,dgc->dc", groups.weight, out)[:, None])


def template_scale(path: Path, groups: FrameGroups) -> np.ndarray:
    """``(g,)`` percent: ``intercept + slope * exposure`` at each group.

    A group shows a particle as the template's projection at ``(1 + percent / 100) r``:
    a positive scale is a smaller particle.
    """
    data = _read_json(path, "ripple_template_scale")
    first, last = (float(v) for v in data["exposure_range"])
    middle = groups.exposure
    _check_range(path, first, last, float(middle.min()), float(middle.max()))
    return np.asarray(float(data["intercept"]) + float(data["slope"]) * middle)
