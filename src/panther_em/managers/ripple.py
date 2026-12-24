"""RIPPLE interface: the files its frame alignment writes for a search.

The programs exchange plain files and do not import each other. Another program that
writes the same layout (a particle subtraction, say) works as well.

* :func:`plane_files` reads a ``<name>_planes.csv``: one sum of the movie per defocus
  plane, each corrected for the motion at that plane's depth. Columns: ``file`` (an MRC
  next to the table), ``defocus`` (absolute, Angstroms), ``defocus_offset`` and
  ``largest_displacement``; the last two are not read.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mrcfile
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

DEFOCUS_TOLERANCE = 1.0
"""Angstroms between a searched plane and the image made for it (RIPPLE's own planes
are at least this far apart)."""


def image_shape(path: Path) -> tuple[int, int]:
    """``(H, W)`` of a 2-D MRC image, from its header."""
    with mrcfile.open(path, header_only=True, permissive=True) as mrc:
        nz, ny, nx = (int(mrc.header[k]) for k in ("nz", "ny", "nx"))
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
