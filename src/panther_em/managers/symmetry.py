"""Program ``symmetry``: check a template's symmetry axes (and align them).

A symmetric search (``decompose``'s ``symmetry``) samples only the asymmetric unit of
the point group with its n-fold axis along z and (Dn) a two-fold along x
(:mod:`panther_em.symmetry`). A template simulated from an atomic model is
symmetric about those axes only if the model was placed so; a model in its deposited
frame usually is not, and its symmetric search would miss orientations.

This program correlates the volume with each of its symmetry-rotated copies, finds
the rotation ``Q`` that puts its axes on z / x
(:func:`~panther_em.symmetry.find_symmetry_frame`), and writes a JSON report:
``symmetric`` (every correlation at least ``min_correlation``), the correlations
before and after alignment, and ``Q`` (as a matrix and ZYZ Euler angles). Then either

* rotate the atomic model's coordinates by ``Q^T`` about the volume centre and
  simulate the template again (the best template), or
* use ``aligned_output``: the volume resampled as ``V(Q x)`` (trilinear, slightly
  blurred).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import mrcfile
import numpy as np
from pydantic import Field, field_validator

from panther_em.managers._common import ProgramConfig, read_volume
from panther_em.symmetry import (
    MIN_SYMMETRY_CORRELATION,
    PointGroup,
    align_volume,
    find_symmetry_frame,
    symmetry_correlations,
)


class SymmetryConfig(ProgramConfig):
    """Configuration of :func:`run`.

    Parameters
    ----------
    volume : Path
        The cubic template volume (MRC).
    symmetry : str
        Its point group, ``"Cn"`` or ``"Dn"``.
    output : Path
        The JSON report.
    aligned_output : Path, optional
        Also write the volume resampled onto its symmetry frame (MRC, same voxel
        size); only when it is not already symmetric about z / x.
    min_correlation : float
        Correlation each symmetry-rotated copy must reach. Default 0.9.
    size : int
        Side of the Fourier-cropped volume the correlations use. Default 96.
    device : str
        Compute device. Default ``"cpu"``.
    """

    program: ClassVar[str] = "symmetry"

    volume: Path
    symmetry: str
    output: Path
    aligned_output: Path | None = None
    min_correlation: float = Field(default=MIN_SYMMETRY_CORRELATION, gt=0.0, le=1.0)
    size: int = Field(default=96, ge=16)
    device: str = "cpu"

    @field_validator("symmetry")
    @classmethod
    def _symmetry(cls, value: str) -> str:
        return PointGroup.parse(value).name


def run(config: SymmetryConfig) -> dict[str, Any]:
    """Check the volume's symmetry; write and return the report."""
    group = PointGroup.parse(config.symmetry)
    volume = read_volume(config.volume)
    before = symmetry_correlations(
        volume, group, size=config.size, device=config.device
    )
    symmetric = bool(not before or min(before.values()) >= config.min_correlation)
    report: dict[str, Any] = {
        "volume": str(config.volume),
        "symmetry": group.name,
        "min_correlation": config.min_correlation,
        "correlations": before,
        "symmetric": symmetric,
    }
    if not symmetric:
        frame = find_symmetry_frame(volume, group, device=config.device)
        after = symmetry_correlations(
            volume,
            group,
            size=config.size,
            rotation=frame.rotation,
            device=config.device,
        )
        report["frame"] = frame.as_dict()
        report["aligned_correlations"] = after
        report["aligned_symmetric"] = bool(
            min(after.values()) >= config.min_correlation
        )
        if config.aligned_output is not None:
            aligned = align_volume(volume, frame.rotation, device=config.device)
            with mrcfile.open(str(config.volume), header_only=True) as src:
                voxel = src.voxel_size.copy()
            config.aligned_output.parent.mkdir(parents=True, exist_ok=True)
            with mrcfile.new(str(config.aligned_output), overwrite=True) as dst:
                dst.set_data(np.asarray(aligned, dtype=np.float32))
                dst.voxel_size = voxel
            report["aligned_output"] = str(config.aligned_output)
    report["config"] = config.model_dump(mode="json")
    config.output.parent.mkdir(parents=True, exist_ok=True)
    config.output.write_text(json.dumps(report, indent=1))
    shown = ", ".join(f"{k} {v:.3f}" for k, v in before.items())
    print(f"{group.name}: {'symmetric' if symmetric else 'NOT symmetric'} ({shown})")
    if not symmetric:
        print(
            f"axes found {report['frame']['n_fold_tilt_deg']:.1f} deg from z; aligned: "
            + ", ".join(
                f"{k} {v:.3f}" for k, v in report["aligned_correlations"].items()
            )
        )
    return report
