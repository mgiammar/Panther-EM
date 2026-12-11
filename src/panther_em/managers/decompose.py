"""Program ``decompose``: the template volume's polar projection decomposition."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import Field, field_validator

from panther_em.coordinates import (
    CoordinateTransform,
    OffsetPolarTransform,
    SpiralPolarTransform,
    WarpConfig,
)
from panther_em.decomposition import DecompositionResult, PolarProjectionDecomposer
from panther_em.filters import WhiteningFilter
from panther_em.managers._common import Model, ProgramConfig, read_volume, save_output
from panther_em.orientations import healpix_orientations
from panther_em.symmetry import (
    MIN_SYMMETRY_CORRELATION,
    PointGroup,
    find_symmetry_frame,
    symmetry_correlations,
)

TRANSFORMS: dict[str, type[OffsetPolarTransform] | type[SpiralPolarTransform]] = {
    "offset": OffsetPolarTransform,
    "spiral": SpiralPolarTransform,
}


class PolarGrid(Model):
    """The polar grid the projections are decomposed on.

    Parameters
    ----------
    kind : {"spiral", "offset"}
        :class:`~panther_em.coordinates.SpiralPolarTransform` (default) or
        :class:`~panther_em.coordinates.OffsetPolarTransform`.
    num_angle, num_radius : int
        Grid size; ``num_radius`` defaults to the transform's own choice.
    options : dict
        Further keywords of the transform's ``from_image`` (e.g. a spiral's ``c``).
    """

    kind: Literal["offset", "spiral"] = "spiral"
    num_angle: int = Field(ge=2)
    num_radius: int | None = Field(default=None, ge=1)
    options: dict[str, Any] = Field(default_factory=dict)

    def build(self, box: tuple[int, int]) -> CoordinateTransform:
        """The transform on the ``box`` template grid."""
        return TRANSFORMS[self.kind].from_image(
            image_shape=box,
            num_angle=self.num_angle,
            num_radius=self.num_radius,
            **self.options,
        )


class DecomposeConfig(ProgramConfig):
    """Configuration of :func:`run`.

    Parameters
    ----------
    volume : Path
        The cubic template volume (MRC); its ``(d, d)`` is the template box.
    whitening : Path, optional
        The dataset's whitening filter; the projections are filtered by its
        ``W_avg * band`` (needed by the search). Unfiltered when omitted.
    output : Path
        The decomposition's HDF5 file.
    polar_grid : PolarGrid
        The polar grid.
    healpix_nside : int
        Orientations: the HEALPix pixel centers at this ``nside`` (``12 nside^2``),
        which a search's level and local stages need.
    symmetry : str
        The template's point group, ``"C1"`` (default), ``"Cn"`` or ``"Dn"``, in
        Leopard-EM's convention (:mod:`panther_em.symmetry`: n-fold axis along z,
        a two-fold along x). Only the group's asymmetric unit of the HEALPix pixels
        is decomposed (``|G|`` times fewer), and the search and its null use only
        those.
    min_symmetry_correlation : float
        Before decomposing a symmetric template, its correlation with each of its
        symmetry-rotated copies (:func:`~panther_em.symmetry.symmetry_correlations`)
        must reach this (default 0.9; 0 skips the check): a model whose axes are
        not on z / x must be rotated first (the error reports the rotation, see
        :func:`~panther_em.symmetry.find_symmetry_frame`).
    warp : dict
        :class:`~panther_em.coordinates.WarpConfig` fields; default its defaults.
    k_max, eig_max : int, optional
        Stored angular blocks and components (default all).
    normalize_projections : bool
        Normalize each projection to zero mean, unit variance. Default True.
    svd_method : {"dense", "low_rank"}
        Default ``"dense"``; ``"low_rank"`` is faster when ``eig_max`` is small.
    projection_batch_size, block_batch_size : int
        Projections and angular blocks per device batch.
    device : str
        Compute device. Default ``"cpu"``.
    """

    program: ClassVar[str] = "decompose"

    volume: Path
    whitening: Path | None = None
    output: Path
    polar_grid: PolarGrid
    healpix_nside: int = Field(ge=1)
    symmetry: str = "C1"
    min_symmetry_correlation: float = Field(default=MIN_SYMMETRY_CORRELATION, le=1.0)
    warp: dict[str, Any] = Field(default_factory=dict)
    k_max: int | None = Field(default=None, ge=1)
    eig_max: int | None = Field(default=None, ge=1)
    normalize_projections: bool = True
    svd_method: Literal["dense", "low_rank"] = "dense"
    projection_batch_size: int = Field(default=128, ge=1)
    block_batch_size: int = Field(default=8, ge=1)
    device: str = "cpu"

    @field_validator("symmetry")
    @classmethod
    def _symmetry(cls, value: str) -> str:
        return PointGroup.parse(value).name


def check_symmetry(
    volume: object,
    symmetry: str,
    minimum: float = MIN_SYMMETRY_CORRELATION,
    device: str = "cpu",
) -> dict[str, float]:
    """Raise unless the volume is symmetric about the convention's axes.

    Returns the per-element correlations (:func:`~panther_em.symmetry.
    symmetry_correlations`); when one is below ``minimum`` the error gives the
    rotation that would put the axes on z / x.
    """
    group = PointGroup.parse(symmetry)
    if group.is_trivial:
        return {}
    scores = symmetry_correlations(volume, group, device=device)  # type: ignore[arg-type]
    if min(scores.values()) >= minimum:
        return scores
    frame = find_symmetry_frame(volume, group, device=device)  # type: ignore[arg-type]
    record = frame.as_dict()
    shown = ", ".join(f"{k}: {v:.3f}" for k, v in scores.items())
    after = ", ".join(f"{k}: {v:.3f}" for k, v in frame.correlations.items())
    rotation = "; ".join(" ".join(f"{v:+.6f}" for v in row) for row in frame.rotation)
    raise ValueError(
        f"the volume is not {group.name}-symmetric about the search convention's "
        f"axes (n-fold along z{', a two-fold along x' if group.kind == 'D' else ''}): "
        f"correlations with its rotated copies {shown} (need >= {minimum}). Its "
        f"{group.name} axes were found {frame.tilt_deg:.1f} deg from there "
        f"(correlations once aligned: {after}). Rotate the atomic model by Q^T "
        f"about the volume centre and simulate it again, with Q = [{rotation}] "
        f"(ZYZ {record['rotation_zyz_deg']} deg); or resample the volume "
        "(`panther-em symmetry` with `aligned_output`); or search it as C1"
    )


def run(config: DecomposeConfig) -> DecompositionResult:
    """Decompose the volume and write the result to ``config.output``."""
    volume = read_volume(config.volume)
    box = (int(volume.shape[-2]), int(volume.shape[-1]))
    filters = None
    if config.whitening is not None:
        filters = WhiteningFilter.load(config.whitening).template_filter(box)[None]
    if config.min_symmetry_correlation > 0:
        check_symmetry(
            volume,
            config.symmetry,
            config.min_symmetry_correlation,
            config.device,
        )
    phi, theta = healpix_orientations(config.healpix_nside, config.symmetry)
    result = PolarProjectionDecomposer(
        volume,
        phi,
        theta,
        coordinate_transform=config.polar_grid.build(box),
        fourier_filters=filters,
        warp=WarpConfig(**config.warp),
        device=config.device,
    ).do_decomposition(
        k_max=config.k_max,
        eig_max=config.eig_max,
        projection_batch_size=config.projection_batch_size,
        block_batch_size=config.block_batch_size,
        normalize_projections=config.normalize_projections,
        svd_method=config.svd_method,
    )
    result.symmetry = config.symmetry
    save_output(result.save, config.output, config)
    return result
