"""Program ``export``: search results to a Leopard-EM particle stack (HDF5).

One particle per accepted detection (:func:`~.leopard.pick_particles`: the z-score
maximum of each accepted or ambiguous region, ``peak_radius`` apart) goes into one
Leopard-EM ``ParticleStackHDF5`` that its template refinement reads directly. The
table holds no images and no statistic crops: Leopard-EM extracts the particles from
each row's ``micrograph_path`` and the statistic maps from its ``*_path`` columns,
the search result file (which the ``search`` program made a Leopard-EM
match-template result too).

The optics, the micrograph and the template volume come from the configs the result
files record. With a ``mag_matrix`` or ``odd_zernikes`` in the optics the result's
maps are in the search frame (:class:`~panther_em.filters.OpticsCorrection`), and
``frame`` says where Leopard-EM refines:

* ``search`` (default): on the corrected micrograph, which the export writes
  (``micrograph_dir``, one MRC per micrograph: the micrograph resampled into the
  search frame with the odd aberrations removed, as the search saw it before
  whitening). Positions are the search's own pixels, so the refinement's shift
  lattice is the search's and the statistic maps are read where they were measured.
  The optics carry no matrix and no odd terms (the CTF is real, which the GEMM
  refine needs); the defocus, astigmatism, Cs and even Zernikes are the search's CTF
  written without a transform
  (:meth:`~panther_em.filters.OpticsCorrection.search_frame_ctf`). Refined positions
  go back to the micrograph with :func:`~.leopard.detector_positions`.
* ``detector``: on the micrograph itself. Positions are mapped back to it and
  rounded, and the ``mag_matrix`` and ``odd_zernikes`` go into the optics columns
  for Leopard-EM's refinement (which applies the matrix to its CTF as well as to the
  projection). Rounding puts the refinement's lattice off the search's by each
  particle's fraction of a pixel, which costs noise peaks ~0.1 z after the
  refinement, and the statistic maps are read up to ``|A - I|`` x half the image
  from where they were measured.

With ``mates`` and a point-group search (``decompose``'s ``symmetry``), every
symmetry mate of each particle's pose is refined: the search scored one mate of each
pose, and refinement around one mate cannot reach the others. Two ways
(:data:`~panther_em.symmetry.MATE_MODES`):

* ``pose`` (or ``true``): each particle is written once per mate, at the pose
  ``g R`` (:func:`~.leopard.with_mates`), with a shared ``panther_peak_id`` (unique
  over the stack) and its ``panther_mate``; one refinement of the stack.
* ``template``: one row per particle at the search's pose ``R``, and the turned
  templates ``V_g(y) = V(g y)`` (:func:`~panther_em.symmetry.turned_volume`) written
  to ``template_dir`` (``<volume stem>_mate<j>.mrc``; mate 0 is the volume itself).
  The stack is refined once per template, the ``j``-th with mate ``j``'s. As
  refinement composes its offsets on the left, a symmetric template's mates then
  repeat the search mate's refinement exactly; at poses ``g R`` they sample the
  neighbourhood on turned grids.

The stack records the mode, the group and the templates (attribute
``panther_em_mates``). The ``mates`` program (:mod:`~.mates`) keeps each peak's best
refined mate; the null's ``refine: {mates: ...}`` models that maximum.

Both frames keep each particle's unrounded micrograph centre in
``panther_detector_pos_y_img`` / ``_x_img``. ``scaled_mip`` is
Panther-EM's z-score; ``mip`` and the correlation mean and standard deviation are
Panther-EM's divided by each micrograph's median correlation standard deviation,
which brings them near Leopard-EM's unit-noise scale (see
:mod:`~.leopard`), as its refinement's pose selection and ``refined_scaled_mip`` need.
The ``panther_*`` columns are kept in the stack but not in Leopard-EM's refinement
output.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

import h5py
import mrcfile
import numpy as np
import pandas as pd
from leopard_em.pydantic_models.data_structures.particle_stack import (
    ParticleStackHDF5,
)
from pydantic import Field, field_validator

from panther_em.managers import leopard
from panther_em.managers._common import (
    ProgramConfig,
    read_attr,
    read_config,
    read_micrograph,
    save_output,
)
from panther_em.managers.decompose import DecomposeConfig
from panther_em.managers.search import SearchConfig
from panther_em.search import SearchResult
from panther_em.symmetry import PointGroup, mate_mode, turned_volume

if TYPE_CHECKING:
    from panther_em.filters import OpticsCorrection


class ExportConfig(ProgramConfig):
    """Configuration of :func:`run`.

    Parameters
    ----------
    results : list of Path
        Result files written by the ``search`` program.
    output : Path
        The particle stack (HDF5).
    peak_radius : float
        Minimum distance between two particles, pixels. Default 10 (Leopard-EM's).
    box_margin : int
        Extracted particle boxes are this many pixels larger than the template (the
        room refinement has to shift particles). Default 16.
    frame : {"search", "detector"}
        Where Leopard-EM refines when the search corrected its micrographs (a
        ``mag_matrix`` or ``odd_zernikes``): on the corrected micrograph
        (``"search"``, default) or on the micrograph itself (``"detector"``); see
        the module docstring. Without a correction both are the micrograph.
    micrograph_dir : Path, optional
        Where ``frame: search`` writes the corrected micrographs (``<name>.mrc``).
        Default: ``<output stem>_micrographs`` next to ``output``.
    mates : {"none", "pose", "template"}
        Refine every symmetry mate of each particle's pose when the search's
        decomposition has a point group: at the poses ``g R`` (``"pose"``, or
        ``true``: ``|G|`` rows per particle) or with turned templates at ``R``
        (``"template"``); see the module docstring. Default ``"none"`` (``false``):
        the search's own mate.
    template_dir : Path, optional
        Where ``mates: template`` writes the turned templates. Default:
        ``<output stem>_templates`` next to ``output``.
    """

    program: ClassVar[str] = "export"

    results: list[Path] = Field(min_length=1)
    output: Path
    peak_radius: float = Field(default=10.0, gt=0)
    box_margin: int = Field(default=16, ge=0)
    frame: Literal["search", "detector"] = "search"
    micrograph_dir: Path | None = None
    mates: Literal["none", "pose", "template"] = "none"
    template_dir: Path | None = None

    @field_validator("mates", mode="before")
    @classmethod
    def _mates(cls, value: object) -> str:
        return mate_mode(value)  # type: ignore[arg-type]

    def turned_template(self, volume: Path, mate: int) -> Path:
        """Mate ``mate``'s turned template that ``mates: template`` writes."""
        directory = self.template_dir
        if directory is None:
            directory = self.output.with_name(f"{self.output.stem}_templates")
        return Path(directory) / f"{Path(volume).stem}_mate{mate}.mrc"

    def search_frame_micrograph(self, name: str) -> Path:
        """The corrected micrograph ``name`` that ``frame: search`` writes."""
        directory = self.micrograph_dir
        if directory is None:
            directory = self.output.with_name(f"{self.output.stem}_micrographs")
        return Path(directory) / f"{name}.mrc"


def write_search_frame_micrograph(
    source: Path, correction: OpticsCorrection, path: Path, pixel_size: float
) -> Path:
    """Write ``source`` corrected into the search frame as a float32 MRC at ``path``.

    :meth:`~panther_em.filters.OpticsCorrection.apply` on the micrograph as the
    search reads it (mean subtracted, contrast as stored): Leopard-EM whitens and
    normalizes it itself. Written under a temporary name and moved into place.
    """
    image = correction.apply(read_micrograph(source))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.stem}.partial{path.suffix}")
    with mrcfile.new(str(partial), overwrite=True) as mrc:
        mrc.set_data(np.ascontiguousarray(image.cpu().numpy(), dtype=np.float32))
        mrc.voxel_size = float(pixel_size)
    partial.replace(path)
    return path


def table(
    path: Path,
    radius: float,
    *,
    frame: Literal["search", "detector"] = "detector",
    config: ExportConfig | None = None,
    mates: str | bool = "none",
) -> tuple[pd.DataFrame, tuple[int, int]]:
    """The particle table of one result file and its template box.

    With ``frame="search"`` and a corrected search, the corrected micrograph is
    written (``config``'s :meth:`~ExportConfig.search_frame_micrograph`) and the
    table points at it; see the module docstring. With ``mates="pose"``, every
    particle at each symmetry mate of the decomposition's point group (``"template"``
    keeps one row per particle: :func:`run` writes the turned templates).
    """
    search = read_config(path, SearchConfig)
    name = read_attr(path, "micrograph")
    if search is None or name is None:
        raise ValueError(f"'{path}' was not written by the search program")
    entry = next(m for m in search.micrographs if m.key == name)
    decomposition = read_config(search.decomposition, DecomposeConfig)
    result = SearchResult.load(path)
    optics = search.optics
    correction = optics.correction()
    ctf: dict[str, object] = {
        "spherical_aberration": optics.spherical_aberration,
        "defocus_u": entry.defocus_u,
        "defocus_v": entry.defocus_v,
        "astigmatism_angle": entry.astigmatism_angle,
        "mag_matrix": optics.mag_matrix,
        "odd_zernikes": optics.odd_zernikes,
    }
    micrograph_path = entry.path
    if frame == "search" and correction is not None:
        if config is None:
            raise ValueError("frame 'search' needs the export config (micrograph_dir)")
        micrograph_path = write_search_frame_micrograph(
            entry.path,
            correction,
            config.search_frame_micrograph(name),
            optics.pixel_size,
        )
        ctf = {
            **correction.search_frame_ctf(
                entry.defocus_u, entry.defocus_v, entry.astigmatism_angle
            ),
            "mag_matrix": None,
            "odd_zernikes": None,
        }
    rows = leopard.particle_table(
        result,
        result_path=path,
        micrograph_path=micrograph_path,
        template_path=None if decomposition is None else decomposition.volume,
        optics={
            "label": name,
            "pixel_size": optics.pixel_size,
            "voltage": optics.voltage,
            "amplitude_contrast_ratio": optics.amplitude_contrast_ratio,
            "phase_shift": optics.phase_shift,
            **ctf,
        },
        radius=radius,
        correction=correction,
        frame=frame,
    )
    if mate_mode(mates) == "pose":
        rows = leopard.with_mates(rows, search_symmetry(search, decomposition))
    h, w = result.geometry.template_shape
    return rows, (int(h), int(w))


def search_symmetry(
    search: SearchConfig, decomposition: DecomposeConfig | None = None
) -> str:
    """The point group the search's decomposition covers (``"C1"`` if none)."""
    if decomposition is None:
        decomposition = read_config(search.decomposition, DecomposeConfig)
    if decomposition is not None:
        return decomposition.symmetry
    with h5py.File(search.decomposition, "r") as f:  # the decomposition's own record
        value = f.attrs.get("symmetry")
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return "C1" if value is None else str(value)


def run(config: ExportConfig) -> ParticleStackHDF5:
    """Write the particle stack; returns it (as read back from the file)."""
    tables, boxes = zip(
        *(
            table(
                Path(p),
                config.peak_radius,
                frame=config.frame,
                config=config,
                mates=config.mates,
            )
            for p in config.results
        ),
        strict=True,
    )
    if len(set(boxes)) != 1:
        raise ValueError(f"the results come from templates of different boxes {boxes}")
    offset = 0
    for rows_of_result in tables:  # peak ids unique over the stack
        rows_of_result["panther_peak_id"] += offset
        if not rows_of_result.empty:
            offset = int(rows_of_result["panther_peak_id"].max()) + 1
    rows = pd.concat(tables, ignore_index=True)
    if rows.empty:
        raise ValueError("the results hold no accepted particle")
    rows["particle_index"] = range(len(rows))
    mates = mates_record(config)

    def write(path: Path) -> None:
        leopard.write_particle_stack(
            rows, path, template_shape=boxes[0], margin=config.box_margin
        )

    save_output(write, config.output, config, mates=json.dumps(mates))
    return ParticleStackHDF5(hdf5_path=str(config.output))


def mates_record(config: ExportConfig) -> dict[str, object]:
    """The stack's ``panther_em_mates`` record; writes ``mates: template``'s templates.

    ``{"mode", "symmetry", "elements", "templates"}``: the mode, the point group and
    its element names (mate ``j`` is the ``j``-th of
    :meth:`~panther_em.symmetry.PointGroup.matrices`) and, for ``"template"``, the
    template each mate is refined with (mate 0 the volume itself).
    """
    searches = [read_config(Path(p), SearchConfig) for p in config.results]
    if any(s is None for s in searches):
        raise ValueError("the results were not written by the search program")
    symmetries = {search_symmetry(s) for s in searches if s is not None}
    if len(symmetries) != 1:
        raise ValueError(f"the results come from different point groups {symmetries}")
    group = PointGroup.parse(symmetries.pop())
    record: dict[str, object] = {
        "mode": config.mates,
        "symmetry": group.name,
        "elements": group.element_names(),
        "templates": None,
    }
    if config.mates != "template" or group.is_trivial:
        return record
    volumes = set()
    for s in searches:
        assert s is not None
        decomposition = read_config(s.decomposition, DecomposeConfig)
        if decomposition is None:
            raise ValueError(
                f"'{s.decomposition}' records no template volume to turn (mates: "
                "template)"
            )
        volumes.add(Path(decomposition.volume))
    if len(volumes) != 1:
        raise ValueError(f"the results come from different templates {volumes}")
    volume = volumes.pop()
    data, voxel = read_volume_and_voxel(volume)
    templates = [str(volume)]
    for j, g in enumerate(group.matrices()[1:], start=1):
        path = config.turned_template(volume, j)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f".{path.stem}.partial{path.suffix}")
        with mrcfile.new(str(partial), overwrite=True) as mrc:
            mrc.set_data(turned_volume(data, g.numpy()))
            mrc.voxel_size = voxel
        partial.replace(path)
        templates.append(str(path))
    record["templates"] = templates
    return record


def read_volume_and_voxel(path: Path) -> tuple[np.ndarray, float]:
    """A template volume (float32) and its voxel size, A."""
    with mrcfile.open(str(path), permissive=True) as mrc:
        return np.asarray(mrc.data, dtype=np.float32), float(mrc.voxel_size.x)
