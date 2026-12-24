"""managers: a search on RIPPLE's ``<name>_planes.csv``, from the config to the export.

The images of ``scripts/threshold_test_pipeline.py``; the search itself is tested on a
tilting specimen in ``test_planes.py``.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import h5py
import mrcfile
import numpy as np
import pandas as pd
import pytest
from leopard_em.pydantic_models.data_structures.particle_stack import (
    ParticleStackHDF5,
)
from pydantic import ValidationError

from panther_em.managers import ExportConfig, SearchConfig, export, search
from panther_em.managers._common import read_attr
from panther_em.managers.export import PLANE_IMAGE_COLUMN
from panther_em.search import SearchResult

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "threshold_test_pipeline.py"

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def load_script():
    spec = importlib.util.spec_from_file_location("threshold_test_pipeline", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    out = tmp_path_factory.mktemp("pipeline")
    load_script().run(out)
    return out


def write_planes(folder: Path, images, defocus) -> Path:
    """A planes table and its images, as RIPPLE writes them."""
    folder.mkdir(exist_ok=True)
    names = []
    for value, image in zip(defocus, images, strict=True):
        names.append(f"sum_dz{value - 15000:+05.0f}.mrc")
        mrcfile.write(str(folder / names[-1]), image.astype(np.float32), overwrite=True)
    table = folder / "sum_planes.csv"
    pd.DataFrame(
        {
            "file": names,
            "defocus": defocus,
            "defocus_offset": np.asarray(defocus) - 15000.0,
            "largest_displacement": 0.0,
        }
    ).to_csv(table, index=False)
    return table


def config_for(out: Path, folder: Path, planes: Path | None, **update) -> SearchConfig:
    """The pipeline's search of ``m0``, with plane images, written to ``folder``."""
    data = SearchConfig.from_yaml(out / "search.yaml").model_dump()
    data["micrographs"] = data["micrographs"][:1]
    data["micrographs"][0]["plane_images"] = planes
    data |= {"output_dir": folder, "particle_radius": 15.0} | update
    return SearchConfig.model_validate(data)


def image_of(out: Path, name: str = "m0") -> np.ndarray:
    return mrcfile.read(str(out / "micrographs" / f"{name}.mrc"))


@pytest.mark.parametrize("invert", [False, True])
def test_identical_planes_give_the_ordinary_result(pipeline, tmp_path, invert):
    image = image_of(pipeline)
    # rows in any order, and more planes than the search has
    table = write_planes(tmp_path / "in", [image] * 3, [20000.0, 15000.0, 10000.0])
    results = []
    for name, planes in (("ordinary", None), ("planes", table)):
        config = config_for(pipeline, tmp_path / name, planes, invert_contrast=invert)
        results.append(search.run(config)["m0"])
    with h5py.File(results[0]) as a, h5py.File(results[1]) as b:
        names = []
        a.visititems(lambda n, x: names.append(n) if hasattr(x, "shape") else None)
        for name in names:
            np.testing.assert_array_equal(a[name][()], b[name][()], err_msg=name)
    assert len(names) > 10
    files = json.loads(read_attr(results[1], "plane_images"))
    assert [Path(f).name for f in files] == ["sum_dz-5000.mrc", "sum_dz+5000.mrc"]
    assert read_attr(results[0], "plane_images") is None
    summaries = [
        json.loads((tmp_path / n / "search_summary.json").read_text())["m0"]
        for n in ("ordinary", "planes")
    ]
    assert "plane_noise_scale" not in summaries[0]
    assert summaries[1]["plane_noise_scale"] == [1.0, 1.0]


def test_the_planes_are_what_is_searched(pipeline, tmp_path):
    """A particle present in its own plane's image only is found, in no other only."""
    with_particle, r, c = image_of(pipeline), 20, 44  # on plane 1, 20000 A
    # the same noise without it (its CTF fringes cross the whole image: no cutting out)
    module = load_script()
    noise = module.colored_noise(with_particle.shape, 1.0, seed=module.NOISE_SEED)
    other = noise.numpy()
    z = []
    for name, images in (
        ("right", [other, with_particle]),
        ("swapped", [with_particle, other]),
    ):
        table = write_planes(tmp_path / f"in_{name}", images, [10000.0, 20000.0])
        config = config_for(pipeline, tmp_path / name, table)
        result = SearchResult.load(search.run(config)["m0"])
        z.append(float(result.zscore[0, r, c]))
        if name == "right":
            assert int(result.decode()["defocus_index"][0, r, c]) == 1
    assert z[0] > z[1] + 2.0


def test_a_table_that_does_not_fit_stops_the_run(pipeline, tmp_path):
    image, good = image_of(pipeline), [10000.0, 20000.0]

    def refused(planes, match, error=ValueError):
        out = tmp_path / "refused"
        with pytest.raises(error, match=match):
            search.run(config_for(pipeline, out, planes))
        assert not out.exists()  # before any work

    table = write_planes(tmp_path / "a", [image] * 2, [10000.0, 19900.0])
    refused(table, "no image for the plane at defocus 20000.0")
    table = write_planes(tmp_path / "b", [image, image[:-2]], good)
    refused(table, "same movie at the same size")
    table = write_planes(tmp_path / "c", [image] * 2, good)
    (tmp_path / "c" / "sum_dz+5000.mrc").unlink()
    refused(table, "does not exist", FileNotFoundError)
    table = write_planes(tmp_path / "d", [image] * 2, good)
    pd.read_csv(table).drop(columns="defocus").to_csv(table, index=False)
    refused(table, "no column")
    table = write_planes(tmp_path / "e", [image] * 3, [10000.0, 20000.0, 20000.6])
    refused(table, "2 images for the plane")


def test_images_of_another_micrograph_are_refused(pipeline, tmp_path):
    table = write_planes(
        tmp_path / "in", [image_of(pipeline, "m1")] * 2, [10000.0, 20000.0]
    )
    with pytest.raises(ValueError, match="does not look like a sum of micrograph 'm0'"):
        search.run(config_for(pipeline, tmp_path / "out", table))


def test_the_particle_radius_is_required(pipeline, tmp_path):
    with pytest.raises(ValidationError, match="particle_radius"):
        config_for(pipeline, tmp_path, tmp_path / "p.csv", particle_radius=None)
    assert config_for(pipeline, tmp_path, None, particle_radius=None)


def test_the_micrograph_cache_is_left_alone(pipeline, tmp_path):
    image = image_of(pipeline)
    table = write_planes(tmp_path / "in", [image] * 2, [10000.0, 20000.0])
    cached = tmp_path / "out" / "m0_micrograph.h5"
    config = config_for(pipeline, tmp_path / "out", table)
    search.run(config)
    assert not cached.exists()
    cached.write_bytes(b"not a micrograph")  # would fail if it were read
    config.result_path("m0").unlink()
    search.run(config)
    assert cached.read_bytes() == b"not a micrograph"


def test_export_names_the_plane_image(pipeline, tmp_path):
    image = image_of(pipeline)
    table = write_planes(tmp_path / "in", [image] * 2, [10000.0, 20000.0])
    result = search.run(config_for(pipeline, tmp_path / "out", table))["m0"]
    before = ParticleStackHDF5(hdf5_path=str(pipeline / "particles.h5"))
    before = before.get_dataframe_copy()
    assert PLANE_IMAGE_COLUMN not in before

    config = ExportConfig(results=[result], output=tmp_path / "p.h5")
    df = export.run(config).get_dataframe_copy()
    assert set(df["micrograph_path"]) == {str(pipeline / "micrographs" / "m0.mrc")}
    names = {-5000.0: "sum_dz-5000.mrc", 5000.0: "sum_dz+5000.mrc"}
    for row in df.itertuples():
        found = Path(getattr(row, PLANE_IMAGE_COLUMN)).name
        assert found == names[row.relative_defocus]
    assert df.iloc[0]["relative_defocus"] == 5000.0

    # with a search that used none: empty for its particles
    both = ExportConfig(
        results=[pipeline / "m0_result.h5", result], output=tmp_path / "both.h5"
    )
    df = export.run(both).get_dataframe_copy()
    assert df[PLANE_IMAGE_COLUMN].isna().sum() == len(df) / 2
