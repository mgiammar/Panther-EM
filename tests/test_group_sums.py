"""managers: a search on RIPPLE's group sums, depth motion and template scale files."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import h5py
import mrcfile
import numpy as np
import pandas as pd
import pytest
import torch
from pydantic import ValidationError
from test_plane_images import config_for, image_of, pipeline  # noqa: F401
from tilt_case import DEFOCUS, OFFSETS, TILT, movie, particle, structure, template_case
from tilt_case import PIXEL_SIZE as TILT_PIXEL

from panther_em.managers import ripple, search
from panther_em.managers.group_sums import GroupSums
from panther_em.search import SearchResult

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

EXPOSURE = np.linspace(0.0, 40.0, 10)


def write_groups(folder: Path, groups, weight=None) -> Path:
    """A group stack and its table, as RIPPLE writes them."""
    folder.mkdir(exist_ok=True)
    groups = np.asarray(groups, dtype=np.float32)
    mrcfile.write(str(folder / "sum_groups_of.mrc"), groups, overwrite=True)
    edges = np.linspace(EXPOSURE[0], EXPOSURE[-1], len(groups) + 1)
    weight = np.full(len(groups), 1 / len(groups)) if weight is None else weight
    pd.DataFrame(
        {"exposure_start": edges[:-1], "exposure_end": edges[1:], "weight": weight}
    ).to_csv(folder / "sum_groups_of_groups.csv", index=False)
    return folder / "sum_groups_of.mrc"


def write_motion(path: Path, shift, gradient, reference: float, knots) -> Path:
    """A depth motion file with ``(k, 2)`` (y, x) values at ``knots``."""
    shift, gradient = np.asarray(shift, float), np.asarray(gradient, float)
    curves = {
        f"{name}_{axis}": values[:, i].tolist()
        for name, values in (("shift", shift), ("gradient", gradient))
        for i, axis in enumerate("yx")
    }
    data = {
        "format": "ripple_depth_motion",
        "version": 1,
        "reference_defocus": reference,
        "exposure_start": [float(knots[0])],
        "exposure_end": [float(knots[-1])],
        "spline": {"exposure": list(map(float, knots)), **curves},
    }
    path.write_text(json.dumps(data))
    return path


def write_scale(path: Path, intercept: float, slope: float) -> Path:
    data = {
        "format": "ripple_template_scale",
        "version": 1,
        "intercept": intercept,
        "slope": slope,
        "exposure_range": [float(EXPOSURE[0]), float(EXPOSURE[-1])],
    }
    path.write_text(json.dumps(data))
    return path


def still(path: Path) -> Path:
    """No motion at all."""
    return write_motion(path, np.zeros((4, 2)), np.zeros((4, 2)), 0.0, EXPOSURE[::3])


# --------------------------------------------------------------------------- #
# The files
# --------------------------------------------------------------------------- #


def test_displacement_is_centered_and_linear_in_depth(tmp_path):
    groups = ripple.frame_groups(
        write_groups(tmp_path, np.zeros((5, 6, 8)), [0.4, 0.3, 0.1, 0.1, 0.1]), (6, 8)
    )
    rng = np.random.default_rng(0)
    knots = [0.0, 3.0, 9.0, 21.0, 40.0]
    path = write_motion(
        tmp_path / "m.json",
        rng.normal(size=(5, 2)),
        rng.normal(size=(5, 2)) * 1e-3,
        9500.0,
        knots,
    )
    u = ripple.displacement(path, [9500.0, 10500.0, 11500.0], groups)
    assert u.shape == (3, 5, 2)
    np.testing.assert_allclose(np.einsum("g,dgc->dc", groups.weight, u), 0, atol=1e-12)
    np.testing.assert_allclose(u[2] - u[1], u[1] - u[0], atol=1e-12)

    # straight curves are reproduced, also outside the knots: u = g_f (D - reference)
    line = np.stack([0.0 * np.asarray(knots), 1e-4 * np.asarray(knots)], 1)
    path = write_motion(tmp_path / "l.json", 0 * line, line, 9500.0, knots)
    u = ripple.displacement(path, [10500.0], groups)[0]
    middle = groups.exposure - groups.weight @ groups.exposure
    np.testing.assert_allclose(u[:, 1], 0.1 * middle, atol=1e-9)
    np.testing.assert_allclose(u[:, 0], 0.0, atol=1e-12)


def test_template_scale_is_the_line_at_mid_exposure(tmp_path):
    groups = ripple.frame_groups(write_groups(tmp_path, np.zeros((4, 6, 8))), (6, 8))
    percent = ripple.template_scale(
        write_scale(tmp_path / "s.json", 0.1, -0.02), groups
    )
    np.testing.assert_allclose(percent, 0.1 - 0.02 * np.array([5, 15, 25, 35]))


def test_files_that_do_not_fit_are_refused(tmp_path):
    stack = write_groups(tmp_path, np.zeros((4, 6, 8)))
    with pytest.raises(ValueError, match="one image per row"):
        ripple.frame_groups(stack, (6, 9))
    groups = ripple.frame_groups(stack, (6, 8))
    motion = write_motion(
        tmp_path / "m.json", np.zeros((3, 2)), np.zeros((3, 2)), 0.0, [0, 10, 20]
    )
    with pytest.raises(ValueError, match="outside"):
        ripple.displacement(motion, [0.0], groups)
    with pytest.raises(ValueError, match="not a ripple_template_scale"):
        ripple.template_scale(motion, groups)
    table = tmp_path / "sum_groups_of_groups.csv"
    pd.read_csv(table).iloc[:3].to_csv(table, index=False)
    with pytest.raises(ValueError, match="one image per row"):
        ripple.frame_groups(stack, (6, 8))
    pd.DataFrame({"weight": [1.0]}).to_csv(table, index=False)
    with pytest.raises(ValueError, match="no column"):
        ripple.frame_groups(stack, (6, 8))


# --------------------------------------------------------------------------- #
# The sums
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("invert", [False, True])
def test_shifted_groups_are_the_planes_sums(tmp_path, invert):
    """The groups of a tilting specimen, against its frames moved back by hand."""
    image = particle(template_case(movie(1).ordinary)[1], 2, (60, 70))
    m = movie(1, layers=[(0.0, 4 * structure(1)), (OFFSETS[2], 15 * image)])
    stack = write_groups(tmp_path, m.frames.numpy())
    groups = ripple.frame_groups(stack, tuple(m.ordinary.shape))
    # TILT, pixels per Angstrom of depth along x, is a straight line in exposure
    line = np.interp([0.0, 20.0, 40.0], groups.exposure, TILT)
    step = (TILT[1] - TILT[0]) / 2
    line += [-step, 0.0, step]
    motion = write_motion(
        tmp_path / "m.json",
        np.zeros((3, 2)),
        np.stack([0 * line, line * TILT_PIXEL], 1),
        DEFOCUS,
        [0.0, 20.0, 40.0],
    )
    u = ripple.displacement(motion, [DEFOCUS + o for o in OFFSETS], groups)
    rest = 0.3 * movie(9).frames[0]  # in the ordinary sum only
    sign = -1.0 if invert else 1.0
    ordinary = sign * (m.ordinary + rest)
    ordinary = ordinary - ordinary.mean()
    sums = GroupSums(groups, ordinary, u / TILT_PIXEL, invert=invert)
    for d, want in enumerate(m.planes()):
        want = sign * (want + rest)
        got = sums.sums(d, [range(9)])[0]
        torch.testing.assert_close(got, want - want.mean(), atol=2e-3, rtol=0)
    parts = sums.sums(2, [[0, 1, 2], [3, 4, 5, 6, 7], [8]])
    torch.testing.assert_close(parts.sum(0), sums.sums(2, [range(9)])[0])
    want = float(rest.std() / ordinary.std())
    assert sums.rest_fraction == pytest.approx(want, rel=1e-3)


# --------------------------------------------------------------------------- #
# The program
# --------------------------------------------------------------------------- #


def group_config(out, folder, stack, motion=None, scale=None, **update):
    config = config_for(out, folder, None, **update)
    data = config.model_dump()
    data["micrographs"][0] |= {"group_sums": stack, "depth_motion": motion}
    data["template_scale"] = scale
    return search.SearchConfig.model_validate(data)


def split(image: np.ndarray, n: int = 4) -> np.ndarray:
    """``n`` noisy parts that add up to ``image``."""
    rng = np.random.default_rng(1)
    noise = rng.normal(size=(n, *image.shape)) * image.std() / 2
    return image / n + noise - noise.mean(0)


def maps(path: Path) -> dict[str, np.ndarray]:
    return SearchResult.load(path).to_numpy()


def test_no_motion_and_no_scale_give_the_ordinary_result(pipeline, tmp_path):  # noqa: F811
    image = image_of(pipeline)
    stack = write_groups(tmp_path / "in", split(image))
    motion, zero = still(tmp_path / "m.json"), write_scale(tmp_path / "s.json", 0, 0)
    ordinary = search.run(config_for(pipeline, tmp_path / "a", None))["m0"]
    found = search.run(group_config(pipeline, tmp_path / "b", stack, motion))["m0"]
    a, b = maps(ordinary), maps(found)
    np.testing.assert_allclose(a["zscore"], b["zscore"], atol=2e-3)
    np.testing.assert_array_equal(a["label"], b["label"])
    # a zero scale is the same search, bit for bit
    scaled = search.run(group_config(pipeline, tmp_path / "c", stack, motion, zero))
    with h5py.File(found) as x, h5py.File(scaled["m0"]) as y:
        for name in b:
            np.testing.assert_array_equal(x[name][()], y[name][()], err_msg=name)
    summary = json.loads((tmp_path / "c" / "search_summary.json").read_text())["m0"]
    assert "template_scale_percent" not in summary
    assert summary["group_rest_fraction"] < 1e-3
    assert summary["plane_noise_scale"] == pytest.approx([1.0, 1.0], abs=1e-4)


@pytest.mark.parametrize("mode", ["fft", "direct"])
def test_a_scale_is_searched_in_steps(pipeline, tmp_path, mode):  # noqa: F811
    stack = write_groups(tmp_path / "in", split(image_of(pipeline)))
    scale = write_scale(tmp_path / "s.json", 0.0, -0.025)  # -0.125 to -0.875 %
    runs = {
        name: group_config(
            pipeline,
            tmp_path / name,
            stack,
            still(tmp_path / "m.json"),
            s,
            execution={"featurize_mode": mode},
        )
        for name, s in (("without", None), ("with", scale))
    }
    results = {name: search.run(c)["m0"] for name, c in runs.items()}
    summary = json.loads((tmp_path / "with" / "search_summary.json").read_text())
    np.testing.assert_allclose(
        summary["m0"]["template_scale_percent"], [-0.125, -0.375, -0.625, -0.875]
    )
    a, b = (SearchResult.load(results[n]) for n in ("without", "with"))
    first, last = (
        [r.maps.mip for r in x]
        for x in zip(a.stage_results, b.stage_results, strict=True)
    )
    assert torch.equal(*first)  # the first stage has one template size
    n = min(map(len, last))
    assert n > 0 and not torch.equal(last[0][:n], last[1][:n])
    r, c = 20, 44  # half a percent of a 32 px box: z hardly moves
    assert float(b.zscore[0, r, c]) == pytest.approx(float(a.zscore[0, r, c]), abs=0.2)


def test_groups_of_another_micrograph_are_refused(pipeline, tmp_path):  # noqa: F811
    stack = write_groups(tmp_path / "in", split(image_of(pipeline, "m1")))
    config = group_config(pipeline, tmp_path / "a", stack, still(tmp_path / "m.json"))
    with pytest.raises(ValueError, match="do not add up"):
        search.run(config)


def test_config_validation(pipeline, tmp_path):  # noqa: F811
    def refused(match, entry=None, **top):
        data = config_for(pipeline, tmp_path, None).model_dump() | top
        data["micrographs"][0] |= entry or {}
        with pytest.raises(ValidationError, match=match):
            search.SearchConfig.model_validate(data)

    refused("not both", {"plane_images": "p.csv", "group_sums": "g.mrc"})
    refused("depth_motion needs group_sums", {"depth_motion": "m.json"})
    refused("template_scale needs group_sums", template_scale="s.json")
    refused("need depth_motion, template_scale", {"group_sums": "g.mrc"})
    refused(
        "need particle_radius",
        {"group_sums": "g.mrc", "depth_motion": "m.json"},
        particle_radius=None,
    )
