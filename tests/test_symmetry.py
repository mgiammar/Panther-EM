"""symmetry: point groups, asymmetric units, symmetric searches and their null."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import healpy as hp
import mrcfile
import numpy as np
import pytest
import roma
import torch
from leopard_em.analysis.empirical_null import distinct_peaks
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from torch_so3 import get_symmetry_ranges

from panther_em.coordinates import SpiralPolarTransform
from panther_em.decomposition import projections
from panther_em.decomposition.projections import (
    precompute_volume_dft,
    project_from_precomputed_dft,
)
from panther_em.decomposition.result import DecompositionResult
from panther_em.managers import calibrate, decompose, null, search
from panther_em.managers import symmetry as symmetry_program
from panther_em.orientations import (
    healpix_ipix,
    healpix_level_ids,
    healpix_orientations,
    level_rows,
    ring_neighborhoods,
)
from panther_em.search import SearchResult
from panther_em.search.hypotheses import HypothesisSpace, LocalHypotheses
from panther_em.search.null_model import _neighbours, _UnitGrid, healpix_nside
from panther_em.symmetry import (
    PointGroup,
    align_volume,
    asymmetric_unit,
    canonical_orientations,
    find_symmetry_frame,
    pixel_mates,
    symmetry_correlations,
)

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "threshold_test_pipeline.py"

GROUPS = ["C2", "C3", "C4", "C7", "D1", "D2", "D3", "D4", "D7"]
EXACT = {"C2", "C4", "D1", "D2", "D4"}  # n divides 4 nside: the grid is invariant


def rotations(n: int, seed: int = 0) -> torch.Tensor:
    """``(n, 3, 3)`` float64 Haar-random rotations."""
    q = torch.randn((n, 4), generator=torch.Generator().manual_seed(seed))
    q = (q / q.norm(dim=-1, keepdim=True)).double()
    out: torch.Tensor = roma.unitquat_to_rotmat(q)
    return out


def euler(rot: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    angles = roma.rotmat_to_euler("ZYZ", rot, degrees=True).numpy()
    return angles[:, 0] % 360.0, angles[:, 1], angles[:, 2] % 360.0


def as_rot(phi, theta, psi) -> torch.Tensor:
    angles = torch.as_tensor(np.stack([phi, theta, psi], -1), dtype=torch.float64)
    out: torch.Tensor = roma.euler_to_rotmat("ZYZ", angles, degrees=True)
    return out


def view_vectors(phi_deg: np.ndarray, theta_deg: np.ndarray) -> np.ndarray:
    phi, theta = np.radians(phi_deg), np.radians(theta_deg)
    return np.stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], -1
    )


# --------------------------------------------------------------------------- #
# Point groups
# --------------------------------------------------------------------------- #


def test_parse():
    assert PointGroup.parse("d3") == PointGroup("D", 3)
    assert PointGroup.parse(" C2 ").name == "C2"
    assert PointGroup.parse(None).is_trivial and PointGroup.parse("c1").is_trivial
    assert PointGroup.parse("D3").order == 6 and PointGroup.parse("C7").order == 7
    for bad in ("X2", "C", "c-1", "", "D2.5"):
        with pytest.raises(ValueError):
            PointGroup.parse(bad)
    for unsupported in ("T", "O", "I", "i2"):
        with pytest.raises(ValueError, match="not supported"):
            PointGroup.parse(unsupported)
    with pytest.raises(ValueError):
        PointGroup("C", 0)


@pytest.mark.parametrize("name", GROUPS)
def test_group_matrices_form_the_group(name):
    """Rotations, the identity first, closed under products; the n-fold about z, a
    two-fold about x; the unit's ranges are torch-so3's (Leopard-EM's)."""
    group = PointGroup.parse(name)
    g = group.matrices()
    assert g.shape == (group.order, 3, 3)
    assert torch.allclose(g[0], torch.eye(3, dtype=torch.float64))
    assert torch.allclose(g @ g.transpose(1, 2), torch.eye(3, dtype=torch.float64))
    assert torch.allclose(torch.linalg.det(g), torch.ones(group.order).double())
    flat = g.reshape(group.order, 9)
    for a in g:
        for b in g:
            assert torch.cdist((a @ b).reshape(1, 9), flat).min() < 1e-9
    rz = roma.rotvec_to_rotmat(
        torch.tensor([0.0, 0.0, 2 * math.pi / group.n], dtype=torch.float64)
    )
    assert torch.cdist(rz.reshape(1, 9), flat).min() < 1e-9
    if group.kind == "D":
        rx = torch.diag(torch.tensor([1.0, -1.0, -1.0])).double()
        assert torch.cdist(rx.reshape(1, 9), flat).min() < 1e-9
    ranges = get_symmetry_ranges(group.kind, group.n)
    assert (ranges.phi_max, ranges.theta_max) == (group.phi_max, group.theta_max)
    assert (ranges.psi_min, ranges.psi_max) == (0.0, 360.0)


# --------------------------------------------------------------------------- #
# Asymmetric units on HEALPix
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", GROUPS)
@pytest.mark.parametrize("nside", [4, 16])
def test_unit_is_order_times_smaller(name, nside):
    """|G| times fewer pixels than C1, exactly when the grid is invariant under the
    group and up to a few % more otherwise; every pixel inside the unit's ranges."""
    group = PointGroup.parse(name)
    unit = asymmetric_unit(nside, group)
    npix = 12 * nside**2
    ratio = unit.size * group.order / npix
    if name in EXACT:
        assert ratio == 1.0
    else:
        assert 1.0 <= ratio < (1.1 if nside == 4 else 1.04), ratio
    phi, theta = healpix_orientations(nside, group)
    assert phi.dtype == np.float32 and phi.size == unit.size
    assert float(phi.max()) < group.phi_max and float(theta.max()) <= group.theta_max
    assert group.in_unit(phi, theta, tol_deg=1e-3).all()
    found = healpix_ipix(phi, theta)
    assert found is not None and found[0] == nside
    assert np.array_equal(found[1], unit)
    assert np.array_equal(asymmetric_unit(nside, "C1"), np.arange(npix))


@pytest.mark.parametrize("name", GROUPS)
def test_unit_covers_so3_over_the_group(name):
    """Every rotation has a symmetry mate whose view lies in the unit, at most the C1
    grid's covering radius from a unit pixel (25 % more along the edges of units that
    cut pixel rings); psi is searched whole."""
    nside = 8
    group = PointGroup.parse(name)
    rot = rotations(20000)
    phi, theta, psi = euler(rot)
    c_phi, c_theta, _ = canonical_orientations(phi, theta, psi, group)
    assert group.in_unit(c_phi, c_theta).all()

    def covering(pixels: np.ndarray, views: np.ndarray, mates) -> np.ndarray:
        t, p = hp.pix2ang(nside, pixels, nest=True)
        tree = cKDTree(view_vectors(np.degrees(p), np.degrees(t)))
        dist = np.min([tree.query(views @ g.T)[0] for g in mates], axis=0)
        return np.asarray(2.0 * np.arcsin(dist / 2.0))

    views = view_vectors(phi, theta)
    c1 = covering(np.arange(12 * nside**2), views, np.eye(3)[None])
    unit = covering(asymmetric_unit(nside, group), views, group.matrices().numpy())
    if name in EXACT:
        assert unit.max() <= c1.max() + 1e-9
        assert abs(unit.mean() - c1.mean()) < 0.02 * c1.mean()
    else:
        assert unit.max() <= 1.25 * c1.max()
        assert np.quantile(unit, 0.999) <= 1.2 * np.quantile(c1, 0.999)
        assert abs(unit.mean() - c1.mean()) < 0.02 * c1.mean()


@pytest.mark.parametrize("name", GROUPS)
def test_canonical_orientations_are_equivalent_and_inside(name):
    """The canonical orientation is a symmetry mate in the unit; it is stable, and
    orientations already in the unit (psi on its 0/360 edge included) stay put."""
    group = PointGroup.parse(name)
    rot = rotations(3000, seed=1)
    phi, theta, psi = euler(rot)
    c = canonical_orientations(phi, theta, psi, group)
    assert group.in_unit(c[0], c[1]).all()
    assert ((c[2] >= 0) & (c[2] < 360)).all()
    mates = group.matrices()[None] @ rot[:, None]  # (N, G, 3, 3)
    gap = (mates - as_rot(*c)[:, None]).flatten(2).norm(dim=-1).min(dim=1).values
    assert float(gap.max()) < 1e-6
    again = canonical_orientations(*c, group)
    for a, b in zip(c, again, strict=True):
        assert np.allclose(np.cos(np.radians(a - b)), 1.0, atol=1e-9)

    # unit pixels at in-plane angles on both sides of the 0/360 edge
    u_phi, u_theta = healpix_orientations(8, group)
    for edge in (0.0, 1e-7, 359.9999999, 180.0):
        out = canonical_orientations(u_phi, u_theta, np.full(u_phi.size, edge), group)
        assert np.allclose(out[0], u_phi, atol=1e-4)
        assert np.allclose(out[1], u_theta, atol=1e-4)
        assert np.allclose(np.cos(np.radians(out[2] - edge)), 1.0, atol=1e-9)


def test_canonical_two_fold_edges():
    """A Dn two-fold sends theta to 180 - theta and turns psi by 180 deg; the equator
    keeps phi in [0, 180 / n]."""
    c = canonical_orientations([10.0], [120.0], [30.0], "D2")
    assert np.allclose([c[0][0], c[1][0], c[2][0]], [170.0, 60.0, 210.0])
    # D3: equator views beyond 60 deg fold back
    c = canonical_orientations([100.0], [90.0], [0.0], "D3")
    assert abs(c[1][0] - 90.0) < 1e-6 and 0.0 <= c[0][0] <= 60.0 + 1e-6
    assert abs(c[0][0] - 20.0) < 1e-6
    # Cn keeps psi: only phi moves
    c = canonical_orientations([250.0], [40.0], [77.0], "C3")
    assert np.allclose([c[0][0], c[1][0], c[2][0]], [10.0, 40.0, 77.0])


# --------------------------------------------------------------------------- #
# Levels and neighbourhoods through the symmetry
# --------------------------------------------------------------------------- #


def test_level_rows_on_a_whole_grid_are_the_first_children():
    nside = 8
    ipix = np.arange(12 * nside**2)
    for level in range(4):
        rows = level_rows(nside, ipix, level)
        assert np.array_equal(rows, np.arange(12 * (nside >> level) ** 2) << 2 * level)
        assert np.array_equal(
            healpix_level_ids(ipix, level).numpy(), np.nonzero(ipix % 4**level == 0)[0]
        )
    # a subset without symmetry: cells without an orientation have none
    sub = np.array([5, 4, 8, 0, 33])
    rows = level_rows(4, sub, 1)
    assert rows[0] == 3 and rows[1] == 1 and rows[2] == 2 and rows[8] == 4
    assert (np.delete(rows, [0, 1, 2, 8]) == -1).all()
    assert healpix_level_ids(sub, 1).tolist() == [1, 2, 3, 4]  # 33 stands for cell 8


@pytest.mark.parametrize("name", ["C2", "C3", "D2", "D3", "D4"])
def test_level_rows_map_outside_pixels_to_their_mates(name):
    nside = 8
    group = PointGroup.parse(name)
    ipix = asymmetric_unit(nside, group)
    for level in range(3):
        nside_l = nside >> level
        rows = level_rows(nside, ipix, level, group)
        assert rows.shape == (12 * nside_l**2,) and (rows >= 0).all()
        stands = ipix[rows]  # the unit pixel standing for each level pixel
        present = np.unique(ipix >> 2 * level)
        assert np.array_equal(stands[present] >> 2 * level, present)
        assert set(np.unique(rows)) == set(healpix_level_ids(ipix, level).tolist())
        if level == 0:
            t, p = hp.pix2ang(nside, np.arange(12 * nside**2), nest=True)
            own = view_vectors(np.degrees(p), np.degrees(t))
            images = np.einsum("gij,nj->gni", group.matrices().numpy(), own)
            gap = np.linalg.norm(images - own[stands][None], axis=-1).min(axis=0)
            spacing = math.sqrt(math.pi / 3) / nside
            assert gap.max() < (1e-9 if name in EXACT else spacing)


@pytest.mark.parametrize("name", ["C2", "C4", "D2", "D4"])
def test_local_neighbourhoods_wrap_through_the_symmetry(name):
    """On a grid invariant under the group, a unit pixel's local neighbourhood is
    the C1 neighbourhood with every pixel replaced by its mate in the unit."""
    nside, rings = 4, 2
    group = PointGroup.parse(name)
    unit = asymmetric_unit(nside, group)
    space = HypothesisSpace(n_defocus=1, n_filters=1, n_orientations=unit.size)
    local = LocalHypotheses.build(
        space,
        nside,
        unit,
        level=0,
        seed_level=0,
        rings=rings,
        template_ids=None,
        symmetry=group,
    )
    mates = pixel_mates(nside, unit, group)
    ring = ring_neighborhoods(nside, rings)
    wrapped = 0
    for row, pixel in enumerate(unit):
        cell = int(local.groups(torch.tensor([row]))[0])
        got = set(unit[local.rows[cell, : int(local.counts[cell])].numpy()].tolist())
        c1 = set(ring[pixel].tolist())
        assert got == {int(mates[p]) for p in c1}
        wrapped += not c1 <= set(unit.tolist())
    assert wrapped > 0  # some neighbourhoods cross the unit's edges

    # without the symmetry they are truncated at the edges
    plain = LocalHypotheses.build(
        space, nside, unit, level=0, seed_level=0, rings=rings, template_ids=None
    )
    assert int(plain.counts.sum()) < int(local.counts.sum())


def test_refined_null_neighbours_wrap_through_the_symmetry():
    """The refined null's grid neighbours of a unit point are symmetry mates in the
    unit, with their own in-plane angle."""
    nside, n_psi = 4, 64
    group = PointGroup.parse("D2")
    unit = asymmetric_unit(nside, group)
    grid = _UnitGrid(nside, unit, group)
    phi_u, theta_u = healpix_orientations(nside, group)
    step = 360.0 / n_psi
    for row in range(unit.size):
        rows, psis = _neighbours(nside, n_psi, row, 5, 1, 1, grid)
        full_o, full_j = _neighbours(nside, n_psi, int(unit[row]), 5, 1, 1)
        assert (rows >= 0).all() and len(rows) == len(full_o)
        t, p = hp.pix2ang(nside, full_o.numpy(), nest=True)
        want = as_rot(np.degrees(p), np.degrees(t), full_j.numpy() * step)
        got = as_rot(
            phi_u[rows.numpy()].astype(np.float64),
            theta_u[rows.numpy()].astype(np.float64),
            psis.numpy() * step,
        )
        mates = group.matrices()[None] @ want[:, None]
        gap = (mates - got[:, None]).flatten(2).norm(dim=-1).min(dim=1).values
        assert float(gap.max()) < 1e-4


def test_healpix_nside_accepts_units():
    assert healpix_nside(*healpix_orientations(4, "D2"), "D2") == 4
    assert healpix_nside(*healpix_orientations(8, "C3"), "C3") == 8
    with pytest.raises(ValueError, match="asymmetric unit"):
        healpix_nside(*healpix_orientations(4), "D2")
    with pytest.raises(ValueError, match="complete HEALPix"):
        healpix_nside(*healpix_orientations(4, "D2"))


# --------------------------------------------------------------------------- #
# Templates: is the volume symmetric about z / x?
# --------------------------------------------------------------------------- #


def grid_rotated(volume: np.ndarray, g: np.ndarray) -> np.ndarray:
    """``V(g x)`` exactly on the grid, for ``g`` a signed permutation (about index
    ``box // 2``, periodic)."""
    n = volume.shape[0]
    c = n // 2
    k, j, i = np.indices(volume.shape)
    p = np.stack([i - c, j - c, k - c])  # (x, y, z)
    q = (np.tensordot(np.rint(g).astype(int), p, axes=1) + c) % n
    return volume[q[2], q[1], q[0]]


def exact_volume(name: str = "D2", box: int = 32, seed: int = 0) -> np.ndarray:
    """A smooth random volume, exactly symmetric under a group whose elements are
    signed permutations (C2, C4, D2, D4) on its grid."""
    rng = np.random.default_rng(seed)
    vol = gaussian_filter(rng.standard_normal((box,) * 3), 1.5)
    r = np.linalg.norm(np.indices((box,) * 3) - box // 2, axis=0)
    vol = vol * (r < box // 2 - 3)
    mats = PointGroup.parse(name).matrices().numpy()
    return np.mean([grid_rotated(vol, g) for g in mats], axis=0).astype(np.float32)


def d2_volume(box: int = 32, seed: int = 0) -> np.ndarray:
    """:func:`exact_volume` for D2."""
    return exact_volume("D2", box, seed)


def symmetrized(volume: np.ndarray, name: str) -> np.ndarray:
    """``volume`` averaged over the group (trilinear resampling)."""
    group = PointGroup.parse(name)
    return np.mean([align_volume(volume, g) for g in group.matrices()], axis=0)


def test_projections_follow_the_convention():
    """With Panther's projector, a symmetric volume projects identically at R and at
    every g R: the group acts on the left, on (phi, theta)."""
    vol = torch.from_numpy(d2_volume())
    dft, edge, pad = precompute_volume_dft(vol)
    rot = rotations(4, seed=2)
    group = PointGroup.parse("D2")
    for r in rot:
        base = project_from_precomputed_dft(dft, r[None].float(), edge, pad)[0]
        for g in group.matrices()[1:]:
            mate = project_from_precomputed_dft(dft, (g @ r)[None].float(), edge, pad)
            assert torch.allclose(mate[0], base, atol=1e-3 * float(base.abs().max()))
            right = project_from_precomputed_dft(dft, (r @ g)[None].float(), edge, pad)
            assert not torch.allclose(
                right[0], base, atol=0.1 * float(base.abs().max())
            )


@pytest.mark.parametrize("name", ["D2", "D3", "C3"])
def test_symmetry_check_and_frame(name):
    """A symmetric volume passes; turned off its axes it fails, and the frame found
    puts the axes back (the n-fold where the rotation took z)."""
    vol = d2_volume() if name == "D2" else symmetrized(d2_volume(seed=3), name)
    assert min(symmetry_correlations(vol, name).values()) > 0.97
    q0 = as_rot([40.0], [35.0], [-20.0])[0].numpy()
    turned = align_volume(vol, q0.T)  # V(Q0^T x): axes along Q0's columns
    scores = symmetry_correlations(turned, name)
    assert min(scores.values()) < 0.9
    frame = find_symmetry_frame(turned, name, size=32)
    assert min(frame.correlations.values()) > 0.95
    assert np.allclose(np.linalg.det(frame.rotation), 1.0)
    if name == "D2":  # any two-fold may become z
        cos = np.abs(q0.T @ frame.n_fold_axis)
    else:
        cos = np.abs(q0[:, 2] @ frame.n_fold_axis)
    assert np.max(cos) > math.cos(math.radians(3.0))

    with pytest.raises(ValueError, match="Rotate the atomic model"):
        decompose.check_symmetry(turned, name)
    assert min(decompose.check_symmetry(vol, name).values()) > 0.97


def test_symmetry_program(tmp_path):
    vol = d2_volume()
    q0 = as_rot([40.0], [35.0], [-20.0])[0].numpy()
    path = tmp_path / "turned.mrc"
    mrcfile.write(str(path), align_volume(vol, q0.T), voxel_size=1.5)
    report = symmetry_program.run(
        symmetry_program.SymmetryConfig(
            volume=path,
            symmetry="d2",
            output=tmp_path / "report.json",
            aligned_output=tmp_path / "aligned.mrc",
            size=32,
        )
    )
    assert not report["symmetric"] and report["aligned_symmetric"]
    with mrcfile.open(str(tmp_path / "aligned.mrc")) as m:
        assert m.data.shape == vol.shape and float(m.voxel_size.x) == 1.5
        aligned = np.asarray(m.data)
    assert min(symmetry_correlations(aligned, "D2").values()) > 0.95


# --------------------------------------------------------------------------- #
# End to end: a D2 template searched in its unit and over the whole sphere
# --------------------------------------------------------------------------- #


GROUP_SEARCHES = ("C1", "C4", "D4")


def _float64_projections(original):
    """``generate_projection_batch`` with its Euler angles in float64: in float32 a
    view at theta = 90 exactly gets a rotation whose x row is -1e-8 instead of 0,
    which flips torch-fourier-slice's half-volume lookup and makes equatorial views
    disagree with their own symmetry mates (on any search, not only symmetric
    ones), which would hide what this test compares."""

    def generate(dft, edge_value_scaled, pad_width, phi, theta, psi, **kwargs):
        return original(
            dft,
            edge_value_scaled,
            pad_width,
            phi.double(),
            theta.double(),
            psi.double(),
            **kwargs,
        ).to(torch.float32)

    return generate


@pytest.fixture(scope="module")
def searches(tmp_path_factory):
    """The synthetic pipeline's micrographs searched with a D4 template.

    Decomposed over the whole nside-4 grid (C1, 192 orientations) and over its C4 (48)
    and D4 (24) units, every search with the C1 search's thresholds. Returns
    ``(module, out, results)``.
    """
    spec = importlib.util.spec_from_file_location("threshold_test_pipeline", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path_factory.mktemp("symmetric")
    programs = module.configs(out, "cpu", module.NOISE_SEED)
    # every radial component: no truncation, so the searches differ only by symmetry
    full = (0, 0, module.N_ANGLE // 2 + 1, module.N_RADIUS)
    programs["calibrate"] = programs["calibrate"].model_copy(
        update={"tables": {"coarse": [module.COARSE], "full": [full]}}
    )
    programs["search"] = programs["search"].model_copy(
        update={
            "stages": [
                programs["search"].stages[0],
                programs["search"].stages[1].model_copy(update={"rectangles": [full]}),
            ]
        }
    )
    volume = exact_volume("D4")
    mrcfile.write(
        str(out / "volume.mrc"), volume, voxel_size=module.PIXEL_SIZE, overwrite=True
    )
    programs["whitening"].to_yaml(out / "whitening.yaml")
    module.whitening.run(programs["whitening"])
    results = {}
    thresholds = None
    patch = pytest.MonkeyPatch()
    patch.setattr(
        projections,
        "generate_projection_batch",
        _float64_projections(projections.generate_projection_batch),
    )
    for name in GROUP_SEARCHES:
        tag = name.lower()
        dec = programs["decompose"].model_copy(
            update={
                "healpix_nside": 4,
                "eig_max": module.N_RADIUS,
                "symmetry": name,
                "output": out / f"decomposition_{tag}.h5",
            }
        )
        decompose.run(dec)
        cal = programs["calibrate"].model_copy(
            update={"decomposition": dec.output, "output_dir": out / f"cal_{tag}"}
        )
        calibrate.run(cal)
        stages = programs["search"].stages
        if thresholds is not None:  # the C1 search's: the same gates for all
            stages = [
                st.model_copy(
                    update={"decision": st.decision.model_copy(update={"threshold": t})}
                )
                for st, t in zip(stages, thresholds, strict=True)
            ]
        cfg = programs["search"].model_copy(
            update={
                "decomposition": dec.output,
                "tables": {
                    t: out / f"cal_{tag}" / f"tables_{t}.h5" for t in ("coarse", "full")
                },
                "stages": stages,
                "output_dir": out / f"search_{tag}",
                "cache_micrographs": False,
            }
        )
        cfg.to_yaml(out / f"search_{tag}.yaml")
        search.run(cfg)
        summary = json.loads((cfg.output_dir / "search_summary.json").read_text())
        if thresholds is None:
            thresholds = summary[module.NAMES[0]]["thresholds"]
            assert all(summary[m]["thresholds"] == thresholds for m in module.NAMES)
        results[name] = {
            m: SearchResult.load(out / f"search_{tag}" / f"{m}_result.h5")
            for m in module.NAMES
        }
    patch.undo()
    return module, out, results


def test_decomposition_records_its_symmetry(searches):
    _, out, _ = searches
    for name, count in (("C1", 192), ("C4", 48), ("D4", 24)):
        result = DecompositionResult.load(out / f"decomposition_{name.lower()}.h5")
        assert result.symmetry == name and result.num_orientations == count
        found = healpix_ipix(result.phi_values, result.theta_values)
        assert np.array_equal(found[1], asymmetric_unit(4, name))
    # the config normalises the spelling and refuses unsupported groups
    config = decompose.DecomposeConfig(
        volume=out / "volume.mrc",
        output=out / "x.h5",
        polar_grid=decompose.PolarGrid(num_angle=8),
        healpix_nside=2,
        symmetry="d2",
    )
    assert config.symmetry == "D2"
    with pytest.raises(ValueError):
        decompose.DecomposeConfig(**{**config.model_dump(), "symmetry": "T"})


def test_cyclic_search_equals_the_c1_search(searches):
    """On a grid invariant under the group, the C4 unit's search is the whole
    sphere's: the same pixels reach each stage (but a handful the stage-1 test puts
    on the other side of its margin by rounding), the same z, and best orientations
    that are symmetry mates (a z rotation leaves psi alone, so this is exact)."""
    module, _, results = searches
    matched = total = 0
    for name in module.NAMES:
        c1, c4 = results["C1"][name], results["C4"][name]
        same = c1.last_stage == c4.last_stage
        assert float(same.float().mean()) > 0.995
        both = same & (c1.last_stage == len(c1.stages) - 1)
        dz = (c1.zscore[both] - c4.zscore[both]).abs()
        assert float((dz < 3e-3).float().mean()) > 0.99 and float(dz.max()) < 0.05
        assert abs(float(c1.zscore[both].max()) - float(c4.zscore[both].max())) < 3e-3
        final = both.squeeze(0)
        a, b = c1.decode(), c4.decode()
        phi, theta, psi = (a[k][0][final].numpy() for k in ("phi", "theta", "psi"))
        c = canonical_orientations(phi, theta, psi, "C4")
        same = (
            (np.abs(c[0] - b["phi"][0][final].numpy()) < 1e-3)
            & (np.abs(c[1] - b["theta"][0][final].numpy()) < 1e-3)
            & (np.cos(np.radians(c[2] - b["psi"][0][final].numpy())) > 1 - 1e-6)
        )
        matched += int(same.sum())
        total += int(final.sum())
    assert total > 0 and matched >= 0.95 * total, (matched, total)


def _polar_grid_centred() -> bool:
    """Whether polar grids sit at the projections' rotation centre ``(h // 2, w // 2)``
    (upstream #16); before that they sit at ``((h - 1) / 2, (w - 1) / 2)``."""
    grid = SpiralPolarTransform.from_image(image_shape=(32, 32), num_angle=8)
    return bool(np.allclose(grid.to_dict()["center"], [16.0, 16.0]))


def test_dihedral_search_finds_the_c1_peaks(searches):
    """The D4 unit's search finds the C1 search's peaks: the same z at the same place.

    A two-fold's mate is the unit's template turned by 180 deg in plane, about the
    polar grid's centre. With the grid at the projections' rotation centre that is
    exact; with it half a pixel off, the turn also shifts the template by up to a
    pixel, and on this test's coarse 32 x 16 polar grid the shifted template is
    sampled differently enough to move noise peaks by up to ~1 z."""
    module, _, results = searches
    exact = _polar_grid_centred()
    compared = close = 0
    for name in module.NAMES:
        peaks = {}
        for group in ("C1", "D4"):
            r = results[group][name]
            final = r.last_stage[0] == len(r.stages) - 1
            z = torch.where(final, r.zscore[0], torch.full_like(r.zscore[0], -1e9))
            found = distinct_peaks(z.numpy(), 3.0, 4.0)
            peaks[group] = (np.stack([found.pos_y, found.pos_x], 1), found.zscore)
        (pa, za), (pb, zb) = peaks["C1"], peaks["D4"]
        if exact:
            assert abs(float(za.max()) - float(zb.max())) < 0.03
        for pos, z in zip(pa, za, strict=True):
            if z < 3.6:
                continue
            dist = np.linalg.norm(pb - pos, axis=1)
            near = int(np.argmin(dist))
            compared += 1
            close += bool(dist[near] <= 1.5 and abs(zb[near] - z) < 0.05)
    assert compared >= 50
    assert close >= (0.95 if exact else 0.15) * compared, (close, compared, exact)


def test_null_counts_the_unit(searches, tmp_path):
    """The analytic null of a symmetric search counts its unit's orientations, not
    the sphere's: its cuts sit below the C1 search's of the same template."""
    _, out, _ = searches
    spec = null.AnalyticSpec(n_mean_samples=200, n_kappa_pairs=8, n_lattice_samples=16)
    cuts = {}
    for name, count in (("C1", 192), ("C4", 48), ("D4", 24)):
        summary = null.run(
            null.NullConfig(
                search=out / f"search_{name.lower()}.yaml",
                output_dir=tmp_path / name,
                mode="analytic",
                micrographs=["m1"],
                false_positives=[1.0],
                analytic=spec,
            )
        )
        record = summary["micrographs"]["m1"]
        details = record["analytic"]["details"]
        assert details["symmetry"] == name and details["orientations"] == count
        assert record["hypotheses"] == details["hypotheses"]
        cuts[name] = (record["cuts"][0]["analytic"], record["cuts"][0]["formula"])
    for a, b in (("C1", "C4"), ("C4", "D4")):
        assert cuts[b][0] < cuts[a][0] and cuts[b][1] < cuts[a][1]


def test_searcher_needs_the_unit(searches):
    """A template recorded as symmetric must hold its asymmetric unit."""
    _, out, _ = searches
    result = DecompositionResult.load(out / "decomposition_c1.h5")
    result.symmetry = "D2"
    path = out / "mislabelled.h5"
    result.save(path)
    cfg = search.SearchConfig.from_yaml(out / "search_c1.yaml").model_copy(
        update={"decomposition": path, "output_dir": out / "mislabelled"}
    )
    with pytest.raises(ValueError, match="asymmetric unit"):
        search.run(cfg)
