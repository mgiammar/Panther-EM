# Symmetric templates (`symmetry`)

A template with point-group symmetry `G` projects identically at `|G|` orientations. A
C1 search of it scores every orientation `|G|` times, and its null (the `auto`
threshold's formula and the analytic null of `panther-em null`) counts `|G|` times too
many hypotheses, so its cut is too high (conservative). With `symmetry` the
decomposition, the search and the null use only the group's asymmetric unit.

```yaml
# decompose.yaml
healpix_nside: 32
symmetry: D3        # C1 (default), Cn or Dn
```

Nothing else changes: the search, `export` and `null` read the symmetry from the
decomposition file. T, O and I are not supported; search those as C1 or as a cyclic or
dihedral subgroup.

## 1. Convention (Leopard-EM's)

* ZYZ Euler angles `(phi, theta, psi)`, `R = Rz(phi) Ry(theta) Rz(psi)` (roma). A
  projection samples the volume at `R p`, so the view direction in the volume frame is
  `R e_z`, at polar angle `theta` and azimuth `phi`. Volumes are `(z, y, x)` arrays.
* A symmetry `g` of the volume (`V(g x) = V(x)`) makes `R` and `g R` project the same
  template: the group acts on the view direction `(phi, theta)` and leaves the in-plane
  angle `psi` its full range (which the search's inverse FFT recovers whole anyway).
* `Cn`: the n-fold axis along z. `Dn`: also n two-folds perpendicular to it, one along x.
* The asymmetric unit is torch-so3's `get_symmetry_ranges`, which Leopard-EM's
  `OrientationSearchConfig.symmetry` uses: `phi` in `[0, 360/n)`, `theta` in `[0, 180]`
  (Cn) or `[0, 90]` (Dn), every `psi`. On the Dn equator (`theta = 90`) a two-fold pairs
  `phi` with `-phi`, so only `phi` in `[0, 180/n]` is kept there.

So orientations exported from a symmetric search lie in the same unit as a Leopard-EM
search of the same template with the same `symmetry`, and orientations of a C1 search
map into it with `panther_em.symmetry.canonical_orientations`.

## 2. The template must be symmetric about z (and x)

The convention fixes the axes; a template simulated from a model in its deposited frame
usually has them elsewhere, and a symmetric search of it misses orientations (its unit
is then not an asymmetric unit of the template's group). `decompose` checks this before
decomposing: the template's correlation with each symmetry-rotated copy of itself
(`symmetry_correlations`, on the volume Fourier-cropped to 96 voxels) must reach
`min_symmetry_correlation` (default 0.9; simulated templates on their axes give
0.97-0.99, templates whose axes are off by a few degrees 0.3-0.85). If not, the error
reports where the axes are (`find_symmetry_frame`: principal axes of the density, refined
to the largest correlation) as a rotation `Q`, and what to do:

* rotate the atomic model by `Q^T` about the volume centre and simulate it again (the
  best template), or
* `panther-em symmetry` (below) with `aligned_output`: the volume resampled as
  `V(Q x)`, or
* search the template as C1.

```yaml
# symmetry.yaml: check a template, find its axes, optionally write it aligned
volume: template.mrc
symmetry: D3
output: symmetry_report.json
aligned_output: template_D3aligned.mrc   # optional
```

## 3. What changes

* **Orientations** (`orientations.healpix_orientations(nside, symmetry)`,
  `symmetry.asymmetric_unit`): the HEALPix pixels whose centres lie in the unit. When
  `n` divides `4 nside` (C2, C4, D2, D4) the grid is invariant under the group and the
  unit holds exactly `12 nside^2 / |G|` pixels. For other `n` (C3, D3, C5, ...) the unit's
  edges cut pixel rings: up to ~1 % more pixels at nside 32, and along the edges a
  covering radius up to ~20 % larger than the grid's (99.9th percentile within 4 %).
* **Coarser levels** (`healpix_level_ids`, `level_rows`): one orientation per coarser
  pixel that holds any (its smallest pixel id; on a whole grid the first NESTED child,
  as before).
* **Local stages** (`LocalHypotheses.build(..., symmetry=)`): a neighbour outside the
  unit is searched as its symmetry mate inside it (`symmetry.pixel_mates`; exact on an
  invariant grid, the nearest unit pixel to a mate otherwise). Every in-plane angle is
  searched, so the mate's own angle needs no bookkeeping.
* **The decomposition** records `symmetry`; the searcher refuses a symmetric
  decomposition whose orientations are not the unit.
* **The null** (`null_model.predict_null`, `healpix_nside`): the hypotheses counted are
  the unit's. The field's correlations are sampled as before (Haar-random rotations: `g R`
  projects as `R`, so random rotations of the unit are distributed as random rotations).
  The refined null's grid neighbours outside the unit are their mates inside
  (`canonical_orientations`, in-plane angle included).
* **`export`**: unchanged; its orientations are already the unit's, and
  `total_projections` / `total_orientations` count the unit's hypotheses.

## 4. The polar grid's centre (upstream #16)

The search turns a template in plane by shifting its polar samples, which rotates it
about the polar grid's centre. On main that centre is the projections' rotation centre
`(h // 2, w // 2)` (#16). On branches cut before #16 it is `((h - 1) / 2, (w - 1) / 2)`,
so every in-plane turn also shifts the template by up to a pixel. For C1 searches and
for the `Cn` part of a group (whose mates keep their in-plane angle) this only moves
peaks by up to a pixel. A `Dn` two-fold's mate, however, is the unit's template turned by
180 degrees, which there is shifted by a pixel in x and y relative to the C1 search's own
projection of that view. The tests show both (`tests/test_symmetry.py`): on a toy D4
search the unit's peaks match the C1 search's within 0.03 z at the same pixel with
#16, and only in place (up to 1.5 px) and loosely in z without it.

## 5. Tests

`tests/test_symmetry.py` (CPU, ~30 s):

* the groups (closure, axes, torch-so3's ranges) and `canonical_orientations` (an
  equivalent orientation in the unit, idempotent, psi on its 0/360 edge, the Dn
  two-fold's 180 degree turn of psi, the Dn equator);
* units are `|G|` times smaller than the whole grid (exactly when invariant) and cover
  SO(3)/G: every random rotation has a mate within the C1 grid's covering radius of a
  unit pixel (25 % more along the edges of non-invariant units);
* level rows and local neighbourhoods map outside pixels to their mates, and an
  invariant grid's neighbourhood of a unit pixel is the C1 neighbourhood mapped into the
  unit;
* Panther's projector puts the group on the left (`g R`, not `R g`);
* the template check passes symmetric toy volumes, fails rotated ones and recovers the
  rotation;
* end to end on the synthetic pipeline with a D4 toy template: the C4 unit's search
  equals the C1 search (same pixels per stage, z within 0.003, best orientations that
  are mates), the D4 unit's search finds the C1 peaks, and the analytic null counts 48
  and 24 orientations instead of 192, with lower cuts.

The fixture computes projections with float64 Euler angles: in float32 a view at
`theta = 90` exactly gets a rotation whose x row is `-1e-8` rather than 0, which flips
torch-fourier-slice's half-volume lookup and makes equatorial views differ from their
own symmetry mates (in any search, symmetric or not).

## 6. Validation on real data

See the pull request: an in situ yeast lamella micrograph (300 kV, K3) searched with a
D3 and a D2 template, each as C1 and in its unit, and phase-randomised copies of it
searched with both.
