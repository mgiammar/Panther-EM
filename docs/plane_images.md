# One image per defocus plane

Frame alignment gives every particle at an image position the same shift. A specimen
that tilts a little under the beam also moves its particles by an amount proportional to
their depth, so the sum of the frames is sharp at one depth and blurred at others.

A search already evaluates planes of defocus, and defocus is depth. So each plane can be
searched on its own sum of the movie, corrected for the motion at that plane's depth.
Panther-EM reads these sums from files. RIPPLE writes them (`depth_sums` in its resum
program), and any program that writes the same layout works. Or it makes them itself from
the movie's sum in groups of frames (`group_sums`, [below](#from-frame-groups)).

## Config

```yaml
particle_radius: 100.0          # Angstroms; needed with plane_images
defocus_offsets: [-400.0, -200.0, 0.0, 200.0, 400.0]
micrographs:
  - path: my_movie.mrc          # the ordinary sum
    defocus_u: 9600.0
    defocus_v: 9400.0
    plane_images: my_movie_depth_sum_planes.csv
```

`plane_images` is a table with one row per image. Two of its columns are read:

| Column | Meaning |
|---|---|
| `file` | an MRC next to the table, the same size as `path` |
| `defocus` | the absolute defocus the image was made for (Å) |

Each searched plane, `(defocus_u + defocus_v) / 2 + offset`, takes the row within 1 Å of
it. Make the images with the search's own defocus and offsets. The run stops before any
work if a plane has no image, or if an image has another size. It stops during the
search if an image does not correlate with `path`, that is, if it belongs to another
micrograph. The table may hold planes the search does not use.

Entries with and without `plane_images` can be mixed. Without it, nothing changes.

## From frame groups

Instead of `plane_images`, an entry can name its sum split into groups of frames, and the
movie's motion with depth. The search then shifts the groups for each plane itself, so
the planes can be changed without making new images.

```yaml
micrographs:
  - path: my_movie.mrc
    defocus_u: 9600.0
    defocus_v: 9400.0
    group_sums: my_movie_group_sums.mrc       # a stack; my_movie_group_sums_groups.csv
    depth_motion: my_movie_depth_motion.json  #   next to it
```

| File | What is read |
|---|---|
| `<name>.mrc` | one image per group; together they add up to `path` |
| `<name>_groups.csv` | `exposure_start`, `exposure_end` (e⁻/Å²) and `weight`, the group's share of the sum |
| `<movie>_depth_motion.json` | RIPPLE's splines: a particle at `p` in the sum is at `p + shift + gradient * (defocus - reference_defocus)` in the group |

The displacements are centered under the groups' weights, so no plane moves as a whole.
Motion within a group is not corrected, so make the groups short (about 1 e⁻/Å²).
Whatever `path` holds beyond the groups is added to every plane unshifted. Its rms,
relative to the micrograph's, is written to `search_summary.json` as
`group_rest_fraction`. It should be small. The run stops if the groups do not add up to
`path`.

The groups also allow one more correction, off by default: a
[template whose size follows the exposure](template_scale.md).

## What still comes from the ordinary sum

The whitening filter, the constants of the image normalization, the noise curves and
level map of the threshold test, the mask and the thresholds. Each plane image goes
through exactly the ordinary sum's preparation, with its constants, and is then filtered
by its plane's CTF. The `whitening` program takes the ordinary sums only.

Plane images are read and prepared when a stage first needs them, one at a time, then
kept in host memory (4 bytes per pixel and plane). The micrograph cache
(`cache_micrographs`) is neither read nor written for these entries.

## Noise level between planes

A pixel's z-score divides by a spread pooled over orientations and planes. Shifting the
frames differently in each plane smears the specimen's own structure in the planes far
from its depth. That lowers the pooled spread, and scores rise everywhere, whichever way
the specimen is taken to tilt.

So each plane is scaled, pixel by pixel, to the local noise power that the ordinary sum
has in that same plane. The local power is the image under the plane's CTF and the
templates' rms whitened spectrum, squared and averaged over a disk of `particle_radius`.
The factor is limited to 0.8-1.25. Its mean over the image is written to
`search_summary.json` for each plane, as `plane_noise_scale` (`null`: a plane no stage
searched). A value at a limit means that the images do not fit together.

## Null calibration

A null calibrated on the ordinary sum gives thresholds that are slightly too low for a
search on plane images. The images of neighbouring planes hold differently shifted
frames, so their noise is less alike than that of one image under two CTFs. The search
then takes the maximum over slightly more independent values. The difference grows with
the tilt.

## Refinement

`export` keeps the ordinary sum as `micrograph_path`. The CTF, the whitening and every
other table refer to that image, and one path per micrograph is what groups its
particles. The image each particle was found on is in one more column,
`panther_plane_image`, present only when a search used `plane_images` (there is no such
file with `group_sums`).

Leopard-EM's refinement therefore scores the particles on the ordinary sum, without the
depth correction. Refined scores are lower than the search's for particles far from the
mean depth, and a cut on refined scores can lose some that only the plane images show.
Refining on `panther_plane_image` instead has not been tested. Leopard-EM would whiten
and normalize each image by itself, without the noise matching above.

## Subtracted particles

If other particles were subtracted before the search, they must be subtracted from every
frame where that frame shows them, and the plane images made from those frames.
Subtracted at their mean position, they reappear in the planes of other depths.
