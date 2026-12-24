# A template whose size follows the exposure

A particle's apparent size can change by about a percent while the movie is recorded, so
one template does not fit every frame. With `template_scale`, the search compares each
group of frames with a template of its own size.

**It is off by default.** The frame weights already put most of the signal early, where
the size has changed least, so correcting it changes scores little. It also makes the
last stage slower. It may matter more for specimens that charge strongly, or at high
defocus.

## Config

```yaml
particle_radius: 100.0
template_scale: template_scale.json   # one line for the data set
micrographs:
  - path: my_movie.mrc
    defocus_u: 9600.0
    defocus_v: 9400.0
    group_sums: my_movie_group_sums.mrc
    depth_motion: my_movie_depth_motion.json   # optional
```

Every micrograph needs `group_sums` ([one image per defocus plane](plane_images.md#from-frame-groups)).
RIPPLE writes `template_scale.json`. Three keys are read: `intercept` and `slope`, with
`scale(e) = intercept + slope * e` in percent at the exposure `e` (e⁻/Å²), and
`exposure_range`, which the groups must lie in.

**Sign.** The particle's image at `r`, from its own center, is the template's projection
at `(1 + scale / 100) r`. So a positive scale is a particle smaller than the template.

**The scale belongs to the template.** Never apply it to the micrograph as a
magnification, which would also move the particles.

## What it does

- Groups of frames whose scales differ by at most 0.2 % share one template size. The
  sizes used are written to `search_summary.json` as `template_scale_percent`.
- Only the last stage uses them. Its scores are the ones reported, and the earlier stages
  only choose which pixels it sees. Those stages search the planes' sums with the
  ordinary template.
- A stretch acts on the radius only. The decomposition's weights stay as they are and
  only its image-side kernels are resampled, so no new decomposition is needed. The
  groups' features are added before the search over orientations.
- The error tables, noise model and thresholds stay those of the ordinary template.

With a scale of zero, the search is the one without the option, bit for bit.

## Cost

Each plane needs one image per template size. They are kept in host memory: 4 bytes per
pixel, per plane and per size. In the last stage, the images are read and resampled once
per template size, and the features are contracted once.
