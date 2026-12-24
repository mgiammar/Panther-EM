"""A separate search image for each defocus plane.

Defocus is depth. In a specimen that tilts a little under the beam, particles at
different depths move differently, and one sum of the movie's frames is sharp at one
depth only. A search can therefore be given one sum per defocus plane, each corrected
for the motion at that plane's depth (:class:`PlaneImages`).

Everything else stays that of the *ordinary* sum, the micrograph itself: the whitening
filter, the constants of its normalization (:class:`~.micrograph.ImagePreparation`), the
noise-model curves, the level map and the thresholds.

**Noise level.** A pixel's z-score divides by a spread pooled over orientations *and
planes*. Frames that are shifted differently in each plane smear the specimen's own
structure in the planes far from its depth. That lowers the pooled spread and raises
the scores everywhere, whichever way the specimen is taken to tilt. So each plane is
scaled, pixel by pixel, to the noise power the ordinary sum has in that same plane::

    plane * sqrt(power(ordinary) / power(plane)),   limited to NOISE_SCALE_LIMITS

where ``power`` is the image under the plane's CTF and the templates' rms spectrum,
squared and averaged over a disk of the particle's size: the local variance a template
sees.

**Template size.** Optionally each plane also comes in groups of frames that add up to
its image, each with its own template size (:mod:`~.stretch`). Only a search's last
stage, whose scores are reported, uses the groups.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from panther_em.search.micrograph import disk_mean

if TYPE_CHECKING:
    from collections.abc import Callable

    from panther_em.search.stretch import TemplateStretch

NOISE_SCALE_LIMITS = (0.8, 1.25)
"""Range of the factor that matches a plane's noise to the ordinary sum's."""

POWER_FLOOR = 1e-6
"""Local power floor, relative to its mean (empty regions keep a factor of 1)."""


def centered_disk(radius: float) -> torch.Tensor:
    """``(n, n)`` bool disk of ``radius`` pixels, ``n`` odd."""
    r = int(radius)
    axis = torch.arange(-r, r + 1)
    return axis[:, None] ** 2 + axis[None, :] ** 2 <= radius**2


@dataclass(frozen=True, eq=False)
class PlaneImages:
    """One image per defocus plane of a micrograph, prepared when a search needs it.

    Parameters
    ----------
    load : callable
        ``d -> (H, W)`` float32 search image of plane ``d``: prepared as the ordinary
        image was, with the ordinary image's constants, before any CTF.
    n_planes : int
        Defocus planes ``D``.
    weight : torch.Tensor
        ``(H, W // 2 + 1)`` rms whitened spectrum of the templates (its overall scale
        does not matter).
    disk : torch.Tensor
        Bool disk of the particle's size (:func:`centered_disk`).
    stretch : TemplateStretch, optional
        The template size of each frame group.
    load_groups : callable, optional
        With ``stretch``: ``d -> (G, H, W)``, the frame groups that add up to
        ``load(d)``, prepared alike.
    group_filter : callable, optional
        With ``stretch``: ``g -> (H, W // 2 + 1)``, the group's filter ``D_g``.

    Attributes
    ----------
    noise_scale : dict[int, float]
        Mean over the image of the factor applied to each plane prepared so far.
    """

    load: Callable[[int], torch.Tensor]
    n_planes: int
    weight: torch.Tensor
    disk: torch.Tensor
    stretch: TemplateStretch | None = None
    load_groups: Callable[[int], torch.Tensor] | None = None
    group_filter: Callable[[int], torch.Tensor] | None = None
    noise_scale: dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate (never coerce)."""
        if self.n_planes < 1:
            raise ValueError("n_planes must be >= 1")
        if self.weight.dim() != 2 or self.weight.is_complex():
            raise ValueError("weight must be a real (H, W // 2 + 1) grid")
        if self.disk.dim() != 2 or self.disk.dtype is not torch.bool:
            raise ValueError("disk must be a 2-D bool tensor")
        grouped = (self.stretch, self.load_groups, self.group_filter)
        if any(x is None for x in grouped) != all(x is None for x in grouped):
            raise ValueError("stretch, load_groups and group_filter go together")

    def filtered(
        self, d: int, ordinary: torch.Tensor, ctf: torch.Tensor
    ) -> torch.Tensor:
        """``(H, W)`` plane ``d`` under ``ctf``, at the ordinary image's noise level.

        Parameters
        ----------
        d : int
            The plane.
        ordinary : torch.Tensor
            ``(H, W)`` float32 ordinary search image; the work is done on its device.
        ctf : torch.Tensor
            ``(H, W // 2 + 1)`` rfft filter of the plane.
        """
        shape = self._check(d, ordinary)
        image = self.load(d).to(ordinary)
        if tuple(image.shape) != shape:
            raise ValueError(
                f"the image of plane {d} is {tuple(image.shape)}, the ordinary sum "
                f"{shape}"
            )
        spectrum = torch.fft.rfft2(image) * ctf
        del image
        scale = self._noise_scale(d, spectrum, ordinary, ctf)
        out: torch.Tensor = torch.fft.irfft2(spectrum, s=shape) * scale
        return out

    def filtered_groups(
        self, d: int, ordinary: torch.Tensor, ctf: torch.Tensor
    ) -> torch.Tensor:
        """``(G, H, W)`` frame groups of plane ``d``, each under ``ctf`` and ``D_g``.

        All at the noise scale of their sum, the plane's image (:meth:`filtered`).
        """
        shape = self._check(d, ordinary)
        if self.stretch is None or self.load_groups is None:
            raise ValueError("these plane images have no frame groups")
        assert self.group_filter is not None  # validated together
        groups = self.load_groups(d).to(ordinary)
        if tuple(groups.shape) != (self.stretch.n_groups, *shape):
            raise ValueError(
                f"the frame groups of plane {d} are {tuple(groups.shape)}, expected "
                f"{(self.stretch.n_groups, *shape)}"
            )
        total = torch.fft.rfft2(groups.sum(0)) * ctf
        scale = self._noise_scale(d, total, ordinary, ctf)
        for g in range(self.stretch.n_groups):
            filt = ctf * self.group_filter(g).to(ctf.device)
            groups[g] = torch.fft.irfft2(torch.fft.rfft2(groups[g]) * filt, s=shape)
        return groups.mul_(scale)

    def _check(self, d: int, ordinary: torch.Tensor) -> tuple[int, int]:
        if not 0 <= d < self.n_planes:
            raise ValueError(f"no image for plane {d}: there are {self.n_planes}")
        return int(ordinary.shape[0]), int(ordinary.shape[1])

    def _noise_scale(
        self,
        d: int,
        spectrum: torch.Tensor,
        ordinary: torch.Tensor,
        ctf: torch.Tensor,
    ) -> torch.Tensor:
        """``(H, W)`` factor that brings plane ``d`` to the ordinary noise power."""
        shape = (int(ordinary.shape[0]), int(ordinary.shape[1]))
        reference = self._local_power(torch.fft.rfft2(ordinary) * ctf, shape)
        power = self._local_power(spectrum, shape)
        floor = max(POWER_FLOOR * float(reference.mean()), 1e-30)
        scale = torch.sqrt(reference.clamp_min(floor) / power.clamp_min(floor))
        scale = scale.clamp(*NOISE_SCALE_LIMITS)
        self.noise_scale[d] = float(scale.mean())
        return scale

    def _local_power(
        self, spectrum: torch.Tensor, shape: tuple[int, int]
    ) -> torch.Tensor:
        """``(H, W)`` mean square over the disk of an image under the templates."""
        seen = torch.fft.irfft2(spectrum * self.weight.to(spectrum.device), s=shape)
        return disk_mean(seen.square(), self.disk.to(seen.device))
