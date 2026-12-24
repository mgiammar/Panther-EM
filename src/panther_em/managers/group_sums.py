"""Plane images made from a movie's sum in groups of frames.

A search that is given the groups (:class:`~.ripple.FrameGroups`) shifts them itself:
the image of a plane is the sum of the groups, each moved back by where a particle at
that depth is in it. The groups can also be added in several parts, one per template
size (:mod:`~panther_em.search.stretch`).
"""

from __future__ import annotations

import math
from functools import cached_property
from typing import TYPE_CHECKING

import mrcfile
import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from panther_em.managers.ripple import FrameGroups


class GroupSums:
    """Sums of shifted frame groups, on the ordinary sum's device.

    Parameters
    ----------
    groups : FrameGroups
        The group images (read one at a time, never held together).
    ordinary : torch.Tensor
        ``(H, W)`` ordinary sum, as the search reads it. What it holds beyond the groups
        (:attr:`rest`: a fill outside the beam, say) is added to every sum unshifted.
    shift : np.ndarray
        ``(D, g, 2)`` displacement (y, x) of a particle on each plane in each group,
        pixels: a particle at ``p`` in the sum is at ``p + shift`` in the group.
    invert : bool
        Whether ``ordinary`` was read with its contrast inverted.
    """

    def __init__(
        self,
        groups: FrameGroups,
        ordinary: torch.Tensor,
        shift: np.ndarray,
        *,
        invert: bool = False,
    ) -> None:
        self.groups = groups
        self.ordinary = ordinary
        self.shift = shift
        self.invert = invert
        self.shape = (int(ordinary.shape[0]), int(ordinary.shape[1]))
        device = ordinary.device
        self._ky = torch.fft.fftfreq(self.shape[0], device=device)[:, None]
        self._kx = torch.fft.rfftfreq(self.shape[1], device=device)[None]

    def _spectra(self, members: Sequence[int]) -> Iterator[tuple[int, torch.Tensor]]:
        """``(g, rfft2)`` of the groups ``members``, each with its mean subtracted."""
        with mrcfile.mmap(self.groups.path, mode="r", permissive=True) as mrc:
            stack = mrc.data.reshape(-1, *self.shape)  # one section reads as 2-D
            for g in members:
                image = torch.from_numpy(np.array(stack[g], dtype=np.float32))
                image = (image - image.mean()).to(self.ordinary)
                yield g, torch.fft.rfft2(-image if self.invert else image)

    @cached_property
    def rest(self) -> torch.Tensor:
        """rfft2 of the ordinary sum minus the unshifted groups."""
        out: torch.Tensor = torch.fft.rfft2(self.ordinary)
        for _, spectrum in self._spectra(range(len(self.groups.weight))):
            out -= spectrum
        return out

    @cached_property
    def rest_fraction(self) -> float:
        """Rms of :attr:`rest` over the ordinary sum's."""
        rest = torch.fft.irfft2(self.rest, s=self.shape)
        return float(rest.square().mean().sqrt() / self.ordinary.square().mean().sqrt())

    def sums(self, d: int, parts: Sequence[Sequence[int]]) -> torch.Tensor:
        """``(len(parts), H, W)`` sums for plane ``d``, one per list of groups.

        :attr:`rest` is split over the parts by the groups' weights.
        """
        out = torch.empty((len(parts), *self.shape), device=self.ordinary.device)
        for i, part in enumerate(parts):
            total = self.rest * float(self.groups.weight[list(part)].sum())
            for g, spectrum in self._spectra(part):
                dy, dx = (float(v) for v in self.shift[d, g])
                if dy != 0.0 or dx != 0.0:  # group(p + shift)
                    phase = 2j * math.pi * (self._ky * dy + self._kx * dx)
                    spectrum = spectrum * torch.exp(phase)
                total = total + spectrum
            out[i] = torch.fft.irfft2(total, s=self.shape)
        return out
