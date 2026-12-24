"""A template whose size changes with the exposure.

A particle's image can grow or shrink a little while the movie is recorded. At exposure
``e`` it is the template's projection at ``(1 + s(e) / 100) r`` from the particle's own
center, ``s`` in percent (positive: a smaller particle). The frames are put in groups of
nearly equal ``s`` (:func:`scale_groups`), each group gets the kernels of its own
template size, and the groups' features are added.

A stretch acts on the radius only. It commutes with in-plane rotation, so the
decomposition's orientation weights stay as they are and only the kernels change. A
kernel ``K`` is a basis vector of *whitened* projections, ``W`` times a projection's.
So the stretched kernel is ``W R W^-1 K``, with ``R`` the resampling ``f(r) -> f((1 + s)
r)``.
In Fourier space ``R`` maps ``F(k)`` to ``F(k / (1 + s))`` (and a constant), hence::

    W R W^-1 K = D * (R K),        D(k) = W(k) / W(k / (1 + s))

``D`` is close to 1 and is applied to the group's image
(:meth:`~panther_em.filters.WhiteningFilter.stretch_filter`); ``R`` is a real matrix on
each image axis, applied to the kernels, or transposed to the boxes
(:class:`TemplateStretch`). The identity is exact for a smooth ``W``. The bin-to-bin
noise of a measured whitening curve leaves an error, far below what ignoring the stretch
costs.

The size belongs to the template. Resampling the micrograph instead would also move the
particles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

SCALE_STEP = 0.2
"""Percent: the widest range of scales that shares one set of kernels."""

CROP_RADII = 1.4
"""Half-width, in particle radii, of the central part of the box that is resampled. The
whitened projection's faint tails beyond it are kept, at their unscaled size."""


def scale_groups(
    percent: Sequence[float], weight: Sequence[float]
) -> tuple[list[list[int]], list[float]]:
    """Frames of nearly equal scale: ``(members, percent)`` of each group.

    The range of ``percent`` is cut into equal intervals of at most
    :data:`SCALE_STEP`. A group's scale is the mean of its frames', by ``weight``.
    """
    low, high = min(percent), max(percent)
    n = max(1, math.ceil((high - low) / SCALE_STEP - 1e-9))
    width = max((high - low) / n, 1e-12)
    members: dict[int, list[int]] = {}
    for i, p in enumerate(percent):
        members.setdefault(min(int((p - low) / width), n - 1), []).append(i)
    groups = sorted(members.values())
    means = []
    for group in groups:
        total = sum(weight[i] for i in group)
        means.append(
            sum(weight[i] * percent[i] for i in group) / total
            if total > 0
            else sum(percent[i] for i in group) / len(group)
        )
    return groups, means


def resampling_matrix(n: int, percent: float, size: int | None = None) -> torch.Tensor:
    """``(size, size)`` float32 ``R``: ``(R f)[i] = f((1 + percent / 100) x_i)``.

    ``x_i = i - n // 2`` on an axis of ``n`` samples, exact for a signal below the
    Nyquist frequency that vanishes at the ends. ``size`` keeps the central part.
    """
    size = n if size is None else size
    start = n // 2 - size // 2
    x = torch.arange(start, start + size, dtype=torch.float64) - n // 2
    t = (1.0 + percent / 100.0) * x[:, None] - x[None, :]
    terms = 2 * ((n - 1) // 2) + 1  # integers |k| < n / 2
    below = torch.sin(math.pi * t / n)
    whole = below.abs() < 1e-9
    kernel = torch.sin(math.pi * terms * t / n) / below.where(~whole, 1.0)
    return (kernel.where(~whole, float(terms)) / n).float()


@dataclass(frozen=True, eq=False)
class TemplateStretch:
    """The template size of each frame group, on the template box.

    Build with :meth:`create`.

    Parameters
    ----------
    percent : tuple[float, ...]
        Scale of each group.
    box_shape : tuple[int, int]
        ``(kH, kW)``.
    rows, cols : torch.Tensor
        ``(G, h, h)`` and ``(G, w, w)`` float32 resampling matrices of the central
        ``(h, w)`` part of the box.
    """

    percent: tuple[float, ...]
    box_shape: tuple[int, int]
    rows: torch.Tensor
    cols: torch.Tensor

    @classmethod
    def create(
        cls,
        percent: Sequence[float],
        box_shape: tuple[int, int],
        radius: float,
        device: torch.device | str = "cpu",
    ) -> TemplateStretch:
        """The stretch of a particle of ``radius`` pixels."""
        half = math.ceil(CROP_RADII * radius)
        rows, cols = (
            torch.stack(
                [resampling_matrix(n, p, min(n, 2 * half)) for p in percent]
            ).to(device)
            for n in box_shape
        )
        return cls(tuple(float(p) for p in percent), box_shape, rows, cols)

    @property
    def n_groups(self) -> int:
        """Frame groups ``G``."""
        return len(self.percent)

    @property
    def _crop(self) -> tuple[slice, slice]:
        starts = [
            n // 2 - int(m.shape[-1]) // 2
            for n, m in zip(self.box_shape, (self.rows, self.cols), strict=True)
        ]
        return (
            slice(starts[0], starts[0] + int(self.rows.shape[-1])),
            slice(starts[1], starts[1] + int(self.cols.shape[-1])),
        )

    def kernels(self, kernels: torch.Tensor, g: int) -> torch.Tensor:
        """``R_g K`` of ``(n, kH, kW)`` complex64 kernels."""
        if self.percent[g] == 0.0:
            return kernels
        r, c = self._crop
        out = kernels.clone()
        part = kernels[:, r, c]
        rows, cols = self.rows[g], self.cols[g].T
        out[:, r, c] = torch.complex(rows @ part.real @ cols, rows @ part.imag @ cols)
        return out

    def boxes(self, boxes: torch.Tensor) -> torch.Tensor:
        """``sum_g R_g^T box_g`` of ``(G, N, kH, kW)`` float32 boxes -> ``(N, kH, kW)``.

        Its features under the ordinary kernels are the sum of the groups' features
        under their own.
        """
        r, c = self._crop
        out = boxes.sum(0)
        for g, percent in enumerate(self.percent):
            if percent != 0.0:
                part = boxes[g][:, r, c]
                out[:, r, c] += self.rows[g].T @ part @ self.cols[g] - part
        return out
