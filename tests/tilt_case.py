"""A movie of a specimen that tilts a little, shared by the plane image tests.

Every frame ``f`` shows a layer at defocus offset ``z`` displaced by ``g_f z``, with the
mean of ``g_f`` zero. The ordinary sum adds the frames as they are, so it blurs what
lies far from offset 0; a plane's sum first moves the frames back by ``g_f`` times the
plane's offset.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from noise_case import BOX, colored, decompose
from torch_grid_utils.fftfreq_grid import fftfreq_grid

from panther_em.approximation import compute_error_tables
from panther_em.decomposition.projections import (
    generate_projection_batch,
    precompute_volume_dft,
)
from panther_em.filters import WhiteningFilter, ctf_planes

SHAPE = (160, 160)
PIXEL_SIZE = 1.5
DEFOCUS = 12000.0
OFFSETS = (-3000.0, 0.0, 3000.0)
N_FRAMES = 9
TILT = np.linspace(-1.0, 1.0, N_FRAMES) * 2.5 / 3000.0  # pixels per Angstrom of depth
RECT = (0, 0, 17, 6)
RADIUS = 9.0  # pixels


def shifted(image: torch.Tensor, dx: float) -> torch.Tensor:
    """``image`` with its content moved by ``dx`` pixels along x (periodic)."""
    kx = torch.fft.rfftfreq(image.shape[-1])[None]
    phase = torch.exp(-2j * np.pi * kx * dx)
    return torch.fft.irfft2(torch.fft.rfft2(image) * phase, s=image.shape[-2:])


def planes_ctf() -> torch.Tensor:
    return ctf_planes(SHAPE, [DEFOCUS + o for o in OFFSETS], pixel_size=PIXEL_SIZE)


def structure(seed: int) -> torch.Tensor:
    """Dense static structure at offset 0: low-pass noise under that plane's CTF."""
    r = fftfreq_grid(image_shape=SHAPE, rfft=True, fftshift=False, norm=True)
    x = torch.randn(SHAPE, generator=torch.Generator().manual_seed(seed))
    x = torch.fft.irfft2(torch.fft.rfft2(x) * torch.exp(-((r / 0.12) ** 2)), s=SHAPE)
    x = torch.fft.irfft2(torch.fft.rfft2(x) * planes_ctf()[1], s=SHAPE)
    return x / x.std()


def particle(volume, plane: int, top_left: tuple[int, int]) -> torch.Tensor:
    """One projection of the case's template (row 2), under the CTF of ``plane``."""
    dft, edge, pad = precompute_volume_dft(torch.as_tensor(volume))
    phi, theta = np.linspace(0.0, 300.0, 6), np.linspace(10.0, 80.0, 6)
    angles = [torch.tensor([float(a[2])]) for a in (phi, theta)]
    proj = generate_projection_batch(dft, edge, pad, *angles, torch.zeros(1))[0].float()
    canvas = torch.zeros(SHAPE)
    r, c = top_left
    canvas[r : r + BOX, c : c + BOX] = (proj - proj.mean()) / proj.std()
    return torch.fft.irfft2(torch.fft.rfft2(canvas) * planes_ctf()[plane], s=SHAPE)


class Movie(NamedTuple):
    frames: torch.Tensor

    @property
    def ordinary(self) -> torch.Tensor:
        return self.frames.sum(0)

    def planes(self, sign: float = 1.0) -> list[torch.Tensor]:
        """One sum per plane; ``sign=-1`` takes the specimen to tilt the wrong way."""
        return [
            sum(
                shifted(f, -sign * g * o)
                for f, g in zip(self.frames, TILT, strict=True)
            )
            for o in OFFSETS
        ]


def movie(seed: int, *, layers=()) -> Movie:
    """Noise frames plus ``(offset, image)`` layers that move with the tilt."""
    frames = []
    for f, g in enumerate(TILT):
        frame = colored(SHAPE, 1000 * seed + f)
        for offset, image in layers:
            frame = frame + shifted(image, g * offset) / N_FRAMES
        frames.append(frame)
    return Movie(torch.stack(frames))


def template_case(image: torch.Tensor):
    """``(whitening, volume, template, table)`` of a data set of this one micrograph."""
    whitening = WhiteningFilter.from_images(
        [("m", image)], band_cutoff=0.35, band_falloff=0.05
    )
    volume, template = decompose(whitening.template_filter((BOX, BOX))[None])
    table = compute_error_tables(volume, template.reconstructor, [RECT], whitening)
    return whitening, volume, template, table
