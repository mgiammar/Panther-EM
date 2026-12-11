"""1-D spectra on ``torch_fourier_filter``'s frequency axis and their DFT grids."""

from __future__ import annotations

import torch
from torch_fourier_filter.utils import curve_1dim_to_ndim
from torch_fourier_filter.whitening import (
    calculate_num_freq_bins,
    power_spectral_density,
)
from torch_grid_utils.fftfreq_grid import fftfreq_grid

CORNER_FREQ = 2**0.5 / 2  # the 2-D Fourier corner, the end of the frequency axis


def frequency_axis(
    num_freq_bins: int, device: torch.device | str | None = None
) -> torch.Tensor:
    """The ``(F,)`` frequency axis ``torch_fourier_filter`` bins spectra on."""
    return torch.linspace(0.0, CORNER_FREQ, num_freq_bins, device=device)


def edge_taper_window(
    shape: tuple[int, int],
    edge_taper: float,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Separable cosine roll-off over the outer ``edge_taper`` of each side.

    A Tukey window: 1 in the interior, falling to 0 over ``round(edge_taper * n)``
    samples at each end of each axis.

    Parameters
    ----------
    shape : tuple[int, int]
        ``(H, W)``.
    edge_taper : float
        Width of the roll-off at each edge as a fraction of the axis, in ``[0, 0.5]``.
    device : torch.device or str, optional
        Where the window is returned.

    Returns
    -------
    torch.Tensor
        ``(H, W)`` float32 window.
    """
    if not 0.0 <= edge_taper <= 0.5:
        raise ValueError("edge_taper must lie in [0, 0.5]")

    axes = []
    for n in shape:
        w = torch.ones(n, dtype=torch.float32, device=device)
        width = round(edge_taper * n)
        if width > 0:
            t = (torch.arange(width, dtype=torch.float32, device=device) + 0.5) / width
            ramp = 0.5 * (1.0 - torch.cos(torch.pi * t))
            w[:width] = ramp
            w[n - width :] = torch.minimum(w[n - width :], ramp.flip(0))
        axes.append(w)

    return axes[0][:, None] * axes[1][None, :]


def amplitude_spectrum_1d(
    image: torch.Tensor,
    *,
    num_freq_bins: int | None = None,
    edge_taper: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RMS amplitude spectrum of a real image.

    The DFT treats the image as periodic, so any step between opposite edges (an
    intensity gradient or a feature cut by the border) adds a streak along the
    ``kx = 0`` and ``ky = 0`` axes whose power falls off only as ``1 / k^2``. On
    micrographs with such gradients it can dominate the lowest bins and make their
    whitening far too strong. ``edge_taper > 0`` rolls the mean-subtracted image off to
    zero at its edges first (:func:`edge_taper_window`) and divides the spectrum by the
    window's RMS, so a stationary image keeps its level.

    Parameters
    ----------
    image : torch.Tensor
        ``(H, W)`` real image.
    num_freq_bins : int, optional
        Bins of the axis; defaults to ``calculate_num_freq_bins`` of the shape.
    edge_taper : float, optional
        Roll-off width at each edge as a fraction of the axis, in ``[0, 0.5]``.
        Defaults to 0 (no taper).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``freq (F,)`` and ``spectrum (F,)``, float32.
    """
    if image.dim() != 2 or image.is_complex():
        raise ValueError(
            f"image must be a real (H, W) tensor, got {tuple(image.shape)}"
        )

    if not 0.0 <= edge_taper <= 0.5:
        raise ValueError("edge_taper must lie in [0, 0.5]")

    shape = (int(image.shape[0]), int(image.shape[1]))

    if num_freq_bins is None:
        num_freq_bins = calculate_num_freq_bins(shape)

    x = image.to(torch.float32)
    rms = 1.0
    if edge_taper > 0.0:
        window = edge_taper_window(shape, edge_taper, device=x.device)
        x = (x - x.mean()) * window
        rms = float(window.square().mean().sqrt())

    # a CUDA rfft2 result is not contiguous; power_spectral_density flattens with view
    dft = torch.fft.rfft2(x).contiguous()
    dft[0, 0] = 0.0
    spectrum = power_spectral_density(dft, rfft=True, num_freq_bins=num_freq_bins)

    return frequency_axis(num_freq_bins, device=spectrum.device), spectrum / rms


def whitening_curve(
    spectrum: torch.Tensor, freq: torch.Tensor, max_freq: float | None = 0.5
) -> torch.Tensor:
    """``1 / spectrum`` with a normalization to the maximum value below ``max_freq``.

    Parameters
    ----------
    spectrum : torch.Tensor
        ``(F,)`` amplitude spectrum.
    freq : torch.Tensor
        ``(F,)`` its frequency axis.
    max_freq : float, optional
        Frequency above which the filter is 1 (``None``: nowhere). Defaults to 0.5.

    Returns
    -------
    torch.Tensor
        ``(F,)`` filter.
    """
    if tuple(spectrum.shape) != tuple(freq.shape):
        raise ValueError("spectrum and freq must have the same shape")

    curve = torch.where(spectrum == 0, torch.zeros_like(spectrum), 1 / spectrum)
    above = (
        torch.zeros_like(curve, dtype=torch.bool)
        if max_freq is None
        else freq.to(curve.device) > max_freq
    )
    curve = curve / curve[~above].max()

    return torch.where(above, torch.ones_like(curve), curve)


def curve_to_grid(
    curve: torch.Tensor,
    freq: torch.Tensor,
    shape: tuple[int, int],
    *,
    rfft: bool = True,
    fftshift: bool = False,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """A filter curve on the DFT grid of ``shape`` (1 beyond the axis, as a filter).

    Parameters
    ----------
    curve : torch.Tensor
        ``(F,)`` filter values.
    freq : torch.Tensor
        ``(F,)`` their frequency axis.
    shape : tuple[int, int]
        Real-space ``(H, W)`` of the grid.
    rfft, fftshift : bool, optional
        Grid layout, as ``fftfreq_grid``.
    device : torch.device or str, optional
        Where the grid is returned.

    Returns
    -------
    torch.Tensor
        The grid, float32.
    """
    grid = fftfreq_grid(image_shape=shape, rfft=rfft, fftshift=fftshift, norm=True)
    out = curve_1dim_to_ndim(
        curve.cpu(), freq.cpu(), grid, fill_lower=1.0, fill_upper=1.0
    )
    return out.to(device) if device is not None else out
