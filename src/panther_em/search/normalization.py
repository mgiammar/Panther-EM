r"""After-CTF noise normalization: every ``(plane, template)`` hypothesis at one noise.

Why
---
Panther normalizes each whitened template projection ``m_n`` to unit variance
*before* the CTF and applies the CTF to the image, one plane per searched defocus
``d``. Under the coloured-noise model the noise variance of hypothesis ``(d, n)`` is
then

.. math:: e_{dn} = \sum_F \mathrm{noise}_{dF} \, P_{nF},

with :math:`P_{nF}` the ring power of template row ``n`` (its error table's
``reconstruction_autocorr``) and :math:`\mathrm{noise}_{dF}` the micrograph's noise
power under ``CTF_d`` (:attr:`~panther_em.search.micrograph.Micrograph.noise`; the
same product the stage-1 threshold test calls ``q_kept``). ``e`` varies with ``n``
(how much of a projection's power falls where the CTF passes it) and with ``d`` (the
CTF's own power). It does not depend on the in-plane angle for an isotropic CTF (a
rotation keeps ring sums); astigmatism is ignored.

The z-score divides every hypothesis by one pooled per-pixel sigma, so hypothesis
``h``'s null z has variance :math:`v_h = e_h / \bar e` instead of 1. A particle's z
moves by :math:`\sqrt{v_h}` (no change on average), but the maximum over millions of
noise hypotheses is drawn preferentially from those with :math:`v_h > 1`: with
:math:`v_h = 1 + \epsilon_h` of relative spread :math:`\sigma` the null tail at
threshold ``t`` is inflated by about :math:`\exp(t^4 \sigma^2 / 8)` and the
null-calibrated cut rises by about :math:`t^3 \sigma^2 / 8`. Leopard-EM and cisTEM
avoid this by normalizing each CTF-filtered projection, i.e. *after* the CTF.

What
----
``normalization: after_ctf`` (:class:`~panther_em.managers.search.SearchConfig`)
multiplies every hypothesis by

.. math:: s_{dn} = (e_{dn} / \bar e)^{-1/2},

the exact per-``(plane, template row)`` standardization (the generalized likelihood
ratio statistic of a template of unknown amplitude), computed per micrograph from
its own noise curves (:func:`normalize`; it sets
:attr:`Micrograph.hypothesis_scale <panther_em.search.micrograph.Micrograph>`). The
mean of ``e`` over the hypotheses is unchanged, so the z-score's scale is too. The
search carries the factor in three places:

* the dense loop's reduction multiplies every hypothesis's correlogram by
  :math:`s_{dn}` (the fused kernel after its in-plane maximum: ``max(s c) = s max(c)``
  and the moment sums take ``s`` and ``s^2``), from a per-loop buffer written per
  pass, so the captured graph and the GEMMs are unchanged;
* a local pass scales its neighborhood spectra and builds its closed-form moment
  forms per plane, :math:`Q_{dk} = \sum_n s_{dn}^2 (\cdot)` (built per micrograph,
  evaluated at the same cost);
* the threshold test multiplies ``q_kept`` and ``q_perp`` by :math:`s_{dn}^2`
  (``lam`` and ``rho`` are ratios).

The variance equalized is that of the correlation of the template's *kept* part
``m~`` in the final stage's feature rectangles (that stage's table), the correlation
the reported z-scores come from; earlier stages use the same factors, so their
threshold tests predict the same scaled correlation.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from panther_em.approximation.errors import PerSpatialFrequencyErrorTable
    from panther_em.search.micrograph import Micrograph


def template_power(table: PerSpatialFrequencyErrorTable) -> torch.Tensor:
    """``(N, F)`` float64 ring power of every row's kept template ``m~``."""
    return table.reconstruction_autocorr.to(torch.float64)


def hypothesis_variance(noise: torch.Tensor, power: torch.Tensor) -> torch.Tensor:
    """``(D, N)`` float64 noise variance ``e`` of every ``(plane, row)``.

    ``noise (D, F)`` the noise power per plane and ring, ``power (N, F)`` the
    templates' ring power; the threshold test's ``q_kept`` at unit local level.
    """
    return noise.to(torch.float64) @ power.to(torch.float64).T


def hypothesis_scale(variance: torch.Tensor) -> torch.Tensor:
    """``(D, N)`` float64 ``s = (e / mean e)^(-1/2)`` of a ``(D, N)`` variance ``e``."""
    e = variance.to(torch.float64)
    if not bool(torch.isfinite(e).all()) or bool((e <= 0).any()):
        raise ValueError("hypothesis variances must be finite and positive")
    return (e / e.mean()).rsqrt()


def relative_sd(values: torch.Tensor) -> float:
    """``sd / mean`` over every element."""
    v = values.to(torch.float64)
    return float(v.std(unbiased=False) / v.mean())


def normalize(
    micrograph: Micrograph,
    table: PerSpatialFrequencyErrorTable,
    *,
    power_harmonics: torch.Tensor | None = None,
) -> tuple[Micrograph, dict]:
    """``micrograph`` with every hypothesis scaled to one noise variance, and a report.

    Parameters
    ----------
    micrograph : Micrograph
        Prepared on ``table``'s frequency axis; its noise curves set the factors.
    table : PerSpatialFrequencyErrorTable
        The error table whose kept correlation is equalized (the final stage's).
    power_harmonics : torch.Tensor, optional
        ``(J + 1, N, F)`` angular harmonics of the template rows' kept power
        (:func:`~panther_em.approximation.errors.reconstruction_power_harmonics`,
        ``1 <= J <= 4``). Given, the variance is resolved over psi (the image's own
        anisotropy and the CTF's astigmatism, harmonics ``2 psi .. 2J psi``):
        ``hypothesis_scale`` becomes the psi-RMS factor and ``psi_modulation`` is set.

    Returns
    -------
    tuple[Micrograph, dict]
        The micrograph with :attr:`~Micrograph.hypothesis_scale` (and
        :attr:`~Micrograph.psi_modulation`) set, and a report: the relative sd of
        ``e`` over every ``(plane, row)`` before, the range and relative sd of the
        factors and, psi-resolved, the rms over hypotheses of ``e``'s relative sd over
        psi and the largest modulation.
    """
    if not torch.equal(micrograph.frequencies, table.frequencies):
        raise ValueError("the micrograph's curves are on another frequency axis")
    e = hypothesis_variance(micrograph.noise, template_power(table))
    modulation = None
    psi_report: dict = {}
    if power_harmonics is None:
        scale = hypothesis_scale(e)
    else:
        from panther_em.search.correlation.reduction import (
            PSI_MOD_HARMONICS,
            PSI_MOD_ROWS,
        )

        n_harm = int(power_harmonics.shape[0]) - 1
        if not 1 <= n_harm <= PSI_MOD_HARMONICS:
            raise ValueError(
                f"power_harmonics must carry 1 to {PSI_MOD_HARMONICS} harmonics, got "
                f"{n_harm}"
            )
        if int(power_harmonics.shape[1]) != int(e.shape[1]):
            raise ValueError("power_harmonics must have one row per template row")
        e_psi = psi_variance(
            noise_harmonics(micrograph, table, n_harm), power_harmonics, PSI_SAMPLES
        )
        scale, coeffs, peak = psi_modulation(e_psi, n_harm)
        modulation = torch.zeros((*scale.shape, PSI_MOD_ROWS), dtype=torch.float64)
        modulation[..., : coeffs.shape[-1]] = coeffs
        rel = e_psi.std(-1, unbiased=False) / e_psi.mean(-1)
        psi_report = {
            "psi_harmonics": n_harm,
            "psi_variance_rel_sd_rms": float(rel.square().mean().sqrt()),
            "psi_variance_rel_sd_max": float(rel.max()),
            "psi_peak_over_scale_max": float((peak / scale).max()),
        }
    report = {
        "variance_rel_sd_before": relative_sd(e),
        "scale": {
            "min": float(scale.min()),
            "max": float(scale.max()),
            "rel_sd": relative_sd(scale),
        },
        **psi_report,
    }
    return (
        replace(micrograph, hypothesis_scale=scale, psi_modulation=modulation),
        report,
    )


# --------------------------------------------------------------------------- #
# In-plane (psi) dependence: astigmatism and the image's own anisotropy
# --------------------------------------------------------------------------- #

#: psi samples the variance is evaluated at before its harmonics are taken (period
#: 180 deg, harmonics up to 8 psi: 64 is ample).
PSI_SAMPLES = 64

#: Sign of the in-plane rotation a correlogram sample stands for: sample ``i`` of
#: ``irfft(C)`` is the template turned by ``PSI_SAMPLE_SIGN * 2 pi i / n_psi`` in the
#: frequency plane (checked against measured null variances; see the tests).
PSI_SAMPLE_SIGN = 1.0


def noise_harmonics(
    micrograph: Micrograph, table: PerSpatialFrequencyErrorTable, n_harmonics: int
) -> torch.Tensor:
    r"""``(D, J + 1, F)`` complex128 angular harmonics of each plane's noise power.

    ``n_djF = ring mean of |x^|^2 CTF_d^2 e^{-2 i j phi} / (H W)`` on the table's axis:
    ``n_d0`` is :attr:`Micrograph.noise`, ``j >= 1`` its anisotropy -- the CTF's
    astigmatism and the image's own (astigmatic Thon rings of the specimen, edge
    artefacts), which the ring mean averages away.
    """
    from panther_em.approximation.errors import angle_harmonics

    image = micrograph.image
    h, w = int(image.shape[0]), int(image.shape[1])
    device = image.device
    spectrum = torch.fft.rfft2(image)
    power = spectrum.abs().square().to(torch.float64)
    bins = table.image_bins((h, w), device)
    cos_j, sin_j = angle_harmonics((h, w), n_harmonics, device, torch.float64)
    n_planes = int(micrograph.ctf.shape[0])
    out = torch.empty(
        (n_planes, n_harmonics + 1, table.frequencies.numel()), dtype=torch.complex128
    )
    for d in range(n_planes):
        v = power * micrograph.ctf[d].square()  # as Micrograph.prepare's noise
        re = bins.ring_mean(v[None] * cos_j)
        im = bins.ring_mean(v[None] * sin_j)
        out[d] = torch.complex(re, -im).cpu() / float(h * w)
    return out


def psi_variance(
    noise_h: torch.Tensor, power_h: torch.Tensor, n_samples: int
) -> torch.Tensor:
    r"""``(D, N, n_samples)`` float64 noise variance of every hypothesis over psi.

    With ``noise_h (D, J + 1, F)`` (:func:`noise_harmonics`) and
    ``power_h (J + 1, N, F)``
    (:func:`~panther_em.approximation.errors.reconstruction_power_harmonics`),
    ``E_dnj = sum_F n_djF conj(t_jnF)`` and, for correlogram sample ``i`` (in-plane
    turn ``theta_i = PSI_SAMPLE_SIGN * 2 pi i / n_samples``),

    .. math::

        e_{dn}(\theta) = E_{dn0}
        + 2 \mathrm{Re} \sum_{j \ge 1} E_{dnj} e^{2 i j \theta}.

    ``j = 0`` alone is :func:`hypothesis_variance`.
    """
    n_harm = int(noise_h.shape[1]) - 1
    e_h = torch.einsum("djf,jnf->dnj", noise_h, power_h.conj())  # (D, N, J + 1)
    i = torch.arange(n_samples, dtype=torch.float64)
    theta = PSI_SAMPLE_SIGN * 2 * torch.pi * i / n_samples
    j = torch.arange(1, n_harm + 1, dtype=torch.float64)
    phase = torch.polar(
        torch.ones(n_harm, n_samples, dtype=torch.float64), 2 * j[:, None] * theta[None]
    )
    e = e_h[..., :1].real + 2 * torch.einsum("dnj,ji->dni", e_h[..., 1:], phase).real
    return e


def psi_modulation(
    variance: torch.Tensor, n_harmonics: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Split ``f = (e / mean e)^{-1/2}`` (``(D, N, n)``) into scale and modulation.

    Returns ``(scale (D, N), modulation (D, N, 1 + 2J), peak (D, N))``:

    * ``scale``: the psi-RMS of ``f``. It multiplies the moment sums
      (``sum_psi f^2 c^2 ~ scale^2 sum_psi c^2``: the psi dependence of ``f^2`` and of
      ``c^2`` cancel only on average, a relative error of about ``var(e) / e^2``, 0.2 %
      for a 4 % psi spread) and is what the closed-form moments use.
    * ``modulation``: ``f / scale`` as ``(m_0, a_1, b_1, ..., a_J, b_J)``,
      ``m(i) = m_0 + sum_j a_j cos(2 pi 2j i / n_psi) + b_j sin(2 pi 2j i / n_psi)``
      at correlogram sample ``i``: what the reductions multiply each sample by before
      the maximum. Harmonics above ``2J`` are dropped.
    * ``peak``: ``scale * max_psi m``, the largest factor of the hypothesis (the
      threshold test's conservative noise scale).
    """
    e = variance.to(torch.float64)
    if not bool(torch.isfinite(e).all()) or bool((e <= 0).any()):
        raise ValueError("hypothesis variances must be finite and positive")
    n = int(e.shape[-1])
    if n < 4 * n_harmonics + 2:
        raise ValueError(f"{n} psi samples cannot carry {n_harmonics} harmonics")
    f = (e / e.mean()).rsqrt()
    scale = f.square().mean(-1).sqrt()
    m = f / scale[..., None]
    spec = torch.fft.rfft(m, dim=-1) / n
    coeffs = [spec[..., 0].real]
    for j in range(1, n_harmonics + 1):
        coeffs += [2 * spec[..., 2 * j].real, -2 * spec[..., 2 * j].imag]
    modulation = torch.stack(coeffs, dim=-1)
    m_trunc = evaluate_modulation(modulation, n)
    peak = scale * m_trunc.amax(-1)
    return scale, modulation, peak


def evaluate_modulation(modulation: torch.Tensor, n_psi: int) -> torch.Tensor:
    """``(..., n_psi)`` ``m(i)`` of ``(..., 1 + 2J)`` coefficients.

    See :func:`psi_modulation`.
    """
    n_harm = (int(modulation.shape[-1]) - 1) // 2
    i = torch.arange(n_psi, dtype=modulation.dtype, device=modulation.device)
    out = modulation[..., :1].expand(*modulation.shape[:-1], n_psi).clone()
    for j in range(1, n_harm + 1):
        ang = 2 * torch.pi * 2 * j * i / n_psi
        out = out + modulation[..., 2 * j - 1 : 2 * j] * torch.cos(ang)
        out = out + modulation[..., 2 * j : 2 * j + 1] * torch.sin(ang)
    return out
