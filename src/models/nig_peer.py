"""Conjugate Normal-Inverse-Gamma (NIG) peer-surprise predictive model with null mixture.

Zero imports from ``src.sim`` or ``research`` and zero hardcoded DGP constants.
All standardization scales, posterior parameters, and unconditional null-component
scales are estimated strictly point-in-time from ``training_observations``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from src.numeric import require_finite
from src.schemas import EarningsReport, HistoricalEventRecord


@dataclass(frozen=True, slots=True)
class NIGPrior:
    """Conjugate Normal-Inverse-Gamma prior and regularized PIT composite-scale prior."""

    beta0: float = 0.0
    kappa0: float = 4.0
    nu0: float = 4.0
    s0: float = 0.075
    composite_scale_prior: float = 0.05
    composite_scale_nu0: float = 4.0

    def __post_init__(self) -> None:
        require_finite(self.beta0, "beta0")
        for name, val in (
            ("kappa0", self.kappa0),
            ("nu0", self.nu0),
            ("s0", self.s0),
            ("composite_scale_prior", self.composite_scale_prior),
            ("composite_scale_nu0", self.composite_scale_nu0),
        ):
            require_finite(val, name, strictly_positive=True)


@dataclass(frozen=True, slots=True)
class NIGPosterior:
    """Point-in-time conjugate NIG posterior and unconditional null component."""

    n_obs: int
    beta_n: float
    kappa_n: float
    nu_n: float
    s_n: float
    null_scale: float
    null_df: float
    composite_rms_scale: float


@dataclass(frozen=True, slots=True)
class NIGPredictive:
    """Two-component Student-t predictive specification (NIG + zero-drift null)."""

    raw_composite_decimal: float
    peer_signal_x: float
    nig_mean: float
    nig_scale: float
    nig_df: float
    kappa_n: float
    n_train_events: int
    null_mean: float
    null_scale: float
    null_df: float
    p_null: float


def compute_raw_peer_composite(peer_reports: Sequence[EarningsReport]) -> float:
    """Compute equal-weighted raw surprise composite across public peer reports.

    Prefers ``role == 'peer_primary'``; falls back to all reports if none are primary.
    """
    if not peer_reports:
        return 0.0

    primary = [r for r in peer_reports if r.role == "peer_primary"]
    selected = primary or list(peer_reports)

    report_means: list[float] = []
    for report in selected:
        parts = [report.eps_surprise_decimal]
        if report.revenue_surprise_decimal is not None:
            parts.append(report.revenue_surprise_decimal)
        if report.guidance_surprise_decimal is not None:
            parts.append(report.guidance_surprise_decimal)
        report_means.append(sum(parts) / float(len(parts)))

    return sum(report_means) / float(len(report_means))


def fit_nig_posterior(
    training_observations: Sequence[HistoricalEventRecord],
    prior: NIGPrior = NIGPrior(),
) -> NIGPosterior:
    """Fit exact conjugate NIG posterior and unconditional null scale from training history."""
    n = len(training_observations)
    if n == 0:
        return NIGPosterior(
            0, prior.beta0, prior.kappa0, prior.nu0,
            prior.s0, prior.s0, prior.nu0, prior.composite_scale_prior,
        )
    c_vals = [compute_raw_peer_composite(obs.peer_reports) for obs in training_observations]
    r_vals = [obs.realized_log_return for obs in training_observations]

    composite_rms_scale = math.sqrt(
        (prior.composite_scale_nu0 * (prior.composite_scale_prior**2) + sum(c * c for c in c_vals))
        / (prior.composite_scale_nu0 + float(n))
    )
    x_vals = [c / composite_rms_scale for c in c_vals]

    kappa_n = prior.kappa0 + sum(x * x for x in x_vals)
    beta_n = (
        prior.kappa0 * prior.beta0 + sum(x * r for x, r in zip(x_vals, r_vals, strict=True))
    ) / kappa_n
    nu_n = prior.nu0 + float(n)

    sse_post = (
        prior.nu0 * (prior.s0**2)
        + sum((r - beta_n * x) ** 2 for x, r in zip(x_vals, r_vals, strict=True))
        + prior.kappa0 * ((beta_n - prior.beta0) ** 2)
    )
    s_n = math.sqrt(sse_post / nu_n)
    null_scale = math.sqrt((prior.nu0 * (prior.s0**2) + sum(r * r for r in r_vals)) / nu_n)

    return NIGPosterior(n, beta_n, kappa_n, nu_n, s_n, null_scale, nu_n, composite_rms_scale)


def predict_nig_mixture(
    posterior: NIGPosterior,
    peer_reports: Sequence[EarningsReport],
    *,
    p_null: float = 0.30,
    override_signal_x: float | None = None,
) -> NIGPredictive:
    """Produce Student-t NIG predictive and null-mixture components for an event."""
    p_null_val = require_finite(p_null, "p_null", bounds=(0.0, 1.0))
    raw_c = compute_raw_peer_composite(peer_reports)
    x = (
        require_finite(override_signal_x, "override_signal_x")
        if override_signal_x is not None
        else raw_c / posterior.composite_rms_scale
    )

    nig_mean = posterior.beta_n * x
    nig_scale = posterior.s_n * math.hypot(1.0, abs(x) / math.sqrt(posterior.kappa_n))
    if not (math.isfinite(nig_mean) and math.isfinite(nig_scale)):
        raise ValueError(
            f"Non-finite NIG predictive parameters for peer_signal_x={x!r}: "
            f"nig_mean={nig_mean!r}, nig_scale={nig_scale!r}"
        )

    return NIGPredictive(
        raw_c, x, nig_mean, nig_scale, posterior.nu_n, posterior.kappa_n,
        posterior.n_obs, 0.0, posterior.null_scale, posterior.null_df, p_null_val,
    )
