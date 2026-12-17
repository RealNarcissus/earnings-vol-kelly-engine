"""Null-shrunk fractional-Kelly options structure optimizer over 14 defined-risk structures.

Zero imports from ``src.sim`` or ``research`` and zero hardcoded DGP constants.
Evaluates expected log-wealth under the exact two-component Student-t mixture
``(1 - p_null) * NIG + p_null * Null`` using separate quantile grids and
point-in-time smile exit pricing, then selects the optimal defined-risk structure
and integer contract multiplier via exact discrete concave search.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy import stats

from src.models.ensemble import build_signal_forecast
from src.models.nig_peer import NIGPrior
from src.numeric import require_finite, require_int, student_t_scale_correction
from src.pricing import (
    SmileModel,
    chain_atm_straddle_implied_move_decimal,
    fit_entry_smile,
    market_implied_holding_variance,
    price_exit_legs_matrices,
)
from src.risk import (
    audit_structure_risk,
    evaluate_mark_to_market_pnl_grid,
    scale_legs_to_risk_cap,
)
from src.schemas import (
    EventContext,
    OptionLeg,
    OptionQuote,
    OptionType,
    SignalForecast,
    TradeDecision,
    make_no_trade_decision,
)
from src.strategy.continuous_vol_ramp import (
    ContinuousVolRamp,
    build_condor_from_indexed,
    build_strangle_from_indexed,
    index_entry_chain_by_strike,
    quote_to_leg,
    select_anchor_strike,
    select_directional_strike,
)

BULLISH_STRUCTURES: frozenset[str] = frozenset({
    "long_atm_call", "long_otm_call", "bull_call_spread_atm",
    "bull_call_spread_wide", "bull_put_spread",
})
BEARISH_STRUCTURES: frozenset[str] = frozenset({
    "long_atm_put", "long_otm_put", "bear_put_spread_atm",
    "bear_put_spread_wide", "bear_call_spread",
})
VOL_STRUCTURES: frozenset[str] = frozenset(
    {"long_atm_straddle", "long_otm_strangle", "short_iron_condor", "short_iron_butterfly"}
)
CANONICAL_STRUCTURES: tuple[str, ...] = (
    "long_atm_call", "long_otm_call", "bull_call_spread_atm", "bull_call_spread_wide",
    "bull_put_spread", "long_atm_put", "long_otm_put", "bear_put_spread_atm",
    "bear_put_spread_wide", "bear_call_spread", "long_atm_straddle",
    "long_otm_strangle", "short_iron_condor", "short_iron_butterfly",
)

WEALTH_DOMAIN_FLOOR: float = 1e-9
_MAX_CE_LOG_GROWTH: float = 100.0
_HORNER_COEFFS: tuple[float, ...] = (
    1.0 / 3628800.0, 1.0 / 362880.0, 1.0 / 40320.0, 1.0 / 5040.0,
    1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 1.0 / 2.0,
)
# (is_call, leg1_mult_or_0_if_k0, leg1_qty, leg2_spec: (offset_mult, qty) | None)
_DIRECTIONAL_SPECS: dict[str, tuple[bool, float, int, tuple[float, int] | None]] = {
    "long_atm_call": (True, 0.0, 1, None),
    "long_otm_call": (True, 0.5, 1, None),
    "bull_call_spread_atm": (True, 0.0, 1, (0.5, -1)),
    "bull_call_spread_wide": (True, 0.0, 1, (1.0, -1)),
    "bull_put_spread": (False, -0.5, -1, (-1.5, 1)),
    "long_atm_put": (False, 0.0, 1, None),
    "long_otm_put": (False, -0.5, 1, None),
    "bear_put_spread_atm": (False, 0.0, 1, (-0.5, -1)),
    "bear_put_spread_wide": (False, 0.0, 1, (-1.0, -1)),
    "bear_call_spread": (True, 0.5, -1, (1.5, 1)),
}


def classify_structure_regime(structure_name: str) -> str:
    """Map a canonical structure name or ``NO_TRADE`` to its directional/vol regime."""
    if structure_name == "NO_TRADE":
        return "no_trade"
    if structure_name in BULLISH_STRUCTURES:
        return "bullish"
    if structure_name in BEARISH_STRUCTURES:
        return "bearish"
    if structure_name in VOL_STRUCTURES:
        return "neutral_vol"
    return "other"


def summarize_trade_pnls(
    pnls: Sequence[float],
    structure_names: Sequence[str],
    max_losses: Sequence[float],
    *,
    include_sharpe: bool = False,
) -> dict[str, Any]:
    """Summarize per-event realized P/L, drawdown, trade breakdown, and optional Sharpe."""
    arr = np.asarray(pnls, dtype=np.float64)
    n_events = len(pnls)
    total_pnl = float(np.sum(arr)) if n_events > 0 else 0.0
    mean_pnl = total_pnl / float(n_events) if n_events > 0 else 0.0
    ex_best = float(total_pnl - max(0.0, float(np.max(arr)))) if n_events > 0 else 0.0
    cum = np.cumsum(arr) if n_events > 0 else np.asarray([], dtype=np.float64)
    peaks = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:] if n_events > 0 else cum
    max_dd = float(np.max(peaks - cum)) if n_events > 0 else 0.0

    active = [
        (p, name, ml)
        for p, name, ml in zip(pnls, structure_names, max_losses, strict=True)
        if name != "NO_TRADE"
    ]
    n_trades = len(active)
    vol_count = sum(1 for _, name, _ in active if name in VOL_STRUCTURES)
    out: dict[str, Any] = {
        "n_events": n_events,
        "trade_count": n_trades,
        "directional_count": n_trades - vol_count,
        "vol_count": vol_count,
        "total_pnl": round(total_pnl, 2),
        "mean_pnl_per_event": round(mean_pnl, 2),
        "ex_best_trade_pnl": round(ex_best, 2),
        "max_drawdown": round(max_dd, 2),
        "win_rate": round(float(sum(1 for p, _, _ in active if p > 0.0)) / float(n_trades), 4)
        if n_trades > 0
        else 0.0,
        "avg_max_loss": round(float(np.mean([ml for _, _, ml in active])), 2)
        if n_trades > 0
        else 0.0,
    }
    if include_sharpe:
        std_pnl = float(np.std(arr, ddof=1)) if n_events >= 2 else 0.0
        out["sharpe_per_event"] = round((mean_pnl / std_pnl) if std_pnl > 1e-12 else 0.0, 4)
    return out


@dataclass(frozen=True, slots=True)
class KellyConfig:
    """Hyperparameters for ``KellyStructureOptimizer``."""

    p_null: float = 0.30
    kelly_fraction: float = 0.25
    # CRRA gamma=2.0 curbs single-leg/strangle tails across ablation benchmarks.
    risk_aversion_gamma: float = 2.0
    min_edge_bps: float = 10.0
    n_grid_points: int = 201
    max_units_cap: int = 200
    sleeve_utilization_cap: float = 0.90
    log_return_clip: float = 4.0
    term_structure_crush_ratio: float = 1.0
    prior: NIGPrior = NIGPrior()
    strategy_name: str | None = None

    def __post_init__(self) -> None:
        require_finite(self.p_null, "p_null", bounds=(0.0, 1.0))
        if require_finite(self.kelly_fraction, "kelly_fraction", strictly_positive=True) > 1.0:
            raise ValueError(f"kelly_fraction must be in (0, 1], got {self.kelly_fraction!r}")
        if require_finite(self.risk_aversion_gamma, "risk_aversion_gamma") < 1.0:
            raise ValueError(
                f"risk_aversion_gamma must be >= 1.0, got {self.risk_aversion_gamma!r}"
            )
        require_finite(self.min_edge_bps, "min_edge_bps", non_negative=True)
        require_int(self.n_grid_points, "n_grid_points", min_value=21)
        require_int(self.max_units_cap, "max_units_cap", min_value=1)
        suc = require_finite(self.sleeve_utilization_cap, "sleeve_utilization_cap")
        if suc <= 0.0 or suc > 0.99:
            raise ValueError(f"sleeve_utilization_cap must be in (0, 0.99], got {suc!r}")
        require_finite(self.log_return_clip, "log_return_clip", strictly_positive=True)
        require_finite(
            self.term_structure_crush_ratio, "term_structure_crush_ratio", bounds=(0.0, 1.0)
        )
        if self.strategy_name is not None and not self.strategy_name.strip():
            raise ValueError("strategy_name must be None or a non-empty string")

    @property
    def resolved_strategy_name(self) -> str:
        return self.strategy_name or f"kelly_pnull_{self.p_null:.2f}"


def make_canonical_strategies() -> dict[str, ContinuousVolRamp | KellyStructureOptimizer]:
    """Instantiate the three fixed canonical benchmark strategy engines."""
    return {
        "continuous_vol_ramp": ContinuousVolRamp(),
        "kelly_naive": KellyStructureOptimizer(
            KellyConfig(p_null=0.0, strategy_name="kelly_naive")
        ),
        "kelly_null_shrunk": KellyStructureOptimizer(
            KellyConfig(p_null=0.30, strategy_name="kelly_null_shrunk")
        ),
    }


def _martingale_center(r_raw: np.ndarray, forward_log: float) -> np.ndarray:
    r_centered = r_raw + (forward_log - math.log(float(np.mean(np.exp(r_raw)))))
    residual = forward_log - math.log(float(np.mean(np.exp(r_centered))))
    if residual != 0.0:
        r_centered = r_centered + residual
    return np.asarray(r_centered, dtype=np.float64)


def build_nig_log_return_grid(
    forecast: SignalForecast,
    u: np.ndarray,
    *,
    risk_free_rate_decimal: float,
    dt_hold: float,
    log_return_clip: float,
) -> np.ndarray:
    """Build variance-matched, carry-centered NIG quantile log returns."""
    t_scale = student_t_scale_correction(forecast.nig_df)
    r_eps = np.clip(
        forecast.nig_scale * t_scale * stats.t.ppf(u, df=forecast.nig_df),
        -log_return_clip,
        log_return_clip,
    )
    r_centered = _martingale_center(r_eps, risk_free_rate_decimal * dt_hold)
    mean_shift = float(np.clip(forecast.nig_mean, -log_return_clip, log_return_clip))
    return np.asarray(mean_shift + r_centered, dtype=np.float64)


def build_market_null_log_return_grid(
    smile: SmileModel,
    u: np.ndarray,
    *,
    entry_dte_calendar: int,
    exit_dte_calendar: int,
    risk_free_rate_decimal: float,
    log_return_clip: float,
    term_structure_crush_ratio: float = 1.0,
) -> np.ndarray:
    """Build a martingale-centered market-anchored Gaussian null quantile grid."""
    dt_hold = (entry_dte_calendar - exit_dte_calendar) / 365.0
    var_hold = market_implied_holding_variance(
        smile,
        entry_dte_calendar=entry_dte_calendar,
        exit_dte_calendar=exit_dte_calendar,
        term_structure_crush_ratio=term_structure_crush_ratio,
        floor=1e-8,
    )
    r_raw = np.clip(math.sqrt(var_hold) * stats.norm.ppf(u), -log_return_clip, log_return_clip)
    return _martingale_center(r_raw, risk_free_rate_decimal * dt_hold)


def mixture_ce_log_wealth(
    wealth_nig: np.ndarray | None,
    wealth_null: np.ndarray | None,
    *,
    w_nig: float,
    w_null: float,
    risk_aversion_gamma: float,
) -> float:
    """Compute exact VNM CRRA certainty-equivalent log wealth over the mixture."""
    active = [
        (w, arr)
        for w, arr in ((w_nig, wealth_nig), (w_null, wealth_null))
        if w > 0.0 and arr is not None
    ]
    if not active:
        return 0.0

    total_w = sum(w for w, _ in active)
    log_w_list = [(w, np.log(wealth)) for w, wealth in active]
    mu = sum(w * float(np.mean(lw)) for w, lw in log_w_list) / total_w
    if risk_aversion_gamma == 1.0:
        return mu

    a = 1.0 - risk_aversion_gamma
    worst_log_w = min(float(np.min(lw)) for _, lw in log_w_list)
    max_abs_ad = 0.0
    ad_list: list[tuple[float, np.ndarray, np.ndarray]] = []
    for w, lw in log_w_list:
        d = lw - mu
        with np.errstate(over="ignore", invalid="ignore"):
            ad = a * d
        if not np.all(np.isfinite(ad)):
            return worst_log_w
        max_abs_ad = max(max_abs_ad, float(np.max(np.abs(ad))))
        ad_list.append((w, d, ad))

    if max_abs_ad == 0.0:
        return mu
    if max_abs_ad <= 0.1:
        a2s = 0.0
        h_list: list[tuple[float, np.ndarray, np.ndarray]] = []
        for w, d, ad in ad_list:
            h = np.full_like(ad, 1.0 / 39916800.0)
            for inv_k in _HORNER_COEFFS:
                h = inv_k + ad * h
            a2s += w * float(np.mean((ad * ad) * h))
            h_list.append((w, d, h))
        a2s /= total_w
        if a2s > 1e-16:
            return mu + math.log1p(a2s) / a
        return mu + a * sum(w * float(np.mean((d * d) * h)) for w, d, h in h_list) / total_w

    terms = [
        math.log(w) + (m := float(np.max(ad))) + math.log(float(np.mean(np.exp(ad - m))))
        for w, _, ad in ad_list
    ]
    t_max = max(terms)
    return mu + (t_max + math.log(sum(math.exp(t - t_max) for t in terms)) - math.log(total_w)) / a


@dataclass(frozen=True, slots=True)
class StructureEvaluation:
    """Evaluation summary for a single candidate defined-risk options structure."""

    structure_name: str
    unit_legs: tuple[OptionLeg, ...]
    optimal_units: int
    ce_log_wealth_bps: float
    expected_pnl_dollars: float
    analytical_max_loss_dollars: float
    rejected_reason: str | None


def _build_canonical_unit_legs(
    structure_name: str,
    calls: Mapping[float, OptionQuote],
    puts: Mapping[float, OptionQuote],
    k0: float | None,
    spot: float,
    implied_move_decimal: float,
) -> tuple[OptionLeg, ...] | None:
    if k0 is None:
        return None
    dir_spec = _DIRECTIONAL_SPECS.get(structure_name)
    if dir_spec is not None:
        is_call, m1, q1, leg2 = dir_spec
        qmap = calls if is_call else puts
        dir_kw = {"strictly_above": k0} if is_call else {"strictly_below": k0}
        k1 = (
            k0
            if m1 == 0.0
            else select_directional_strike(qmap, spot, implied_move_decimal, m1, **dir_kw)
        )
        if k1 is None:
            return None
        if leg2 is None:
            return (quote_to_leg(qmap[k1], q1),)
        m2, q2 = leg2
        k2 = select_directional_strike(
            qmap, spot, implied_move_decimal, m2,
            **({"strictly_above": k1} if is_call else {"strictly_below": k1}),
        )
        return (quote_to_leg(qmap[k1], q1), quote_to_leg(qmap[k2], q2)) if k2 is not None else None

    if structure_name == "long_atm_straddle":
        return (quote_to_leg(calls[k0], 1), quote_to_leg(puts[k0], 1))
    if structure_name == "long_otm_strangle":
        return build_strangle_from_indexed(calls, puts, k0, spot, implied_move_decimal)
    if structure_name == "short_iron_condor":
        return build_condor_from_indexed(calls, puts, k0, spot, implied_move_decimal)
    if structure_name == "short_iron_butterfly":
        k_lp = select_directional_strike(puts, spot, implied_move_decimal, -1.0, strictly_below=k0)
        k_lc = select_directional_strike(calls, spot, implied_move_decimal, 1.0, strictly_above=k0)
        if k_lp is None or k_lc is None:
            return None
        return (
            quote_to_leg(puts[k0], -1), quote_to_leg(puts[k_lp], 1),
            quote_to_leg(calls[k0], -1), quote_to_leg(calls[k_lc], 1),
        )
    raise ValueError(f"Unknown canonical structure {structure_name!r}")


def _zero_eval(
    name: str, legs: tuple[OptionLeg, ...], reason: str | None, *, max_loss: float = 0.0
) -> StructureEvaluation:
    return StructureEvaluation(name, legs, 0, 0.0, 0.0, max_loss, reason)


class KellyStructureOptimizer:
    """Fractional-Kelly optimizer across 14 defined-risk structures under a null mixture."""

    def __init__(self, config: KellyConfig = KellyConfig()) -> None:
        self.config = config

    def evaluate_all_structures(
        self,
        ctx: EventContext,
        *,
        override_signal_x: float | None = None,
    ) -> tuple[SignalForecast, tuple[StructureEvaluation, ...]]:
        """Evaluate all 14 canonical structures under the exact two-component mixture."""
        cfg = self.config
        forecast, _ = build_signal_forecast(
            ctx, prior=cfg.prior, p_null=cfg.p_null, override_signal_x=override_signal_x
        )

        try:
            implied_move = chain_atm_straddle_implied_move_decimal(
                ctx.entry_chain, ctx.entry_spot_per_share
            )
        except ValueError as exc:
            if "no strike with both call and put quotes" not in str(exc):
                raise
            implied_move = 0.0
        smile: SmileModel = fit_entry_smile(
            ctx.entry_chain, ctx.entry_spot_per_share, ctx.entry_iv30_decimal
        )

        u = (np.arange(cfg.n_grid_points, dtype=np.float64) + 0.5) / float(cfg.n_grid_points)
        dt_hold = (ctx.entry_dte_calendar - ctx.exit_dte_calendar) / 365.0
        r_nig = build_nig_log_return_grid(
            forecast,
            u,
            risk_free_rate_decimal=ctx.risk_free_rate_decimal,
            dt_hold=dt_hold,
            log_return_clip=cfg.log_return_clip,
        )
        r_null = build_market_null_log_return_grid(
            smile,
            u,
            entry_dte_calendar=ctx.entry_dte_calendar,
            exit_dte_calendar=ctx.exit_dte_calendar,
            risk_free_rate_decimal=ctx.risk_free_rate_decimal,
            log_return_clip=cfg.log_return_clip,
            term_structure_crush_ratio=cfg.term_structure_crush_ratio,
        )
        spots_nig = np.asarray(ctx.entry_spot_per_share * np.exp(r_nig), dtype=np.float64)
        spots_null = np.asarray(ctx.entry_spot_per_share * np.exp(r_null), dtype=np.float64)

        calls, puts = index_entry_chain_by_strike(ctx.entry_chain)
        k0 = select_anchor_strike(calls, puts, ctx.entry_spot_per_share)
        nig_cache: dict[tuple[OptionType, float], tuple[np.ndarray, np.ndarray]] = {}
        null_cache: dict[tuple[OptionType, float], tuple[np.ndarray, np.ndarray]] = {}
        sleeve_bankroll = cfg.kelly_fraction * ctx.bankroll_dollars
        sleeve_budget = cfg.sleeve_utilization_cap * sleeve_bankroll
        w_nig, w_null = 1.0 - cfg.p_null, cfg.p_null

        def _mtm_grid(
            legs: tuple[OptionLeg, ...],
            spots: np.ndarray,
            cache: dict[tuple[OptionType, float], tuple[np.ndarray, np.ndarray]],
        ) -> np.ndarray:
            bids, asks = price_exit_legs_matrices(
                smile, legs, spots, ctx.exit_dte_calendar, ctx.risk_free_rate_decimal,
                term_structure_crush_ratio=cfg.term_structure_crush_ratio, quote_cache=cache,
            )
            return evaluate_mark_to_market_pnl_grid(
                legs, bids, asks,
                commission_per_contract_dollars=ctx.commission_per_contract_dollars,
            )

        def _audit(legs: tuple[OptionLeg, ...], *, strict: bool):
            return audit_structure_risk(
                legs, max_risk_cap_dollars=ctx.max_risk_cap_dollars,
                commission_per_contract_dollars=ctx.commission_per_contract_dollars, strict=strict,
            )

        evaluations: list[StructureEvaluation] = []
        for structure_name in CANONICAL_STRUCTURES:
            unit_legs = _build_canonical_unit_legs(
                structure_name, calls, puts, k0, ctx.entry_spot_per_share, implied_move
            )
            if unit_legs is None:
                evaluations.append(_zero_eval(structure_name, (), "strikes_unavailable"))
                continue

            unit_audit = _audit(unit_legs, strict=False)
            if not unit_audit.accepted:
                evaluations.append(
                    _zero_eval(
                        structure_name, unit_legs,
                        unit_audit.rejection_reason or "unit_risk_rejected",
                        max_loss=unit_audit.analytical_max_loss_dollars,
                    )
                )
                continue

            pnl1_nig = _mtm_grid(unit_legs, spots_nig, nig_cache)
            pnl1_null = _mtm_grid(unit_legs, spots_null, null_cache)
            q_cap = scale_legs_to_risk_cap(
                unit_legs, max_risk_cap_dollars=ctx.max_risk_cap_dollars,
                commission_per_contract_dollars=ctx.commission_per_contract_dollars,
            )
            active_mins = [
                float(np.min(arr)) for w, arr in ((w_nig, pnl1_nig), (w_null, pnl1_null)) if w > 0.0
            ]
            worst_grid_loss = max(0.0, -min(active_mins)) if active_mins else 0.0
            eff_loss = max(unit_audit.analytical_max_loss_dollars, worst_grid_loss)

            q_sleeve = (
                cfg.max_units_cap
                if eff_loss <= 0.0 or (sleeve_budget / float(cfg.max_units_cap)) >= eff_loss
                else min(cfg.max_units_cap, int(math.floor(sleeve_budget / eff_loss)))
            )
            q_max = min(q_cap, q_sleeve, cfg.max_units_cap)
            if q_max <= 0:
                evaluations.append(_zero_eval(structure_name, unit_legs, "zero_feasible_units"))
                continue

            def _g_ce(q: int, *, _pn: np.ndarray = pnl1_nig, _p0: np.ndarray = pnl1_null) -> float:
                if q <= 0:
                    return 0.0
                fq = float(q)
                wn = 1.0 + (fq * _pn) / sleeve_bankroll if w_nig > 0.0 else None
                w0 = 1.0 + (fq * _p0) / sleeve_bankroll if w_null > 0.0 else None
                if (wn is not None and float(np.min(wn)) <= WEALTH_DOMAIN_FLOOR) or (
                    w0 is not None and float(np.min(w0)) <= WEALTH_DOMAIN_FLOOR
                ):
                    return -math.inf
                return cfg.kelly_fraction * mixture_ce_log_wealth(
                    wn, w0, w_nig=w_nig, w_null=w_null, risk_aversion_gamma=cfg.risk_aversion_gamma
                )

            lo, hi = 0, q_max
            while lo < hi:
                mid = (lo + hi) // 2
                if _g_ce(mid + 1) > _g_ce(mid):
                    lo = mid + 1
                else:
                    hi = mid

            q_star, best_g = lo, _g_ce(lo)
            if q_star <= 0 or not math.isfinite(best_g) or best_g <= 0.0:
                evaluations.append(_zero_eval(structure_name, unit_legs, None))
                continue

            ce_bps = 10_000.0 * math.expm1(min(best_g, _MAX_CE_LOG_GROWTH))
            exp_pnl = float(q_star) * (
                (w_nig * float(np.mean(pnl1_nig)) if w_nig > 0.0 else 0.0)
                + (w_null * float(np.mean(pnl1_null)) if w_null > 0.0 else 0.0)
            )
            scaled_legs = tuple(replace(leg, contracts=leg.contracts * q_star) for leg in unit_legs)
            scaled_audit = _audit(scaled_legs, strict=False)
            if not scaled_audit.accepted:
                evaluations.append(
                    _zero_eval(
                        structure_name, unit_legs,
                        scaled_audit.rejection_reason or "scaled_risk_rejected",
                        max_loss=scaled_audit.analytical_max_loss_dollars,
                    )
                )
                continue

            evaluations.append(
                StructureEvaluation(
                    structure_name, unit_legs, q_star, ce_bps, exp_pnl,
                    scaled_audit.analytical_max_loss_dollars, None,
                )
            )

        return forecast, tuple(evaluations)

    def decide(
        self, ctx: EventContext, *, override_signal_x: float | None = None
    ) -> TradeDecision:
        """Select the optimal structure and integer units or return ``NO_TRADE``."""
        forecast, evals = self.evaluate_all_structures(ctx, override_signal_x=override_signal_x)
        strategy_name = self.config.resolved_strategy_name
        valid = [ev for ev in evals if ev.rejected_reason is None and ev.optimal_units > 0]
        best = max(valid, key=lambda ev: ev.ce_log_wealth_bps, default=None)

        if best is None or best.ce_log_wealth_bps < self.config.min_edge_bps:
            best_bps = best.ce_log_wealth_bps if best is not None else 0.0
            return make_no_trade_decision(
                ctx, strategy_name,
                f"skip(edge={best_bps:.2f}bps < {self.config.min_edge_bps:.2f}bps); "
                f"x={forecast.peer_signal_x:.4f}; p_null={self.config.p_null:.2f}",
                forecast=forecast,
            )

        scaled_legs = tuple(
            replace(leg, contracts=leg.contracts * best.optimal_units) for leg in best.unit_legs
        )
        audit = audit_structure_risk(
            scaled_legs, max_risk_cap_dollars=ctx.max_risk_cap_dollars,
            commission_per_contract_dollars=ctx.commission_per_contract_dollars, strict=True,
        )
        return TradeDecision(
            ctx.event_id, ctx.ticker, ctx.entry_date, strategy_name, best.structure_name,
            best.optimal_units, scaled_legs, audit.entry_debit_dollars,
            audit.round_trip_commission_dollars, audit.analytical_max_loss_dollars,
            audit.net_call_contracts, best.expected_pnl_dollars, best.ce_log_wealth_bps, forecast,
            f"trade({best.structure_name}); q={best.optimal_units}; "
            f"ce={best.ce_log_wealth_bps:.2f}bps; E[PnL]=${best.expected_pnl_dollars:.2f}; "
            f"x={forecast.peer_signal_x:.4f}; p_null={self.config.p_null:.2f}",
        )
