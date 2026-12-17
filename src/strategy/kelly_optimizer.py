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

import numpy as np
from scipy import stats

from src.models.ensemble import build_signal_forecast
from src.models.nig_peer import NIGPrior
from src.pricing import (
    SmileModel,
    chain_atm_straddle_implied_move_decimal,
    fit_entry_smile,
    predict_exit_atm_iv,
    price_exit_option_grid,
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
)
from src.strategy.continuous_vol_ramp import (
    build_long_otm_strangle,
    build_short_iron_condor,
    index_entry_chain_by_strike,
    quote_to_leg,
    select_anchor_strike,
    select_directional_strike,
)

CANONICAL_STRUCTURES: tuple[str, ...] = (
    # Bullish (5)
    "long_atm_call",
    "long_otm_call",
    "bull_call_spread_atm",
    "bull_call_spread_wide",
    "bull_put_spread",
    # Bearish (5)
    "long_atm_put",
    "long_otm_put",
    "bear_put_spread_atm",
    "bear_put_spread_wide",
    "bear_call_spread",
    # Neutral / Vol (4)
    "long_atm_straddle",
    "long_otm_strangle",
    "short_iron_condor",
    "short_iron_butterfly",
)

_WEALTH_DOMAIN_FLOOR: float = 1e-9
_MAX_CE_LOG_GROWTH: float = 100.0


def _require_non_bool_finite(
    value: object,
    name: str,
    *,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes, bytearray)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out!r}")
    if strictly_positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0, got {out!r}")
    if non_negative and out < 0.0:
        raise ValueError(f"{name} must be >= 0, got {out!r}")
    return out


def _require_non_bool_int(value: object, name: str, *, min_value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-boolean integer, got {type(value).__name__}")
    out = int(value)
    if out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


@dataclass(frozen=True, slots=True)
class KellyConfig:
    """Hyperparameters for ``KellyStructureOptimizer``."""

    p_null: float = 0.30
    kelly_fraction: float = 0.25
    # CRRA relative risk aversion (gamma=1 is standard log utility). gamma=2.0
    # was selected by the 12-seed 4-world ablation to curb single-leg/strangle
    # lottery-ticket concentration in Worlds B/C and World D bleed.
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
        p_null = _require_non_bool_finite(self.p_null, "p_null")
        if not (0.0 <= p_null <= 1.0):
            raise ValueError(f"p_null must be in [0, 1], got {p_null!r}")

        kf = _require_non_bool_finite(self.kelly_fraction, "kelly_fraction", strictly_positive=True)
        if kf > 1.0:
            raise ValueError(f"kelly_fraction must be in (0, 1], got {kf!r}")

        gamma = _require_non_bool_finite(self.risk_aversion_gamma, "risk_aversion_gamma")
        if gamma < 1.0:
            raise ValueError(f"risk_aversion_gamma must be >= 1.0, got {gamma!r}")

        _require_non_bool_finite(self.min_edge_bps, "min_edge_bps", non_negative=True)
        _require_non_bool_int(self.n_grid_points, "n_grid_points", min_value=21)
        _require_non_bool_int(self.max_units_cap, "max_units_cap", min_value=1)

        suc = _require_non_bool_finite(
            self.sleeve_utilization_cap, "sleeve_utilization_cap", strictly_positive=True
        )
        if suc > 0.99:
            raise ValueError(f"sleeve_utilization_cap must be in (0, 0.99], got {suc!r}")

        _require_non_bool_finite(self.log_return_clip, "log_return_clip", strictly_positive=True)

        crush = _require_non_bool_finite(
            self.term_structure_crush_ratio, "term_structure_crush_ratio"
        )
        if not (0.0 <= crush <= 1.0):
            raise ValueError(f"term_structure_crush_ratio must be in [0, 1], got {crush!r}")

        if self.strategy_name is not None and (
            not self.strategy_name or not self.strategy_name.strip()
        ):
            raise ValueError("strategy_name must be None or a non-empty string")

    @property
    def resolved_strategy_name(self) -> str:
        if self.strategy_name is not None:
            return self.strategy_name
        return f"kelly_pnull_{self.p_null:.2f}"


def _student_t_scale_correction(df: float) -> float:
    """Return ``sqrt((df - 2) / df)`` so a unit-variance Student-t has scale ``1.0``."""
    if df > 2.0:
        return math.sqrt((df - 2.0) / df)
    return 1.0


def _build_nig_log_return_grid(
    forecast: SignalForecast,
    u: np.ndarray,
    *,
    risk_free_rate_decimal: float,
    dt_hold: float,
    log_return_clip: float,
) -> np.ndarray:
    """Build variance-matched, carry-centered NIG quantile log returns."""
    t_scale = _student_t_scale_correction(forecast.nig_df)
    r_eps = np.clip(
        forecast.nig_scale * t_scale * stats.t.ppf(u, df=forecast.nig_df),
        -log_return_clip,
        log_return_clip,
    )
    forward_log = risk_free_rate_decimal * dt_hold
    r_centered = r_eps + (forward_log - math.log(float(np.mean(np.exp(r_eps)))))
    residual = forward_log - math.log(float(np.mean(np.exp(r_centered))))
    if residual != 0.0:
        r_centered = r_centered + residual
    mean_shift = float(np.clip(forecast.nig_mean, -log_return_clip, log_return_clip))
    return np.asarray(mean_shift + r_centered, dtype=np.float64)


def _build_market_null_log_return_grid(
    smile: SmileModel,
    u: np.ndarray,
    *,
    entry_dte_calendar: int,
    exit_dte_calendar: int,
    risk_free_rate_decimal: float,
    log_return_clip: float,
    term_structure_crush_ratio: float = 1.0,
) -> np.ndarray:
    """Build a martingale-centered market-anchored Gaussian null quantile grid.

    Uses the tower-property residual holding variance
    ``max(1e-8, var_w - iv_exit^2 * t_exit)`` and numerically centers the
    discrete grid so ``mean(exp(r_null)) == exp(r_f * dt_hold)``.
    """
    t_exit = exit_dte_calendar / 365.0
    dt_hold = (entry_dte_calendar - exit_dte_calendar) / 365.0
    var_w = (smile.iv0_entry_decimal * smile.iv0_entry_decimal) * (
        entry_dte_calendar / 365.0
    )
    if exit_dte_calendar == 0:
        var_exit = 0.0
    else:
        iv_exit = predict_exit_atm_iv(
            smile,
            exit_dte_calendar,
            term_structure_crush_ratio=term_structure_crush_ratio,
        )
        var_exit = (iv_exit * iv_exit) * t_exit
    var_hold = max(1e-8, var_w - var_exit)
    r_raw = np.clip(
        math.sqrt(var_hold) * stats.norm.ppf(u),
        -log_return_clip,
        log_return_clip,
    )
    forward_log = risk_free_rate_decimal * dt_hold
    r_null = r_raw + (forward_log - math.log(float(np.mean(np.exp(r_raw)))))
    residual = forward_log - math.log(float(np.mean(np.exp(r_null))))
    if residual != 0.0:
        r_null = r_null + residual
    return np.asarray(r_null, dtype=np.float64)


def _mixture_ce_log_wealth(
    wealth_nig: np.ndarray | None,
    wealth_null: np.ndarray | None,
    *,
    w_nig: float,
    w_null: float,
    risk_aversion_gamma: float,
) -> float:
    """Compute exact VNM CRRA certainty-equivalent log wealth over the mixture.

    For ``gamma == 1.0``, returns ``w_nig * E[log W_nig] + w_null * E[log W_null]``.
    For ``gamma > 1.0``, evaluates ``log(E_mix[W^(1 - gamma)]) / (1 - gamma)`` in
    log-sum-exp space, preserving exact VNM linearity in mixture probabilities
    and strict concavity in integer contract quantity ``q``.
    """
    active: list[tuple[float, np.ndarray]] = []
    if w_nig > 0.0 and wealth_nig is not None:
        active.append((w_nig, wealth_nig))
    if w_null > 0.0 and wealth_null is not None:
        active.append((w_null, wealth_null))
    if not active:
        return 0.0

    total_w = sum(w for w, _ in active)
    log_w_list = [(w, np.log(wealth)) for w, wealth in active]
    mu = sum(w * float(np.mean(lw)) for w, lw in log_w_list) / total_w
    if risk_aversion_gamma == 1.0:
        return mu

    a = 1.0 - risk_aversion_gamma
    worst_log_w = min(float(np.min(lw)) for _, lw in log_w_list)
    deltas = [(w, lw - mu) for w, lw in log_w_list]

    max_abs_ad = 0.0
    ad_list: list[tuple[float, np.ndarray, np.ndarray]] = []
    for w, d in deltas:
        with np.errstate(over="ignore", invalid="ignore"):
            ad = a * d
        if not np.all(np.isfinite(ad)):
            # Smooth gamma -> +infinity limit: worst-outcome log wealth.
            return worst_log_w
        m = float(np.max(np.abs(ad)))
        if m > max_abs_ad:
            max_abs_ad = m
        ad_list.append((w, d, ad))

    if max_abs_ad == 0.0:
        return mu

    if max_abs_ad <= 0.1:
        # Exact zero-cancellation cumulant identity (since E_mix[d] == 0):
        # E_mix[exp(a*d) - 1] = E_mix[(a*d)^2 * h(a*d)], h(x) = (e^x - 1 - x) / x^2.
        a2s = 0.0
        h_list: list[tuple[float, np.ndarray, np.ndarray]] = []
        for w, d, ad in ad_list:
            h = (
                1.0 / 2.0
                + ad
                * (
                    1.0 / 6.0
                    + ad
                    * (
                        1.0 / 24.0
                        + ad
                        * (
                            1.0 / 120.0
                            + ad
                            * (
                                1.0 / 720.0
                                + ad
                                * (
                                    1.0 / 5040.0
                                    + ad
                                    * (
                                        1.0 / 40320.0
                                        + ad
                                        * (
                                            1.0 / 362880.0
                                            + ad * (1.0 / 3628800.0 + ad / 39916800.0)
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
            a2s += w * float(np.mean((ad * ad) * h))
            h_list.append((w, d, h))
        a2s /= total_w
        if a2s > 1e-16:
            return mu + math.log1p(a2s) / a
        s_val = sum(w * float(np.mean((d * d) * h)) for w, d, h in h_list) / total_w
        return mu + a * s_val

    terms: list[float] = []
    for w, _, ad in ad_list:
        m_max = float(np.max(ad))
        log_mean_pow = m_max + math.log(float(np.mean(np.exp(ad - m_max))))
        terms.append(math.log(w) + log_mean_pow)

    t_max = max(terms)
    sum_exp = sum(math.exp(t - t_max) for t in terms)
    log_mix = t_max + math.log(sum_exp) - math.log(total_w)
    return mu + log_mix / a


def _component_ce_log_wealth(
    wealth: np.ndarray,
    *,
    risk_aversion_gamma: float,
) -> float:
    """Compute single-component CRRA certainty-equivalent log wealth."""
    return _mixture_ce_log_wealth(
        wealth,
        None,
        w_nig=1.0,
        w_null=0.0,
        risk_aversion_gamma=risk_aversion_gamma,
    )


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
    entry_chain: Sequence[OptionQuote],
    calls: Mapping[float, OptionQuote],
    puts: Mapping[float, OptionQuote],
    k0: float | None,
    spot: float,
    implied_move_decimal: float,
) -> tuple[OptionLeg, ...] | None:
    if k0 is None:
        return None

    if structure_name == "long_atm_call":
        return (quote_to_leg(calls[k0], 1),)

    if structure_name == "long_otm_call":
        k_c = select_directional_strike(calls, spot, implied_move_decimal, 0.5, strictly_above=k0)
        return (quote_to_leg(calls[k_c], 1),) if k_c is not None else None

    if structure_name == "bull_call_spread_atm":
        k_c = select_directional_strike(calls, spot, implied_move_decimal, 0.5, strictly_above=k0)
        if k_c is None:
            return None
        return (quote_to_leg(calls[k0], 1), quote_to_leg(calls[k_c], -1))

    if structure_name == "bull_call_spread_wide":
        k_c = select_directional_strike(calls, spot, implied_move_decimal, 1.0, strictly_above=k0)
        if k_c is None:
            return None
        return (quote_to_leg(calls[k0], 1), quote_to_leg(calls[k_c], -1))

    if structure_name == "bull_put_spread":
        k_sp = select_directional_strike(puts, spot, implied_move_decimal, -0.5, strictly_below=k0)
        if k_sp is None:
            return None
        k_lp = select_directional_strike(
            puts, spot, implied_move_decimal, -1.5, strictly_below=k_sp
        )
        if k_lp is None:
            return None
        return (quote_to_leg(puts[k_sp], -1), quote_to_leg(puts[k_lp], 1))

    if structure_name == "long_atm_put":
        return (quote_to_leg(puts[k0], 1),)

    if structure_name == "long_otm_put":
        k_p = select_directional_strike(puts, spot, implied_move_decimal, -0.5, strictly_below=k0)
        return (quote_to_leg(puts[k_p], 1),) if k_p is not None else None

    if structure_name == "bear_put_spread_atm":
        k_p = select_directional_strike(puts, spot, implied_move_decimal, -0.5, strictly_below=k0)
        if k_p is None:
            return None
        return (quote_to_leg(puts[k0], 1), quote_to_leg(puts[k_p], -1))

    if structure_name == "bear_put_spread_wide":
        k_p = select_directional_strike(puts, spot, implied_move_decimal, -1.0, strictly_below=k0)
        if k_p is None:
            return None
        return (quote_to_leg(puts[k0], 1), quote_to_leg(puts[k_p], -1))

    if structure_name == "bear_call_spread":
        k_sc = select_directional_strike(calls, spot, implied_move_decimal, 0.5, strictly_above=k0)
        if k_sc is None:
            return None
        k_lc = select_directional_strike(
            calls, spot, implied_move_decimal, 1.5, strictly_above=k_sc
        )
        if k_lc is None:
            return None
        return (quote_to_leg(calls[k_sc], -1), quote_to_leg(calls[k_lc], 1))

    if structure_name == "long_atm_straddle":
        return (quote_to_leg(calls[k0], 1), quote_to_leg(puts[k0], 1))

    if structure_name == "long_otm_strangle":
        return build_long_otm_strangle(entry_chain, spot, implied_move_decimal, otm_move_mult=0.5)

    if structure_name == "short_iron_condor":
        return build_short_iron_condor(
            entry_chain, spot, implied_move_decimal, otm_move_mult=0.5, wing_width_mult=1.0
        )

    if structure_name == "short_iron_butterfly":
        k_lp = select_directional_strike(puts, spot, implied_move_decimal, -1.0, strictly_below=k0)
        k_lc = select_directional_strike(calls, spot, implied_move_decimal, 1.0, strictly_above=k0)
        if k_lp is None or k_lc is None:
            return None
        return (
            quote_to_leg(puts[k0], -1),
            quote_to_leg(puts[k_lp], 1),
            quote_to_leg(calls[k0], -1),
            quote_to_leg(calls[k_lc], 1),
        )

    raise ValueError(f"Unknown canonical structure {structure_name!r}")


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
            ctx,
            prior=cfg.prior,
            p_null=cfg.p_null,
            override_signal_x=override_signal_x,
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

        m = cfg.n_grid_points
        u = (np.arange(m, dtype=np.float64) + 0.5) / float(m)
        dt_hold = (ctx.entry_dte_calendar - ctx.exit_dte_calendar) / 365.0

        r_nig = _build_nig_log_return_grid(
            forecast,
            u,
            risk_free_rate_decimal=ctx.risk_free_rate_decimal,
            dt_hold=dt_hold,
            log_return_clip=cfg.log_return_clip,
        )
        spots_nig = np.asarray(ctx.entry_spot_per_share * np.exp(r_nig), dtype=np.float64)

        r_null = _build_market_null_log_return_grid(
            smile,
            u,
            entry_dte_calendar=ctx.entry_dte_calendar,
            exit_dte_calendar=ctx.exit_dte_calendar,
            risk_free_rate_decimal=ctx.risk_free_rate_decimal,
            log_return_clip=cfg.log_return_clip,
            term_structure_crush_ratio=cfg.term_structure_crush_ratio,
        )
        spots_null = np.asarray(ctx.entry_spot_per_share * np.exp(r_null), dtype=np.float64)

        calls, puts = index_entry_chain_by_strike(ctx.entry_chain)
        k0 = select_anchor_strike(calls, puts, ctx.entry_spot_per_share)

        nig_grid_cache: dict[tuple[OptionType, float], tuple[np.ndarray, np.ndarray]] = {}
        null_grid_cache: dict[tuple[OptionType, float], tuple[np.ndarray, np.ndarray]] = {}

        def _get_exit_quotes(
            opt_type: OptionType,
            strike: float,
            *,
            is_null: bool,
        ) -> tuple[np.ndarray, np.ndarray]:
            cache = null_grid_cache if is_null else nig_grid_cache
            key = (opt_type, strike)
            cached = cache.get(key)
            if cached is not None:
                return cached
            spots = spots_null if is_null else spots_nig
            bid_g, ask_g, _ = price_exit_option_grid(
                smile,
                opt_type,
                strike,
                spots,
                ctx.exit_dte_calendar,
                ctx.risk_free_rate_decimal,
                term_structure_crush_ratio=cfg.term_structure_crush_ratio,
            )
            cache[key] = (bid_g, ask_g)
            return bid_g, ask_g

        sleeve_bankroll = cfg.kelly_fraction * ctx.bankroll_dollars
        w_nig = 1.0 - cfg.p_null
        w_null = cfg.p_null

        evaluations: list[StructureEvaluation] = []
        for structure_name in CANONICAL_STRUCTURES:
            unit_legs = _build_canonical_unit_legs(
                structure_name,
                ctx.entry_chain,
                calls,
                puts,
                k0,
                ctx.entry_spot_per_share,
                implied_move,
            )
            if unit_legs is None:
                evaluations.append(
                    StructureEvaluation(
                        structure_name=structure_name,
                        unit_legs=(),
                        optimal_units=0,
                        ce_log_wealth_bps=0.0,
                        expected_pnl_dollars=0.0,
                        analytical_max_loss_dollars=0.0,
                        rejected_reason="strikes_unavailable",
                    )
                )
                continue

            unit_audit = audit_structure_risk(
                unit_legs,
                max_risk_cap_dollars=ctx.max_risk_cap_dollars,
                commission_per_contract_dollars=ctx.commission_per_contract_dollars,
                strict=False,
            )
            if not unit_audit.accepted:
                evaluations.append(
                    StructureEvaluation(
                        structure_name=structure_name,
                        unit_legs=unit_legs,
                        optimal_units=0,
                        ce_log_wealth_bps=0.0,
                        expected_pnl_dollars=0.0,
                        analytical_max_loss_dollars=unit_audit.analytical_max_loss_dollars,
                        rejected_reason=unit_audit.rejection_reason or "unit_risk_rejected",
                    )
                )
                continue

            nig_bids = np.vstack(
                [
                    _get_exit_quotes(leg.option_type, leg.strike_per_share, is_null=False)[0]
                    for leg in unit_legs
                ]
            )
            nig_asks = np.vstack(
                [
                    _get_exit_quotes(leg.option_type, leg.strike_per_share, is_null=False)[1]
                    for leg in unit_legs
                ]
            )
            null_bids = np.vstack(
                [
                    _get_exit_quotes(leg.option_type, leg.strike_per_share, is_null=True)[0]
                    for leg in unit_legs
                ]
            )
            null_asks = np.vstack(
                [
                    _get_exit_quotes(leg.option_type, leg.strike_per_share, is_null=True)[1]
                    for leg in unit_legs
                ]
            )

            pnl1_nig = evaluate_mark_to_market_pnl_grid(
                unit_legs,
                nig_bids,
                nig_asks,
                commission_per_contract_dollars=ctx.commission_per_contract_dollars,
            )
            pnl1_null = evaluate_mark_to_market_pnl_grid(
                unit_legs,
                null_bids,
                null_asks,
                commission_per_contract_dollars=ctx.commission_per_contract_dollars,
            )

            q_cap = scale_legs_to_risk_cap(
                unit_legs,
                max_risk_cap_dollars=ctx.max_risk_cap_dollars,
                commission_per_contract_dollars=ctx.commission_per_contract_dollars,
            )
            active_grid_mins: list[float] = []
            if w_nig > 0.0:
                active_grid_mins.append(float(np.min(pnl1_nig)))
            if w_null > 0.0:
                active_grid_mins.append(float(np.min(pnl1_null)))
            worst_grid_loss = max(0.0, -min(active_grid_mins)) if active_grid_mins else 0.0
            effective_unit_loss = max(unit_audit.analytical_max_loss_dollars, worst_grid_loss)

            if (
                effective_unit_loss <= 0.0
                or (cfg.sleeve_utilization_cap * sleeve_bankroll / float(cfg.max_units_cap))
                >= effective_unit_loss
            ):
                q_sleeve = cfg.max_units_cap
            else:
                sleeve_budget = cfg.sleeve_utilization_cap * sleeve_bankroll
                q_sleeve = min(
                    cfg.max_units_cap,
                    int(math.floor(sleeve_budget / effective_unit_loss)),
                )

            q_max = min(q_cap, q_sleeve, cfg.max_units_cap)
            if q_max <= 0:
                evaluations.append(
                    StructureEvaluation(
                        structure_name=structure_name,
                        unit_legs=unit_legs,
                        optimal_units=0,
                        ce_log_wealth_bps=0.0,
                        expected_pnl_dollars=0.0,
                        analytical_max_loss_dollars=0.0,
                        rejected_reason="zero_feasible_units",
                    )
                )
                continue

            def _g_ce(
                q: int,
                *,
                _pnl_nig: np.ndarray = pnl1_nig,
                _pnl_null: np.ndarray = pnl1_null,
            ) -> float:
                if q <= 0:
                    return 0.0
                fq = float(q)
                wealth_nig: np.ndarray | None = None
                wealth_null: np.ndarray | None = None
                if w_nig > 0.0:
                    wealth_nig = 1.0 + (fq * _pnl_nig) / sleeve_bankroll
                    if float(np.min(wealth_nig)) <= _WEALTH_DOMAIN_FLOOR:
                        return -math.inf
                if w_null > 0.0:
                    wealth_null = 1.0 + (fq * _pnl_null) / sleeve_bankroll
                    if float(np.min(wealth_null)) <= _WEALTH_DOMAIN_FLOOR:
                        return -math.inf
                return cfg.kelly_fraction * _mixture_ce_log_wealth(
                    wealth_nig,
                    wealth_null,
                    w_nig=w_nig,
                    w_null=w_null,
                    risk_aversion_gamma=cfg.risk_aversion_gamma,
                )

            lo = 0
            hi = q_max
            while lo < hi:
                mid = (lo + hi) // 2
                if _g_ce(mid + 1) > _g_ce(mid):
                    lo = mid + 1
                else:
                    hi = mid

            q_star = lo
            best_g = _g_ce(q_star)
            if q_star <= 0 or not math.isfinite(best_g) or best_g <= 0.0:
                evaluations.append(
                    StructureEvaluation(
                        structure_name=structure_name,
                        unit_legs=unit_legs,
                        optimal_units=0,
                        ce_log_wealth_bps=0.0,
                        expected_pnl_dollars=0.0,
                        analytical_max_loss_dollars=0.0,
                        rejected_reason=None,
                    )
                )
                continue

            ce_bps = 10_000.0 * math.expm1(min(best_g, _MAX_CE_LOG_GROWTH))
            exp_pnl = float(q_star) * (
                (w_nig * float(np.mean(pnl1_nig)) if w_nig > 0.0 else 0.0)
                + (w_null * float(np.mean(pnl1_null)) if w_null > 0.0 else 0.0)
            )
            scaled_legs = tuple(replace(leg, contracts=leg.contracts * q_star) for leg in unit_legs)
            scaled_audit = audit_structure_risk(
                scaled_legs,
                max_risk_cap_dollars=ctx.max_risk_cap_dollars,
                commission_per_contract_dollars=ctx.commission_per_contract_dollars,
                strict=False,
            )
            if not scaled_audit.accepted:
                evaluations.append(
                    StructureEvaluation(
                        structure_name=structure_name,
                        unit_legs=unit_legs,
                        optimal_units=0,
                        ce_log_wealth_bps=0.0,
                        expected_pnl_dollars=0.0,
                        analytical_max_loss_dollars=scaled_audit.analytical_max_loss_dollars,
                        rejected_reason=scaled_audit.rejection_reason or "scaled_risk_rejected",
                    )
                )
                continue

            evaluations.append(
                StructureEvaluation(
                    structure_name=structure_name,
                    unit_legs=unit_legs,
                    optimal_units=q_star,
                    ce_log_wealth_bps=ce_bps,
                    expected_pnl_dollars=exp_pnl,
                    analytical_max_loss_dollars=scaled_audit.analytical_max_loss_dollars,
                    rejected_reason=None,
                )
            )

        return forecast, tuple(evaluations)

    def decide(
        self,
        ctx: EventContext,
        *,
        override_signal_x: float | None = None,
    ) -> TradeDecision:
        """Select the optimal structure and integer units or return ``NO_TRADE``."""
        forecast, evaluations = self.evaluate_all_structures(
            ctx, override_signal_x=override_signal_x
        )
        strategy_name = self.config.resolved_strategy_name

        best: StructureEvaluation | None = None
        for ev in evaluations:
            if ev.rejected_reason is not None or ev.optimal_units <= 0:
                continue
            if best is None or ev.ce_log_wealth_bps > best.ce_log_wealth_bps:
                best = ev

        if best is None or best.ce_log_wealth_bps < self.config.min_edge_bps:
            best_bps = best.ce_log_wealth_bps if best is not None else 0.0
            return TradeDecision(
                event_id=ctx.event_id,
                ticker=ctx.ticker,
                entry_date=ctx.entry_date,
                strategy_name=strategy_name,
                structure_name="NO_TRADE",
                quantity_units=0,
                legs=(),
                entry_debit_dollars=0.0,
                round_trip_commission_dollars=0.0,
                analytical_max_loss_dollars=0.0,
                net_call_contracts=0,
                expected_pnl_dollars=0.0,
                ce_log_wealth_bps=0.0,
                forecast=forecast,
                rationale=(
                    f"skip(below_min_edge); best_ce_bps={best_bps:.2f}; "
                    f"min_edge_bps={self.config.min_edge_bps:.2f}; "
                    f"p_null={self.config.p_null:.2f}; x={forecast.peer_signal_x:.3f}"
                ),
            )

        scaled_legs = tuple(
            replace(leg, contracts=leg.contracts * best.optimal_units) for leg in best.unit_legs
        )
        audit = audit_structure_risk(
            scaled_legs,
            max_risk_cap_dollars=ctx.max_risk_cap_dollars,
            commission_per_contract_dollars=ctx.commission_per_contract_dollars,
            strict=True,
        )
        return TradeDecision(
            event_id=ctx.event_id,
            ticker=ctx.ticker,
            entry_date=ctx.entry_date,
            strategy_name=strategy_name,
            structure_name=best.structure_name,
            quantity_units=best.optimal_units,
            legs=scaled_legs,
            entry_debit_dollars=audit.entry_debit_dollars,
            round_trip_commission_dollars=audit.round_trip_commission_dollars,
            analytical_max_loss_dollars=audit.analytical_max_loss_dollars,
            net_call_contracts=audit.net_call_contracts,
            expected_pnl_dollars=best.expected_pnl_dollars,
            ce_log_wealth_bps=best.ce_log_wealth_bps,
            forecast=forecast,
            rationale=(
                f"trade({best.structure_name}); q={best.optimal_units}; "
                f"ce_bps={best.ce_log_wealth_bps:.2f}; exp_pnl={best.expected_pnl_dollars:.2f}; "
                f"p_null={self.config.p_null:.2f}; x={forecast.peer_signal_x:.3f}"
            ),
        )
