"""Model-free continuous volatility ramp strategy and shared deterministic strike builders.

STRICT ISOLATION: Zero imports from ``src.models.nig_peer``, ``src.models.ensemble``,
``src.sim``, or ``research``. Operates strictly on point-in-time ``entry_chain`` and
entry ``iv30`` term-structure variance decomposition (``vol_stretch``), never
consulting peer reports or training histories.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from src.models.vol_stretch import compute_vol_stretch
from src.risk import audit_structure_risk, scale_legs_to_risk_cap
from src.schemas import EventContext, OptionLeg, OptionQuote, TradeDecision

VolRegime = Literal["long_vol", "short_vol", "skip"]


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


def _require_non_bool_positive_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-boolean integer, got {type(value).__name__}")
    out = int(value)
    if out < 1:
        raise ValueError(f"{name} must be >= 1, got {out}")
    return out


# ---------------------------------------------------------------------------
# Shared deterministic strike selection & defined-risk leg builders
# ---------------------------------------------------------------------------


def index_entry_chain_by_strike(
    entry_chain: Sequence[OptionQuote],
) -> tuple[dict[float, OptionQuote], dict[float, OptionQuote]]:
    """Index ``entry_chain`` quotes into ``(calls_by_strike, puts_by_strike)``."""
    calls: dict[float, OptionQuote] = {}
    puts: dict[float, OptionQuote] = {}
    for quote in entry_chain:
        if quote.snapshot != "entry":
            raise ValueError(
                f"Expected snapshot == 'entry' in strike builder, got {quote.snapshot!r}"
            )
        target_map = calls if quote.option_type == "call" else puts
        if quote.strike_per_share in target_map:
            raise ValueError(
                f"Duplicate {quote.option_type!r} quote at strike {quote.strike_per_share}"
            )
        target_map[quote.strike_per_share] = quote
    return calls, puts


def quote_to_leg(quote: OptionQuote, contracts: int) -> OptionLeg:
    """Construct an ``OptionLeg`` directly from an entry ``OptionQuote``."""
    return OptionLeg(
        option_type=quote.option_type,
        strike_per_share=quote.strike_per_share,
        expiration_date=quote.expiration_date,
        contracts=contracts,
        entry_bid_per_share=quote.bid_per_share,
        entry_ask_per_share=quote.ask_per_share,
        entry_iv_decimal=quote.iv_decimal,
    )


def select_anchor_strike(
    calls_by_strike: Mapping[float, OptionQuote],
    puts_by_strike: Mapping[float, OptionQuote],
    spot: float,
) -> float | None:
    """Pick the paired call/put strike minimizing ``(abs(k - spot), k)``."""
    paired = sorted(calls_by_strike.keys() & puts_by_strike.keys())
    if not paired:
        return None
    return min(paired, key=lambda k: (abs(k - spot), k))


def select_directional_strike(
    quotes_by_strike: Mapping[float, OptionQuote],
    spot: float,
    implied_move_decimal: float,
    offset_mult: float,
    *,
    strictly_above: float | None = None,
    strictly_below: float | None = None,
) -> float | None:
    """Pick available strike minimizing ``(abs(k - target_k), k)`` with strict ordering."""
    clamped_exp = max(-50.0, min(50.0, offset_mult * implied_move_decimal))
    target_k = spot * math.exp(clamped_exp)
    candidates = [
        k
        for k in quotes_by_strike
        if (strictly_above is None or k > strictly_above)
        and (strictly_below is None or k < strictly_below)
    ]
    if not candidates:
        return None
    hi_k = max(candidates)
    if target_k >= hi_k:
        return hi_k
    lo_k = min(candidates)
    if target_k <= lo_k:
        return lo_k
    return min(candidates, key=lambda k: (abs(k - target_k), k))


def build_long_otm_strangle(
    entry_chain: Sequence[OptionQuote],
    spot: float,
    implied_move_decimal: float,
    *,
    otm_move_mult: float = 0.5,
) -> tuple[OptionLeg, ...] | None:
    """Build 1-unit ``long_otm_strangle``: ``+1 C(K_{+otm}), +1 P(K_{-otm})``."""
    calls, puts = index_entry_chain_by_strike(entry_chain)
    k0 = select_anchor_strike(calls, puts, spot)
    if k0 is None:
        return None
    k_call = select_directional_strike(
        calls, spot, implied_move_decimal, +otm_move_mult, strictly_above=k0
    )
    k_put = select_directional_strike(
        puts, spot, implied_move_decimal, -otm_move_mult, strictly_below=k0
    )
    if k_call is None or k_put is None:
        return None
    return (quote_to_leg(calls[k_call], 1), quote_to_leg(puts[k_put], 1))


def build_short_iron_condor(
    entry_chain: Sequence[OptionQuote],
    spot: float,
    implied_move_decimal: float,
    *,
    otm_move_mult: float = 0.5,
    wing_width_mult: float = 1.0,
) -> tuple[OptionLeg, ...] | None:
    """Build 1-unit ``short_iron_condor``: short OTM strangle hedged by outer wings."""
    calls, puts = index_entry_chain_by_strike(entry_chain)
    k0 = select_anchor_strike(calls, puts, spot)
    if k0 is None:
        return None
    k_short_put = select_directional_strike(
        puts, spot, implied_move_decimal, -otm_move_mult, strictly_below=k0
    )
    if k_short_put is None:
        return None
    k_long_put = select_directional_strike(
        puts,
        spot,
        implied_move_decimal,
        -(otm_move_mult + wing_width_mult),
        strictly_below=k_short_put,
    )
    k_short_call = select_directional_strike(
        calls, spot, implied_move_decimal, +otm_move_mult, strictly_above=k0
    )
    if k_short_call is None:
        return None
    k_long_call = select_directional_strike(
        calls,
        spot,
        implied_move_decimal,
        +(otm_move_mult + wing_width_mult),
        strictly_above=k_short_call,
    )
    if k_long_put is None or k_long_call is None:
        return None
    return (
        quote_to_leg(puts[k_short_put], -1),
        quote_to_leg(puts[k_long_put], 1),
        quote_to_leg(calls[k_short_call], -1),
        quote_to_leg(calls[k_long_call], 1),
    )


# ---------------------------------------------------------------------------
# ContinuousVolRamp configuration and strategy engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ContinuousVolRampConfig:
    """Hyperparameters for the model-free ``ContinuousVolRamp`` strategy.

    ``pivot=3.0`` is the dimensionless structural fair anchor: a priced event jump
    standard deviation equal to three daily diffusive sigmas corresponds to ~nine
    trading days of diffusive variance. ``deadzone=0.5`` and ``ramp_span=1.8``
    continuously size conviction around that anchor.
    """

    pivot: float = 3.0
    deadzone: float = 0.5
    ramp_span: float = 1.8
    otm_move_mult: float = 0.5
    wing_width_mult: float = 1.0
    rv_window: int = 20
    strategy_name: str = "continuous_vol_ramp"

    def __post_init__(self) -> None:
        pivot = _require_non_bool_finite(self.pivot, "pivot", strictly_positive=True)
        deadzone = _require_non_bool_finite(self.deadzone, "deadzone", non_negative=True)
        if pivot - deadzone <= 0.0:
            raise ValueError(
                f"pivot - deadzone must be > 0, got pivot={pivot}, deadzone={deadzone}"
            )
        _require_non_bool_finite(self.ramp_span, "ramp_span", strictly_positive=True)
        _require_non_bool_finite(self.otm_move_mult, "otm_move_mult", strictly_positive=True)
        _require_non_bool_finite(self.wing_width_mult, "wing_width_mult", strictly_positive=True)
        _require_non_bool_positive_int(self.rv_window, "rv_window")
        if not self.strategy_name or not self.strategy_name.strip():
            raise ValueError("strategy_name must be a non-empty string")


def compute_ramp_target_budget(
    stretch_rv20: float,
    max_risk_cap_dollars: float,
    config: ContinuousVolRampConfig,
) -> tuple[VolRegime, float]:
    """Map dimensionless event/diffusive stretch continuously to ``(regime, budget)``."""
    stretch = _require_non_bool_finite(stretch_rv20, "stretch_rv20")
    cap = _require_non_bool_finite(
        max_risk_cap_dollars, "max_risk_cap_dollars", strictly_positive=True
    )

    upper = config.pivot + config.deadzone
    lower = config.pivot - config.deadzone

    if stretch > upper:
        conviction = min(1.0, (stretch - upper) / config.ramp_span)
        return "short_vol", conviction * cap
    if stretch < lower:
        conviction = min(1.0, (lower - stretch) / config.ramp_span)
        return "long_vol", conviction * cap
    return "skip", 0.0


def _no_trade(ctx: EventContext, strategy_name: str, rationale: str) -> TradeDecision:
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
        forecast=None,
        rationale=rationale,
    )


class ContinuousVolRamp:
    """Model-free continuous volatility sizing fallback (long strangles / short iron condors)."""

    def __init__(self, config: ContinuousVolRampConfig = ContinuousVolRampConfig()) -> None:
        self.config = config

    def decide(self, ctx: EventContext) -> TradeDecision:
        """Select and size a defined-risk neutral volatility structure from the stretch."""
        vol_est = compute_vol_stretch(ctx, window=self.config.rv_window)
        if (
            not vol_est.valid
            or vol_est.stretch_rv20 is None
            or vol_est.daily_rv_decimal is None
        ):
            return _no_trade(
                ctx,
                self.config.strategy_name,
                rationale=(
                    f"skip({vol_est.skip_reason}); "
                    f"implied_move={vol_est.implied_move_decimal:.6f}; "
                    f"rv_samples={vol_est.rv20_sample_count}; target_budget=0.00"
                ),
            )

        stretch = vol_est.stretch_rv20
        daily_rv = vol_est.daily_rv_decimal
        implied_move = vol_est.implied_move_decimal

        regime, target_budget = compute_ramp_target_budget(
            stretch, ctx.max_risk_cap_dollars, self.config
        )
        base_diag = (
            f"stretch_rv20={stretch:.4f}; daily_rv={daily_rv:.6f}; "
            f"implied_move={implied_move:.6f}; target_budget={target_budget:.2f}"
        )

        if regime == "skip" or target_budget <= 0.0:
            return _no_trade(
                ctx,
                self.config.strategy_name,
                rationale=f"skip(deadzone); {base_diag}",
            )

        if regime == "long_vol":
            structure_name = "long_otm_strangle"
            unit_legs = build_long_otm_strangle(
                ctx.entry_chain,
                ctx.entry_spot_per_share,
                implied_move,
                otm_move_mult=self.config.otm_move_mult,
            )
        else:
            structure_name = "short_iron_condor"
            unit_legs = build_short_iron_condor(
                ctx.entry_chain,
                ctx.entry_spot_per_share,
                implied_move,
                otm_move_mult=self.config.otm_move_mult,
                wing_width_mult=self.config.wing_width_mult,
            )

        if unit_legs is None:
            return _no_trade(
                ctx,
                self.config.strategy_name,
                rationale=f"skip(strikes_unavailable:{structure_name}); {base_diag}",
            )

        q = scale_legs_to_risk_cap(
            unit_legs,
            max_risk_cap_dollars=target_budget,
            commission_per_contract_dollars=ctx.commission_per_contract_dollars,
        )
        if q <= 0:
            return _no_trade(
                ctx,
                self.config.strategy_name,
                rationale=f"skip(zero_units:{structure_name}); {base_diag}",
            )

        scaled_legs = tuple(replace(leg, contracts=leg.contracts * q) for leg in unit_legs)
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
            strategy_name=self.config.strategy_name,
            structure_name=structure_name,
            quantity_units=q,
            legs=scaled_legs,
            entry_debit_dollars=audit.entry_debit_dollars,
            round_trip_commission_dollars=audit.round_trip_commission_dollars,
            analytical_max_loss_dollars=audit.analytical_max_loss_dollars,
            net_call_contracts=audit.net_call_contracts,
            expected_pnl_dollars=0.0,
            ce_log_wealth_bps=0.0,
            forecast=None,
            rationale=f"trade({regime}:{structure_name}); q={q}; {base_diag}",
        )
