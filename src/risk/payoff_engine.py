"""Exact defined-risk multi-leg options accounting, vertex max-loss audit, and P/L engine.

Zero imports from ``src.sim``. Enforces exact bid/ask execution (buys at ask,
sells at bid, 100 shares/contract), round-trip per-contract commissions, zero
net short calls (asymptotic expiry slope >= 0 as S -> inf), and analytical
piecewise-linear expiry max-loss verification across all payoff vertices.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date

import numpy as np

from src.numeric import (
    require_finite,
    require_int,
    to_float64_array,
    validate_option_type,
    validate_uniform_chain,
)
from src.schemas import (
    CONTRACT_MULTIPLIER,
    DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
    DEFAULT_MAX_RISK_CAP_DOLLARS,
    OptionLeg,
    OptionQuote,
    OptionType,
    TradeDecision,
)

MAX_ABS_CONTRACTS: int = 10**9
MAX_STRIKE_PER_SHARE: float = 1e9

# (option_type, strike, expiration_date, contracts, bid, ask)
_LegRow = tuple[OptionType, float, date, int, float, float]


@dataclass(frozen=True, slots=True)
class RiskCheckResult:
    """Audit verdict and exact defined-risk accounting for a multi-leg structure."""

    accepted: bool
    rejection_reason: str | None
    net_call_contracts: int
    total_contracts: int
    entry_debit_dollars: float
    entry_commission_dollars: float
    round_trip_commission_dollars: float
    min_expiry_pnl_dollars: float
    analytical_max_loss_dollars: float
    worst_vertex_spot_per_share: float
    vertex_spots: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class RealizedPnlResult:
    """Exact realized P/L accounting from entry legs and exit option chain quotes."""

    entry_cashflow_dollars: float
    exit_cashflow_dollars: float
    gross_pnl_dollars: float
    round_trip_commission_dollars: float
    net_pnl_dollars: float
    total_contracts: int


def _check_fee(commission_per_contract_dollars: float) -> float:
    return require_finite(
        commission_per_contract_dollars, "commission_per_contract_dollars", non_negative=True
    )


def _validate_legs_numerics(legs: Sequence[OptionLeg]) -> list[_LegRow]:
    if len(legs) == 0:
        raise ValueError("legs must be non-empty")

    validated: list[_LegRow] = []
    for idx, leg in enumerate(legs):
        opt = validate_option_type(leg.option_type)
        contracts = require_int(
            leg.contracts, f"legs[{idx}].contracts", non_zero=True, max_abs=MAX_ABS_CONTRACTS
        )
        strike = require_finite(
            leg.strike_per_share, f"legs[{idx}].strike_per_share", strictly_positive=True
        )
        if strike > MAX_STRIKE_PER_SHARE:
            raise ValueError(f"legs[{idx}].strike_per_share ({strike}) exceeds max guard")
        bid = require_finite(leg.entry_bid_per_share, f"legs[{idx}].entry_bid_per_share")
        ask = require_finite(leg.entry_ask_per_share, f"legs[{idx}].entry_ask_per_share")
        validated.append((opt, strike, leg.expiration_date, contracts, bid, ask))
    return validated


def _compute_entry_accounting(
    validated_legs: Sequence[_LegRow],
    commission_per_contract_dollars: float,
) -> tuple[int, int, float, float, float, float]:
    net_call_contracts = sum(c for opt, _, _, c, _, _ in validated_legs if opt == "call")
    total_contracts = sum(abs(c) for _, _, _, c, _, _ in validated_legs)
    if total_contracts > MAX_ABS_CONTRACTS * len(validated_legs):
        raise ValueError("total_contracts overflow")

    entry_cashflow = 0.0
    for _, _, _, contracts, bid, ask in validated_legs:
        exec_px = ask if contracts > 0 else bid
        leg_cf = -float(contracts) * exec_px * float(CONTRACT_MULTIPLIER)
        if not math.isfinite(leg_cf):
            raise ValueError("Non-finite entry cashflow overflow")
        entry_cashflow += leg_cf
    if not math.isfinite(entry_cashflow):
        raise ValueError("Non-finite total entry cashflow overflow")

    entry_commission = commission_per_contract_dollars * float(total_contracts)
    round_trip_commission = 2.0 * entry_commission
    if not (math.isfinite(entry_commission) and math.isfinite(round_trip_commission)):
        raise ValueError("Non-finite commission overflow")

    return (
        net_call_contracts,
        total_contracts,
        entry_cashflow,
        -entry_cashflow,
        entry_commission,
        round_trip_commission,
    )


def audit_structure_risk(
    legs: Sequence[OptionLeg],
    *,
    max_risk_cap_dollars: float = DEFAULT_MAX_RISK_CAP_DOLLARS,
    commission_per_contract_dollars: float = DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
    strict: bool = True,
) -> RiskCheckResult:
    """Audit a multi-leg structure for defined-risk invariants and analytical vertex max loss."""
    cap = require_finite(max_risk_cap_dollars, "max_risk_cap_dollars", strictly_positive=True)
    fee = _check_fee(commission_per_contract_dollars)
    validated_legs = _validate_legs_numerics(legs)
    net_calls, total_contracts, entry_cf, entry_debit, entry_comm, rt_comm = (
        _compute_entry_accounting(validated_legs, fee)
    )
    vertex_spots = (0.0,) + tuple(sorted({s for _, s, _, _, _, _ in validated_legs}))

    def _result(
        accepted: bool,
        reason: str | None,
        min_pnl: float = -math.inf,
        max_loss: float = math.inf,
        worst_spot: float = math.inf,
    ) -> RiskCheckResult:
        if not accepted and strict:
            raise ValueError(reason)
        return RiskCheckResult(
            accepted, reason, net_calls, total_contracts, entry_debit,
            entry_comm, rt_comm, min_pnl, max_loss, worst_spot, vertex_spots,
        )

    expirations = {exp for _, _, exp, _, _, _ in validated_legs}
    if len(expirations) > 1:
        return _result(False, f"Mixed expiration_date across legs: {sorted(expirations)}")

    seen_keys: set[tuple[OptionType, float]] = set()
    for opt, strike, _, _, _, _ in validated_legs:
        if (key := (opt, strike)) in seen_keys:
            return _result(False, f"Duplicate leg for (option_type={opt!r}, strike={strike})")
        seen_keys.add(key)

    for idx, (_, _, _, contracts, bid, ask) in enumerate(validated_legs):
        if bid < 0.0:
            return _result(False, f"Leg legs[{idx}] requires entry_bid_per_share >= 0, got {bid}")
        if bid > ask:
            return _result(False, f"Crossed quote on legs[{idx}]: bid ({bid}) > ask ({ask})")
        if contracts > 0 and ask <= 0.0:
            return _result(
                False, f"Buy leg legs[{idx}] requires entry_ask_per_share > 0, got {ask}"
            )

    if net_calls < 0:
        return _result(
            False, f"Zero net short calls invariant violated: net_call_contracts={net_calls} < 0"
        )

    min_pnl = math.inf
    worst_spot = vertex_spots[0]
    base_pnl = entry_cf - rt_comm
    for spot in vertex_spots:
        intrinsic_dollars = sum(
            float(c) * (max(spot - s, 0.0) if opt == "call" else max(s - spot, 0.0)) * 100.0
            for opt, s, _, c, _, _ in validated_legs
        )
        pnl_at_vertex = base_pnl + intrinsic_dollars
        if not math.isfinite(pnl_at_vertex):
            raise ValueError("Non-finite vertex P/L overflow")
        if pnl_at_vertex < min_pnl:
            min_pnl, worst_spot = pnl_at_vertex, spot

    max_loss = max(0.0, -min_pnl)
    if max_loss > cap:
        return _result(
            False,
            f"analytical_max_loss_dollars ({max_loss:.6f}) exceeds "
            f"max_risk_cap_dollars ({cap:.6f})",
            min_pnl,
            max_loss,
            worst_spot,
        )
    return _result(True, None, min_pnl, max_loss, worst_spot)


def evaluate_expiry_pnl_vector(
    legs: Sequence[OptionLeg],
    spots: np.ndarray,
    *,
    commission_per_contract_dollars: float = DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
) -> np.ndarray:
    """Compute vectorized expiry net P/L (dollars) across ``spots`` including round-trip fees."""
    fee = _check_fee(commission_per_contract_dollars)
    validated_legs = _validate_legs_numerics(legs)
    spots_arr = to_float64_array(spots, "spots", non_negative=True)
    _, _, entry_cf, _, _, rt_comm = _compute_entry_accounting(validated_legs, fee)

    pnl = np.full(spots_arr.shape, entry_cf - rt_comm, dtype=np.float64)
    for opt, strike, _, contracts, _, _ in validated_legs:
        intr = (
            np.maximum(spots_arr - strike, 0.0)
            if opt == "call"
            else np.maximum(strike - spots_arr, 0.0)
        )
        pnl = pnl + (float(contracts) * float(CONTRACT_MULTIPLIER)) * intr

    if not np.all(np.isfinite(pnl)):
        raise ValueError("Non-finite expiry P/L overflow")
    return np.asarray(pnl, dtype=np.float64)


def evaluate_mark_to_market_pnl_grid(
    legs: Sequence[OptionLeg],
    exit_bid_matrix: np.ndarray,
    exit_ask_matrix: np.ndarray,
    *,
    commission_per_contract_dollars: float = DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
) -> np.ndarray:
    """Compute vectorized mark-to-market net P/L (dollars) across exit bid/ask quotes."""
    fee = _check_fee(commission_per_contract_dollars)
    validated_legs = _validate_legs_numerics(legs)
    bid_mat = to_float64_array(exit_bid_matrix, "exit_bid_matrix", non_negative=True)
    ask_mat = to_float64_array(exit_ask_matrix, "exit_ask_matrix", non_negative=True)

    if bid_mat.ndim != 2 or ask_mat.ndim != 2 or bid_mat.shape != ask_mat.shape:
        raise ValueError(
            f"exit quote matrices must match 2-D shape, got {bid_mat.shape} vs {ask_mat.shape}"
        )
    if bid_mat.shape[0] != len(validated_legs):
        raise ValueError(
            f"exit quote matrix row count ({bid_mat.shape[0]}) != len(legs) ({len(validated_legs)})"
        )
    if np.any(bid_mat > ask_mat):
        raise ValueError("Crossed exit quotes detected: exit_bid_matrix > exit_ask_matrix")

    _, _, entry_cf, _, _, rt_comm = _compute_entry_accounting(validated_legs, fee)
    pnl = np.full((bid_mat.shape[1],), entry_cf - rt_comm, dtype=np.float64)
    for idx, (_, _, _, contracts, _, _) in enumerate(validated_legs):
        pnl = pnl + (float(contracts) * float(CONTRACT_MULTIPLIER)) * (
            bid_mat[idx] if contracts > 0 else ask_mat[idx]
        )

    if not np.all(np.isfinite(pnl)):
        raise ValueError("Non-finite mark-to-market P/L overflow")
    return np.asarray(pnl, dtype=np.float64)


def compute_realized_pnl(
    legs: Sequence[OptionLeg],
    exit_chain: Sequence[OptionQuote],
    *,
    commission_per_contract_dollars: float = DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
) -> RealizedPnlResult:
    """Compute exact realized P/L from entered legs and ``exit_chain`` quotes."""
    fee = _check_fee(commission_per_contract_dollars)
    validated_legs = _validate_legs_numerics(legs)
    validate_uniform_chain(
        exit_chain, expected_snapshot="exit", caller="compute_realized_pnl",
        chain_name="exit_chain", check_expiration=False, error_style="mixed",
    )

    exit_by_key: dict[tuple[OptionType, float, date], OptionQuote] = {}
    for quote in exit_chain:
        key = (quote.option_type, quote.strike_per_share, quote.expiration_date)
        if key in exit_by_key:
            raise ValueError(
                f"Duplicate exit quote for (option_type={quote.option_type!r}, "
                f"strike={quote.strike_per_share}, expiration={quote.expiration_date})"
            )
        exit_by_key[key] = quote

    _, total_contracts, entry_cf, _, _, rt_comm = _compute_entry_accounting(validated_legs, fee)
    exit_cf = 0.0
    for opt, strike, exp, contracts, _, _ in validated_legs:
        key = (opt, strike, exp)
        exit_quote = exit_by_key.get(key)
        if exit_quote is None:
            raise ValueError(f"Missing exit quote for ({opt!r}, strike={strike}, expiration={exp})")
        exit_bid = require_finite(
            exit_quote.bid_per_share, "exit_quote.bid_per_share", non_negative=True
        )
        exit_ask = require_finite(
            exit_quote.ask_per_share, "exit_quote.ask_per_share", non_negative=True
        )
        if exit_bid > exit_ask:
            raise ValueError(f"Crossed exit quote for {key}: bid ({exit_bid}) > ask ({exit_ask})")
        exec_px = exit_bid if contracts > 0 else exit_ask
        leg_cf = float(contracts) * exec_px * float(CONTRACT_MULTIPLIER)
        if not math.isfinite(leg_cf):
            raise ValueError("Non-finite exit cashflow overflow")
        exit_cf += leg_cf

    gross_pnl = entry_cf + exit_cf
    net_pnl = gross_pnl - rt_comm
    if not (math.isfinite(exit_cf) and math.isfinite(gross_pnl) and math.isfinite(net_pnl)):
        raise ValueError("Non-finite realized P/L overflow")
    return RealizedPnlResult(entry_cf, exit_cf, gross_pnl, rt_comm, net_pnl, total_contracts)


def scale_legs_to_risk_cap(
    unit_legs: Sequence[OptionLeg],
    *,
    max_risk_cap_dollars: float = DEFAULT_MAX_RISK_CAP_DOLLARS,
    commission_per_contract_dollars: float = DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
) -> int:
    """Return exact max integer ``q >= 0`` passing ``audit_structure_risk``."""
    cap = require_finite(max_risk_cap_dollars, "max_risk_cap_dollars", strictly_positive=True)
    fee = _check_fee(commission_per_contract_dollars)
    unit_audit = audit_structure_risk(
        unit_legs, max_risk_cap_dollars=cap, commission_per_contract_dollars=fee, strict=False
    )
    if not unit_audit.accepted:
        return 0

    max_abs_unit = max(abs(int(leg.contracts)) for leg in unit_legs)
    max_feasible_q = MAX_ABS_CONTRACTS // max_abs_unit
    unit_loss = unit_audit.analytical_max_loss_dollars
    q = (
        max_feasible_q
        if unit_loss <= 0.0 or (cap / float(max_feasible_q)) >= unit_loss
        else min(int(math.floor(cap / unit_loss)), max_feasible_q)
    )

    def _scaled_passes(scale: int) -> bool:
        if scale <= 0 or scale > max_feasible_q:
            return False
        scaled = [replace(leg, contracts=int(leg.contracts) * scale) for leg in unit_legs]
        try:
            return audit_structure_risk(
                scaled, max_risk_cap_dollars=cap, commission_per_contract_dollars=fee, strict=False
            ).accepted
        except ValueError:
            return False

    if q > 0 and not _scaled_passes(q):
        lo, hi = 0, q
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if _scaled_passes(mid):
                lo = mid
            else:
                hi = mid
        q = lo

    while q < max_feasible_q and _scaled_passes(q + 1):
        q += 1
    return q


def realize_decision_pnl(
    decision: TradeDecision,
    exit_chain: Sequence[OptionQuote],
    *,
    max_risk_cap_dollars: float = DEFAULT_MAX_RISK_CAP_DOLLARS,
    commission_per_contract_dollars: float = DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
) -> float:
    """Audit ``decision`` under ``strict=True`` and return net realized P/L in dollars."""
    if decision.structure_name == "NO_TRADE":
        return 0.0
    audit_structure_risk(
        decision.legs,
        max_risk_cap_dollars=max_risk_cap_dollars,
        commission_per_contract_dollars=commission_per_contract_dollars,
        strict=True,
    )
    return compute_realized_pnl(
        decision.legs,
        exit_chain,
        commission_per_contract_dollars=commission_per_contract_dollars,
    ).net_pnl_dollars
