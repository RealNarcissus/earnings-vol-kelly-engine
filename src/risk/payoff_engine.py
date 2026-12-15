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

from src.schemas import (
    CONTRACT_MULTIPLIER,
    DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
    DEFAULT_MAX_RISK_CAP_DOLLARS,
    OptionLeg,
    OptionQuote,
    OptionType,
)

MAX_ABS_CONTRACTS: int = 10**9
MAX_STRIKE_PER_SHARE: float = 1e9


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


@dataclass(frozen=True, slots=True)
class _ValidatedLeg:
    option_type: OptionType
    strike: float
    expiration_date: date
    contracts: int
    bid: float
    ask: float

    @property
    def exec_price(self) -> float:
        return self.ask if self.contracts > 0 else self.bid


def _contains_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            return True
        if value.dtype == object:
            return any(_contains_bool(item) for item in value.flat)
        return False
    if isinstance(value, (list, tuple)):
        return any(_contains_bool(item) for item in value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(_contains_bool(item) for item in value)
    return False


def _require_non_bool_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-boolean integer, got {type(value).__name__}")
    return int(value)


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


def _to_float64_array(value: object, name: str, *, non_negative: bool = False) -> np.ndarray:
    if isinstance(value, (str, bytes, bytearray)) or _contains_bool(value):
        raise ValueError(f"{name} must be numeric and must not contain booleans")
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} could not be converted to float64 array") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    if non_negative and np.any(arr < 0.0):
        raise ValueError(f"{name} must be >= 0")
    return arr


def _validate_legs_numerics(legs: Sequence[OptionLeg]) -> list[_ValidatedLeg]:
    if len(legs) == 0:
        raise ValueError("legs must be non-empty")

    validated: list[_ValidatedLeg] = []
    for idx, leg in enumerate(legs):
        if leg.option_type == "call":
            opt: OptionType = "call"
        elif leg.option_type == "put":
            opt = "put"
        else:
            raise ValueError(f"legs[{idx}].option_type must be 'call' or 'put'")

        contracts = _require_non_bool_int(leg.contracts, f"legs[{idx}].contracts")
        if contracts == 0:
            raise ValueError(f"legs[{idx}].contracts must be non-zero")
        if abs(contracts) > MAX_ABS_CONTRACTS:
            raise ValueError(
                f"legs[{idx}].contracts ({contracts}) exceeds overflow guard "
                f"(|contracts| <= {MAX_ABS_CONTRACTS})"
            )

        strike = _require_non_bool_finite(
            leg.strike_per_share, f"legs[{idx}].strike_per_share", strictly_positive=True
        )
        if strike > MAX_STRIKE_PER_SHARE:
            raise ValueError(
                f"legs[{idx}].strike_per_share ({strike}) exceeds overflow guard "
                f"(<= {MAX_STRIKE_PER_SHARE})"
            )

        bid = _require_non_bool_finite(
            leg.entry_bid_per_share, f"legs[{idx}].entry_bid_per_share"
        )
        ask = _require_non_bool_finite(
            leg.entry_ask_per_share, f"legs[{idx}].entry_ask_per_share"
        )

        validated.append(
            _ValidatedLeg(
                option_type=opt,
                strike=strike,
                expiration_date=leg.expiration_date,
                contracts=contracts,
                bid=bid,
                ask=ask,
            )
        )
    return validated


def _compute_entry_accounting(
    validated_legs: Sequence[_ValidatedLeg],
    commission_per_contract_dollars: float,
) -> tuple[int, int, float, float, float, float]:
    net_call_contracts = sum(leg.contracts for leg in validated_legs if leg.option_type == "call")
    total_contracts = sum(abs(leg.contracts) for leg in validated_legs)
    if total_contracts > MAX_ABS_CONTRACTS * len(validated_legs):
        raise ValueError("total_contracts overflow")

    entry_cashflow = 0.0
    for leg in validated_legs:
        leg_cf = -float(leg.contracts) * leg.exec_price * float(CONTRACT_MULTIPLIER)
        if not math.isfinite(leg_cf):
            raise ValueError("Non-finite entry cashflow overflow")
        entry_cashflow += leg_cf
    if not math.isfinite(entry_cashflow):
        raise ValueError("Non-finite total entry cashflow overflow")

    entry_debit = -entry_cashflow
    entry_commission = commission_per_contract_dollars * float(total_contracts)
    round_trip_commission = 2.0 * entry_commission
    if not (math.isfinite(entry_commission) and math.isfinite(round_trip_commission)):
        raise ValueError("Non-finite commission overflow")

    return (
        net_call_contracts,
        total_contracts,
        entry_cashflow,
        entry_debit,
        entry_commission,
        round_trip_commission,
    )


def _reject_or_raise(
    *,
    strict: bool,
    reason: str,
    net_call_contracts: int,
    total_contracts: int,
    entry_debit_dollars: float,
    entry_commission_dollars: float,
    round_trip_commission_dollars: float,
    min_expiry_pnl_dollars: float,
    analytical_max_loss_dollars: float,
    worst_vertex_spot_per_share: float,
    vertex_spots: tuple[float, ...],
) -> RiskCheckResult:
    if strict:
        raise ValueError(reason)
    return RiskCheckResult(
        accepted=False,
        rejection_reason=reason,
        net_call_contracts=net_call_contracts,
        total_contracts=total_contracts,
        entry_debit_dollars=entry_debit_dollars,
        entry_commission_dollars=entry_commission_dollars,
        round_trip_commission_dollars=round_trip_commission_dollars,
        min_expiry_pnl_dollars=min_expiry_pnl_dollars,
        analytical_max_loss_dollars=analytical_max_loss_dollars,
        worst_vertex_spot_per_share=worst_vertex_spot_per_share,
        vertex_spots=vertex_spots,
    )


def audit_structure_risk(
    legs: Sequence[OptionLeg],
    *,
    max_risk_cap_dollars: float = DEFAULT_MAX_RISK_CAP_DOLLARS,
    commission_per_contract_dollars: float = DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
    strict: bool = True,
) -> RiskCheckResult:
    """Audit a multi-leg structure for defined-risk invariants and analytical vertex max loss.

    Always raises ``ValueError`` on malformed inputs (empty ``legs``, booleans,
    non-finite or overflow values, ``contracts == 0``, ``max_risk_cap_dollars <= 0``,
    ``commission_per_contract_dollars < 0``). Domain violations (mixed expirations,
    duplicate leg keys, invalid/crossed quotes, ``net_call_contracts < 0``, or
    ``analytical_max_loss_dollars > max_risk_cap_dollars``) raise ``ValueError``
    when ``strict=True`` and return ``RiskCheckResult(accepted=False, ...)`` when
    ``strict=False``.
    """
    cap = _require_non_bool_finite(
        max_risk_cap_dollars, "max_risk_cap_dollars", strictly_positive=True
    )
    fee = _require_non_bool_finite(
        commission_per_contract_dollars,
        "commission_per_contract_dollars",
        non_negative=True,
    )
    validated_legs = _validate_legs_numerics(legs)

    (
        net_call_contracts,
        total_contracts,
        entry_cashflow,
        entry_debit,
        entry_commission,
        round_trip_commission,
    ) = _compute_entry_accounting(validated_legs, fee)

    vertex_spots: tuple[float, ...] = (0.0,) + tuple(
        sorted({leg.strike for leg in validated_legs})
    )

    expirations = {leg.expiration_date for leg in validated_legs}
    if len(expirations) > 1:
        return _reject_or_raise(
            strict=strict,
            reason=f"Mixed expiration_date across legs: {sorted(expirations)}",
            net_call_contracts=net_call_contracts,
            total_contracts=total_contracts,
            entry_debit_dollars=entry_debit,
            entry_commission_dollars=entry_commission,
            round_trip_commission_dollars=round_trip_commission,
            min_expiry_pnl_dollars=-math.inf,
            analytical_max_loss_dollars=math.inf,
            worst_vertex_spot_per_share=math.inf,
            vertex_spots=vertex_spots,
        )

    seen_keys: set[tuple[OptionType, float]] = set()
    for leg in validated_legs:
        key = (leg.option_type, leg.strike)
        if key in seen_keys:
            return _reject_or_raise(
                strict=strict,
                reason=f"Duplicate leg for (option_type={leg.option_type!r}, strike={leg.strike})",
                net_call_contracts=net_call_contracts,
                total_contracts=total_contracts,
                entry_debit_dollars=entry_debit,
                entry_commission_dollars=entry_commission,
                round_trip_commission_dollars=round_trip_commission,
                min_expiry_pnl_dollars=-math.inf,
                analytical_max_loss_dollars=math.inf,
                worst_vertex_spot_per_share=math.inf,
                vertex_spots=vertex_spots,
            )
        seen_keys.add(key)

    for idx, leg in enumerate(validated_legs):
        if leg.bid < 0.0:
            return _reject_or_raise(
                strict=strict,
                reason=f"Leg legs[{idx}] requires entry_bid_per_share >= 0, got {leg.bid}",
                net_call_contracts=net_call_contracts,
                total_contracts=total_contracts,
                entry_debit_dollars=entry_debit,
                entry_commission_dollars=entry_commission,
                round_trip_commission_dollars=round_trip_commission,
                min_expiry_pnl_dollars=-math.inf,
                analytical_max_loss_dollars=math.inf,
                worst_vertex_spot_per_share=math.inf,
                vertex_spots=vertex_spots,
            )
        if leg.bid > leg.ask:
            return _reject_or_raise(
                strict=strict,
                reason=f"Crossed quote on legs[{idx}]: bid ({leg.bid}) > ask ({leg.ask})",
                net_call_contracts=net_call_contracts,
                total_contracts=total_contracts,
                entry_debit_dollars=entry_debit,
                entry_commission_dollars=entry_commission,
                round_trip_commission_dollars=round_trip_commission,
                min_expiry_pnl_dollars=-math.inf,
                analytical_max_loss_dollars=math.inf,
                worst_vertex_spot_per_share=math.inf,
                vertex_spots=vertex_spots,
            )
        if leg.contracts > 0 and leg.ask <= 0.0:
            return _reject_or_raise(
                strict=strict,
                reason=f"Buy leg legs[{idx}] requires entry_ask_per_share > 0, got {leg.ask}",
                net_call_contracts=net_call_contracts,
                total_contracts=total_contracts,
                entry_debit_dollars=entry_debit,
                entry_commission_dollars=entry_commission,
                round_trip_commission_dollars=round_trip_commission,
                min_expiry_pnl_dollars=-math.inf,
                analytical_max_loss_dollars=math.inf,
                worst_vertex_spot_per_share=math.inf,
                vertex_spots=vertex_spots,
            )

    if net_call_contracts < 0:
        return _reject_or_raise(
            strict=strict,
            reason=(
                "Zero net short calls invariant violated: "
                f"net_call_contracts={net_call_contracts} < 0"
            ),
            net_call_contracts=net_call_contracts,
            total_contracts=total_contracts,
            entry_debit_dollars=entry_debit,
            entry_commission_dollars=entry_commission,
            round_trip_commission_dollars=round_trip_commission,
            min_expiry_pnl_dollars=-math.inf,
            analytical_max_loss_dollars=math.inf,
            worst_vertex_spot_per_share=math.inf,
            vertex_spots=vertex_spots,
        )

    min_pnl = math.inf
    worst_spot = vertex_spots[0]
    base_pnl = entry_cashflow - round_trip_commission
    for spot in vertex_spots:
        intrinsic_dollars = 0.0
        for leg in validated_legs:
            intrinsic_ps = (
                max(spot - leg.strike, 0.0)
                if leg.option_type == "call"
                else max(leg.strike - spot, 0.0)
            )
            intrinsic_dollars += float(leg.contracts) * intrinsic_ps * float(CONTRACT_MULTIPLIER)
        pnl_at_vertex = base_pnl + intrinsic_dollars
        if not math.isfinite(pnl_at_vertex):
            raise ValueError("Non-finite vertex P/L overflow")
        if pnl_at_vertex < min_pnl:
            min_pnl = pnl_at_vertex
            worst_spot = spot

    analytical_max_loss = max(0.0, -min_pnl)
    if analytical_max_loss > cap:
        return _reject_or_raise(
            strict=strict,
            reason=(
                f"analytical_max_loss_dollars ({analytical_max_loss:.6f}) exceeds "
                f"max_risk_cap_dollars ({cap:.6f})"
            ),
            net_call_contracts=net_call_contracts,
            total_contracts=total_contracts,
            entry_debit_dollars=entry_debit,
            entry_commission_dollars=entry_commission,
            round_trip_commission_dollars=round_trip_commission,
            min_expiry_pnl_dollars=min_pnl,
            analytical_max_loss_dollars=analytical_max_loss,
            worst_vertex_spot_per_share=worst_spot,
            vertex_spots=vertex_spots,
        )

    return RiskCheckResult(
        accepted=True,
        rejection_reason=None,
        net_call_contracts=net_call_contracts,
        total_contracts=total_contracts,
        entry_debit_dollars=entry_debit,
        entry_commission_dollars=entry_commission,
        round_trip_commission_dollars=round_trip_commission,
        min_expiry_pnl_dollars=min_pnl,
        analytical_max_loss_dollars=analytical_max_loss,
        worst_vertex_spot_per_share=worst_spot,
        vertex_spots=vertex_spots,
    )


def evaluate_expiry_pnl_vector(
    legs: Sequence[OptionLeg],
    spots: np.ndarray,
    *,
    commission_per_contract_dollars: float = DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
) -> np.ndarray:
    """Compute vectorized expiry net P/L (dollars) across ``spots`` including round-trip fees."""
    fee = _require_non_bool_finite(
        commission_per_contract_dollars,
        "commission_per_contract_dollars",
        non_negative=True,
    )
    validated_legs = _validate_legs_numerics(legs)
    spots_arr = _to_float64_array(spots, "spots", non_negative=True)
    _, _, entry_cashflow, _, _, round_trip_commission = _compute_entry_accounting(
        validated_legs, fee
    )

    pnl = np.full(spots_arr.shape, entry_cashflow - round_trip_commission, dtype=np.float64)
    for leg in validated_legs:
        if leg.option_type == "call":
            intrinsic = np.maximum(spots_arr - leg.strike, 0.0)
        else:
            intrinsic = np.maximum(leg.strike - spots_arr, 0.0)
        pnl = pnl + (float(leg.contracts) * float(CONTRACT_MULTIPLIER)) * intrinsic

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
    """Compute vectorized mark-to-market net P/L (dollars) across a grid of exit bid/ask quotes.

    Long legs liquidate at ``exit_bid_matrix[i]``; short legs buy back at
    ``exit_ask_matrix[i]``; full round-trip commissions are deducted.
    """
    fee = _require_non_bool_finite(
        commission_per_contract_dollars,
        "commission_per_contract_dollars",
        non_negative=True,
    )
    validated_legs = _validate_legs_numerics(legs)
    bid_mat = _to_float64_array(exit_bid_matrix, "exit_bid_matrix", non_negative=True)
    ask_mat = _to_float64_array(exit_ask_matrix, "exit_ask_matrix", non_negative=True)

    if bid_mat.ndim != 2 or ask_mat.ndim != 2:
        raise ValueError(
            f"exit_bid_matrix and exit_ask_matrix must be 2-D, got {bid_mat.shape} and "
            f"{ask_mat.shape}"
        )
    if bid_mat.shape != ask_mat.shape:
        raise ValueError(
            f"exit_bid_matrix shape {bid_mat.shape} != exit_ask_matrix shape {ask_mat.shape}"
        )
    if bid_mat.shape[0] != len(validated_legs):
        raise ValueError(
            f"exit quote matrix row count ({bid_mat.shape[0]}) != len(legs) ({len(validated_legs)})"
        )
    if np.any(bid_mat > ask_mat):
        raise ValueError("Crossed exit quotes detected: exit_bid_matrix > exit_ask_matrix")

    _, _, entry_cashflow, _, _, round_trip_commission = _compute_entry_accounting(
        validated_legs, fee
    )

    pnl = np.full((bid_mat.shape[1],), entry_cashflow - round_trip_commission, dtype=np.float64)
    for idx, leg in enumerate(validated_legs):
        exit_price_row = bid_mat[idx] if leg.contracts > 0 else ask_mat[idx]
        pnl = pnl + (float(leg.contracts) * float(CONTRACT_MULTIPLIER)) * exit_price_row

    if not np.all(np.isfinite(pnl)):
        raise ValueError("Non-finite mark-to-market P/L overflow")
    return np.asarray(pnl, dtype=np.float64)


def compute_realized_pnl(
    legs: Sequence[OptionLeg],
    exit_chain: Sequence[OptionQuote],
    *,
    commission_per_contract_dollars: float = DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
) -> RealizedPnlResult:
    """Compute exact realized P/L from entered legs and ``exit_chain`` quotes.

    Matches every leg by ``(option_type, strike_per_share, expiration_date)``.
    Raises ``ValueError`` if any leg is missing or duplicated in ``exit_chain``.
    Always charges round-trip commissions (entry + exit) even on worthless closes.
    """
    fee = _require_non_bool_finite(
        commission_per_contract_dollars,
        "commission_per_contract_dollars",
        non_negative=True,
    )
    validated_legs = _validate_legs_numerics(legs)
    if len(exit_chain) == 0:
        raise ValueError("exit_chain must be non-empty")

    first_exit = exit_chain[0]
    first_ticker = first_exit.ticker
    first_quote_date = first_exit.quote_date

    exit_by_key: dict[tuple[OptionType, float, date], OptionQuote] = {}
    for quote in exit_chain:
        if quote.snapshot != "exit":
            raise ValueError(
                f"compute_realized_pnl requires snapshot == 'exit', got {quote.snapshot!r}"
            )
        if quote.ticker != first_ticker:
            raise ValueError(
                f"Mixed ticker in exit_chain: {first_ticker!r} and {quote.ticker!r}"
            )
        if quote.quote_date != first_quote_date:
            raise ValueError(
                f"Mixed quote_date in exit_chain: {first_quote_date} and {quote.quote_date}"
            )
        key = (quote.option_type, quote.strike_per_share, quote.expiration_date)
        if key in exit_by_key:
            raise ValueError(
                f"Duplicate exit quote for (option_type={quote.option_type!r}, "
                f"strike={quote.strike_per_share}, expiration={quote.expiration_date})"
            )
        exit_by_key[key] = quote

    _, total_contracts, entry_cashflow, _, _, round_trip_commission = _compute_entry_accounting(
        validated_legs, fee
    )

    exit_cashflow = 0.0
    for leg in validated_legs:
        key = (leg.option_type, leg.strike, leg.expiration_date)
        exit_quote = exit_by_key.get(key)
        if exit_quote is None:
            raise ValueError(
                f"Missing exit quote for leg (option_type={leg.option_type!r}, "
                f"strike={leg.strike}, expiration={leg.expiration_date})"
            )
        exit_bid = _require_non_bool_finite(
            exit_quote.bid_per_share, "exit_quote.bid_per_share", non_negative=True
        )
        exit_ask = _require_non_bool_finite(
            exit_quote.ask_per_share, "exit_quote.ask_per_share", non_negative=True
        )
        if exit_bid > exit_ask:
            raise ValueError(
                f"Crossed exit quote for {key}: bid ({exit_bid}) > ask ({exit_ask})"
            )
        exit_exec = exit_bid if leg.contracts > 0 else exit_ask
        leg_exit_cf = float(leg.contracts) * exit_exec * float(CONTRACT_MULTIPLIER)
        if not math.isfinite(leg_exit_cf):
            raise ValueError("Non-finite exit cashflow overflow")
        exit_cashflow += leg_exit_cf

    gross_pnl = entry_cashflow + exit_cashflow
    net_pnl = gross_pnl - round_trip_commission
    if not (math.isfinite(exit_cashflow) and math.isfinite(gross_pnl) and math.isfinite(net_pnl)):
        raise ValueError("Non-finite realized P/L overflow")

    return RealizedPnlResult(
        entry_cashflow_dollars=entry_cashflow,
        exit_cashflow_dollars=exit_cashflow,
        gross_pnl_dollars=gross_pnl,
        round_trip_commission_dollars=round_trip_commission,
        net_pnl_dollars=net_pnl,
        total_contracts=total_contracts,
    )


def scale_legs_to_risk_cap(
    unit_legs: Sequence[OptionLeg],
    *,
    max_risk_cap_dollars: float = DEFAULT_MAX_RISK_CAP_DOLLARS,
    commission_per_contract_dollars: float = DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
) -> int:
    """Return the exact largest integer ``q >= 0`` whose scaled legs pass ``audit_structure_risk``.

    Returns ``0`` if ``unit_legs`` fail any domain risk check (including net short
    calls or mixed expirations) or if a single unit exceeds ``max_risk_cap_dollars``.
    """
    cap = _require_non_bool_finite(
        max_risk_cap_dollars, "max_risk_cap_dollars", strictly_positive=True
    )
    fee = _require_non_bool_finite(
        commission_per_contract_dollars,
        "commission_per_contract_dollars",
        non_negative=True,
    )
    unit_audit = audit_structure_risk(
        unit_legs,
        max_risk_cap_dollars=cap,
        commission_per_contract_dollars=fee,
        strict=False,
    )
    if not unit_audit.accepted:
        return 0

    max_abs_unit = max(abs(int(leg.contracts)) for leg in unit_legs)
    max_feasible_q = MAX_ABS_CONTRACTS // max_abs_unit

    unit_loss = unit_audit.analytical_max_loss_dollars
    if unit_loss <= 0.0 or (cap / float(max_feasible_q)) >= unit_loss:
        q = max_feasible_q
    else:
        q = min(int(math.floor(cap / unit_loss)), max_feasible_q)

    def _scaled_passes(scale: int) -> bool:
        if scale <= 0 or scale > max_feasible_q:
            return False
        scaled = [replace(leg, contracts=int(leg.contracts) * scale) for leg in unit_legs]
        try:
            res = audit_structure_risk(
                scaled,
                max_risk_cap_dollars=cap,
                commission_per_contract_dollars=fee,
                strict=False,
            )
        except ValueError:
            return False
        return res.accepted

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
