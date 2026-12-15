"""Offline tests and Hypothesis vertex-fuzzing oracle for payoff and risk engine."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.risk import (
    MAX_ABS_CONTRACTS,
    audit_structure_risk,
    compute_realized_pnl,
    evaluate_expiry_pnl_vector,
    evaluate_mark_to_market_pnl_grid,
    scale_legs_to_risk_cap,
)
from src.schemas import (
    DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
    OptionLeg,
    OptionQuote,
    OptionType,
)

EXP = date(2025, 2, 21)
EXIT_DATE = date(2025, 2, 20)


def _leg(
    opt: OptionType,
    strike: float,
    contracts: int,
    bid: float,
    ask: float,
    expiration: date = EXP,
) -> OptionLeg:
    return OptionLeg(
        option_type=opt,
        strike_per_share=strike,
        expiration_date=expiration,
        contracts=contracts,
        entry_bid_per_share=bid,
        entry_ask_per_share=ask,
    )


def _exit_quote(
    opt: OptionType,
    strike: float,
    bid: float,
    ask: float,
    *,
    spot: float = 100.0,
    expiration: date = EXP,
    quote_date: date = EXIT_DATE,
) -> OptionQuote:
    return OptionQuote(
        ticker="TEST",
        quote_date=quote_date,
        expiration_date=expiration,
        snapshot="exit",
        option_type=opt,
        strike_per_share=strike,
        bid_per_share=bid,
        ask_per_share=ask,
        iv_decimal=0.30 if (expiration - quote_date).days > 0 else 0.0,
        underlying_spot_per_share=spot,
        dte_calendar=(expiration - quote_date).days,
    )


# ---------------------------------------------------------------------------
# Hand-verified multi-leg structures
# ---------------------------------------------------------------------------


def test_hand_verified_defined_risk_structures() -> None:
    fee = DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS  # 0.65

    # 1. Long strangle: +1 105C @ ask 2.10, +1 95P @ ask 1.90
    strangle = [
        _leg("call", 105.0, +1, 1.90, 2.10),
        _leg("put", 95.0, +1, 1.70, 1.90),
    ]
    res = audit_structure_risk(strangle, max_risk_cap_dollars=5_000.0, strict=True)
    assert res.accepted is True
    assert res.net_call_contracts == 1
    assert res.total_contracts == 2
    assert math.isclose(res.entry_debit_dollars, 400.0, abs_tol=1e-9)
    assert math.isclose(res.round_trip_commission_dollars, 2.0 * 2 * fee, abs_tol=1e-9)
    assert math.isclose(res.analytical_max_loss_dollars, 400.0 + 4.0 * fee, abs_tol=1e-9)

    # 2. Bull call spread: +1 100C @ ask 4.50, -1 110C @ bid 1.50
    bull_call = [
        _leg("call", 100.0, +1, 4.30, 4.50),
        _leg("call", 110.0, -1, 1.50, 1.70),
    ]
    res_bc = audit_structure_risk(bull_call, max_risk_cap_dollars=5_000.0, strict=True)
    assert res_bc.net_call_contracts == 0
    assert math.isclose(res_bc.entry_debit_dollars, 300.0, abs_tol=1e-9)
    assert math.isclose(res_bc.analytical_max_loss_dollars, 300.0 + 4.0 * fee, abs_tol=1e-9)

    # 3. Bear put spread: +1 100P @ ask 4.20, -1 90P @ bid 1.20
    bear_put = [
        _leg("put", 100.0, +1, 4.00, 4.20),
        _leg("put", 90.0, -1, 1.20, 1.40),
    ]
    res_bp = audit_structure_risk(bear_put, max_risk_cap_dollars=5_000.0, strict=True)
    assert res_bp.net_call_contracts == 0
    assert math.isclose(res_bp.analytical_max_loss_dollars, 300.0 + 4.0 * fee, abs_tol=1e-9)

    # 4. Short iron condor: -1 95P @ bid 2.00, +1 85P @ ask 0.50,
    #    -1 105C @ bid 2.00, +1 115C @ ask 0.50
    # Credit = (2.0 + 2.0 - 0.5 - 0.5) * 100 = 300; wing width = 1000; max loss = 700 + 8*fee
    condor = [
        _leg("put", 95.0, -1, 2.00, 2.20),
        _leg("put", 85.0, +1, 0.40, 0.50),
        _leg("call", 105.0, -1, 2.00, 2.20),
        _leg("call", 115.0, +1, 0.40, 0.50),
    ]
    res_ic = audit_structure_risk(condor, max_risk_cap_dollars=5_000.0, strict=True)
    assert res_ic.net_call_contracts == 0
    assert math.isclose(res_ic.entry_debit_dollars, -300.0, abs_tol=1e-9)
    assert math.isclose(res_ic.analytical_max_loss_dollars, 700.0 + 8.0 * fee, abs_tol=1e-9)

    # 5. Long call butterfly: +1 95C @ 7.0, -2 100C @ 4.0, +1 105C @ 2.0
    # Debit = (7 - 8 + 2) * 100 = 100; max loss = 100 + 8*fee
    butterfly = [
        _leg("call", 95.0, +1, 6.80, 7.00),
        _leg("call", 100.0, -2, 4.00, 4.20),
        _leg("call", 105.0, +1, 1.80, 2.00),
    ]
    res_bf = audit_structure_risk(butterfly, max_risk_cap_dollars=5_000.0, strict=True)
    assert res_bf.net_call_contracts == 0
    assert math.isclose(res_bf.analytical_max_loss_dollars, 100.0 + 8.0 * fee, abs_tol=1e-9)

    # 6. 1x2 call backspread: -1 100C @ bid 6.0, +2 105C @ ask 3.5 -> net_calls = +1
    # Entry debit = (7.0 - 6.0)*100 = 100; worst at S=105: -100 - 6*fee - 500 = -600 - 6*fee
    backspread = [
        _leg("call", 100.0, -1, 6.00, 6.20),
        _leg("call", 105.0, +2, 3.30, 3.50),
    ]
    res_bs = audit_structure_risk(backspread, max_risk_cap_dollars=5_000.0, strict=True)
    assert res_bs.net_call_contracts == 1
    assert res_bs.worst_vertex_spot_per_share == 105.0
    assert math.isclose(res_bs.analytical_max_loss_dollars, 600.0 + 6.0 * fee, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# Exhaustive rejection visibility tests
# ---------------------------------------------------------------------------


def test_malformed_inputs_always_raise_value_error() -> None:
    valid_leg = _leg("call", 100.0, +1, 2.0, 2.2)

    with pytest.raises(ValueError):
        audit_structure_risk([], strict=False)
    with pytest.raises(ValueError):
        audit_structure_risk([valid_leg], max_risk_cap_dollars=True, strict=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        audit_structure_risk([valid_leg], commission_per_contract_dollars=False, strict=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        audit_structure_risk([valid_leg], max_risk_cap_dollars=0.0, strict=False)
    with pytest.raises(ValueError):
        audit_structure_risk([valid_leg], max_risk_cap_dollars=float("nan"), strict=False)
    with pytest.raises(ValueError):
        audit_structure_risk([valid_leg], commission_per_contract_dollars=-0.1, strict=False)

    # Bool contracts (Python bool is subclass of int!)
    bool_leg = OptionLeg("call", 100.0, EXP, True, 2.0, 2.2)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        audit_structure_risk([bool_leg], strict=False)

    # np.bool_ strike bypassed via object.__setattr__
    np_bool_leg = _leg("call", 100.0, +1, 2.0, 2.2)
    object.__setattr__(np_bool_leg, "strike_per_share", np.bool_(True))
    with pytest.raises(ValueError):
        audit_structure_risk([np_bool_leg], strict=False)

    # 2**63 overflow guard
    huge_leg = _leg("call", 100.0, 2**63, 2.0, 2.2)
    with pytest.raises(ValueError):
        audit_structure_risk([huge_leg], strict=False)

    # contracts == 0 bypassed via object.__setattr__
    zero_leg = _leg("call", 100.0, +1, 2.0, 2.2)
    object.__setattr__(zero_leg, "contracts", 0)
    with pytest.raises(ValueError):
        audit_structure_risk([zero_leg], strict=False)

    # NaN/Inf on leg field bypassed via object.__setattr__
    nan_leg = _leg("call", 100.0, +1, 2.0, 2.2)
    object.__setattr__(nan_leg, "entry_ask_per_share", float("inf"))
    with pytest.raises(ValueError):
        audit_structure_risk([nan_leg], strict=False)


def test_domain_rejections_strict_true_vs_strict_false() -> None:
    # 1. Mixed expirations
    mixed = [
        _leg("call", 100.0, +1, 2.0, 2.2, expiration=EXP),
        _leg("put", 95.0, +1, 1.5, 1.7, expiration=date(2025, 2, 28)),
    ]
    with pytest.raises(ValueError, match="Mixed expiration_date"):
        audit_structure_risk(mixed, strict=True)
    r_mixed = audit_structure_risk(mixed, strict=False)
    assert r_mixed.accepted is False
    assert r_mixed.rejection_reason is not None and "Mixed" in r_mixed.rejection_reason

    # 2. Duplicate (option_type, strike)
    dup = [
        _leg("call", 100.0, +1, 2.0, 2.2),
        _leg("call", 100.0, +1, 2.0, 2.2),
    ]
    with pytest.raises(ValueError, match="Duplicate"):
        audit_structure_risk(dup, strict=True)
    r_dup = audit_structure_risk(dup, strict=False)
    assert r_dup.accepted is False
    assert r_dup.rejection_reason is not None and "Duplicate" in r_dup.rejection_reason

    # 3. Crossed quote (bypassing OptionLeg.__post_init__)
    crossed_leg = _leg("call", 100.0, +1, 2.0, 2.2)
    object.__setattr__(crossed_leg, "entry_bid_per_share", 2.5)
    with pytest.raises(ValueError, match="Crossed"):
        audit_structure_risk([crossed_leg], strict=True)
    r_crossed = audit_structure_risk([crossed_leg], strict=False)
    assert r_crossed.accepted is False
    assert r_crossed.rejection_reason is not None and "Crossed" in r_crossed.rejection_reason

    # 4. entry_ask <= 0 on buy
    zero_ask_buy = _leg("call", 100.0, +1, 0.0, 0.0)
    with pytest.raises(ValueError, match="entry_ask_per_share > 0"):
        audit_structure_risk([zero_ask_buy], strict=True)
    assert audit_structure_risk([zero_ask_buy], strict=False).accepted is False

    # 5. entry_bid < 0 on sell AND buy (bypassing OptionLeg.__post_init__)
    neg_bid_sell = _leg("put", 100.0, -1, 0.0, 0.2)
    object.__setattr__(neg_bid_sell, "entry_bid_per_share", -0.05)
    with pytest.raises(ValueError, match="entry_bid_per_share >= 0"):
        audit_structure_risk([neg_bid_sell], strict=True)
    assert audit_structure_risk([neg_bid_sell], strict=False).accepted is False

    neg_bid_buy = _leg("call", 100.0, +1, 0.0, 0.2)
    object.__setattr__(neg_bid_buy, "entry_bid_per_share", -0.05)
    with pytest.raises(ValueError, match="entry_bid_per_share >= 0"):
        audit_structure_risk([neg_bid_buy], strict=True)
    assert audit_structure_risk([neg_bid_buy], strict=False).accepted is False

    # 6. entry_bid == 0.0 on sell IS ALLOWED (when defined risk)
    zero_bid_sell_spread = [
        _leg("put", 100.0, +1, 1.8, 2.0),
        _leg("put", 90.0, -1, 0.0, 0.05),
    ]
    r_zbs = audit_structure_risk(zero_bid_sell_spread, strict=True)
    assert r_zbs.accepted is True

    # 7. net_call_contracts < 0
    naked_call = [_leg("call", 105.0, -1, 2.0, 2.2)]
    with pytest.raises(ValueError, match="Zero net short calls"):
        audit_structure_risk(naked_call, strict=True)
    r_nc = audit_structure_risk(naked_call, strict=False)
    assert r_nc.accepted is False
    assert r_nc.net_call_contracts == -1
    assert r_nc.min_expiry_pnl_dollars == -math.inf
    assert r_nc.analytical_max_loss_dollars == math.inf

    # 8. max_loss > cap
    big_long = [_leg("call", 100.0, +10, 5.8, 6.0)]  # debit = 6000 > 5000
    with pytest.raises(ValueError, match="exceeds max_risk_cap_dollars"):
        audit_structure_risk(big_long, max_risk_cap_dollars=5_000.0, strict=True)
    r_cap = audit_structure_risk(big_long, max_risk_cap_dollars=5_000.0, strict=False)
    assert r_cap.accepted is False
    assert r_cap.analytical_max_loss_dollars > 5_000.0


# ---------------------------------------------------------------------------
# Realized P/L & mark-to-market grid tests
# ---------------------------------------------------------------------------


def test_compute_realized_pnl_and_mtm_grid_consistency() -> None:
    fee = DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS
    legs = [
        _leg("call", 100.0, +2, 4.0, 4.2),  # entry cf = -840
        _leg("call", 110.0, -2, 1.5, 1.7),  # entry cf = +300
    ]
    exit_chain = [
        _exit_quote("call", 100.0, 7.5, 7.8, spot=108.0),  # long exits at bid 7.5 => +1500
        _exit_quote("call", 110.0, 0.8, 1.0, spot=108.0),  # short exits at ask 1.0 => -200
    ]
    res = compute_realized_pnl(legs, exit_chain)
    assert math.isclose(res.entry_cashflow_dollars, -540.0, abs_tol=1e-9)
    assert math.isclose(res.exit_cashflow_dollars, 1300.0, abs_tol=1e-9)
    assert math.isclose(res.gross_pnl_dollars, 760.0, abs_tol=1e-9)
    assert math.isclose(res.round_trip_commission_dollars, 8.0 * fee, abs_tol=1e-9)
    assert math.isclose(res.net_pnl_dollars, 760.0 - 8.0 * fee, abs_tol=1e-9)

    # Mark-to-market 1-column grid must match compute_realized_pnl bit-for-bit
    mtm = evaluate_mark_to_market_pnl_grid(
        legs,
        np.array([[7.5], [0.8]]),
        np.array([[7.8], [1.0]]),
    )
    assert math.isclose(float(mtm[0]), res.net_pnl_dollars, abs_tol=1e-12)

    # 1-DTE worthless long close (uniform quote_date=EXIT_DATE): exit fee still charged
    worthless_1dte_exit = [
        _exit_quote("call", 100.0, 0.0, 0.05, spot=80.0, quote_date=EXIT_DATE),
        _exit_quote("call", 110.0, 0.0, 0.02, spot=80.0, quote_date=EXIT_DATE),
    ]
    res_w1 = compute_realized_pnl(legs, worthless_1dte_exit)
    assert math.isclose(res_w1.exit_cashflow_dollars, -4.0, abs_tol=1e-9)
    assert math.isclose(res_w1.net_pnl_dollars, -544.0 - 8.0 * fee, abs_tol=1e-9)

    # 0-DTE worthless expiry close (uniform quote_date=EXP, bid=0.0, ask=0.0)
    worthless_0dte_exit = [
        _exit_quote("call", 100.0, 0.0, 0.0, spot=80.0, quote_date=EXP),
        _exit_quote("call", 110.0, 0.0, 0.0, spot=80.0, quote_date=EXP),
    ]
    res_w0 = compute_realized_pnl(legs, worthless_0dte_exit)
    assert math.isclose(res_w0.exit_cashflow_dollars, 0.0, abs_tol=1e-9)
    assert math.isclose(res_w0.net_pnl_dollars, -540.0 - 8.0 * fee, abs_tol=1e-9)

    # Reject snapshot="entry", mixed ticker, and mixed quote_date in exit_chain
    entry_snapshot_quote = replace(exit_chain[0], snapshot="entry")
    with pytest.raises(ValueError, match="snapshot == 'exit'"):
        compute_realized_pnl(legs, [entry_snapshot_quote, exit_chain[1]])

    mixed_ticker_quote = replace(exit_chain[1], ticker="OTHER")
    with pytest.raises(ValueError, match="Mixed ticker"):
        compute_realized_pnl(legs, [exit_chain[0], mixed_ticker_quote])

    mixed_date_quote = _exit_quote("call", 110.0, 0.0, 0.0, spot=80.0, quote_date=EXP)
    with pytest.raises(ValueError, match="Mixed quote_date"):
        compute_realized_pnl(legs, [worthless_1dte_exit[0], mixed_date_quote])

    # Missing leg raises ValueError
    with pytest.raises(ValueError, match="Missing exit quote"):
        compute_realized_pnl(legs, exit_chain[:1])

    # Duplicate exit quote raises ValueError
    with pytest.raises(ValueError, match="Duplicate exit quote"):
        compute_realized_pnl(legs, [exit_chain[0], exit_chain[0], exit_chain[1]])

    # MTM grid rejects shape mismatch, crossed quotes, and booleans
    with pytest.raises(ValueError):
        evaluate_mark_to_market_pnl_grid(legs, np.array([[7.5]]), np.array([[7.8]]))
    with pytest.raises(ValueError, match="Crossed"):
        evaluate_mark_to_market_pnl_grid(legs, np.array([[8.0], [0.8]]), np.array([[7.8], [1.0]]))
    with pytest.raises(ValueError):
        evaluate_mark_to_market_pnl_grid(
            legs,
            np.array([[True], [False]]),  # type: ignore[arg-type]
            np.array([[1.0], [1.0]]),
        )


def test_scale_legs_to_risk_cap_numerical_edge_counterexamples() -> None:
    # Cold Gate #1 counterexample A: near-zero floating-point residual max loss with tiny cap
    spread_near_zero = [
        _leg("put", 41.52, +1, 2.90, 2.93),
        _leg("put", 44.03, -1, 5.44, 5.48),
    ]
    q_a = scale_legs_to_risk_cap(
        spread_near_zero,
        max_risk_cap_dollars=1e-7,
        commission_per_contract_dollars=0.0,
    )
    assert q_a >= 1
    scaled_a = [replace(leg, contracts=leg.contracts * q_a) for leg in spread_near_zero]
    assert audit_structure_risk(
        scaled_a, max_risk_cap_dollars=1e-7, commission_per_contract_dollars=0.0, strict=True
    ).accepted

    # Cold Gate #1 counterexample B: cap / unit_loss would overflow float64 (1e305 / 1e-10)
    tiny_ask_leg = [_leg("call", 100.0, +1, 0.0, 1e-12)]
    q_b = scale_legs_to_risk_cap(
        tiny_ask_leg,
        max_risk_cap_dollars=1e305,
        commission_per_contract_dollars=0.0,
    )
    assert q_b == MAX_ABS_CONTRACTS
    scaled_b = [replace(leg, contracts=leg.contracts * q_b) for leg in tiny_ask_leg]
    assert audit_structure_risk(
        scaled_b, max_risk_cap_dollars=1e305, commission_per_contract_dollars=0.0, strict=True
    ).accepted


# ---------------------------------------------------------------------------
# Hypothesis property-based vertex-fuzzing oracle
# ---------------------------------------------------------------------------


@st.composite
def _random_structure_strategy(draw: st.DrawFn) -> list[OptionLeg]:
    n_legs = draw(st.integers(min_value=1, max_value=5))
    keys = draw(
        st.lists(
            st.tuples(
                st.sampled_from(["call", "put"]),
                st.floats(
                    min_value=10.0,
                    max_value=500.0,
                    allow_nan=False,
                    allow_infinity=False,
                ).map(lambda x: round(x, 2)),
            ),
            min_size=n_legs,
            max_size=n_legs,
            unique=True,
        )
    )
    legs: list[OptionLeg] = []
    for opt_str, strike in keys:
        opt: OptionType = "call" if opt_str == "call" else "put"
        contracts = draw(st.integers(min_value=-5, max_value=5).filter(lambda c: c != 0))
        bid = round(
            draw(st.floats(min_value=0.0, max_value=40.0, allow_nan=False, allow_infinity=False)),
            2,
        )
        spread = round(
            draw(st.floats(min_value=0.01, max_value=5.0, allow_nan=False, allow_infinity=False)),
            2,
        )
        ask = round(bid + spread, 2)
        legs.append(_leg(opt, strike, contracts, bid, ask))
    return legs


@settings(max_examples=250, deadline=None)
@given(
    legs=_random_structure_strategy(),
    cap=st.floats(min_value=500.0, max_value=25_000.0, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_vertex_max_loss_and_scaling_oracle(
    legs: list[OptionLeg],
    cap: float,
) -> None:
    res = audit_structure_risk(legs, max_risk_cap_dollars=cap, strict=False)
    net_calls = sum(leg.contracts for leg in legs if leg.option_type == "call")

    # Invariant 1: net_call_contracts < 0 is NEVER admitted
    if net_calls < 0:
        assert res.accepted is False
        assert res.analytical_max_loss_dollars == math.inf
        assert scale_legs_to_risk_cap(legs, max_risk_cap_dollars=cap) == 0
        return

    # Build dense numerical spot grid covering [0, 3 * max_K] + exact strikes + midpoints
    strikes = sorted({leg.strike_per_share for leg in legs})
    max_k = strikes[-1]
    midpoints = [0.5 * (a + b) for a, b in zip([0.0, *strikes], strikes, strict=False)]
    dense_grid = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, 3.0 * max_k, 1001),
                np.asarray([0.0, *strikes, *midpoints], dtype=np.float64),
            ]
        )
    )

    pnl_vec = evaluate_expiry_pnl_vector(legs, dense_grid)
    numerical_min_pnl = float(np.min(pnl_vec))
    numerical_max_loss = max(0.0, -numerical_min_pnl)

    # Invariant 2: analytical vertex max loss matches dense numerical spot grid within 1e-7
    assert math.isclose(
        res.analytical_max_loss_dollars,
        numerical_max_loss,
        rel_tol=1e-9,
        abs_tol=1e-7,
    )

    # Invariant 3: accepted=True never admits max_loss > cap
    if res.accepted:
        assert res.analytical_max_loss_dollars <= cap + 1e-12
    else:
        assert res.analytical_max_loss_dollars > cap

    # Invariant 4: scale_legs_to_risk_cap produces exact tight scaling
    q = scale_legs_to_risk_cap(legs, max_risk_cap_dollars=cap)
    if not res.accepted:
        assert q == 0
    else:
        assert q >= 1
        scaled_q = [replace(leg, contracts=leg.contracts * q) for leg in legs]
        q_audit = audit_structure_risk(scaled_q, max_risk_cap_dollars=cap, strict=True)
        assert q_audit.accepted is True
        max_abs_unit = max(abs(leg.contracts) for leg in legs)
        if res.analytical_max_loss_dollars > 0.0 and q < MAX_ABS_CONTRACTS // max_abs_unit:
            scaled_q1 = [replace(leg, contracts=leg.contracts * (q + 1)) for leg in legs]
            q1_audit = audit_structure_risk(scaled_q1, max_risk_cap_dollars=cap, strict=False)
            assert q1_audit.accepted is False
