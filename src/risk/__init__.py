"""Exact defined-risk options accounting, analytical vertex max loss, and P/L evaluation."""

from src.risk.payoff_engine import (
    MAX_ABS_CONTRACTS,
    MAX_STRIKE_PER_SHARE,
    RealizedPnlResult,
    RiskCheckResult,
    audit_structure_risk,
    compute_realized_pnl,
    evaluate_expiry_pnl_vector,
    evaluate_mark_to_market_pnl_grid,
    realize_decision_pnl,
    scale_legs_to_risk_cap,
)

__all__ = [
    "MAX_ABS_CONTRACTS", "MAX_STRIKE_PER_SHARE", "RealizedPnlResult", "RiskCheckResult",
    "audit_structure_risk", "compute_realized_pnl", "evaluate_expiry_pnl_vector",
    "evaluate_mark_to_market_pnl_grid", "realize_decision_pnl", "scale_legs_to_risk_cap",
]
