"""Vectorized Black-Scholes pricing, Greeks, and point-in-time smile calibration."""

from src.pricing.black_scholes import (
    BSGreeks,
    bs_greeks,
    bs_price,
    build_strike_grid,
    chain_atm_straddle_implied_move_decimal,
    sigma_t_move_decimal,
)
from src.pricing.smile_pricer import (
    DIFFUSIVE_IV_FLOOR_RATIO,
    IV_CLIP_MAX,
    IV_CLIP_MIN,
    MAX_ABS_CURV_REL_B,
    MAX_ABS_SKEW_REL_A,
    MAX_REL_HALF_SPREAD,
    NEAR_ATM_LOG_MONEYNESS_BAND,
    SmileModel,
    evaluate_smile_iv,
    fit_entry_smile,
    market_implied_holding_variance,
    predict_exit_atm_iv,
    price_exit_legs_matrices,
    price_exit_option_grid,
)

__all__ = [
    "BSGreeks", "DIFFUSIVE_IV_FLOOR_RATIO", "IV_CLIP_MAX", "IV_CLIP_MIN",
    "MAX_ABS_CURV_REL_B", "MAX_ABS_SKEW_REL_A", "MAX_REL_HALF_SPREAD",
    "NEAR_ATM_LOG_MONEYNESS_BAND", "SmileModel", "bs_greeks", "bs_price", "build_strike_grid",
    "chain_atm_straddle_implied_move_decimal", "evaluate_smile_iv", "fit_entry_smile",
    "market_implied_holding_variance", "predict_exit_atm_iv", "price_exit_legs_matrices",
    "price_exit_option_grid", "sigma_t_move_decimal",
]
