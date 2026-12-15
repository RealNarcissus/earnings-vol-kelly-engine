"""Synthetic 4-world earnings market simulator and deterministic corruption injector.

Generates canonical ``daily_bars``, ``earnings``, and ``option_chains`` DataFrames
across four controlled research worlds with constant unconditional event jump
volatility (0.0684), plus an optional ``--corrupt`` mode that injects five
realistic vendor-data anomalies with an exact ``InjectionManifest``.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.schemas import CompanyRole, ReportSession, WorldName

DAILY_BARS_COLUMNS: tuple[str, ...] = (
    "ticker",
    "trade_date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "iv30",
)
EARNINGS_COLUMNS: tuple[str, ...] = (
    "event_id",
    "ticker",
    "role",
    "fiscal_quarter",
    "report_date",
    "session",
    "eps_est",
    "eps_act",
    "rev_est_m",
    "rev_act_m",
    "guide_est_m",
    "guide_act_m",
)
OPTION_CHAINS_COLUMNS: tuple[str, ...] = (
    "event_id",
    "ticker",
    "quote_date",
    "expiration_date",
    "snapshot",
    "option_type",
    "strike",
    "bid",
    "ask",
    "iv",
    "underlying_spot",
    "dte_calendar",
    "volume",
    "open_interest",
)

UNCONDITIONAL_JUMP_STD: float = 0.0684


@dataclass(frozen=True, slots=True)
class WorldParams:
    """Data-generating process parameters for one of the four research worlds."""

    name: WorldName
    beta_peer: float
    sigma_idio: float
    vol_recency_bias: float

    @property
    def sigma_jump_total(self) -> float:
        return math.hypot(self.beta_peer, self.sigma_idio)


WORLD_PRESETS: dict[WorldName, WorldParams] = {
    "world_a_full": WorldParams(
        name="world_a_full",
        beta_peer=0.042,
        sigma_idio=0.0540,
        vol_recency_bias=0.65,
    ),
    "world_b_broken_peer": WorldParams(
        name="world_b_broken_peer",
        beta_peer=0.000,
        sigma_idio=0.0684,
        vol_recency_bias=0.65,
    ),
    "world_c_fair_vol": WorldParams(
        name="world_c_fair_vol",
        beta_peer=0.042,
        sigma_idio=0.0540,
        vol_recency_bias=0.00,
    ),
    "world_d_efficient_null": WorldParams(
        name="world_d_efficient_null",
        beta_peer=0.000,
        sigma_idio=0.0684,
        vol_recency_bias=0.00,
    ),
}


@dataclass(frozen=True, slots=True)
class GeneratorConfig:
    """Configuration for synthetic 4-world market generation."""

    world: WorldName = "world_a_full"
    n_quarters: int = 16
    seed: int = 42
    start_year: int = 2022
    start_quarter: int = 1
    initial_spot: float = 140.0
    risk_free_rate: float = 0.045

    def __post_init__(self) -> None:
        if self.world not in WORLD_PRESETS:
            raise ValueError(f"Unknown world {self.world!r}")
        if self.n_quarters < 1:
            raise ValueError(f"n_quarters must be >= 1, got {self.n_quarters}")
        if not (1 <= self.start_quarter <= 4):
            raise ValueError(f"start_quarter must be in 1..4, got {self.start_quarter}")
        if self.initial_spot <= 0.0:
            raise ValueError(f"initial_spot must be > 0, got {self.initial_spot}")


@dataclass(frozen=True, slots=True)
class InjectionManifest:
    """Ground-truth manifest of every deterministic corruption injected."""

    duplicate_ticker: str
    duplicate_date: date
    missing_ticker: str
    missing_date: date
    split_ticker: str
    split_date: date
    split_factor: int
    rounding_tie_event_id: str
    rounding_tie_date: date
    rounding_tie_original_spot: float
    rounding_tie_snapped_spot: float
    rename_old_ticker: str
    rename_new_ticker: str
    rename_date: date


@dataclass(frozen=True, slots=True)
class GeneratedMarket:
    """Container for generated canonical tables and optional corruption manifest."""

    config: GeneratorConfig
    world_params: WorldParams
    daily_bars: pd.DataFrame
    earnings: pd.DataFrame
    option_chains: pd.DataFrame
    manifest: InjectionManifest | None = None


@dataclass(frozen=True, slots=True)
class _PeerSpec:
    ticker: str
    role: CompanyRole
    loading: float
    lead_days_min: int
    lead_days_max: int
    initial_spot: float
    base_rev_m: float
    base_eps: float


_PEER_SPECS: tuple[_PeerSpec, ...] = (
    _PeerSpec(
        ticker="PEER_A",
        role="peer_primary",
        loading=0.85,
        lead_days_min=8,
        lead_days_max=14,
        initial_spot=185.0,
        base_rev_m=12_500.0,
        base_eps=3.40,
    ),
    _PeerSpec(
        ticker="PEER_B",
        role="peer_secondary",
        loading=0.45,
        lead_days_min=4,
        lead_days_max=10,
        initial_spot=92.0,
        base_rev_m=6_800.0,
        base_eps=1.95,
    ),
    _PeerSpec(
        ticker="PEER_C",
        role="peer_supplier",
        loading=0.50,
        lead_days_min=12,
        lead_days_max=18,
        initial_spot=240.0,
        base_rev_m=8_200.0,
        base_eps=4.10,
    ),
)

# Cycles through (weekday_of_report: 2=Wed, 3=Thu; session: AMC/BMO)
# Wed AMC: entry Wed -> exit Thu -> exp Fri (2->1 DTE)
# Thu AMC: entry Thu -> exit Fri -> exp Fri (1->0 DTE)
# Wed BMO: entry Tue -> exit Wed -> exp Fri (3->2 DTE)
# Thu BMO: entry Wed -> exit Thu -> exp Fri (2->1 DTE)
_REGIME_CYCLE: tuple[tuple[int, ReportSession], ...] = (
    (2, "AMC"),
    (3, "AMC"),
    (2, "BMO"),
    (3, "BMO"),
)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs_price(
    spot: float,
    strike: float,
    t_years: float,
    rate: float,
    vol: float,
    option_type: str,
) -> float:
    """Self-contained Black-Scholes European option price."""
    if t_years <= 0.0 or vol <= 0.0:
        if option_type == "call":
            return max(spot - strike, 0.0)
        return max(strike - spot, 0.0)
    sqrt_t = math.sqrt(t_years)
    vol_sqrt_t = vol * sqrt_t
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * t_years) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    disc = math.exp(-rate * t_years)
    if option_type == "call":
        return max(spot * _norm_cdf(d1) - strike * disc * _norm_cdf(d2), 0.0)
    return max(strike * disc * _norm_cdf(-d2) - spot * _norm_cdf(-d1), 0.0)


def _strike_step(spot: float) -> float:
    if spot >= 200.0:
        return 5.0
    if spot >= 50.0:
        return 2.5
    if spot >= 20.0:
        return 1.0
    return 0.5


def _quarter_label(start_year: int, start_quarter: int, offset: int) -> tuple[int, int, str]:
    total_q = (start_quarter - 1) + offset
    year = start_year + total_q // 4
    quarter = (total_q % 4) + 1
    return year, quarter, f"{year}Q{quarter}"


def _nearest_weekday_on_or_before(d: date) -> date:
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def _target_event_dates(
    year: int,
    quarter: int,
    regime_idx: int,
) -> tuple[date, date, date, date, ReportSession]:
    """Return (report_date, entry_date, exit_date, expiration_date, session) on weekdays."""
    # Place earnings in the middle of the month following quarter end:
    # Q1 -> Apr, Q2 -> Jul, Q3 -> Oct, Q4 -> Jan (next year)
    month_map = {1: (year, 4), 2: (year, 7), 3: (year, 10), 4: (year + 1, 1)}
    ev_year, ev_month = month_map[quarter]
    # Anchor around the 3rd week of the month (Monday on or after the 15th)
    anchor = date(ev_year, ev_month, 15)
    days_to_monday = (7 - anchor.weekday()) % 7
    monday = anchor + timedelta(days=days_to_monday)

    report_weekday, session = _REGIME_CYCLE[regime_idx % len(_REGIME_CYCLE)]
    report_date = monday + timedelta(days=report_weekday)
    expiration_date = monday + timedelta(days=4)  # Friday
    if session == "AMC":
        entry_date = report_date
        exit_date = report_date + timedelta(days=1)
    else:
        entry_date = report_date - timedelta(days=1)
        exit_date = report_date
    return report_date, entry_date, exit_date, expiration_date, session


def _generate_business_calendar(start_date: date, end_date: date) -> list[date]:
    days: list[date] = []
    cur = start_date
    while cur <= end_date:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _build_chain_rows(
    *,
    event_id: str,
    ticker: str,
    quote_date: date,
    expiration_date: date,
    snapshot: str,
    spot: float,
    atm_iv: float,
    smile_a: float,
    smile_b: float,
    rate: float,
    strikes: list[float],
    rng: np.random.Generator,
) -> list[dict[str, object]]:
    dte = (expiration_date - quote_date).days
    t_years = dte / 365.0
    rows: list[dict[str, object]] = []

    for strike in strikes:
        k = math.log(strike / spot)
        for opt_type in ("call", "put"):
            if dte == 0:
                intrinsic = (
                    max(spot - strike, 0.0) if opt_type == "call" else max(strike - spot, 0.0)
                )
                bid = round(intrinsic, 4)
                ask = bid
                iv = 0.0
            else:
                iv = max(0.05, atm_iv * (1.0 + smile_a * k + smile_b * k * k))
                mid = _bs_price(spot, strike, t_years, rate, iv, opt_type)
                half_spread = max(0.02, mid * (0.025 + 0.10 * abs(k)))
                bid = max(0.0, round(mid - half_spread, 4))
                ask = max(bid, round(mid + half_spread, 4))

            # Keep option volume/OI exact multiples of 4 for lossless 4:1 split round-trip
            base_liq = max(1, int(round(300.0 * math.exp(-4.0 * k * k))))
            vol_contracts = int(rng.integers(max(1, base_liq // 2), base_liq + 20)) * 4
            oi_contracts = int(rng.integers(base_liq, base_liq * 4 + 40)) * 4

            rows.append(
                {
                    "event_id": event_id,
                    "ticker": ticker,
                    "quote_date": quote_date,
                    "expiration_date": expiration_date,
                    "snapshot": snapshot,
                    "option_type": opt_type,
                    "strike": float(strike),
                    "bid": float(bid),
                    "ask": float(ask),
                    "iv": float(round(iv, 6)),
                    "underlying_spot": float(spot),
                    "dte_calendar": int(dte),
                    "volume": int(vol_contracts),
                    "open_interest": int(oi_contracts),
                }
            )
    return rows


def _inject_corruptions(
    daily_bars: pd.DataFrame,
    earnings: pd.DataFrame,
    option_chains: pd.DataFrame,
    quarter_schedule: list[dict[str, object]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, InjectionManifest]:
    """Deterministically inject five vendor-data anomalies into pristine tables."""
    if len(quarter_schedule) < 10:
        raise ValueError("corrupt=True requires n_quarters >= 10")

    bars = daily_bars.copy()
    earns = earnings.copy()
    chains = option_chains.copy()

    target_event_dates: set[date] = set()
    for q in quarter_schedule:
        target_event_dates.add(q["report_date"])  # type: ignore[arg-type]
        target_event_dates.add(q["entry_date"])  # type: ignore[arg-type]
        target_event_dates.add(q["exit_date"])  # type: ignore[arg-type]
        target_event_dates.add(q["expiration_date"])  # type: ignore[arg-type]

    target_bars = bars.loc[bars["ticker"] == "TARGET"].sort_values("trade_date")
    target_dates = list(target_bars["trade_date"])

    def _pick_clean_date(after_date: date, before_date: date, forbidden: set[date]) -> date:
        candidates = [
            d
            for d in target_dates
            if after_date < d < before_date and d not in target_event_dates and d not in forbidden
        ]
        if not candidates:
            raise ValueError(
                f"No clean non-event TARGET date available between {after_date} and {before_date}"
            )
        return candidates[len(candidates) // 2]

    used_dates: set[date] = set()

    # 1. DUPLICATE_BAR: 1 exact duplicate non-event TARGET bar in Q2 (between Q1 exp and Q2 entry)
    dup_date = _pick_clean_date(
        quarter_schedule[0]["expiration_date"],  # type: ignore[arg-type]
        quarter_schedule[1]["entry_date"],  # type: ignore[arg-type]
        used_dates,
    )
    used_dates.add(dup_date)
    dup_row = bars.loc[(bars["ticker"] == "TARGET") & (bars["trade_date"] == dup_date)].iloc[[0]]
    bars = pd.concat([bars, dup_row], ignore_index=True)

    # 2. MISSING_TRADING_DAY: drop 1 non-event TARGET bar in Q3 (peers retain it)
    missing_date = _pick_clean_date(
        quarter_schedule[1]["expiration_date"],  # type: ignore[arg-type]
        quarter_schedule[2]["entry_date"],  # type: ignore[arg-type]
        used_dates,
    )
    used_dates.add(missing_date)
    bars = bars.loc[~((bars["ticker"] == "TARGET") & (bars["trade_date"] == missing_date))].copy()

    # 3. UNADJUSTED_SPLIT: 4:1 forward split on clean non-event date between Q5 & Q6
    split_factor = 4
    split_date = _pick_clean_date(
        quarter_schedule[4]["expiration_date"],  # type: ignore[arg-type]
        quarter_schedule[5]["entry_date"],  # type: ignore[arg-type]
        used_dates,
    )
    used_dates.add(split_date)

    # Apply 4:1 pre-split scaling strictly < split_date for TARGET across all 3 tables
    bar_pre = (bars["ticker"] == "TARGET") & (bars["trade_date"] < split_date)
    for col in ("open", "high", "low", "close"):
        bars.loc[bar_pre, col] = bars.loc[bar_pre, col] * float(split_factor)
    bars.loc[bar_pre, "volume"] = (bars.loc[bar_pre, "volume"] // split_factor).astype(np.int64)

    earn_pre = (earns["ticker"] == "TARGET") & (earns["report_date"] < split_date)
    for col in ("eps_est", "eps_act"):
        earns.loc[earn_pre, col] = earns.loc[earn_pre, col] * float(split_factor)

    chain_pre = (chains["ticker"] == "TARGET") & (chains["quote_date"] < split_date)
    for col in ("strike", "bid", "ask", "underlying_spot"):
        chains.loc[chain_pre, col] = chains.loc[chain_pre, col] * float(split_factor)
    chains.loc[chain_pre, "volume"] = (chains.loc[chain_pre, "volume"] // split_factor).astype(
        np.int64
    )
    chains.loc[chain_pre, "open_interest"] = (
        chains.loc[chain_pre, "open_interest"] // split_factor
    ).astype(np.int64)

    # 4. PRESPLIT_ROUNDING_TIE: on Q4 (idx 3) pre-split TARGET entry chain, snap underlying_spot
    # to rounded exact midpoint of two adjacent pre-split strikes straddling spot.
    tie_q_idx = 3
    tie_event_id = str(quarter_schedule[tie_q_idx]["event_id"])
    tie_date: date = quarter_schedule[tie_q_idx]["entry_date"]  # type: ignore[assignment]
    tie_mask = (
        (chains["event_id"] == tie_event_id)
        & (chains["ticker"] == "TARGET")
        & (chains["snapshot"] == "entry")
    )
    pre_strikes = sorted(float(s) for s in chains.loc[tie_mask, "strike"].unique())
    orig_pre_spot = float(chains.loc[tie_mask, "underlying_spot"].iloc[0])

    # Find adjacent strike pair straddling orig_pre_spot with non-zero midpoint discrepancy
    snapped_pre_spot: float | None = None
    for idx in range(len(pre_strikes) - 1):
        k_lo, k_hi = pre_strikes[idx], pre_strikes[idx + 1]
        if k_lo <= orig_pre_spot <= k_hi:
            mid = round(0.5 * (k_lo + k_hi), 2)
            if abs(mid - orig_pre_spot) > 1e-4:
                snapped_pre_spot = mid
            elif idx + 2 < len(pre_strikes):
                # Rare exact-midpoint coincidence: nudge by 0.02 within half strike spacing
                snapped_pre_spot = round(mid + 0.02, 2)
            break
    if snapped_pre_spot is None:
        # Fallback if spot is outside strike bounds (should never happen for 19-strike ATM chain)
        k_lo, k_hi = pre_strikes[len(pre_strikes) // 2 - 1], pre_strikes[len(pre_strikes) // 2]
        snapped_pre_spot = round(0.5 * (k_lo + k_hi), 2)

    chains.loc[tie_mask, "underlying_spot"] = float(snapped_pre_spot)

    # 5. TICKER_RENAME: clean non-event date between Q9 (idx 8) and Q10 (idx 9)
    rename_date = _pick_clean_date(
        quarter_schedule[8]["expiration_date"],  # type: ignore[arg-type]
        quarter_schedule[9]["entry_date"],  # type: ignore[arg-type]
        used_dates,
    )
    used_dates.add(rename_date)

    rename_old = "TARGET_OLD"
    rename_new = "TARGET"

    bars.loc[(bars["ticker"] == rename_new) & (bars["trade_date"] < rename_date), "ticker"] = (
        rename_old
    )

    earn_ren = (earns["ticker"] == rename_new) & (earns["report_date"] < rename_date)
    earns.loc[earn_ren, "ticker"] = rename_old
    earns.loc[earn_ren, "event_id"] = earns.loc[earn_ren, "event_id"].str.replace(
        f"{rename_new}_", f"{rename_old}_", n=1, regex=False
    )

    chain_ren = (chains["ticker"] == rename_new) & (chains["quote_date"] < rename_date)
    chains.loc[chain_ren, "ticker"] = rename_old
    chains.loc[chain_ren, "event_id"] = chains.loc[chain_ren, "event_id"].str.replace(
        f"{rename_new}_", f"{rename_old}_", n=1, regex=False
    )

    manifest = InjectionManifest(
        duplicate_ticker="TARGET",
        duplicate_date=dup_date,
        missing_ticker="TARGET",
        missing_date=missing_date,
        split_ticker="TARGET",
        split_date=split_date,
        split_factor=split_factor,
        rounding_tie_event_id=tie_event_id,
        rounding_tie_date=tie_date,
        rounding_tie_original_spot=orig_pre_spot / float(split_factor),
        rounding_tie_snapped_spot=snapped_pre_spot / float(split_factor),
        rename_old_ticker=rename_old,
        rename_new_ticker=rename_new,
        rename_date=rename_date,
    )
    return (
        bars.reset_index(drop=True),
        earns.reset_index(drop=True),
        chains.reset_index(drop=True),
        manifest,
    )


def generate_market(
    config: GeneratorConfig | None = None,
    *,
    corrupt: bool = False,
) -> GeneratedMarket:
    """Generate a complete synthetic 4-world market dataset.

    Parameters
    ----------
    config:
        Optional ``GeneratorConfig`` (defaults to ``world_a_full``, 16 quarters, seed 42).
    corrupt:
        If True, deterministically inject five vendor-data flaws and attach
        an ``InjectionManifest``.
    """
    cfg = config if config is not None else GeneratorConfig()
    params = WORLD_PRESETS[cfg.world]
    rng = np.random.default_rng(cfg.seed)

    # 1. Build quarterly event schedule
    quarter_schedule: list[dict[str, object]] = []
    same_day_amc_q = 4 if cfg.n_quarters > 4 else 0

    for q_idx in range(cfg.n_quarters):
        year, quarter, fq = _quarter_label(cfg.start_year, cfg.start_quarter, q_idx)
        report_date, entry_date, exit_date, exp_date, session = _target_event_dates(
            year, quarter, q_idx
        )
        quarter_schedule.append(
            {
                "q_idx": q_idx,
                "fiscal_quarter": fq,
                "event_id": f"TARGET_{fq}",
                "report_date": report_date,
                "entry_date": entry_date,
                "exit_date": exit_date,
                "expiration_date": exp_date,
                "session": session,
            }
        )

    first_report: date = quarter_schedule[0]["report_date"]  # type: ignore[assignment]
    last_exp: date = quarter_schedule[-1]["expiration_date"]  # type: ignore[assignment]
    cal_start = _nearest_weekday_on_or_before(first_report - timedelta(days=65))
    cal_end = _nearest_weekday_on_or_before(last_exp + timedelta(days=20))
    business_days = _generate_business_calendar(cal_start, cal_end)

    # 2. Draw latent quarterly factors, jumps, diffusive vols, and priced event vols
    z_factors = rng.normal(0.0, 1.0, size=cfg.n_quarters)
    t5_scale = math.sqrt(3.0 / 5.0)
    eps_idio = rng.standard_t(df=5.0, size=cfg.n_quarters) * t5_scale
    raw_target_jumps = params.beta_peer * z_factors + params.sigma_idio * eps_idio
    target_jumps = np.clip(raw_target_jumps, -0.35, 0.35)

    # Diffusive vol AR(1) around 0.36 clipped to [0.24, 0.54]
    sigma_diff = np.empty(cfg.n_quarters, dtype=np.float64)
    prev_diff = float(np.clip(0.36 + rng.normal(0.0, 0.04), 0.24, 0.54))
    for q_idx in range(cfg.n_quarters):
        prev_diff = float(
            np.clip(0.36 + 0.65 * (prev_diff - 0.36) + rng.normal(0.0, 0.05), 0.24, 0.54)
        )
        sigma_diff[q_idx] = prev_diff

    # Priced event jump vol with recency bias
    sigma_jump_total = params.sigma_jump_total
    sigma_event_priced = np.empty(cfg.n_quarters, dtype=np.float64)
    prev_abs_jump = float(
        abs(
            params.beta_peer * rng.normal(0.0, 1.0)
            + params.sigma_idio * rng.standard_t(5.0) * t5_scale
        )
    )
    for q_idx in range(cfg.n_quarters):
        if params.vol_recency_bias > 0.0:
            eta = float(rng.normal(0.0, 0.08))
            recency_term = 1.25 * prev_abs_jump * math.exp(eta)
            priced = (
                (1.0 - params.vol_recency_bias) * sigma_jump_total
                + params.vol_recency_bias * recency_term
            )
            sigma_event_priced[q_idx] = float(np.clip(priced, 0.035, 0.140))
        else:
            sigma_event_priced[q_idx] = sigma_jump_total
        prev_abs_jump = float(abs(target_jumps[q_idx]))

    # Map TARGET exit dates to jumps & quarterly regime metadata
    target_jump_by_exit_date: dict[date, float] = {}
    target_quarter_by_date: dict[date, int] = {}
    for q_idx, q in enumerate(quarter_schedule):
        exit_d: date = q["exit_date"]  # type: ignore[assignment]
        target_jump_by_exit_date[exit_d] = float(target_jumps[q_idx])

    # Assign each calendar day to its governing quarter index for diffusive vol
    q_exit_dates = [q["exit_date"] for q in quarter_schedule]
    for d in business_days:
        assigned = cfg.n_quarters - 1
        for q_idx, ex_d in enumerate(q_exit_dates):
            if d <= ex_d:  # type: ignore[operator]
                assigned = q_idx
                break
        target_quarter_by_date[d] = assigned

    # 3. Generate earnings table (TARGET + 3 peers) and peer event jump dates
    earnings_rows: list[dict[str, object]] = []
    peer_jump_by_ticker_date: dict[tuple[str, date], float] = {}

    for q_idx, q in enumerate(quarter_schedule):
        fq = str(q["fiscal_quarter"])
        t_report: date = q["report_date"]  # type: ignore[assignment]
        t_session: ReportSession = q["session"]  # type: ignore[assignment]
        z_q = float(z_factors[q_idx])
        r_q = float(target_jumps[q_idx])

        # Target earnings report
        growth = 1.0 + 0.025 * q_idx
        t_eps_est = round(3.20 * growth, 2)
        t_eps_surp = float(np.clip(0.8 * r_q + rng.normal(0.0, 0.02), -0.35, 0.35))
        t_eps_act = round(t_eps_est * (1.0 + t_eps_surp), 2)
        t_rev_est = round(10_000.0 * growth, 1)
        t_rev_surp = float(np.clip(0.45 * r_q + rng.normal(0.0, 0.012), -0.25, 0.25))
        t_rev_act = round(t_rev_est * (1.0 + t_rev_surp), 1)
        t_guide_est = round(10_250.0 * growth, 1)
        t_guide_surp = float(np.clip(0.55 * r_q + rng.normal(0.0, 0.015), -0.25, 0.25))
        t_guide_act = round(t_guide_est * (1.0 + t_guide_surp), 1)

        earnings_rows.append(
            {
                "event_id": str(q["event_id"]),
                "ticker": "TARGET",
                "role": "target",
                "fiscal_quarter": fq,
                "report_date": t_report,
                "session": t_session,
                "eps_est": float(t_eps_est),
                "eps_act": float(t_eps_act),
                "rev_est_m": float(t_rev_est),
                "rev_act_m": float(t_rev_act),
                "guide_est_m": float(t_guide_est),
                "guide_act_m": float(t_guide_act),
            }
        )

        # Peer earnings reports
        for peer in _PEER_SPECS:
            if peer.ticker == "PEER_B" and q_idx == same_day_amc_q:
                p_report = t_report
                p_session: ReportSession = "AMC"
            else:
                lead_days = int(rng.integers(peer.lead_days_min, peer.lead_days_max + 1))
                p_report = _nearest_weekday_on_or_before(t_report - timedelta(days=lead_days))
                p_session = "AMC" if int(rng.integers(0, 2)) == 0 else "BMO"

            p_signal = peer.loading * z_q + math.sqrt(1.0 - peer.loading**2) * float(
                rng.normal(0.0, 1.0)
            )
            p_eps_est = round(peer.base_eps * growth, 2)
            p_eps_surp = float(np.clip(0.06 * p_signal + rng.normal(0.0, 0.015), -0.35, 0.35))
            p_eps_act = round(p_eps_est * (1.0 + p_eps_surp), 2)

            p_rev_est = round(peer.base_rev_m * growth, 1)
            p_rev_surp = float(np.clip(0.03 * p_signal + rng.normal(0.0, 0.008), -0.25, 0.25))
            p_rev_act = round(p_rev_est * (1.0 + p_rev_surp), 1)

            p_guide_est = round(peer.base_rev_m * 1.02 * growth, 1)
            p_guide_surp = float(np.clip(0.04 * p_signal + rng.normal(0.0, 0.010), -0.25, 0.25))
            p_guide_act = round(p_guide_est * (1.0 + p_guide_surp), 1)

            earnings_rows.append(
                {
                    "event_id": f"{peer.ticker}_{fq}",
                    "ticker": peer.ticker,
                    "role": peer.role,
                    "fiscal_quarter": fq,
                    "report_date": p_report,
                    "session": p_session,
                    "eps_est": float(p_eps_est),
                    "eps_act": float(p_eps_act),
                    "rev_est_m": float(p_rev_est),
                    "rev_act_m": float(p_rev_act),
                    "guide_est_m": float(p_guide_est),
                    "guide_act_m": float(p_guide_act),
                }
            )

            # Peer reaction date
            p_react_date = (
                p_report
                if p_session == "BMO"
                else _nearest_weekday_on_or_before(p_report + timedelta(days=3))
                if (p_report + timedelta(days=1)).weekday() >= 5
                else p_report + timedelta(days=1)
            )
            peer_jump_by_ticker_date[(peer.ticker, p_react_date)] = float(
                np.clip(0.04 * p_signal, -0.25, 0.25)
            )

    # 4. Generate daily_bars for TARGET and all 3 peers
    bar_rows: list[dict[str, object]] = []
    target_close_by_date: dict[date, float] = {}
    entry_dates_by_q: dict[date, int] = {
        q["entry_date"]: int(q["q_idx"]) for q in quarter_schedule  # type: ignore[misc]
    }
    report_dates_list: list[date] = [q["report_date"] for q in quarter_schedule]  # type: ignore[misc]

    ticker_configs: list[tuple[str, float, float]] = [("TARGET", cfg.initial_spot, 1.0)]
    for peer in _PEER_SPECS:
        ticker_configs.append((peer.ticker, peer.initial_spot, 0.85))

    for ticker, init_spot, vol_mult in ticker_configs:
        spot = init_spot
        for day in business_days:
            q_idx = target_quarter_by_date[day]
            ann_vol = float(sigma_diff[q_idx]) * vol_mult
            daily_std = ann_vol / math.sqrt(252.0)

            overnight_ret = float(np.clip(rng.normal(0.0, 0.45 * daily_std), -0.10, 0.10))
            intraday_ret = float(np.clip(rng.normal(0.0, 0.85 * daily_std), -0.12, 0.12))

            if ticker == "TARGET" and day in target_jump_by_exit_date:
                # Realize the full target earnings jump across the entry->exit close-to-close return
                total_ret = target_jump_by_exit_date[day]
                overnight_ret = 0.80 * total_ret
                intraday_ret = 0.20 * total_ret
            elif (ticker, day) in peer_jump_by_ticker_date:
                p_ret = peer_jump_by_ticker_date[(ticker, day)]
                overnight_ret = 0.75 * p_ret
                intraday_ret = 0.25 * p_ret

            open_px = max(1.0, round(spot * math.exp(overnight_ret), 2))
            close_px = max(1.0, round(open_px * math.exp(intraday_ret), 2))
            hi_wick = abs(float(rng.normal(0.0, 0.35 * daily_std)))
            lo_wick = abs(float(rng.normal(0.0, 0.35 * daily_std)))
            high_px = round(max(open_px, close_px) * math.exp(min(hi_wick, 0.06)), 2)
            low_px = max(0.5, round(min(open_px, close_px) * math.exp(-min(lo_wick, 0.06)), 2))
            high_px = max(high_px, open_px, close_px)
            low_px = min(low_px, open_px, close_px)

            # Volume strictly a multiple of 100 (and thus divisible by 4 for lossless 4:1 split)
            base_vol = 2_500_000 if ticker == "TARGET" else 1_200_000
            vol_mult_day = 2.2 if (ticker == "TARGET" and day in target_jump_by_exit_date) else 1.0
            volume_shares = (
                int(round(base_vol * vol_mult_day * float(rng.uniform(0.7, 1.4)) / 100.0)) * 100
            )

            if ticker == "TARGET":
                if day in entry_dates_by_q:
                    eq = entry_dates_by_q[day]
                    v30 = (
                        float(sigma_event_priced[eq]) ** 2
                        + (float(sigma_diff[eq]) ** 2) * (30.0 / 365.0)
                    )
                    iv30 = math.sqrt(v30 / (30.0 / 365.0))
                else:
                    # Check if next target report is within 30 calendar days
                    upcoming_v = 0.0
                    for r_idx, r_date in enumerate(report_dates_list):
                        days_ahead = (r_date - day).days
                        if 0 < days_ahead <= 30:
                            upcoming_v = float(sigma_event_priced[r_idx]) ** 2
                            break
                    v30 = upcoming_v + (ann_vol**2) * (30.0 / 365.0)
                    iv30 = math.sqrt(v30 / (30.0 / 365.0))
                target_close_by_date[day] = close_px
            else:
                iv30 = ann_vol

            bar_rows.append(
                {
                    "ticker": ticker,
                    "trade_date": day,
                    "open": float(open_px),
                    "high": float(high_px),
                    "low": float(low_px),
                    "close": float(close_px),
                    "volume": int(volume_shares),
                    "iv30": float(round(iv30, 6)),
                }
            )
            spot = close_px

    # 5. Generate 19-strike entry & exit option chains for every TARGET earnings event
    chain_rows: list[dict[str, object]] = []
    for q_idx, q in enumerate(quarter_schedule):
        event_id = str(q["event_id"])
        entry_date: date = q["entry_date"]  # type: ignore[assignment]
        exit_date: date = q["exit_date"]  # type: ignore[assignment]
        exp_date: date = q["expiration_date"]  # type: ignore[assignment]

        entry_spot = target_close_by_date[entry_date]
        exit_spot = target_close_by_date[exit_date]

        step = _strike_step(entry_spot)
        center = round(entry_spot / step) * step
        strikes = [round(center + offset * step, 4) for offset in range(-9, 10)]
        strikes = [s for s in strikes if s > 0.0]

        smile_a = float(np.clip(-0.25 + rng.normal(0.0, 0.06), -0.45, -0.05))
        smile_b = float(np.clip(0.65 + rng.normal(0.0, 0.12), 0.30, 1.10))

        t_entry = (exp_date - entry_date).days / 365.0
        v_w = float(sigma_event_priced[q_idx]) ** 2 + (float(sigma_diff[q_idx]) ** 2) * t_entry
        entry_atm_iv = math.sqrt(v_w / t_entry)
        exit_atm_iv = float(sigma_diff[q_idx])

        chain_rows.extend(
            _build_chain_rows(
                event_id=event_id,
                ticker="TARGET",
                quote_date=entry_date,
                expiration_date=exp_date,
                snapshot="entry",
                spot=entry_spot,
                atm_iv=entry_atm_iv,
                smile_a=smile_a,
                smile_b=smile_b,
                rate=cfg.risk_free_rate,
                strikes=strikes,
                rng=rng,
            )
        )
        chain_rows.extend(
            _build_chain_rows(
                event_id=event_id,
                ticker="TARGET",
                quote_date=exit_date,
                expiration_date=exp_date,
                snapshot="exit",
                spot=exit_spot,
                atm_iv=exit_atm_iv,
                smile_a=smile_a,
                smile_b=smile_b,
                rate=cfg.risk_free_rate,
                strikes=strikes,
                rng=rng,
            )
        )

    daily_bars_df = pd.DataFrame(bar_rows, columns=list(DAILY_BARS_COLUMNS))
    daily_bars_df["volume"] = daily_bars_df["volume"].astype(np.int64)
    for col in ("open", "high", "low", "close", "iv30"):
        daily_bars_df[col] = daily_bars_df[col].astype(np.float64)

    earnings_df = pd.DataFrame(earnings_rows, columns=list(EARNINGS_COLUMNS))
    for col in ("eps_est", "eps_act", "rev_est_m", "rev_act_m", "guide_est_m", "guide_act_m"):
        earnings_df[col] = earnings_df[col].astype(np.float64)

    option_chains_df = pd.DataFrame(chain_rows, columns=list(OPTION_CHAINS_COLUMNS))
    for col in ("strike", "bid", "ask", "iv", "underlying_spot"):
        option_chains_df[col] = option_chains_df[col].astype(np.float64)
    for col in ("dte_calendar", "volume", "open_interest"):
        option_chains_df[col] = option_chains_df[col].astype(np.int64)

    manifest: InjectionManifest | None = None
    if corrupt:
        daily_bars_df, earnings_df, option_chains_df, manifest = _inject_corruptions(
            daily_bars_df, earnings_df, option_chains_df, quarter_schedule
        )

    return GeneratedMarket(
        config=cfg,
        world_params=params,
        daily_bars=daily_bars_df,
        earnings=earnings_df,
        option_chains=option_chains_df,
        manifest=manifest,
    )


def write_market_csvs(market: GeneratedMarket, out_dir: Path) -> tuple[Path, Path, Path]:
    """Write canonical ``daily_bars.csv``, ``earnings.csv``, and ``option_chains.csv``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bars_path = out_dir / "daily_bars.csv"
    earnings_path = out_dir / "earnings.csv"
    chains_path = out_dir / "option_chains.csv"

    market.daily_bars.to_csv(bars_path, index=False)
    market.earnings.to_csv(earnings_path, index=False)
    market.option_chains.to_csv(chains_path, index=False)
    return bars_path, earnings_path, chains_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic 4-world earnings market CSVs."
    )
    parser.add_argument(
        "--world",
        choices=list(WORLD_PRESETS.keys()),
        default="world_a_full",
        help="Research world preset to simulate.",
    )
    parser.add_argument(
        "--n-quarters",
        type=int,
        default=16,
        help="Number of quarterly earnings cycles to simulate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic PRNG seed.",
    )
    parser.add_argument(
        "--corrupt",
        action="store_true",
        help="Inject deterministic vendor-data anomalies.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory to write daily_bars.csv, earnings.csv, and option_chains.csv.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg = GeneratorConfig(
        world=args.world,
        n_quarters=args.n_quarters,
        seed=args.seed,
    )
    market = generate_market(cfg, corrupt=args.corrupt)
    bars_path, earnings_path, chains_path = write_market_csvs(market, args.out_dir)
    print(
        f"Wrote {cfg.world} (corrupt={args.corrupt}, seed={cfg.seed}): "
        f"{bars_path}, {earnings_path}, {chains_path}"
    )


if __name__ == "__main__":
    main()
