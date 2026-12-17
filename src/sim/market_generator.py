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
from typing import cast

import numpy as np
import pandas as pd

from src.data.forensics_loader import cast_market_df
from src.pricing import bs_price, build_strike_grid
from src.schemas import (
    DAILY_BARS_COLUMNS,
    EARNINGS_COLUMNS,
    OPTION_CHAINS_COLUMNS,
    CompanyRole,
    OptionType,
    ReportSession,
    WorldName,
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
    "world_a_full": WorldParams("world_a_full", 0.042, 0.0540, 0.65),
    "world_b_broken_peer": WorldParams("world_b_broken_peer", 0.000, 0.0684, 0.65),
    "world_c_fair_vol": WorldParams("world_c_fair_vol", 0.042, 0.0540, 0.00),
    "world_d_efficient_null": WorldParams("world_d_efficient_null", 0.000, 0.0684, 0.00),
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
    _PeerSpec("PEER_A", "peer_primary", 0.85, 8, 14, 185.0, 12_500.0, 3.40),
    _PeerSpec("PEER_B", "peer_secondary", 0.45, 4, 10, 92.0, 6_800.0, 1.95),
    _PeerSpec("PEER_C", "peer_supplier", 0.50, 12, 18, 240.0, 8_200.0, 4.10),
)

# (weekday_of_report: 2=Wed, 3=Thu; session) -> 2->1, 1->0, 3->2, 2->1 DTE
_REGIME_CYCLE: tuple[tuple[int, ReportSession], ...] = (
    (2, "AMC"),
    (3, "AMC"),
    (2, "BMO"),
    (3, "BMO"),
)


def _quarter_label(start_year: int, start_quarter: int, offset: int) -> tuple[int, int, str]:
    total_q = (start_quarter - 1) + offset
    year, quarter = start_year + total_q // 4, (total_q % 4) + 1
    return year, quarter, f"{year}Q{quarter}"


def _nearest_weekday_on_or_before(d: date) -> date:
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def _target_event_dates(
    year: int, quarter: int, regime_idx: int
) -> tuple[date, date, date, date, ReportSession]:
    month_map = {1: (year, 4), 2: (year, 7), 3: (year, 10), 4: (year + 1, 1)}
    ev_year, ev_month = month_map[quarter]
    anchor = date(ev_year, ev_month, 15)
    monday = anchor + timedelta(days=(7 - anchor.weekday()) % 7)
    report_weekday, session = _REGIME_CYCLE[regime_idx % len(_REGIME_CYCLE)]
    report_date = monday + timedelta(days=report_weekday)
    expiration_date = monday + timedelta(days=4)
    if session == "AMC":
        return report_date, report_date, report_date + timedelta(days=1), expiration_date, session
    return report_date, report_date - timedelta(days=1), report_date, expiration_date, session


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
    opts: tuple[OptionType, OptionType] = ("call", "put")
    rows: list[dict[str, object]] = []
    if strikes:
        s_arr = np.asarray(strikes, dtype=np.float64)
        k_arr = np.log(s_arr / spot)
        iv_arr = (
            np.zeros_like(s_arr)
            if dte == 0
            else np.maximum(0.05, atm_iv * (1.0 + smile_a * k_arr + smile_b * k_arr * k_arr))
        )
        mids = {ot: bs_price(spot, s_arr, t_years, rate, iv_arr, ot) for ot in opts}
    else:
        k_arr, iv_arr, mids = np.empty(0), np.empty(0), {}

    for idx, strike in enumerate(strikes):
        k = float(k_arr[idx])
        base_liq = max(1, int(round(300.0 * math.exp(-4.0 * k * k))))
        for opt_type in opts:
            mid = float(mids[opt_type][idx])
            if dte == 0:
                bid = ask = round(mid, 4)
                iv = 0.0
            else:
                iv = float(iv_arr[idx])
                half_spread = max(0.02, mid * (0.025 + 0.10 * abs(k)))
                bid = max(0.0, round(mid - half_spread, 4))
                ask = max(bid, round(mid + half_spread, 4))

            # Keep option volume/OI multiples of 4 for lossless 4:1 split round-trip.
            vol_contracts = int(rng.integers(max(1, base_liq // 2), base_liq + 20)) * 4
            oi_contracts = int(rng.integers(base_liq, base_liq * 4 + 40)) * 4

            rows.append(
                {
                    "event_id": event_id, "ticker": ticker, "quote_date": quote_date,
                    "expiration_date": expiration_date, "snapshot": snapshot,
                    "option_type": opt_type, "strike": float(strike), "bid": float(bid),
                    "ask": float(ask), "iv": float(round(iv, 6)), "underlying_spot": float(spot),
                    "dte_calendar": int(dte), "volume": vol_contracts,
                    "open_interest": oi_contracts,
                }
            )
    return rows


def _make_earnings_row(
    event_id: str, ticker: str, role: CompanyRole, fq: str, report_date: date,
    session: ReportSession, eps_est: float, eps_surp: float,
    rev_est: float, rev_surp: float, guide_est: float, guide_surp: float,
) -> dict[str, object]:
    return {
        "event_id": event_id, "ticker": ticker, "role": role, "fiscal_quarter": fq,
        "report_date": report_date, "session": session, "eps_est": float(eps_est),
        "eps_act": float(round(eps_est * (1.0 + eps_surp), 2)), "rev_est_m": float(rev_est),
        "rev_act_m": float(round(rev_est * (1.0 + rev_surp), 1)), "guide_est_m": float(guide_est),
        "guide_act_m": float(round(guide_est * (1.0 + guide_surp), 1)),
    }


def _inject_corruptions(
    daily_bars: pd.DataFrame,
    earnings: pd.DataFrame,
    option_chains: pd.DataFrame,
    quarter_schedule: list[dict[str, object]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, InjectionManifest]:
    """Deterministically inject five vendor-data anomalies into pristine tables."""
    if len(quarter_schedule) < 10:
        raise ValueError("corrupt=True requires n_quarters >= 10")

    bars, earns, chains = daily_bars.copy(), earnings.copy(), option_chains.copy()
    target_event_dates: set[date] = {
        cast(date, q[field])
        for q in quarter_schedule
        for field in ("report_date", "entry_date", "exit_date", "expiration_date")
    }
    target_dates = list(
        bars.loc[bars["ticker"] == "TARGET"].sort_values("trade_date")["trade_date"]
    )

    def _pick_clean_date(after_d: date, before_d: date, forbidden: set[date]) -> date:
        cands = [
            d
            for d in target_dates
            if after_d < d < before_d and d not in target_event_dates and d not in forbidden
        ]
        if not cands:
            raise ValueError(f"No clean non-event TARGET date between {after_d} and {before_d}")
        picked = cands[len(cands) // 2]
        forbidden.add(picked)
        return picked

    used: set[date] = set()
    dup_date = _pick_clean_date(
        cast(date, quarter_schedule[0]["expiration_date"]),
        cast(date, quarter_schedule[1]["entry_date"]),
        used,
    )
    dup_row = bars.loc[(bars["ticker"] == "TARGET") & (bars["trade_date"] == dup_date)].iloc[[0]]
    bars = pd.concat([bars, dup_row], ignore_index=True)

    missing_date = _pick_clean_date(
        cast(date, quarter_schedule[1]["expiration_date"]),
        cast(date, quarter_schedule[2]["entry_date"]),
        used,
    )
    bars = bars.loc[~((bars["ticker"] == "TARGET") & (bars["trade_date"] == missing_date))].copy()

    split_factor = 4
    split_date = _pick_clean_date(
        cast(date, quarter_schedule[4]["expiration_date"]),
        cast(date, quarter_schedule[5]["entry_date"]),
        used,
    )
    for df, dcol, px_cols, qty_cols in (
        (bars, "trade_date", ("open", "high", "low", "close"), ("volume",)),
        (earns, "report_date", ("eps_est", "eps_act"), ()),
        (
            chains,
            "quote_date",
            ("strike", "bid", "ask", "underlying_spot"),
            ("volume", "open_interest"),
        ),
    ):
        mask = (df["ticker"] == "TARGET") & (df[dcol] < split_date)
        for col in px_cols:
            df.loc[mask, col] = df.loc[mask, col] * float(split_factor)
        for col in qty_cols:
            df.loc[mask, col] = (df.loc[mask, col] // split_factor).astype(np.int64)

    tie_q = quarter_schedule[3]
    tie_event_id = str(tie_q["event_id"])
    tie_date = cast(date, tie_q["entry_date"])
    tie_mask = (
        (chains["event_id"] == tie_event_id)
        & (chains["ticker"] == "TARGET")
        & (chains["snapshot"] == "entry")
    )
    pre_strikes = sorted(float(s) for s in chains.loc[tie_mask, "strike"].unique())
    orig_pre_spot = float(chains.loc[tie_mask, "underlying_spot"].iloc[0])

    snapped_pre_spot: float | None = None
    for idx in range(len(pre_strikes) - 1):
        k_lo, k_hi = pre_strikes[idx], pre_strikes[idx + 1]
        if k_lo <= orig_pre_spot <= k_hi:
            mid = round(0.5 * (k_lo + k_hi), 2)
            snapped_pre_spot = (
                mid
                if abs(mid - orig_pre_spot) > 1e-4
                else (round(mid + 0.02, 2) if idx + 2 < len(pre_strikes) else mid)
            )
            break
    if snapped_pre_spot is None:
        h = len(pre_strikes) // 2
        snapped_pre_spot = round(0.5 * (pre_strikes[h - 1] + pre_strikes[h]), 2)
    chains.loc[tie_mask, "underlying_spot"] = float(snapped_pre_spot)

    rename_date = _pick_clean_date(
        cast(date, quarter_schedule[8]["expiration_date"]),
        cast(date, quarter_schedule[9]["entry_date"]),
        used,
    )
    rename_old, rename_new = "TARGET_OLD", "TARGET"
    bars.loc[(bars["ticker"] == rename_new) & (bars["trade_date"] < rename_date), "ticker"] = (
        rename_old
    )
    for df, dcol in ((earns, "report_date"), (chains, "quote_date")):
        mask = (df["ticker"] == rename_new) & (df[dcol] < rename_date)
        df.loc[mask, "ticker"] = rename_old
        df.loc[mask, "event_id"] = df.loc[mask, "event_id"].str.replace(
            f"{rename_new}_", f"{rename_old}_", n=1, regex=False
        )

    return (
        bars.reset_index(drop=True),
        earns.reset_index(drop=True),
        chains.reset_index(drop=True),
        InjectionManifest(
            "TARGET", dup_date, "TARGET", missing_date, "TARGET", split_date, split_factor,
            tie_event_id, tie_date, orig_pre_spot / float(split_factor),
            snapped_pre_spot / float(split_factor), rename_old, rename_new, rename_date,
        ),
    )


def generate_market(
    config: GeneratorConfig | None = None,
    *,
    corrupt: bool = False,
) -> GeneratedMarket:
    """Generate a complete synthetic 4-world market dataset."""
    cfg = config if config is not None else GeneratorConfig()
    params = WORLD_PRESETS[cfg.world]
    rng = np.random.default_rng(cfg.seed)

    quarter_schedule: list[dict[str, object]] = []
    same_day_amc_q = 4 if cfg.n_quarters > 4 else 0
    for q_idx in range(cfg.n_quarters):
        year, quarter, fq = _quarter_label(cfg.start_year, cfg.start_quarter, q_idx)
        rep_d, ent_d, ex_d, exp_d, sess = _target_event_dates(year, quarter, q_idx)
        quarter_schedule.append(
            {
                "q_idx": q_idx,
                "fiscal_quarter": fq,
                "event_id": f"TARGET_{fq}",
                "report_date": rep_d,
                "entry_date": ent_d,
                "exit_date": ex_d,
                "expiration_date": exp_d,
                "session": sess,
            }
        )

    cal_start = _nearest_weekday_on_or_before(
        cast(date, quarter_schedule[0]["report_date"]) - timedelta(days=65)
    )
    cal_end = _nearest_weekday_on_or_before(
        cast(date, quarter_schedule[-1]["expiration_date"]) + timedelta(days=20)
    )
    business_days = _generate_business_calendar(cal_start, cal_end)

    z_factors = rng.normal(0.0, 1.0, size=cfg.n_quarters)
    t5_scale = math.sqrt(3.0 / 5.0)
    eps_idio = rng.standard_t(df=5.0, size=cfg.n_quarters) * t5_scale
    target_jumps = np.clip(params.beta_peer * z_factors + params.sigma_idio * eps_idio, -0.35, 0.35)

    sigma_diff = np.empty(cfg.n_quarters, dtype=np.float64)
    prev_diff = float(np.clip(0.36 + rng.normal(0.0, 0.04), 0.24, 0.54))
    for q_idx in range(cfg.n_quarters):
        prev_diff = float(
            np.clip(0.36 + 0.65 * (prev_diff - 0.36) + rng.normal(0.0, 0.05), 0.24, 0.54)
        )
        sigma_diff[q_idx] = prev_diff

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
                1.0 - params.vol_recency_bias
            ) * sigma_jump_total + params.vol_recency_bias * recency_term
            sigma_event_priced[q_idx] = float(np.clip(priced, 0.035, 0.140))
        else:
            sigma_event_priced[q_idx] = sigma_jump_total
        prev_abs_jump = float(abs(target_jumps[q_idx]))

    target_jump_by_exit_date = {
        cast(date, q["exit_date"]): float(target_jumps[q_idx])
        for q_idx, q in enumerate(quarter_schedule)
    }
    q_exit_dates = [cast(date, q["exit_date"]) for q in quarter_schedule]
    target_quarter_by_date = {
        d: next((i for i, ex_d in enumerate(q_exit_dates) if d <= ex_d), cfg.n_quarters - 1)
        for d in business_days
    }

    earnings_rows: list[dict[str, object]] = []
    peer_jump_by_ticker_date: dict[tuple[str, date], float] = {}
    for q_idx, q in enumerate(quarter_schedule):
        fq = str(q["fiscal_quarter"])
        t_report = cast(date, q["report_date"])
        t_session = cast(ReportSession, q["session"])
        z_q, r_q, growth = float(z_factors[q_idx]), float(target_jumps[q_idx]), 1.0 + 0.025 * q_idx

        def _surp(mean: float, sd: float, lim: float) -> float:
            return float(np.clip(mean + rng.normal(0.0, sd), -lim, lim))

        earnings_rows.append(
            _make_earnings_row(
                str(q["event_id"]), "TARGET", "target", fq, t_report, t_session,
                round(3.20 * growth, 2), _surp(0.8 * r_q, 0.02, 0.35),
                round(10_000.0 * growth, 1), _surp(0.45 * r_q, 0.012, 0.25),
                round(10_250.0 * growth, 1), _surp(0.55 * r_q, 0.015, 0.25),
            )
        )

        for peer in _PEER_SPECS:
            if peer.ticker == "PEER_B" and q_idx == same_day_amc_q:
                p_report, p_session = t_report, cast(ReportSession, "AMC")
            else:
                lead_days = int(rng.integers(peer.lead_days_min, peer.lead_days_max + 1))
                p_report = _nearest_weekday_on_or_before(t_report - timedelta(days=lead_days))
                p_session = "AMC" if int(rng.integers(0, 2)) == 0 else "BMO"

            p_signal = peer.loading * z_q + math.sqrt(1.0 - peer.loading**2) * float(
                rng.normal(0.0, 1.0)
            )
            earnings_rows.append(
                _make_earnings_row(
                    f"{peer.ticker}_{fq}", peer.ticker, peer.role, fq, p_report, p_session,
                    round(peer.base_eps * growth, 2), _surp(0.06 * p_signal, 0.015, 0.35),
                    round(peer.base_rev_m * growth, 1), _surp(0.03 * p_signal, 0.008, 0.25),
                    round(peer.base_rev_m * 1.02 * growth, 1), _surp(0.04 * p_signal, 0.010, 0.25),
                )
            )
            p_react_date = (
                p_report
                if p_session == "BMO"
                else (
                    _nearest_weekday_on_or_before(p_report + timedelta(days=3))
                    if (p_report + timedelta(days=1)).weekday() >= 5
                    else p_report + timedelta(days=1)
                )
            )
            peer_jump_by_ticker_date[(peer.ticker, p_react_date)] = float(
                np.clip(0.04 * p_signal, -0.25, 0.25)
            )

    bar_rows: list[dict[str, object]] = []
    target_close_by_date: dict[date, float] = {}
    entry_dates_by_q = {cast(date, q["entry_date"]): int(q["q_idx"]) for q in quarter_schedule}  # type: ignore[arg-type]
    report_dates_list = [cast(date, q["report_date"]) for q in quarter_schedule]
    ticker_configs = [("TARGET", cfg.initial_spot, 1.0)] + [
        (p.ticker, p.initial_spot, 0.85) for p in _PEER_SPECS
    ]

    for ticker, init_spot, vol_mult in ticker_configs:
        spot = init_spot
        for day in business_days:
            q_idx = target_quarter_by_date[day]
            ann_vol = float(sigma_diff[q_idx]) * vol_mult
            daily_std = ann_vol / math.sqrt(252.0)

            overnight_ret = float(np.clip(rng.normal(0.0, 0.45 * daily_std), -0.10, 0.10))
            intraday_ret = float(np.clip(rng.normal(0.0, 0.85 * daily_std), -0.12, 0.12))
            if ticker == "TARGET" and day in target_jump_by_exit_date:
                total_ret = target_jump_by_exit_date[day]
                overnight_ret, intraday_ret = 0.80 * total_ret, 0.20 * total_ret
            elif (ticker, day) in peer_jump_by_ticker_date:
                p_ret = peer_jump_by_ticker_date[(ticker, day)]
                overnight_ret, intraday_ret = 0.75 * p_ret, 0.25 * p_ret

            open_px = max(1.0, round(spot * math.exp(overnight_ret), 2))
            close_px = max(1.0, round(open_px * math.exp(intraday_ret), 2))
            hi_wick = abs(float(rng.normal(0.0, 0.35 * daily_std)))
            lo_wick = abs(float(rng.normal(0.0, 0.35 * daily_std)))
            high_px = max(
                round(max(open_px, close_px) * math.exp(min(hi_wick, 0.06)), 2), open_px, close_px
            )
            low_px = min(
                max(0.5, round(min(open_px, close_px) * math.exp(-min(lo_wick, 0.06)), 2)),
                open_px,
                close_px,
            )

            base_vol = 2_500_000 if ticker == "TARGET" else 1_200_000
            vol_mult_day = 2.2 if (ticker == "TARGET" and day in target_jump_by_exit_date) else 1.0
            volume_shares = (
                int(round(base_vol * vol_mult_day * float(rng.uniform(0.7, 1.4)) / 100.0)) * 100
            )

            if ticker == "TARGET":
                if day in entry_dates_by_q:
                    eq = entry_dates_by_q[day]
                    upcoming_v = float(sigma_event_priced[eq]) ** 2
                    diff_v = float(sigma_diff[eq]) ** 2
                else:
                    upcoming_v = next(
                        (
                            float(sigma_event_priced[r_i]) ** 2
                            for r_i, r_d in enumerate(report_dates_list)
                            if 0 < (r_d - day).days <= 30
                        ),
                        0.0,
                    )
                    diff_v = ann_vol**2
                iv30 = math.sqrt((upcoming_v + diff_v * (30.0 / 365.0)) / (30.0 / 365.0))
                target_close_by_date[day] = close_px
            else:
                iv30 = ann_vol

            bar_rows.append(
                {
                    "ticker": ticker, "trade_date": day, "open": float(open_px),
                    "high": float(high_px), "low": float(low_px), "close": float(close_px),
                    "volume": int(volume_shares), "iv30": float(round(iv30, 6)),
                }
            )
            spot = close_px

    chain_rows: list[dict[str, object]] = []
    for q_idx, q in enumerate(quarter_schedule):
        event_id = str(q["event_id"])
        entry_d = cast(date, q["entry_date"])
        exit_d = cast(date, q["exit_date"])
        exp_d = cast(date, q["expiration_date"])
        entry_spot, exit_spot = target_close_by_date[entry_d], target_close_by_date[exit_d]
        strikes = build_strike_grid(entry_spot)

        smile_a = float(np.clip(-0.25 + rng.normal(0.0, 0.06), -0.45, -0.05))
        smile_b = float(np.clip(0.65 + rng.normal(0.0, 0.12), 0.30, 1.10))
        t_entry = (exp_d - entry_d).days / 365.0
        entry_atm_iv = math.sqrt(
            (float(sigma_event_priced[q_idx]) ** 2 + (float(sigma_diff[q_idx]) ** 2) * t_entry)
            / t_entry
        )
        exit_atm_iv = float(sigma_diff[q_idx])

        for snap, qd, sp, iv in (
            ("entry", entry_d, entry_spot, entry_atm_iv),
            ("exit", exit_d, exit_spot, exit_atm_iv),
        ):
            chain_rows.extend(
                _build_chain_rows(
                    event_id=event_id, ticker="TARGET", quote_date=qd, expiration_date=exp_d,
                    snapshot=snap, spot=sp, atm_iv=iv, smile_a=smile_a, smile_b=smile_b,
                    rate=cfg.risk_free_rate, strikes=strikes, rng=rng,
                )
            )

    daily_bars_df = cast_market_df(
        pd.DataFrame(bar_rows, columns=list(DAILY_BARS_COLUMNS)), "daily_bars"
    )
    earnings_df = cast_market_df(
        pd.DataFrame(earnings_rows, columns=list(EARNINGS_COLUMNS)), "earnings"
    )
    option_chains_df = cast_market_df(
        pd.DataFrame(chain_rows, columns=list(OPTION_CHAINS_COLUMNS)), "option_chains"
    )

    manifest: InjectionManifest | None = None
    if corrupt:
        daily_bars_df, earnings_df, option_chains_df, manifest = _inject_corruptions(
            daily_bars_df, earnings_df, option_chains_df, quarter_schedule
        )

    return GeneratedMarket(cfg, params, daily_bars_df, earnings_df, option_chains_df, manifest)


def write_market_csvs(market: GeneratedMarket, out_dir: Path) -> tuple[Path, Path, Path]:
    """Write canonical ``daily_bars.csv``, ``earnings.csv``, and ``option_chains.csv``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = (out_dir / "daily_bars.csv", out_dir / "earnings.csv", out_dir / "option_chains.csv")
    for df, path in zip(
        (market.daily_bars, market.earnings, market.option_chains), paths, strict=True
    ):
        df.to_csv(path, index=False)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic 4-world earnings market CSVs.")
    parser.add_argument("--world", choices=list(WORLD_PRESETS.keys()), default="world_a_full")
    parser.add_argument("--n-quarters", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--corrupt", action="store_true")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = GeneratorConfig(world=args.world, n_quarters=args.n_quarters, seed=args.seed)
    paths = write_market_csvs(generate_market(cfg, corrupt=args.corrupt), args.out_dir)
    print(
        f"Wrote {cfg.world} (corrupt={args.corrupt}, seed={cfg.seed}): {', '.join(map(str, paths))}"
    )


if __name__ == "__main__":
    main()
