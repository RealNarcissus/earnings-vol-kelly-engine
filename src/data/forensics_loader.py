"""Autonomous 6-step vendor-data forensics loader and typed schema converters.

Zero imports from ``src.sim``. Zero hardcoded ticker names, dates, or split
factors. Never silently drops rows, forward-fills missing bars, or swaps
crossed quotes. Every detected anomaly emits a structured ``AuditIssue``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from src.schemas import (
    AuditCode,
    AuditIssue,
    CompanyRole,
    DailyBar,
    EarningsReport,
    OptionQuote,
    OptionType,
    ReportSession,
    SnapshotKind,
)

DAILY_BARS_REQUIRED_COLS: tuple[str, ...] = (
    "ticker",
    "trade_date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "iv30",
)
EARNINGS_REQUIRED_COLS: tuple[str, ...] = (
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
OPTION_CHAINS_REQUIRED_COLS: tuple[str, ...] = (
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

_CANDIDATE_SPLIT_FACTORS: tuple[int, ...] = (2, 3, 4, 5, 10)
_RENAME_CONTINUITY_MIN: float = 0.75
_RENAME_CONTINUITY_MAX: float = 1.33
_SPOT_EXACT_TOL: float = 1e-6


@dataclass(frozen=True, slots=True)
class ForensicsResult:
    """Audited and deterministically repaired market tables plus full audit trail."""

    daily_bars: pd.DataFrame
    earnings: pd.DataFrame
    option_chains: pd.DataFrame
    quarantined_quotes: pd.DataFrame
    audit_issues: list[AuditIssue]
    missing_dates_by_ticker: dict[str, tuple[date, ...]]


def _parse_iso_date(value: object) -> date:
    """Parse an ISO date string or ``datetime.date`` into a timezone-invariant ``date``."""
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value.strip())
    raise ValueError(f"Expected ISO date string or datetime.date, got {value!r}")


def _validate_columns(df: pd.DataFrame, required: tuple[str, ...], table_name: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")


def _normalize_date_column(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if df.empty:
        return df
    sample = df[col].iloc[0]
    if (
        isinstance(sample, date)
        and not isinstance(sample, datetime)
        and all(isinstance(v, date) and not isinstance(v, datetime) for v in df[col])
    ):
        return df
    df = df.copy()
    df[col] = [_parse_iso_date(v) for v in df[col]]
    return df


def _rows_equal(row_a: pd.Series, row_b: pd.Series) -> bool:
    for col in row_a.index:
        va = row_a[col]
        vb = row_b[col]
        if bool(pd.isna(va)) and bool(pd.isna(vb)):
            continue
        if isinstance(va, (float, np.floating)) and isinstance(vb, (float, np.floating)):
            if not math.isclose(float(va), float(vb), rel_tol=1e-12, abs_tol=1e-12):
                return False
        elif bool(va != vb):
            return False
    return True


def _step1_deduplicate_bars(
    bars: pd.DataFrame,
    issues: list[AuditIssue],
) -> pd.DataFrame:
    """Step 1: Detect exact duplicate (ticker, trade_date) bars; fail loud on conflicts."""
    dup_mask = bars.duplicated(subset=["ticker", "trade_date"], keep=False)
    if not bool(dup_mask.any()):
        return bars

    dup_subset = bars.loc[dup_mask]
    dates_by_ticker: dict[str, list[date]] = {}
    removed_by_ticker: dict[str, int] = {}

    for key, group in dup_subset.groupby(["ticker", "trade_date"], sort=False):
        ticker_val, trade_date_val = cast(tuple[str, date], key)
        first_row = group.iloc[0]
        for idx in range(1, len(group)):
            if not _rows_equal(first_row, group.iloc[idx]):
                raise ValueError(
                    f"Conflicting non-identical duplicate daily_bars rows for "
                    f"({ticker_val!r}, {trade_date_val})"
                )
        removed_by_ticker[ticker_val] = removed_by_ticker.get(ticker_val, 0) + (len(group) - 1)
        dates_by_ticker.setdefault(ticker_val, []).append(trade_date_val)

    cleaned = bars.loc[~bars.duplicated(subset=["ticker", "trade_date"], keep="first")].reset_index(
        drop=True
    )
    for ticker_val, count in removed_by_ticker.items():
        affected_dates = sorted(dates_by_ticker[ticker_val])
        issues.append(
            AuditIssue(
                code=AuditCode.DUPLICATE_BAR,
                table_name="daily_bars",
                affected_rows=count,
                detection_rule="Exact duplicate (ticker, trade_date) key in daily_bars",
                deterministic_fix="Deduplicated identical rows keeping first occurrence",
                ticker=ticker_val,
                date_range=(affected_dates[0], affected_dates[-1]),
                details=(("duplicate_dates", ",".join(d.isoformat() for d in affected_dates)),),
            )
        )
    return cleaned


def _step2_unify_ticker_renames(
    bars: pd.DataFrame,
    earnings: pd.DataFrame,
    chains: pd.DataFrame,
    issues: list[AuditIssue],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Step 2: Autonomously match strictly adjacent 1-to-1 ticker renames and unify."""
    if bars.empty:
        return bars, earnings, chains

    exchange_cal = sorted(set(bars["trade_date"]))
    if len(exchange_cal) < 2:
        return bars, earnings, chains

    cal_pos: dict[date, int] = {d: idx for idx, d in enumerate(exchange_cal)}
    global_min = exchange_cal[0]
    global_max = exchange_cal[-1]

    # Gather endpoints per ticker
    endpoints: dict[str, tuple[date, date, float, float]] = {}
    for ticker_val, grp in bars.groupby("ticker", sort=False):
        t_str = str(ticker_val)
        ordered = grp.sort_values("trade_date")
        min_d = cast(date, ordered["trade_date"].iloc[0])
        max_d = cast(date, ordered["trade_date"].iloc[-1])
        first_open = float(ordered["open"].iloc[0])
        last_close = float(ordered["close"].iloc[-1])
        endpoints[t_str] = (min_d, max_d, first_open, last_close)

    ended = [t for t, (_, max_d, _, _) in endpoints.items() if max_d < global_max]
    started = [t for t, (min_d, _, _, _) in endpoints.items() if min_d > global_min]

    if not ended or not started:
        return bars, earnings, chains

    matches_by_old: dict[str, list[str]] = {t: [] for t in ended}
    matches_by_new: dict[str, list[str]] = {t: [] for t in started}

    for old_t in ended:
        _, old_max, _, old_close = endpoints[old_t]
        old_pos = cal_pos[old_max]
        for new_t in started:
            if old_t == new_t:
                continue
            new_min, _, new_open, _ = endpoints[new_t]
            if cal_pos[new_min] != old_pos + 1:
                continue
            ratio = old_close / new_open
            if _RENAME_CONTINUITY_MIN <= ratio <= _RENAME_CONTINUITY_MAX:
                matches_by_old[old_t].append(new_t)
                matches_by_new[new_t].append(old_t)

    # Enforce strict unique 1-to-1 candidate matching
    for old_t, candidates in matches_by_old.items():
        if len(candidates) > 1:
            raise ValueError(
                f"Ambiguous ticker rename: ended ticker {old_t!r} matches multiple "
                f"started candidates {candidates!r}"
            )
    for new_t, candidates in matches_by_new.items():
        if len(candidates) > 1:
            raise ValueError(
                f"Ambiguous ticker rename: started ticker {new_t!r} matched by multiple "
                f"ended candidates {candidates!r}"
            )

    rename_pairs = [
        (old_t, cands[0]) for old_t, cands in matches_by_old.items() if len(cands) == 1
    ]
    if not rename_pairs:
        return bars, earnings, chains

    bars = bars.copy()
    earnings = earnings.copy()
    chains = chains.copy()

    for old_t, new_t in rename_pairs:
        old_min, old_max, _, old_close = endpoints[old_t]
        new_min, _, new_open, _ = endpoints[new_t]
        ratio = old_close / new_open
        rule = (
            f"Ended ticker {old_t!r} (max_date={old_max.isoformat()}) strictly adjacent on "
            f"exchange calendar to started ticker {new_t!r} (min_date={new_min.isoformat()}) "
            f"with close/open ratio={ratio:.4f} in "
            f"[{_RENAME_CONTINUITY_MIN}, {_RENAME_CONTINUITY_MAX}]"
        )
        fix = f"Unified ticker {old_t!r} -> {new_t!r} and event_id prefix {old_t}_ -> {new_t}_"
        details = (
            ("old_ticker", old_t),
            ("new_ticker", new_t),
            ("rename_date", new_min.isoformat()),
            ("continuity_ratio", f"{ratio:.6f}"),
        )

        # daily_bars
        b_mask = bars["ticker"] == old_t
        b_count = int(np.count_nonzero(b_mask.to_numpy()))
        if b_count > 0:
            bars.loc[b_mask, "ticker"] = new_t
            issues.append(
                AuditIssue(
                    code=AuditCode.TICKER_RENAME,
                    table_name="daily_bars",
                    affected_rows=b_count,
                    detection_rule=rule,
                    deterministic_fix=fix,
                    ticker=new_t,
                    date_range=(old_min, old_max),
                    details=details,
                )
            )

        # earnings
        e_mask = earnings["ticker"] == old_t
        e_count = int(np.count_nonzero(e_mask.to_numpy()))
        if e_count > 0:
            e_dates = sorted(cast(list[date], list(earnings.loc[e_mask, "report_date"])))
            earnings.loc[e_mask, "ticker"] = new_t
            earnings.loc[e_mask, "event_id"] = [
                f"{new_t}_{eid[len(old_t) + 1:]}" if eid.startswith(f"{old_t}_") else eid
                for eid in earnings.loc[e_mask, "event_id"].astype(str)
            ]
            issues.append(
                AuditIssue(
                    code=AuditCode.TICKER_RENAME,
                    table_name="earnings",
                    affected_rows=e_count,
                    detection_rule=rule,
                    deterministic_fix=fix,
                    ticker=new_t,
                    date_range=(e_dates[0], e_dates[-1]),
                    details=details,
                )
            )

        # option_chains
        c_mask = chains["ticker"] == old_t
        c_count = int(np.count_nonzero(c_mask.to_numpy()))
        if c_count > 0:
            c_dates = sorted(cast(list[date], list(chains.loc[c_mask, "quote_date"])))
            chains.loc[c_mask, "ticker"] = new_t
            chains.loc[c_mask, "event_id"] = [
                f"{new_t}_{eid[len(old_t) + 1:]}" if eid.startswith(f"{old_t}_") else eid
                for eid in chains.loc[c_mask, "event_id"].astype(str)
            ]
            issues.append(
                AuditIssue(
                    code=AuditCode.TICKER_RENAME,
                    table_name="option_chains",
                    affected_rows=c_count,
                    detection_rule=rule,
                    deterministic_fix=fix,
                    ticker=new_t,
                    date_range=(c_dates[0], c_dates[-1]),
                    details=details,
                )
            )

    return bars, earnings, chains


def _step3_detect_missing_days(
    bars: pd.DataFrame,
    issues: list[AuditIssue],
) -> dict[str, tuple[date, ...]]:
    """Step 3: Detect union-calendar gaps inside [ticker_min, ticker_max]; never forward-fill."""
    missing_by_ticker: dict[str, tuple[date, ...]] = {}
    if bars.empty:
        return missing_by_ticker

    union_cal = sorted(set(bars["trade_date"]))
    for ticker_val, grp in bars.groupby("ticker", sort=False):
        t_str = str(ticker_val)
        present = set(grp["trade_date"])
        t_min = min(present)
        t_max = max(present)
        missing = tuple(d for d in union_cal if t_min <= d <= t_max and d not in present)
        if missing:
            missing_by_ticker[t_str] = missing
            issues.append(
                AuditIssue(
                    code=AuditCode.MISSING_TRADING_DAY,
                    table_name="daily_bars",
                    affected_rows=len(missing),
                    detection_rule=(
                        "Date present in union exchange calendar within "
                        "[ticker_min, ticker_max] but absent for ticker"
                    ),
                    deterministic_fix=(
                        "Preserved gap unfilled (zero forward-fill) and recorded in "
                        "missing_dates_by_ticker"
                    ),
                    ticker=t_str,
                    date_range=(missing[0], missing[-1]),
                    details=(("missing_dates", ",".join(d.isoformat() for d in missing)),),
                )
            )
    return missing_by_ticker


def _step4_adjust_unadjusted_splits(
    bars: pd.DataFrame,
    earnings: pd.DataFrame,
    chains: pd.DataFrame,
    issues: list[AuditIssue],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Step 4: Detect unadjusted integer splits and adjust strictly < split_date."""
    if bars.empty:
        return bars, earnings, chains

    detected_splits: list[tuple[str, date, int, float, float]] = []
    for ticker_val, grp in bars.groupby("ticker", sort=False):
        t_str = str(ticker_val)
        ordered = grp.sort_values("trade_date")
        dates_arr = list(ordered["trade_date"])
        opens_arr = ordered["open"].to_numpy(dtype=np.float64)
        closes_arr = ordered["close"].to_numpy(dtype=np.float64)

        for i in range(1, len(dates_arr)):
            open_ratio = closes_arr[i - 1] / opens_arr[i]
            close_ratio = closes_arr[i - 1] / closes_arr[i]
            matched_k: int | None = None
            best_err = float("inf")
            for k in _CANDIDATE_SPLIT_FACTORS:
                open_err = abs(open_ratio - k) / k
                close_err = abs(close_ratio - k) / k
                if open_err <= 0.10 and close_err <= 0.20 and open_err < best_err:
                    best_err = open_err
                    matched_k = k
            if matched_k is not None:
                detected_splits.append(
                    (
                        t_str,
                        cast(date, dates_arr[i]),
                        matched_k,
                        float(open_ratio),
                        float(close_ratio),
                    )
                )

    if not detected_splits:
        return bars, earnings, chains

    bars = bars.copy()
    earnings = earnings.copy()
    chains = chains.copy()

    for t_str, split_date, factor, open_ratio, close_ratio in detected_splits:
        rule = (
            f"Consecutive-bar overnight close/open={open_ratio:.4f} within +/-10% of "
            f"{factor}:1 split corroborated by close/close={close_ratio:.4f} within +/-20%"
        )
        details = (
            ("split_date", split_date.isoformat()),
            ("split_factor", str(factor)),
            ("open_ratio", f"{open_ratio:.6f}"),
            ("close_ratio", f"{close_ratio:.6f}"),
        )

        # daily_bars strictly < split_date
        b_mask = (bars["ticker"] == t_str) & (bars["trade_date"] < split_date)
        b_count = int(np.count_nonzero(b_mask.to_numpy()))
        if b_count > 0:
            for col in ("open", "high", "low", "close"):
                bars.loc[b_mask, col] = bars.loc[b_mask, col] / float(factor)
            bars.loc[b_mask, "volume"] = (bars.loc[b_mask, "volume"] * factor).astype(np.int64)
            b_dates = sorted(cast(list[date], list(bars.loc[b_mask, "trade_date"])))
            issues.append(
                AuditIssue(
                    code=AuditCode.UNADJUSTED_SPLIT,
                    table_name="daily_bars",
                    affected_rows=b_count,
                    detection_rule=rule,
                    deterministic_fix=(
                        f"Divided OHLC by {factor} and multiplied volume by {factor} "
                        f"for trade_date < {split_date.isoformat()}"
                    ),
                    ticker=t_str,
                    date_range=(b_dates[0], b_dates[-1]),
                    details=details,
                )
            )

        # earnings strictly < split_date
        e_mask = (earnings["ticker"] == t_str) & (earnings["report_date"] < split_date)
        e_count = int(np.count_nonzero(e_mask.to_numpy()))
        if e_count > 0:
            for col in ("eps_est", "eps_act"):
                earnings.loc[e_mask, col] = earnings.loc[e_mask, col] / float(factor)
            e_dates = sorted(cast(list[date], list(earnings.loc[e_mask, "report_date"])))
            issues.append(
                AuditIssue(
                    code=AuditCode.UNADJUSTED_SPLIT,
                    table_name="earnings",
                    affected_rows=e_count,
                    detection_rule=rule,
                    deterministic_fix=(
                        f"Divided eps_est and eps_act by {factor} "
                        f"for report_date < {split_date.isoformat()}"
                    ),
                    ticker=t_str,
                    date_range=(e_dates[0], e_dates[-1]),
                    details=details,
                )
            )

        # option_chains strictly < split_date
        c_mask = (chains["ticker"] == t_str) & (chains["quote_date"] < split_date)
        c_count = int(np.count_nonzero(c_mask.to_numpy()))
        if c_count > 0:
            for col in ("strike", "bid", "ask", "underlying_spot"):
                chains.loc[c_mask, col] = chains.loc[c_mask, col] / float(factor)
            chains.loc[c_mask, "volume"] = (chains.loc[c_mask, "volume"] * factor).astype(np.int64)
            chains.loc[c_mask, "open_interest"] = (
                chains.loc[c_mask, "open_interest"] * factor
            ).astype(np.int64)
            c_dates = sorted(cast(list[date], list(chains.loc[c_mask, "quote_date"])))
            issues.append(
                AuditIssue(
                    code=AuditCode.UNADJUSTED_SPLIT,
                    table_name="option_chains",
                    affected_rows=c_count,
                    detection_rule=rule,
                    deterministic_fix=(
                        f"Divided strike/bid/ask/underlying_spot by {factor} and multiplied "
                        f"volume/OI by {factor} for quote_date < {split_date.isoformat()}"
                    ),
                    ticker=t_str,
                    date_range=(c_dates[0], c_dates[-1]),
                    details=details,
                )
            )

    return bars, earnings, chains


def _step5_quarantine_crossed_quotes(
    chains: pd.DataFrame,
    issues: list[AuditIssue],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Step 5: Quarantine crossed or negative option quotes without swapping bid/ask."""
    if chains.empty:
        return chains, chains.iloc[0:0].copy()

    bid = chains["bid"].to_numpy(dtype=np.float64)
    ask = chains["ask"].to_numpy(dtype=np.float64)
    bad_mask = (~np.isfinite(bid)) | (~np.isfinite(ask)) | (bid < 0.0) | (ask < 0.0) | (bid > ask)

    if not bool(bad_mask.any()):
        return chains, chains.iloc[0:0].copy()

    quarantined = chains.loc[bad_mask].reset_index(drop=True)
    clean_chains = chains.loc[~bad_mask].reset_index(drop=True)

    for ticker_val, grp in quarantined.groupby("ticker", sort=False):
        t_str = str(ticker_val)
        q_dates = sorted(cast(list[date], list(grp["quote_date"])))
        issues.append(
            AuditIssue(
                code=AuditCode.CROSSED_QUOTE,
                table_name="option_chains",
                affected_rows=len(grp),
                detection_rule="Option quote has bid > ask, negative bid/ask, or non-finite quote",
                deterministic_fix=(
                    "Quarantined affected rows into quarantined_quotes without swapping"
                ),
                ticker=t_str,
                date_range=(q_dates[0], q_dates[-1]),
            )
        )
    return clean_chains, quarantined


def _local_strike_spacing(unique_strikes: list[float], spot: float) -> float:
    """Compute local strike spacing around ``spot`` from sorted unique strikes."""
    for s_lo, s_hi in zip(unique_strikes, unique_strikes[1:], strict=False):
        if s_lo <= spot <= s_hi:
            return s_hi - s_lo
    diffs = [
        s_hi - s_lo
        for s_lo, s_hi in zip(unique_strikes, unique_strikes[1:], strict=False)
        if s_hi > s_lo
    ]
    return min(diffs) if diffs else 0.0


def _step6_reconcile_spot_rounding(
    bars: pd.DataFrame,
    chains: pd.DataFrame,
    issues: list[AuditIssue],
) -> pd.DataFrame:
    """Step 6: Reconcile bounded pre-split rounding discrepancies; fail loud on large mismatches."""
    if chains.empty:
        return chains

    close_lookup: dict[tuple[str, date], float] = {
        (str(t), cast(date, d)): float(c)
        for t, d, c in zip(bars["ticker"], bars["trade_date"], bars["close"], strict=True)
    }

    updates: list[tuple[int, float]] = []
    reconciled_dates_by_ticker: dict[str, list[date]] = {}
    reconciled_counts_by_ticker: dict[str, int] = {}
    max_diff_by_ticker: dict[str, float] = {}

    group_cols = ["ticker", "quote_date", "expiration_date", "snapshot"]
    for key, grp in chains.groupby(group_cols, sort=False):
        t_str, q_date, _exp_date, _snap = cast(tuple[str, date, date, str], key)
        if (t_str, q_date) not in close_lookup:
            raise ValueError(
                f"Option chain quote_date {q_date} for ticker {t_str!r} has no matching "
                f"canonical daily_bars close"
            )
        canonical_close = close_lookup[(t_str, q_date)]
        unique_strikes = sorted(float(s) for s in grp["strike"].unique())
        if len(unique_strikes) >= 2:
            spacing = _local_strike_spacing(unique_strikes, canonical_close)
            upper_bound = max(0.05, 0.02 * canonical_close, 0.5 * spacing)
        else:
            upper_bound = max(0.05, 0.02 * canonical_close)

        for row_idx, spot_val in zip(grp.index, grp["underlying_spot"], strict=True):
            spot_f = float(spot_val)
            diff = abs(spot_f - canonical_close)
            if not math.isfinite(spot_f) or diff > upper_bound:
                raise ValueError(
                    f"Option chain underlying_spot mismatch exceeds tolerance for "
                    f"({t_str!r}, {q_date}): underlying_spot={spot_f!r}, "
                    f"canonical_close={canonical_close:.4f}, |diff|={diff:.4f} > "
                    f"upper_bound={upper_bound:.4f}"
                )
            if diff > _SPOT_EXACT_TOL:
                updates.append((int(row_idx), canonical_close))
                reconciled_counts_by_ticker[t_str] = reconciled_counts_by_ticker.get(t_str, 0) + 1
                reconciled_dates_by_ticker.setdefault(t_str, []).append(q_date)
                max_diff_by_ticker[t_str] = max(max_diff_by_ticker.get(t_str, 0.0), diff)

    if not updates:
        return chains

    chains = chains.copy()
    for row_idx, canonical_close in updates:
        chains.at[row_idx, "underlying_spot"] = canonical_close

    for t_str, count in reconciled_counts_by_ticker.items():
        q_dates = sorted(set(reconciled_dates_by_ticker[t_str]))
        issues.append(
            AuditIssue(
                code=AuditCode.PRESPLIT_ROUNDING_TIE,
                table_name="option_chains",
                affected_rows=count,
                detection_rule=(
                    "1e-6 < |underlying_spot - canonical_close| <= "
                    "max(0.05, 0.02*close, 0.5*local_strike_spacing)"
                ),
                deterministic_fix=(
                    "Reconciled option_chains.underlying_spot to canonical "
                    "post-adjustment daily_bars.close"
                ),
                ticker=t_str,
                date_range=(q_dates[0], q_dates[-1]),
                details=(("max_abs_diff_dollars", f"{max_diff_by_ticker[t_str]:.6f}"),),
            )
        )
    return chains


def load_and_audit_market(
    daily_bars: pd.DataFrame,
    earnings: pd.DataFrame,
    option_chains: pd.DataFrame,
) -> ForensicsResult:
    """Run the 6-step autonomous vendor-data forensics pipeline."""
    _validate_columns(daily_bars, DAILY_BARS_REQUIRED_COLS, "daily_bars")
    _validate_columns(earnings, EARNINGS_REQUIRED_COLS, "earnings")
    _validate_columns(option_chains, OPTION_CHAINS_REQUIRED_COLS, "option_chains")

    bars = _normalize_date_column(daily_bars, "trade_date")
    earns = _normalize_date_column(earnings, "report_date")
    chains = _normalize_date_column(option_chains, "quote_date")
    chains = _normalize_date_column(chains, "expiration_date")

    issues: list[AuditIssue] = []

    bars = _step1_deduplicate_bars(bars, issues)
    bars, earns, chains = _step2_unify_ticker_renames(bars, earns, chains, issues)
    missing_by_ticker = _step3_detect_missing_days(bars, issues)
    bars, earns, chains = _step4_adjust_unadjusted_splits(bars, earns, chains, issues)
    chains, quarantined = _step5_quarantine_crossed_quotes(chains, issues)
    chains = _step6_reconcile_spot_rounding(bars, chains, issues)

    return ForensicsResult(
        daily_bars=bars,
        earnings=earns,
        option_chains=chains,
        quarantined_quotes=quarantined,
        audit_issues=issues,
        missing_dates_by_ticker=missing_by_ticker,
    )


def load_and_audit_csv_dir(data_dir: Path) -> ForensicsResult:
    """Load canonical CSV files from ``data_dir`` and run the forensics pipeline."""
    bars_df = pd.read_csv(data_dir / "daily_bars.csv")
    earnings_df = pd.read_csv(data_dir / "earnings.csv")
    chains_df = pd.read_csv(data_dir / "option_chains.csv")

    if not bars_df.empty:
        bars_df["volume"] = bars_df["volume"].astype(np.int64)
        for col in ("open", "high", "low", "close", "iv30"):
            bars_df[col] = bars_df[col].astype(np.float64)

    if not earnings_df.empty:
        for col in ("eps_est", "eps_act", "rev_est_m", "rev_act_m", "guide_est_m", "guide_act_m"):
            earnings_df[col] = earnings_df[col].astype(np.float64)

    if not chains_df.empty:
        for col in ("strike", "bid", "ask", "iv", "underlying_spot"):
            chains_df[col] = chains_df[col].astype(np.float64)
        for col in ("dte_calendar", "volume", "open_interest"):
            chains_df[col] = chains_df[col].astype(np.int64)

    return load_and_audit_market(bars_df, earnings_df, chains_df)


def to_daily_bars(df: pd.DataFrame) -> tuple[DailyBar, ...]:
    """Convert a canonical ``daily_bars`` DataFrame into immutable ``DailyBar`` records."""
    _validate_columns(df, DAILY_BARS_REQUIRED_COLS, "daily_bars")
    records: list[DailyBar] = []
    for ticker, trade_d, o_px, h_px, l_px, c_px, vol, iv30_raw in zip(
        df["ticker"],
        df["trade_date"],
        df["open"],
        df["high"],
        df["low"],
        df["close"],
        df["volume"],
        df["iv30"],
        strict=True,
    ):
        iv30_val = None if bool(pd.isna(iv30_raw)) else float(iv30_raw)
        records.append(
            DailyBar(
                ticker=str(ticker),
                trade_date=_parse_iso_date(trade_d),
                open_per_share=float(o_px),
                high_per_share=float(h_px),
                low_per_share=float(l_px),
                close_per_share=float(c_px),
                volume_shares=int(vol),
                iv30_decimal=iv30_val,
            )
        )
    return tuple(records)


def to_earnings_reports(df: pd.DataFrame) -> tuple[EarningsReport, ...]:
    """Convert a canonical ``earnings`` DataFrame into immutable ``EarningsReport`` records."""
    _validate_columns(df, EARNINGS_REQUIRED_COLS, "earnings")
    records: list[EarningsReport] = []
    for (
        event_id,
        ticker,
        role,
        fq,
        rep_d,
        session,
        eps_est,
        eps_act,
        rev_est_raw,
        rev_act_raw,
        guide_est_raw,
        guide_act_raw,
    ) in zip(
        df["event_id"],
        df["ticker"],
        df["role"],
        df["fiscal_quarter"],
        df["report_date"],
        df["session"],
        df["eps_est"],
        df["eps_act"],
        df["rev_est_m"],
        df["rev_act_m"],
        df["guide_est_m"],
        df["guide_act_m"],
        strict=True,
    ):
        rev_est = None if bool(pd.isna(rev_est_raw)) else float(rev_est_raw)
        rev_act = None if bool(pd.isna(rev_act_raw)) else float(rev_act_raw)
        guide_est = None if bool(pd.isna(guide_est_raw)) else float(guide_est_raw)
        guide_act = None if bool(pd.isna(guide_act_raw)) else float(guide_act_raw)
        records.append(
            EarningsReport(
                event_id=str(event_id),
                ticker=str(ticker),
                role=cast(CompanyRole, str(role)),
                fiscal_quarter=str(fq),
                report_date=_parse_iso_date(rep_d),
                session=cast(ReportSession, str(session)),
                eps_estimate_per_share=float(eps_est),
                eps_actual_per_share=float(eps_act),
                revenue_estimate_millions=rev_est,
                revenue_actual_millions=rev_act,
                guidance_estimate_millions=guide_est,
                guidance_actual_millions=guide_act,
            )
        )
    return tuple(records)


def to_option_quotes(df: pd.DataFrame) -> tuple[OptionQuote, ...]:
    """Convert a canonical ``option_chains`` DataFrame into immutable ``OptionQuote`` records."""
    _validate_columns(df, OPTION_CHAINS_REQUIRED_COLS, "option_chains")
    records: list[OptionQuote] = []
    for (
        ticker,
        q_date,
        exp_date,
        snapshot,
        opt_type,
        strike,
        bid,
        ask,
        iv,
        spot,
        dte,
        vol,
        oi,
    ) in zip(
        df["ticker"],
        df["quote_date"],
        df["expiration_date"],
        df["snapshot"],
        df["option_type"],
        df["strike"],
        df["bid"],
        df["ask"],
        df["iv"],
        df["underlying_spot"],
        df["dte_calendar"],
        df["volume"],
        df["open_interest"],
        strict=True,
    ):
        records.append(
            OptionQuote(
                ticker=str(ticker),
                quote_date=_parse_iso_date(q_date),
                expiration_date=_parse_iso_date(exp_date),
                snapshot=cast(SnapshotKind, str(snapshot)),
                option_type=cast(OptionType, str(opt_type)),
                strike_per_share=float(strike),
                bid_per_share=float(bid),
                ask_per_share=float(ask),
                iv_decimal=float(iv),
                underlying_spot_per_share=float(spot),
                dte_calendar=int(dte),
                volume_contracts=int(vol),
                open_interest_contracts=int(oi),
            )
        )
    return tuple(records)
