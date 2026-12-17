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
    DAILY_BARS_COLUMNS,
    EARNINGS_COLUMNS,
    OPTION_CHAINS_COLUMNS,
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

DAILY_BARS_REQUIRED_COLS: tuple[str, ...] = DAILY_BARS_COLUMNS
EARNINGS_REQUIRED_COLS: tuple[str, ...] = EARNINGS_COLUMNS
OPTION_CHAINS_REQUIRED_COLS: tuple[str, ...] = OPTION_CHAINS_COLUMNS

MARKET_TABLE_DTYPES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "daily_bars": (("open", "high", "low", "close", "iv30"), ("volume",)),
    "earnings": (
        ("eps_est", "eps_act", "rev_est_m", "rev_act_m", "guide_est_m", "guide_act_m"), ()
    ),
    "option_chains": (
        ("strike", "bid", "ask", "iv", "underlying_spot"),
        ("dte_calendar", "volume", "open_interest"),
    ),
}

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
    out = df.copy()
    out[col] = [_parse_iso_date(v) for v in out[col]]
    return out


def _rows_equal(row_a: pd.Series, row_b: pd.Series) -> bool:
    for col in row_a.index:
        va, vb = row_a[col], row_b[col]
        if bool(pd.isna(va)) and bool(pd.isna(vb)):
            continue
        if isinstance(va, (float, np.floating)) and isinstance(vb, (float, np.floating)):
            if not math.isclose(float(va), float(vb), rel_tol=1e-12, abs_tol=1e-12):
                return False
        elif bool(va != vb):
            return False
    return True


def _emit_masked_issue(
    issues: list[AuditIssue],
    df: pd.DataFrame,
    mask: pd.Series,
    date_col: str,
    *,
    code: AuditCode,
    table_name: str,
    rule: str,
    fix: str,
    ticker: str,
    details: tuple[tuple[str, str], ...],
) -> int:
    count = int(np.count_nonzero(mask.to_numpy()))
    if count <= 0:
        return 0
    dates = sorted(cast(list[date], list(df.loc[mask, date_col])))
    issues.append(
        AuditIssue(code, table_name, count, rule, fix, ticker, (dates[0], dates[-1]), details)
    )
    return count


def _step1_deduplicate_bars(bars: pd.DataFrame, issues: list[AuditIssue]) -> pd.DataFrame:
    dup_mask = bars.duplicated(subset=["ticker", "trade_date"], keep=False)
    if not bool(dup_mask.any()):
        return bars

    dates_by_ticker: dict[str, list[date]] = {}
    removed_by_ticker: dict[str, int] = {}
    for key, group in bars.loc[dup_mask].groupby(["ticker", "trade_date"], sort=False):
        t_val, d_val = cast(tuple[str, date], key)
        first_row = group.iloc[0]
        if any(not _rows_equal(first_row, group.iloc[idx]) for idx in range(1, len(group))):
            raise ValueError(
                f"Conflicting non-identical duplicate daily_bars rows for ({t_val!r}, {d_val})"
            )
        removed_by_ticker[t_val] = removed_by_ticker.get(t_val, 0) + (len(group) - 1)
        dates_by_ticker.setdefault(t_val, []).append(d_val)

    cleaned = bars.loc[~bars.duplicated(subset=["ticker", "trade_date"], keep="first")].reset_index(
        drop=True
    )
    for t_val, count in removed_by_ticker.items():
        ds = sorted(dates_by_ticker[t_val])
        issues.append(
            AuditIssue(
                AuditCode.DUPLICATE_BAR, "daily_bars", count,
                "Exact duplicate (ticker, trade_date) key in daily_bars",
                "Deduplicated identical rows keeping first occurrence",
                t_val, (ds[0], ds[-1]), (("duplicate_dates", ",".join(d.isoformat() for d in ds)),),
            )
        )
    return cleaned


def _step2_unify_ticker_renames(
    bars: pd.DataFrame,
    earnings: pd.DataFrame,
    chains: pd.DataFrame,
    issues: list[AuditIssue],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if bars.empty:
        return bars, earnings, chains

    exchange_cal = sorted(set(bars["trade_date"]))
    if len(exchange_cal) < 2:
        return bars, earnings, chains

    cal_pos = {d: idx for idx, d in enumerate(exchange_cal)}
    global_min, global_max = exchange_cal[0], exchange_cal[-1]
    endpoints: dict[str, tuple[date, date, float, float]] = {}
    for ticker_val, grp in bars.groupby("ticker", sort=False):
        ordered = grp.sort_values("trade_date")
        endpoints[str(ticker_val)] = (
            cast(date, ordered["trade_date"].iloc[0]),
            cast(date, ordered["trade_date"].iloc[-1]),
            float(ordered["open"].iloc[0]),
            float(ordered["close"].iloc[-1]),
        )

    ended = [t for t, (_, max_d, _, _) in endpoints.items() if max_d < global_max]
    started = [t for t, (min_d, _, _, _) in endpoints.items() if min_d > global_min]
    if not ended or not started:
        return bars, earnings, chains

    matches_by_old: dict[str, list[str]] = {t: [] for t in ended}
    matches_by_new: dict[str, list[str]] = {t: [] for t in started}
    for old_t in ended:
        _, old_max, _, old_close = endpoints[old_t]
        for new_t in started:
            if old_t == new_t:
                continue
            new_min, _, new_open, _ = endpoints[new_t]
            if cal_pos[new_min] == cal_pos[old_max] + 1 and (
                _RENAME_CONTINUITY_MIN <= (old_close / new_open) <= _RENAME_CONTINUITY_MAX
            ):
                matches_by_old[old_t].append(new_t)
                matches_by_new[new_t].append(old_t)

    for old_t, c in matches_by_old.items():
        if len(c) > 1:
            raise ValueError(f"Ambiguous ticker rename: ended ticker {old_t!r} matches {c!r}")
    for new_t, c in matches_by_new.items():
        if len(c) > 1:
            raise ValueError(f"Ambiguous ticker rename: started ticker {new_t!r} matched by {c!r}")

    rename_pairs = [(old_t, c[0]) for old_t, c in matches_by_old.items() if len(c) == 1]
    if not rename_pairs:
        return bars, earnings, chains

    bars, earnings, chains = bars.copy(), earnings.copy(), chains.copy()
    for old_t, new_t in rename_pairs:
        _, old_max, _, old_close = endpoints[old_t]
        new_min, _, new_open, _ = endpoints[new_t]
        ratio = old_close / new_open
        rule = (
            f"Ended ticker {old_t!r} ({old_max.isoformat()}) adjacent to "
            f"{new_t!r} ({new_min.isoformat()}) close/open={ratio:.4f}"
        )
        fix = f"Unified ticker {old_t!r} -> {new_t!r} and event_id prefix {old_t}_ -> {new_t}_"
        details = (
            ("old_ticker", old_t), ("new_ticker", new_t),
            ("rename_date", new_min.isoformat()), ("continuity_ratio", f"{ratio:.6f}"),
        )
        for tbl_name, df, date_col, has_eid in (
            ("daily_bars", bars, "trade_date", False),
            ("earnings", earnings, "report_date", True),
            ("option_chains", chains, "quote_date", True),
        ):
            mask = cast(pd.Series, df["ticker"] == old_t)
            if _emit_masked_issue(
                issues, df, mask, date_col, code=AuditCode.TICKER_RENAME,
                table_name=tbl_name, rule=rule, fix=fix, ticker=new_t, details=details,
            ):
                df.loc[mask, "ticker"] = new_t
                if has_eid:
                    df.loc[mask, "event_id"] = [
                        f"{new_t}_{eid[len(old_t) + 1 :]}" if eid.startswith(f"{old_t}_") else eid
                        for eid in df.loc[mask, "event_id"].astype(str)
                    ]
    return bars, earnings, chains


def _step3_detect_missing_days(
    bars: pd.DataFrame, issues: list[AuditIssue]
) -> dict[str, tuple[date, ...]]:
    missing_by_ticker: dict[str, tuple[date, ...]] = {}
    if bars.empty:
        return missing_by_ticker
    union_cal = sorted(set(bars["trade_date"]))
    for ticker_val, grp in bars.groupby("ticker", sort=False):
        t_str, present = str(ticker_val), set(grp["trade_date"])
        t_min, t_max = min(present), max(present)
        missing = tuple(d for d in union_cal if t_min <= d <= t_max and d not in present)
        if missing:
            missing_by_ticker[t_str] = missing
            issues.append(
                AuditIssue(
                    AuditCode.MISSING_TRADING_DAY, "daily_bars", len(missing),
                    "Union calendar date missing within [ticker_min, ticker_max]",
                    "Preserved gap unfilled and recorded in missing_dates_by_ticker",
                    t_str, (missing[0], missing[-1]),
                    (("missing_dates", ",".join(d.isoformat() for d in missing)),),
                )
            )
    return missing_by_ticker


def _step4_adjust_unadjusted_splits(
    bars: pd.DataFrame,
    earnings: pd.DataFrame,
    chains: pd.DataFrame,
    issues: list[AuditIssue],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if bars.empty:
        return bars, earnings, chains

    detected: list[tuple[str, date, int, float, float]] = []
    for ticker_val, grp in bars.groupby("ticker", sort=False):
        ordered = grp.sort_values("trade_date")
        dates_arr = list(ordered["trade_date"])
        opens_arr = ordered["open"].to_numpy(dtype=np.float64)
        closes_arr = ordered["close"].to_numpy(dtype=np.float64)
        for i in range(1, len(dates_arr)):
            open_r, close_r = closes_arr[i - 1] / opens_arr[i], closes_arr[i - 1] / closes_arr[i]
            matched_k, best_err = None, float("inf")
            for k in _CANDIDATE_SPLIT_FACTORS:
                open_err, close_err = abs(open_r - k) / k, abs(close_r - k) / k
                if open_err <= 0.10 and close_err <= 0.20 and open_err < best_err:
                    best_err, matched_k = open_err, k
            if matched_k is not None:
                d_s = cast(date, dates_arr[i])
                detected.append((str(ticker_val), d_s, matched_k, float(open_r), float(close_r)))

    if not detected:
        return bars, earnings, chains
    bars, earnings, chains = bars.copy(), earnings.copy(), chains.copy()
    for t_str, split_date, factor, open_r, close_r in detected:
        iso = split_date.isoformat()
        rule = f"Close/open={open_r:.4f} ~ {factor}:1 split (close/close={close_r:.4f})"
        details = (
            ("split_date", iso), ("split_factor", str(factor)),
            ("open_ratio", f"{open_r:.6f}"), ("close_ratio", f"{close_r:.6f}"),
        )
        specs = (
            ("daily_bars", bars, "trade_date", ("open", "high", "low", "close"), ("volume",),
             f"Divided OHLC by {factor}, scaled volume by {factor} < {iso}"),
            ("earnings", earnings, "report_date", ("eps_est", "eps_act"), (),
             f"Divided eps_est/eps_act by {factor} < {iso}"),
            ("option_chains", chains, "quote_date", ("strike", "bid", "ask", "underlying_spot"),
             ("volume", "open_interest"),
             f"Divided prices/strikes by {factor}, scaled vol/OI < {iso}"),
        )
        for tbl_name, df, date_col, px_cols, qty_cols, fix_msg in specs:
            mask = cast(pd.Series, (df["ticker"] == t_str) & (df[date_col] < split_date))
            if _emit_masked_issue(
                issues, df, mask, date_col, code=AuditCode.UNADJUSTED_SPLIT,
                table_name=tbl_name, rule=rule, fix=fix_msg, ticker=t_str, details=details,
            ):
                for col in px_cols:
                    df.loc[mask, col] = df.loc[mask, col] / float(factor)
                for col in qty_cols:
                    df.loc[mask, col] = (df.loc[mask, col] * factor).astype(np.int64)
    return bars, earnings, chains


def _step5_quarantine_crossed_quotes(
    chains: pd.DataFrame, issues: list[AuditIssue]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if chains.empty:
        return chains, chains.iloc[0:0].copy()
    bid, ask = chains["bid"].to_numpy(dtype=np.float64), chains["ask"].to_numpy(dtype=np.float64)
    bad_mask = (~np.isfinite(bid)) | (~np.isfinite(ask)) | (bid < 0.0) | (ask < 0.0) | (bid > ask)
    if not bool(bad_mask.any()):
        return chains, chains.iloc[0:0].copy()

    quarantined = chains.loc[bad_mask].reset_index(drop=True)
    for ticker_val, grp in quarantined.groupby("ticker", sort=False):
        q_dates = sorted(cast(list[date], list(grp["quote_date"])))
        issues.append(
            AuditIssue(
                AuditCode.CROSSED_QUOTE, "option_chains", len(grp),
                "Option quote has bid > ask, negative bid/ask, or non-finite quote",
                "Quarantined affected rows without swapping bid/ask",
                str(ticker_val), (q_dates[0], q_dates[-1]),
            )
        )
    return chains.loc[~bad_mask].reset_index(drop=True), quarantined


def _local_strike_spacing(unique_strikes: list[float], spot: float) -> float:
    for s_lo, s_hi in zip(unique_strikes, unique_strikes[1:], strict=False):
        if s_lo <= spot <= s_hi:
            return s_hi - s_lo
    diffs = [b - a for a, b in zip(unique_strikes, unique_strikes[1:], strict=False) if b > a]
    return min(diffs) if diffs else 0.0


def _step6_reconcile_spot_rounding(
    bars: pd.DataFrame, chains: pd.DataFrame, issues: list[AuditIssue]
) -> pd.DataFrame:
    if chains.empty:
        return chains
    close_lookup = {
        (str(t), cast(date, d)): float(c)
        for t, d, c in zip(bars["ticker"], bars["trade_date"], bars["close"], strict=True)
    }
    updates: list[tuple[int, float]] = []
    dates_by_ticker: dict[str, list[date]] = {}
    counts_by_ticker: dict[str, int] = {}
    max_diff_by_ticker: dict[str, float] = {}

    for key, grp in chains.groupby(
        ["ticker", "quote_date", "expiration_date", "snapshot"], sort=False
    ):
        t_str, q_date, _, _ = cast(tuple[str, date, date, str], key)
        if (t_str, q_date) not in close_lookup:
            raise ValueError(
                f"Option chain quote_date {q_date} for {t_str!r} has no canonical daily_bars close"
            )
        canonical_close = close_lookup[(t_str, q_date)]
        unique_strikes = sorted(float(s) for s in grp["strike"].unique())
        spacing = (
            _local_strike_spacing(unique_strikes, canonical_close)
            if len(unique_strikes) >= 2
            else 0.0
        )
        upper_bound = max(0.05, 0.02 * canonical_close, 0.5 * spacing)

        for row_idx, spot_val in zip(grp.index, grp["underlying_spot"], strict=True):
            spot_f = float(spot_val)
            diff = abs(spot_f - canonical_close)
            if not math.isfinite(spot_f) or diff > upper_bound:
                raise ValueError(
                    f"Option chain underlying_spot mismatch exceeds tolerance for "
                    f"({t_str!r}, {q_date}): spot={spot_f!r}, close={canonical_close:.4f}, "
                    f"|diff|={diff:.4f} > {upper_bound:.4f}"
                )
            if diff > _SPOT_EXACT_TOL:
                updates.append((int(row_idx), canonical_close))
                counts_by_ticker[t_str] = counts_by_ticker.get(t_str, 0) + 1
                dates_by_ticker.setdefault(t_str, []).append(q_date)
                max_diff_by_ticker[t_str] = max(max_diff_by_ticker.get(t_str, 0.0), diff)

    if not updates:
        return chains
    out = chains.copy()
    for row_idx, canonical_close in updates:
        out.at[row_idx, "underlying_spot"] = canonical_close
    for t_str, count in counts_by_ticker.items():
        q_dates = sorted(set(dates_by_ticker[t_str]))
        issues.append(
            AuditIssue(
                AuditCode.PRESPLIT_ROUNDING_TIE, "option_chains", count,
                "1e-6 < |spot - close| <= max(0.05, 0.02*close, 0.5*strike_spacing)",
                "Reconciled option_chains.underlying_spot to canonical daily_bars.close",
                t_str, (q_dates[0], q_dates[-1]),
                (("max_abs_diff_dollars", f"{max_diff_by_ticker[t_str]:.6f}"),),
            )
        )
    return out


def load_and_audit_market(
    daily_bars: pd.DataFrame, earnings: pd.DataFrame, option_chains: pd.DataFrame
) -> ForensicsResult:
    """Run the 6-step autonomous vendor-data forensics pipeline."""
    _validate_columns(daily_bars, DAILY_BARS_REQUIRED_COLS, "daily_bars")
    _validate_columns(earnings, EARNINGS_REQUIRED_COLS, "earnings")
    _validate_columns(option_chains, OPTION_CHAINS_REQUIRED_COLS, "option_chains")

    bars = _normalize_date_column(daily_bars, "trade_date")
    earns = _normalize_date_column(earnings, "report_date")
    chains = _normalize_date_column(
        _normalize_date_column(option_chains, "quote_date"), "expiration_date"
    )
    issues: list[AuditIssue] = []
    bars = _step1_deduplicate_bars(bars, issues)
    bars, earns, chains = _step2_unify_ticker_renames(bars, earns, chains, issues)
    missing_by_ticker = _step3_detect_missing_days(bars, issues)
    bars, earns, chains = _step4_adjust_unadjusted_splits(bars, earns, chains, issues)
    chains, quarantined = _step5_quarantine_crossed_quotes(chains, issues)
    chains = _step6_reconcile_spot_rounding(bars, chains, issues)
    return ForensicsResult(bars, earns, chains, quarantined, issues, missing_by_ticker)


def cast_market_df(df: pd.DataFrame, table_name: str, *, skip_empty: bool = False) -> pd.DataFrame:
    """Cast numeric columns of a canonical market DataFrame to float64 / int64 in place."""
    if skip_empty and df.empty:
        return df
    float_cols, int_cols = MARKET_TABLE_DTYPES[table_name]
    for col in float_cols:
        df[col] = df[col].astype(np.float64)
    for col in int_cols:
        df[col] = df[col].astype(np.int64)
    return df


def load_and_audit_csv_dir(data_dir: Path) -> ForensicsResult:
    """Load canonical CSV files from ``data_dir`` and run the forensics pipeline."""
    bars_df = cast_market_df(
        pd.read_csv(data_dir / "daily_bars.csv"), "daily_bars", skip_empty=True
    )
    earns_df = cast_market_df(pd.read_csv(data_dir / "earnings.csv"), "earnings", skip_empty=True)
    chains_df = cast_market_df(
        pd.read_csv(data_dir / "option_chains.csv"), "option_chains", skip_empty=True
    )
    return load_and_audit_market(bars_df, earns_df, chains_df)


def _opt_float(val: object) -> float | None:
    return None if bool(pd.isna(val)) else float(val)  # type: ignore[arg-type]


def to_daily_bars(df: pd.DataFrame) -> tuple[DailyBar, ...]:
    """Convert a canonical ``daily_bars`` DataFrame into immutable ``DailyBar`` records."""
    _validate_columns(df, DAILY_BARS_REQUIRED_COLS, "daily_bars")
    return tuple(
        DailyBar(
            str(t), _parse_iso_date(td), float(o), float(h), float(lo), float(c),
            int(v), _opt_float(iv30),
        )
        for t, td, o, h, lo, c, v, iv30 in zip(*(df[c] for c in DAILY_BARS_COLUMNS), strict=True)
    )


def to_earnings_reports(df: pd.DataFrame) -> tuple[EarningsReport, ...]:
    """Convert a canonical ``earnings`` DataFrame into immutable ``EarningsReport`` records."""
    _validate_columns(df, EARNINGS_REQUIRED_COLS, "earnings")
    return tuple(
        EarningsReport(
            str(eid), str(t), cast(CompanyRole, str(role)), str(fq), _parse_iso_date(rd),
            cast(ReportSession, str(sess)), float(ee), float(ea),
            _opt_float(re_), _opt_float(ra), _opt_float(ge), _opt_float(ga),
        )
        for eid, t, role, fq, rd, sess, ee, ea, re_, ra, ge, ga in zip(
            *(df[c] for c in EARNINGS_COLUMNS), strict=True
        )
    )


def to_option_quotes(df: pd.DataFrame) -> tuple[OptionQuote, ...]:
    """Convert a canonical ``option_chains`` DataFrame into immutable ``OptionQuote`` records."""
    _validate_columns(df, OPTION_CHAINS_REQUIRED_COLS, "option_chains")
    return tuple(
        OptionQuote(
            str(t), _parse_iso_date(qd), _parse_iso_date(ed), cast(SnapshotKind, str(snap)),
            cast(OptionType, str(ot)), float(k), float(bid), float(ask), float(iv),
            float(spot), int(dte), int(vol), int(oi),
        )
        for t, qd, ed, snap, ot, k, bid, ask, iv, spot, dte, vol, oi in zip(
            *(df[c] for c in OPTION_CHAINS_COLUMNS[1:]), strict=True
        )
    )
