"""Real public semiconductors dataset loader, offline fixture, and dual-layer evaluation.

Zero imports from ``src.sim`` or ``research``. Default loading and all evaluation
functions operate 100% offline from ``src/data/fixtures/public_semis.json``.
Network calls occur ONLY when explicitly running ``--refresh`` via CLI.

Dual-layer separation:
- Layer A (``evaluate_public_semis_equity_readthrough``): Real equity close-to-close
  earnings returns and real Yahoo Finance EPS consensus/actual surprises (no
  fabricated revenue/guidance consensus).
- Layer B (``build_public_semis_modeled_dataset``, ``evaluate_public_semis_options_overlay``):
  Explicitly labeled ``modeled_bs_reconstructed_not_opra`` options overlay using
  strictly point-in-time variance decomposition and Black-Scholes quotes with
  2.5% proportional half-spreads.
"""

from __future__ import annotations

import argparse
import bisect
import http.cookiejar
import json
import math
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast
from zoneinfo import ZoneInfo

import numpy as np
from scipy import stats

from src.models.ensemble import build_event_context
from src.models.nig_peer import NIGPrior, fit_nig_posterior, predict_nig_mixture
from src.models.vol_stretch import compute_trailing_rv20
from src.pricing.black_scholes import bs_price
from src.risk import audit_structure_risk, compute_realized_pnl
from src.schemas import (
    CVMode,
    DailyBar,
    EarningsReport,
    HistoricalEventRecord,
    OptionQuote,
    OptionType,
    ReportSession,
    TradeDecision,
    is_announcement_public,
)
from src.strategy.continuous_vol_ramp import ContinuousVolRamp
from src.strategy.kelly_optimizer import KellyConfig, KellyStructureOptimizer

NY_TZ = ZoneInfo("America/New_York")

PUBLIC_SEMIS_TICKERS: tuple[str, ...] = ("TSM", "AVGO", "NVDA", "AMD")
PEER_LEADER_TICKERS: tuple[str, ...] = ("TSM", "AVGO")
TARGET_TICKERS: tuple[str, ...] = ("NVDA", "AMD")

DATE_WINDOW_START: date = date(2019, 10, 1)
DATE_WINDOW_END: date = date(2025, 7, 1)
WAVE_WINDOW_START: str = "2020Q1"
WAVE_WINDOW_END: str = "2025Q2"

DEFAULT_FIXTURE_PATH: Path = Path(__file__).resolve().parent / "fixtures" / "public_semis.json"

_YAHOO_CHART_ENDPOINT = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=10y&interval=1d"
_YAHOO_EARNINGS_ENDPOINT = "https://query1.finance.yahoo.com/v1/finance/visualization"
_YAHOO_USER_AGENT = "Mozilla/5.0"

_PRIOR_EVENT_VOL_NU0: float = 4.0
_PRIOR_EVENT_VOL_S0: float = 0.075
_MODELED_REL_HALF_SPREAD: float = 0.025
_MODELED_MIN_ASK_DOLLARS: float = 0.02
_DEFAULT_RISK_FREE_RATE: float = 0.045
_DEFAULT_NIG_PRIOR: NIGPrior = NIGPrior()

OverlayKind = Literal["modeled_bs_reconstructed_not_opra"]
OVERLAY_KIND_LABEL: OverlayKind = "modeled_bs_reconstructed_not_opra"


@dataclass(frozen=True, slots=True)
class PublicSemisFixture:
    """Loaded offline public semiconductors fixture with provenance metadata."""

    metadata: dict[str, Any]
    daily_bars_by_ticker: dict[str, tuple[DailyBar, ...]]
    earnings: tuple[EarningsReport, ...]


@dataclass(frozen=True, slots=True)
class ModeledSemisDataset:
    """Point-in-time BS-reconstructed options dataset for a single target ticker."""

    overlay_kind: OverlayKind
    target_ticker: str
    vrp_multiplier: float
    daily_bars: tuple[DailyBar, ...]
    earnings: tuple[EarningsReport, ...]
    option_chains: tuple[OptionQuote, ...]
    target_event_ids: tuple[str, ...]
    skipped_events: tuple[tuple[str, str], ...]


# ---------------------------------------------------------------------------
# Reporting-wave bucketing & calendar utilities
# ---------------------------------------------------------------------------


def map_reporting_wave(ticker: str, report_date: date) -> str:
    """Map ``(ticker, report_date)`` to a collision-free reporting wave ``YYYYQ#``.

    Shifts ``AVGO`` by ``+10`` calendar days before bucketing so late-month
    releases (e.g., ``2022-05-26`` -> ``2022Q3``, ``2023-08-31`` -> ``2023Q4``,
    ``2019-12-12`` -> ``2020Q1``) never collide with the prior wave.
    """
    eff_date = report_date + timedelta(days=10) if ticker == "AVGO" else report_date
    if eff_date.month == 12:
        return f"{eff_date.year + 1}Q1"
    quarter = (eff_date.month % 12) // 3 + 1
    return f"{eff_date.year}Q{quarter}"


def _parse_wave_key(wave: str) -> tuple[int, int]:
    year_str, q_str = wave.split("Q")
    return int(year_str), int(q_str)


def _is_wave_in_window(
    wave: str,
    start_wave: str = WAVE_WINDOW_START,
    end_wave: str = WAVE_WINDOW_END,
) -> bool:
    return _parse_wave_key(start_wave) <= _parse_wave_key(wave) <= _parse_wave_key(end_wave)


def _strike_step(spot: float) -> float:
    if spot >= 200.0:
        return 5.0
    if spot >= 50.0:
        return 2.5
    if spot >= 20.0:
        return 1.0
    return 0.5


def _nearest_friday_on_or_after(d: date) -> date:
    return d + timedelta(days=(4 - d.weekday()) % 7)


# ---------------------------------------------------------------------------
# Yahoo Finance acquisition (--refresh CLI only)
# ---------------------------------------------------------------------------


def _build_yahoo_opener() -> tuple[urllib.request.OpenerDirector, str]:
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    opener.addheaders = [
        ("User-Agent", _YAHOO_USER_AGENT),
        ("Accept", "application/json,text/plain,*/*"),
    ]

    # Seed Yahoo consent/session cookies (fc.yahoo.com typically returns 404 with Set-Cookie).
    try:
        with opener.open("https://fc.yahoo.com", timeout=20):
            pass
    except urllib.error.HTTPError:
        pass

    with opener.open("https://query1.finance.yahoo.com/v1/test/getcrumb", timeout=20) as resp:
        crumb = resp.read().decode("utf-8").strip()
    if not crumb:
        raise RuntimeError("Failed to obtain Yahoo Finance crumb")
    return opener, crumb


def _fetch_yahoo_daily_bars(
    opener: urllib.request.OpenerDirector,
    ticker: str,
) -> list[dict[str, Any]]:
    url = _YAHOO_CHART_ENDPOINT.format(ticker=urllib.parse.quote(ticker))
    with opener.open(url, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    chart = payload.get("chart", {})
    if chart.get("error"):
        raise RuntimeError(f"Yahoo chart error for {ticker}: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise RuntimeError(f"Empty Yahoo chart result for {ticker}")

    res0 = results[0]
    timestamps = res0.get("timestamp") or []
    quote = (res0.get("indicators", {}).get("quote") or [{}])[0]
    opens = quote.get("open") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    volumes = quote.get("volume") or []

    by_date: dict[date, dict[str, Any]] = {}
    for ts, o_raw, h_raw, l_raw, c_raw, v_raw in zip(
        timestamps, opens, highs, lows, closes, volumes, strict=True
    ):
        if any(x is None for x in (ts, o_raw, h_raw, l_raw, c_raw, v_raw)):
            continue
        trade_d = datetime.fromtimestamp(int(ts), tz=UTC).astimezone(NY_TZ).date()
        if not (DATE_WINDOW_START <= trade_d <= DATE_WINDOW_END):
            continue

        o_val = float(o_raw)
        h_val = float(h_raw)
        l_val = float(l_raw)
        c_val = float(c_raw)
        v_val = int(v_raw)

        if not all(math.isfinite(x) and x > 0.0 for x in (o_val, h_val, l_val, c_val)):
            raise ValueError(f"Non-positive/non-finite OHLC for {ticker} on {trade_d}")
        if v_val < 0:
            raise ValueError(f"Negative volume for {ticker} on {trade_d}: {v_val}")

        # Validate OHLC envelope (Yahoo occasionally has 1e-6 float jitter on adjusted quotes).
        min_oc = min(o_val, c_val)
        max_oc = max(o_val, c_val)
        if l_val > min_oc + 1e-4 or max_oc > h_val + 1e-4:
            raise ValueError(
                f"Invalid OHLC envelope for {ticker} on {trade_d}: "
                f"O={o_val}, H={h_val}, L={l_val}, C={c_val}"
            )
        l_clean = min(l_val, min_oc)
        h_clean = max(h_val, max_oc)

        by_date[trade_d] = {
            "trade_date": trade_d.isoformat(),
            "open": round(o_val, 6),
            "high": round(h_clean, 6),
            "low": round(l_clean, 6),
            "close": round(c_val, 6),
            "volume": v_val,
        }

    return [by_date[d] for d in sorted(by_date)]


def _fetch_yahoo_earnings(
    opener: urllib.request.OpenerDirector,
    crumb: str,
    ticker: str,
) -> tuple[list[dict[str, Any]], int]:
    url = f"{_YAHOO_EARNINGS_ENDPOINT}?crumb={urllib.parse.quote(crumb)}&lang=en-US&region=US"
    body = json.dumps(
        {
            "entityIdType": "earnings",
            "includeFields": [
                "ticker",
                "companyshortname",
                "startdatetime",
                "startdatetimetype",
                "epsestimate",
                "epsactual",
                "epssurprisepct",
            ],
            "offset": 0,
            "query": {
                "operator": "and",
                "operands": [{"operator": "eq", "operands": ["ticker", ticker]}],
            },
            "size": 40,
            "sortField": "startdatetime",
            "sortType": "DESC",
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    finance = payload.get("finance", {})
    if finance.get("error"):
        raise RuntimeError(f"Yahoo visualization error for {ticker}: {finance['error']}")

    docs = finance.get("result", [{}])[0].get("documents", [])
    if not docs:
        raise RuntimeError(f"No earnings documents returned for {ticker}")

    doc0 = docs[0]
    columns = [col["id"] for col in doc0.get("columns", [])]
    rows = doc0.get("rows", [])

    records: list[dict[str, Any]] = []
    dropped_missing_eps = 0

    for row in rows:
        item = dict(zip(columns, row, strict=True))
        eps_est = item.get("epsestimate")
        eps_act = item.get("epsactual")
        start_dt_raw = item.get("startdatetime")
        if eps_est is None or eps_act is None or start_dt_raw is None:
            dropped_missing_eps += 1
            continue

        eps_est_f = float(eps_est)
        eps_act_f = float(eps_act)
        if not (math.isfinite(eps_est_f) and math.isfinite(eps_act_f)):
            dropped_missing_eps += 1
            continue

        dt_utc = datetime.fromisoformat(str(start_dt_raw).replace("Z", "+00:00"))
        dt_ny = dt_utc.astimezone(NY_TZ)
        rep_date = dt_ny.date()
        session: ReportSession = "BMO" if dt_ny.hour < 12 else "AMC"
        wave = map_reporting_wave(ticker, rep_date)

        if not _is_wave_in_window(wave):
            continue

        role = "peer_primary" if ticker in PEER_LEADER_TICKERS else "target"
        records.append(
            {
                "event_id": f"{ticker}_{wave}",
                "ticker": ticker,
                "role": role,
                "fiscal_quarter": wave,
                "report_date": rep_date.isoformat(),
                "session": session,
                "startdatetime_utc": str(start_dt_raw),
                "startdatetime_et": dt_ny.isoformat(),
                "eps_estimate_per_share": round(eps_est_f, 6),
                "eps_actual_per_share": round(eps_act_f, 6),
            }
        )

    records.sort(key=lambda r: (_parse_wave_key(r["fiscal_quarter"]), r["report_date"]))
    return records, dropped_missing_eps


def refresh_public_semis_fixture(out_path: Path = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    """Fetch public semiconductors data from Yahoo Finance and freeze to JSON."""
    opener, crumb = _build_yahoo_opener()

    daily_bars_out: dict[str, list[dict[str, Any]]] = {}
    earnings_out: list[dict[str, Any]] = []
    dropped_by_ticker: dict[str, int] = {}

    for ticker in PUBLIC_SEMIS_TICKERS:
        bars = _fetch_yahoo_daily_bars(opener, ticker)
        daily_bars_out[ticker] = bars
        earns, dropped = _fetch_yahoo_earnings(opener, crumb, ticker)
        dropped_by_ticker[ticker] = dropped
        earnings_out.extend(earns)

    # Assert strict (ticker, fiscal_quarter) uniqueness across all 4 tickers.
    seen_keys: set[tuple[str, str]] = set()
    for rec in earnings_out:
        key = (str(rec["ticker"]), str(rec["fiscal_quarter"]))
        if key in seen_keys:
            raise ValueError(f"Duplicate (ticker, fiscal_quarter) collision detected: {key}")
        seen_keys.add(key)

    # Verify every target (NVDA, AMD) report_date exists in its daily_bars trading calendar.
    bar_dates_by_ticker = {
        t: {row["trade_date"] for row in rows} for t, rows in daily_bars_out.items()
    }
    for rec in earnings_out:
        t = str(rec["ticker"])
        if t in TARGET_TICKERS and rec["report_date"] not in bar_dates_by_ticker[t]:
            raise ValueError(
                f"Target {t} report_date {rec['report_date']} ({rec['fiscal_quarter']}) "
                f"not found in daily_bars trading calendar"
            )

    earnings_out.sort(key=lambda r: (_parse_wave_key(r["fiscal_quarter"]), r["ticker"]))

    fixture_payload: dict[str, Any] = {
        "metadata": {
            "source": "Yahoo Finance public endpoints (chart v8 + visualization v1 earnings)",
            "chart_endpoint": _YAHOO_CHART_ENDPOINT,
            "earnings_endpoint": _YAHOO_EARNINGS_ENDPOINT,
            "fetched_utc": datetime.now(tz=UTC).isoformat(),
            "tickers": list(PUBLIC_SEMIS_TICKERS),
            "peer_leader_tickers": list(PEER_LEADER_TICKERS),
            "target_tickers": list(TARGET_TICKERS),
            "date_window": [DATE_WINDOW_START.isoformat(), DATE_WINDOW_END.isoformat()],
            "wave_window": [WAVE_WINDOW_START, WAVE_WINDOW_END],
            "dropped_missing_eps_rows_by_ticker": dropped_by_ticker,
            "eps_split_basis_note": (
                "Yahoo Finance visualization v1 epsestimate/epsactual are as-reported on "
                "a consistent share basis within each release (not retroactively "
                "split-adjusted across subsequent splits); surprises are scale-invariant ratios."
            ),
            "guidance_available": False,
            "revenue_consensus_available": False,
        },
        "daily_bars": daily_bars_out,
        "earnings": earnings_out,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(fixture_payload, indent=2) + "\n", encoding="utf-8")
    return fixture_payload


# ---------------------------------------------------------------------------
# Offline fixture loading
# ---------------------------------------------------------------------------


def load_public_semis_fixture(fixture_path: Path = DEFAULT_FIXTURE_PATH) -> PublicSemisFixture:
    """Load the frozen offline public semiconductors fixture (zero network calls)."""
    raw = json.loads(fixture_path.read_text(encoding="utf-8"))
    metadata = dict(raw["metadata"])

    daily_bars_by_ticker: dict[str, tuple[DailyBar, ...]] = {}
    for ticker, rows in raw["daily_bars"].items():
        bars = tuple(
            DailyBar(
                ticker=str(ticker),
                trade_date=date.fromisoformat(row["trade_date"]),
                open_per_share=float(row["open"]),
                high_per_share=float(row["high"]),
                low_per_share=float(row["low"]),
                close_per_share=float(row["close"]),
                volume_shares=int(row["volume"]),
                iv30_decimal=None,
            )
            for row in rows
        )
        daily_bars_by_ticker[str(ticker)] = bars

    seen_keys: set[tuple[str, str]] = set()
    earnings_list: list[EarningsReport] = []
    for row in raw["earnings"]:
        t = str(row["ticker"])
        fq = str(row["fiscal_quarter"])
        if (t, fq) in seen_keys:
            raise ValueError(f"Duplicate (ticker, fiscal_quarter) in fixture: {(t, fq)}")
        seen_keys.add((t, fq))
        earnings_list.append(
            EarningsReport(
                event_id=str(row["event_id"]),
                ticker=t,
                role=cast(Any, str(row["role"])),
                fiscal_quarter=fq,
                report_date=date.fromisoformat(row["report_date"]),
                session=cast(ReportSession, str(row["session"])),
                eps_estimate_per_share=float(row["eps_estimate_per_share"]),
                eps_actual_per_share=float(row["eps_actual_per_share"]),
                revenue_estimate_millions=None,
                revenue_actual_millions=None,
                guidance_estimate_millions=None,
                guidance_actual_millions=None,
            )
        )

    return PublicSemisFixture(
        metadata=metadata,
        daily_bars_by_ticker=daily_bars_by_ticker,
        earnings=tuple(earnings_list),
    )


# ---------------------------------------------------------------------------
# Event calendar resolution helpers
# ---------------------------------------------------------------------------


def _resolve_target_entry_exit_dates(
    report: EarningsReport,
    sorted_dates: list[date],
    bars_by_date: dict[date, DailyBar],
) -> tuple[date, date]:
    if report.session == "AMC":
        if report.report_date not in bars_by_date:
            raise ValueError(
                f"AMC report {report.event_id!r} missing daily bar on {report.report_date}"
            )
        entry_date = report.report_date
        idx = bisect.bisect_right(sorted_dates, entry_date)
        if idx >= len(sorted_dates):
            raise ValueError(
                f"AMC report {report.event_id!r} has no trading day after {entry_date}"
            )
        exit_date = sorted_dates[idx]
        return entry_date, exit_date

    # BMO: entry is previous trading day, exit is report_date
    if report.report_date not in bars_by_date:
        raise ValueError(
            f"BMO report {report.event_id!r} missing daily bar on {report.report_date}"
        )
    idx_prev = bisect.bisect_left(sorted_dates, report.report_date) - 1
    if idx_prev < 0:
        raise ValueError(
            f"BMO report {report.event_id!r} has no trading day before {report.report_date}"
        )
    return sorted_dates[idx_prev], report.report_date


def _build_target_history_records(
    fixture: PublicSemisFixture,
    target_ticker: str,
    peer_tickers: Sequence[str] = PEER_LEADER_TICKERS,
) -> tuple[list[tuple[EarningsReport, HistoricalEventRecord]], dict[date, DailyBar], list[date]]:
    bars = fixture.daily_bars_by_ticker[target_ticker]
    bars_by_date = {b.trade_date: b for b in bars}
    sorted_dates = sorted(bars_by_date)
    peer_set = set(peer_tickers)

    target_reports = sorted(
        (r for r in fixture.earnings if r.ticker == target_ticker),
        key=lambda r: (r.report_date, r.event_id),
    )
    peer_pool = [
        EarningsReport(
            event_id=r.event_id,
            ticker=r.ticker,
            role="peer_primary",
            fiscal_quarter=r.fiscal_quarter,
            report_date=r.report_date,
            session=r.session,
            eps_estimate_per_share=r.eps_estimate_per_share,
            eps_actual_per_share=r.eps_actual_per_share,
            revenue_estimate_millions=None,
            revenue_actual_millions=None,
            guidance_estimate_millions=None,
            guidance_actual_millions=None,
        )
        for r in fixture.earnings
        if r.ticker in peer_set and r.ticker != target_ticker
    ]

    paired: list[tuple[EarningsReport, HistoricalEventRecord]] = []
    for rep in target_reports:
        entry_d, exit_d = _resolve_target_entry_exit_dates(rep, sorted_dates, bars_by_date)
        causal_peers = tuple(
            p
            for p in peer_pool
            if p.fiscal_quarter == rep.fiscal_quarter
            and is_announcement_public(p.report_date, p.session, entry_d)
        )
        hist = HistoricalEventRecord(
            event_id=rep.event_id,
            ticker=target_ticker,
            fiscal_quarter=rep.fiscal_quarter,
            entry_date=entry_d,
            exit_date=exit_d,
            entry_spot_per_share=bars_by_date[entry_d].close_per_share,
            exit_spot_per_share=bars_by_date[exit_d].close_per_share,
            peer_reports=causal_peers,
            entry_implied_move_decimal=None,
        )
        paired.append((rep, hist))

    return paired, bars_by_date, sorted_dates


# ---------------------------------------------------------------------------
# Layer A: Real Equity Peer Read-Through
# ---------------------------------------------------------------------------


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    val = float(np.corrcoef(x, y)[0, 1])
    return val if math.isfinite(val) else 0.0


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    res = stats.spearmanr(x, y)
    val = float(res.statistic)  # type: ignore[union-attr]
    return val if math.isfinite(val) else 0.0


def _score_equity_readthrough_records(
    records: Sequence[HistoricalEventRecord],
    *,
    cv_mode: CVMode,
    prior: NIGPrior,
) -> tuple[list[dict[str, Any]], float, float, float, float, int]:
    rows: list[dict[str, Any]] = []
    scored_preds: list[float] = []
    scored_rets: list[float] = []
    hit_flags: list[float] = []
    signed_rets: list[float] = []

    for rec in records:
        if cv_mode == "pit":
            train = [obs for obs in records if obs.exit_date <= rec.entry_date]
        elif cv_mode == "loo":
            train = [obs for obs in records if obs.event_id != rec.event_id]
        else:
            train = list(records)

        posterior = fit_nig_posterior(train, prior=prior)
        pred = predict_nig_mixture(posterior, rec.peer_reports, p_null=0.0)
        realized_r = rec.realized_log_return
        has_causal_peer = len(rec.peer_reports) > 0
        is_scored = len(train) >= 1 and has_causal_peer

        if is_scored:
            scored_preds.append(pred.nig_mean)
            scored_rets.append(realized_r)
            if pred.nig_mean != 0.0:
                sign_pred = 1.0 if pred.nig_mean > 0.0 else -1.0
                signed_rets.append(sign_pred * realized_r)
                if realized_r != 0.0:
                    hit_flags.append(1.0 if (pred.nig_mean * realized_r) > 0.0 else 0.0)
            else:
                signed_rets.append(0.0)

        rows.append(
            {
                "event_id": rec.event_id,
                "fiscal_quarter": rec.fiscal_quarter,
                "entry_date": rec.entry_date.isoformat(),
                "exit_date": rec.exit_date.isoformat(),
                "n_train": len(train),
                "causal_peers": [p.ticker for p in rec.peer_reports],
                "peer_signal_x": round(pred.peer_signal_x, 6),
                "nig_mean": round(pred.nig_mean, 6),
                "realized_log_return": round(realized_r, 6),
                "scored": is_scored,
            }
        )

    pred_arr = np.asarray(scored_preds, dtype=np.float64)
    ret_arr = np.asarray(scored_rets, dtype=np.float64)
    pearson_ic = _safe_pearson(pred_arr, ret_arr)
    spearman_ic = _safe_spearman(pred_arr, ret_arr)
    hit_rate = float(np.mean(hit_flags)) if hit_flags else 0.0
    mean_signed_return = float(np.mean(signed_rets)) if signed_rets else 0.0
    return rows, pearson_ic, spearman_ic, hit_rate, mean_signed_return, len(scored_preds)


def _permute_peer_payloads(
    records: Sequence[HistoricalEventRecord],
    rng: np.random.Generator,
) -> list[HistoricalEventRecord]:
    """Permute peer EPS payloads across quarters while preserving PIT timing."""
    by_ticker: dict[str, list[tuple[float, float]]] = {}
    for rec in records:
        for p in rec.peer_reports:
            by_ticker.setdefault(p.ticker, []).append(
                (p.eps_estimate_per_share, p.eps_actual_per_share)
            )

    perm_queues: dict[str, list[tuple[float, float]]] = {}
    for ticker, payloads in by_ticker.items():
        order = rng.permutation(len(payloads))
        perm_queues[ticker] = [payloads[int(i)] for i in order]

    cursors: dict[str, int] = {t: 0 for t in perm_queues}
    out: list[HistoricalEventRecord] = []
    for rec in records:
        new_peers: list[EarningsReport] = []
        for p in rec.peer_reports:
            idx = cursors[p.ticker]
            cursors[p.ticker] = idx + 1
            eps_est, eps_act = perm_queues[p.ticker][idx]
            new_peers.append(
                EarningsReport(
                    event_id=p.event_id,
                    ticker=p.ticker,
                    role=p.role,
                    fiscal_quarter=p.fiscal_quarter,
                    report_date=p.report_date,
                    session=p.session,
                    eps_estimate_per_share=eps_est,
                    eps_actual_per_share=eps_act,
                    revenue_estimate_millions=None,
                    revenue_actual_millions=None,
                    guidance_estimate_millions=None,
                    guidance_actual_millions=None,
                )
            )
        out.append(
            HistoricalEventRecord(
                event_id=rec.event_id,
                ticker=rec.ticker,
                fiscal_quarter=rec.fiscal_quarter,
                entry_date=rec.entry_date,
                exit_date=rec.exit_date,
                entry_spot_per_share=rec.entry_spot_per_share,
                exit_spot_per_share=rec.exit_spot_per_share,
                peer_reports=tuple(new_peers),
                entry_implied_move_decimal=rec.entry_implied_move_decimal,
            )
        )
    return out


def evaluate_public_semis_equity_readthrough(
    fixture: PublicSemisFixture | None = None,
    *,
    targets: Sequence[str] = TARGET_TICKERS,
    peer_tickers: Sequence[str] = PEER_LEADER_TICKERS,
    cv_modes: Sequence[CVMode] = ("pit", "loo"),
    n_shuffles: int = 100,
    seed: int = 42,
    prior: NIGPrior = _DEFAULT_NIG_PRIOR,
) -> dict[str, Any]:
    """Evaluate Layer A real equity peer read-through (PIT & LOO + permutation placebo)."""
    fx = fixture if fixture is not None else load_public_semis_fixture()
    results_by_target: dict[str, Any] = {}

    for t_idx, target in enumerate(targets):
        paired, _, _ = _build_target_history_records(fx, target, peer_tickers=peer_tickers)
        records = [hist for _, hist in paired]
        target_res: dict[str, Any] = {}

        for m_idx, mode in enumerate(cv_modes):
            rows, obs_ic, spearman_ic, hit_rate, mean_signed_ret, n_scored = (
                _score_equity_readthrough_records(records, cv_mode=mode, prior=prior)
            )
            rng = np.random.default_rng(seed + t_idx * 100 + m_idx * 10)
            placebo_ics: list[float] = []
            for _ in range(n_shuffles):
                perm_records = _permute_peer_payloads(records, rng)
                _, p_ic, _, _, _, _ = _score_equity_readthrough_records(
                    perm_records, cv_mode=mode, prior=prior
                )
                placebo_ics.append(p_ic)

            placebo_arr = np.asarray(placebo_ics, dtype=np.float64)
            exceed = int(np.sum(placebo_arr >= obs_ic))
            p_value = (1.0 + float(exceed)) / float(n_shuffles + 1)

            target_res[mode] = {
                "n_events": len(records),
                "n_scored": n_scored,
                "pearson_ic": round(obs_ic, 6),
                "spearman_ic": round(spearman_ic, 6),
                "directional_hit_rate": round(hit_rate, 6),
                "mean_signed_log_return": round(mean_signed_ret, 6),
                "placebo_n_shuffles": n_shuffles,
                "placebo_ic_mean": round(float(np.mean(placebo_arr)), 6) if n_shuffles > 0 else 0.0,
                "placebo_ic_std": round(float(np.std(placebo_arr)), 6) if n_shuffles > 0 else 0.0,
                "placebo_p_value": round(p_value, 6),
                "events": rows,
            }

        results_by_target[target] = target_res

    return {
        "layer": "real_equity_readthrough",
        "data_basis": "real_yahoo_finance_daily_bars_and_eps_surprises",
        "peer_tickers": list(peer_tickers),
        "revenue_consensus_available": False,
        "guidance_available": False,
        "targets": results_by_target,
    }


# ---------------------------------------------------------------------------
# Layer B: Explicitly Labeled BS-Reconstructed Options Overlay
# ---------------------------------------------------------------------------


def _build_modeled_chain(
    *,
    ticker: str,
    quote_date: date,
    expiration_date: date,
    snapshot: Literal["entry", "exit"],
    spot: float,
    iv_flat: float,
    strikes: Sequence[float],
    rate: float = _DEFAULT_RISK_FREE_RATE,
) -> list[OptionQuote]:
    dte = (expiration_date - quote_date).days
    t_years = dte / 365.0
    quotes: list[OptionQuote] = []

    for strike in strikes:
        for opt_type in ("call", "put"):
            opt_typed: OptionType = opt_type
            if dte == 0:
                intrinsic = (
                    max(spot - strike, 0.0) if opt_typed == "call" else max(strike - spot, 0.0)
                )
                bid = round(intrinsic, 4)
                ask = bid
                iv_val = 0.0
            else:
                mid = float(bs_price(spot, strike, t_years, rate, iv_flat, opt_typed))
                half_spread = max(_MODELED_MIN_ASK_DOLLARS, _MODELED_REL_HALF_SPREAD * mid)
                bid = max(0.0, round(mid - half_spread, 4))
                ask = max(_MODELED_MIN_ASK_DOLLARS, bid, round(mid + half_spread, 4))
                iv_val = round(iv_flat, 6)

            quotes.append(
                OptionQuote(
                    ticker=ticker,
                    quote_date=quote_date,
                    expiration_date=expiration_date,
                    snapshot=snapshot,
                    option_type=opt_typed,
                    strike_per_share=float(strike),
                    bid_per_share=float(bid),
                    ask_per_share=float(ask),
                    iv_decimal=float(iv_val),
                    underlying_spot_per_share=float(spot),
                    dte_calendar=dte,
                    volume_contracts=100,
                    open_interest_contracts=500,
                )
            )
    return quotes


def build_public_semis_modeled_dataset(
    fixture: PublicSemisFixture | None = None,
    *,
    target_ticker: str,
    vrp_multiplier: float = 1.00,
    peer_tickers: Sequence[str] = PEER_LEADER_TICKERS,
    risk_free_rate_decimal: float = _DEFAULT_RISK_FREE_RATE,
) -> ModeledSemisDataset:
    """Build strictly PIT BS-reconstructed options chains for a real public semis target."""
    if vrp_multiplier <= 0.0 or not math.isfinite(vrp_multiplier):
        raise ValueError(f"vrp_multiplier must be finite > 0, got {vrp_multiplier!r}")

    fx = fixture if fixture is not None else load_public_semis_fixture()
    paired, bars_by_date, sorted_dates = _build_target_history_records(
        fx, target_ticker, peer_tickers=peer_tickers
    )

    iv30_by_entry_date: dict[date, float] = {}
    all_chains: list[OptionQuote] = []
    valid_event_ids: list[str] = []
    skipped_events: list[tuple[str, str]] = []
    prior_completed: list[HistoricalEventRecord] = []

    date_to_idx = {d: i for i, d in enumerate(sorted_dates)}
    raw_target_bars = [bars_by_date[d] for d in sorted_dates]

    for _rep, hist in paired:
        entry_idx = date_to_idx[hist.entry_date]
        history_up_to_entry = raw_target_bars[: entry_idx + 1]
        daily_rv, _ = compute_trailing_rv20(history_up_to_entry, window=20)
        if daily_rv is None or daily_rv <= 0.0:
            skipped_events.append((hist.event_id, "insufficient_trailing_rv20"))
            prior_completed.append(hist)
            continue

        # Strictly causal prior target events whose exit_date <= entry_date.
        causal_prior = [p for p in prior_completed if p.exit_date <= hist.entry_date]
        sum_r2 = sum(p.realized_log_return ** 2 for p in causal_prior)
        n_prior = len(causal_prior)

        sigma_diff_pit = vrp_multiplier * daily_rv * math.sqrt(252.0)
        sigma_event_pit = vrp_multiplier * math.sqrt(
            (_PRIOR_EVENT_VOL_NU0 * (_PRIOR_EVENT_VOL_S0**2) + sum_r2)
            / (_PRIOR_EVENT_VOL_NU0 + float(n_prior))
        )

        expiration_date = _nearest_friday_on_or_after(hist.exit_date)
        dte_entry = (expiration_date - hist.entry_date).days
        if dte_entry <= 0:
            skipped_events.append((hist.event_id, "non_positive_dte_entry"))
            prior_completed.append(hist)
            continue

        t_w = dte_entry / 365.0
        t_30 = 30.0 / 365.0
        iv_w_entry = math.sqrt((sigma_event_pit**2 + (sigma_diff_pit**2) * t_w) / t_w)
        entry_iv30 = math.sqrt((sigma_event_pit**2 + (sigma_diff_pit**2) * t_30) / t_30)
        iv30_by_entry_date[hist.entry_date] = entry_iv30

        step = _strike_step(hist.entry_spot_per_share)
        k_atm = round(hist.entry_spot_per_share / step) * step
        strikes = [
            round(k_atm + i * step, 4) for i in range(-9, 10) if (k_atm + i * step) > 0.0
        ]

        entry_quotes = _build_modeled_chain(
            ticker=target_ticker,
            quote_date=hist.entry_date,
            expiration_date=expiration_date,
            snapshot="entry",
            spot=hist.entry_spot_per_share,
            iv_flat=iv_w_entry,
            strikes=strikes,
            rate=risk_free_rate_decimal,
        )
        exit_quotes = _build_modeled_chain(
            ticker=target_ticker,
            quote_date=hist.exit_date,
            expiration_date=expiration_date,
            snapshot="exit",
            spot=hist.exit_spot_per_share,
            iv_flat=sigma_diff_pit,
            strikes=strikes,
            rate=risk_free_rate_decimal,
        )
        all_chains.extend(entry_quotes)
        all_chains.extend(exit_quotes)
        valid_event_ids.append(hist.event_id)
        prior_completed.append(hist)

    # Populate valid iv30_decimal on target entry dates so build_event_context holds cleanly.
    updated_bars = tuple(
        DailyBar(
            ticker=b.ticker,
            trade_date=b.trade_date,
            open_per_share=b.open_per_share,
            high_per_share=b.high_per_share,
            low_per_share=b.low_per_share,
            close_per_share=b.close_per_share,
            volume_shares=b.volume_shares,
            iv30_decimal=iv30_by_entry_date.get(b.trade_date, b.iv30_decimal),
        )
        for b in raw_target_bars
    )

    peer_set = set(peer_tickers)
    scoped_earnings = tuple(
        EarningsReport(
            event_id=r.event_id,
            ticker=r.ticker,
            role="target" if r.ticker == target_ticker else "peer_primary",
            fiscal_quarter=r.fiscal_quarter,
            report_date=r.report_date,
            session=r.session,
            eps_estimate_per_share=r.eps_estimate_per_share,
            eps_actual_per_share=r.eps_actual_per_share,
            revenue_estimate_millions=None,
            revenue_actual_millions=None,
            guidance_estimate_millions=None,
            guidance_actual_millions=None,
        )
        for r in fx.earnings
        if r.ticker == target_ticker or (r.ticker in peer_set and r.ticker != target_ticker)
    )

    return ModeledSemisDataset(
        overlay_kind=OVERLAY_KIND_LABEL,
        target_ticker=target_ticker,
        vrp_multiplier=vrp_multiplier,
        daily_bars=updated_bars,
        earnings=scoped_earnings,
        option_chains=tuple(all_chains),
        target_event_ids=tuple(valid_event_ids),
        skipped_events=tuple(skipped_events),
    )


def _summarize_overlay_trades(
    decisions_and_pnls: Sequence[tuple[TradeDecision, float]],
) -> dict[str, Any]:
    pnls = np.asarray([p for _, p in decisions_and_pnls], dtype=np.float64)
    total_pnl = float(np.sum(pnls)) if pnls.size > 0 else 0.0
    cum = np.cumsum(pnls) if pnls.size > 0 else np.asarray([], dtype=np.float64)
    running_peak = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:] if cum.size > 0 else cum
    max_dd = float(np.max(running_peak - cum)) if cum.size > 0 else 0.0
    ex_best = float(total_pnl - max(0.0, float(np.max(pnls)))) if pnls.size > 0 else 0.0

    trades = [(d, p) for d, p in decisions_and_pnls if d.structure_name != "NO_TRADE"]
    vol_names = {
        "long_atm_straddle",
        "long_otm_strangle",
        "short_iron_condor",
        "short_iron_butterfly",
    }
    vol_count = sum(1 for d, _ in trades if d.structure_name in vol_names)
    dir_count = len(trades) - vol_count
    win_rate = float(sum(1 for _, p in trades if p > 0.0) / len(trades)) if trades else 0.0
    avg_max_loss = (
        float(np.mean([d.analytical_max_loss_dollars for d, _ in trades])) if trades else 0.0
    )

    return {
        "n_events": len(decisions_and_pnls),
        "trade_count": len(trades),
        "directional_count": dir_count,
        "vol_count": vol_count,
        "total_pnl": round(total_pnl, 2),
        "mean_pnl_per_event": round(total_pnl / len(decisions_and_pnls), 2)
        if decisions_and_pnls
        else 0.0,
        "ex_best_trade_pnl": round(ex_best, 2),
        "max_drawdown": round(max_dd, 2),
        "win_rate": round(win_rate, 4),
        "avg_max_loss": round(avg_max_loss, 2),
    }


def evaluate_public_semis_options_overlay(
    fixture: PublicSemisFixture | None = None,
    *,
    targets: Sequence[str] = TARGET_TICKERS,
    vrp_multipliers: Sequence[float] = (1.00, 1.15),
    peer_tickers: Sequence[str] = PEER_LEADER_TICKERS,
    cv_mode: CVMode = "pit",
) -> dict[str, Any]:
    """Evaluate Layer B explicitly modeled BS options overlay under strict PIT."""
    fx = fixture if fixture is not None else load_public_semis_fixture()
    strategies = {
        "continuous_vol_ramp": ContinuousVolRamp(),
        "kelly_naive": KellyStructureOptimizer(
            KellyConfig(p_null=0.0, strategy_name="kelly_naive")
        ),
        "kelly_null_shrunk": KellyStructureOptimizer(
            KellyConfig(p_null=0.30, strategy_name="kelly_null_shrunk")
        ),
    }

    by_target: dict[str, Any] = {}
    for target in targets:
        by_vrp: dict[str, Any] = {}
        for vrp in vrp_multipliers:
            ds = build_public_semis_modeled_dataset(
                fx,
                target_ticker=target,
                vrp_multiplier=vrp,
                peer_tickers=peer_tickers,
            )
            exit_chains_by_key: dict[tuple[date, date], list[OptionQuote]] = {}
            for q in ds.option_chains:
                if q.snapshot == "exit":
                    exit_chains_by_key.setdefault((q.quote_date, q.expiration_date), []).append(q)

            strat_results: dict[str, Any] = {}
            for strat_name, engine in strategies.items():
                decisions_and_pnls: list[tuple[TradeDecision, float]] = []
                for event_id in ds.target_event_ids:
                    ctx = build_event_context(
                        ds.daily_bars,
                        ds.earnings,
                        ds.option_chains,
                        target_event_id=event_id,
                        cv_mode=cv_mode,
                    )
                    decision = engine.decide(ctx)
                    if decision.structure_name == "NO_TRADE":
                        decisions_and_pnls.append((decision, 0.0))
                    else:
                        audit_structure_risk(
                            decision.legs,
                            max_risk_cap_dollars=ctx.max_risk_cap_dollars,
                            commission_per_contract_dollars=ctx.commission_per_contract_dollars,
                            strict=True,
                        )
                        exit_chain = exit_chains_by_key[(ctx.exit_date, ctx.expiration_date)]
                        realized = compute_realized_pnl(
                            decision.legs,
                            exit_chain,
                            commission_per_contract_dollars=ctx.commission_per_contract_dollars,
                        )
                        decisions_and_pnls.append((decision, realized.net_pnl_dollars))

                strat_results[strat_name] = _summarize_overlay_trades(decisions_and_pnls)

            by_vrp[f"vrp_{vrp:.2f}"] = {
                "overlay_kind": OVERLAY_KIND_LABEL,
                "vrp_multiplier": vrp,
                "n_valid_events": len(ds.target_event_ids),
                "skipped_events": [
                    {"event_id": eid, "reason": reason} for eid, reason in ds.skipped_events
                ],
                "strategies": strat_results,
            }
        by_target[target] = by_vrp

    return {
        "layer": "modeled_bs_overlay",
        "overlay_kind": OVERLAY_KIND_LABEL,
        "cv_mode": cv_mode,
        "rel_half_spread": _MODELED_REL_HALF_SPREAD,
        "min_ask_dollars": _MODELED_MIN_ASK_DOLLARS,
        "targets": by_target,
    }


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Public semiconductors offline fixture manager and Yahoo Finance refresher."
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Fetch live Yahoo Finance data and overwrite src/data/fixtures/public_semis.json.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_FIXTURE_PATH,
        help="Output JSON fixture path (used with --refresh).",
    )
    args = parser.parse_args(argv)

    if args.refresh:
        payload = refresh_public_semis_fixture(out_path=args.out)
        meta = payload["metadata"]
        counts = {t: len(rows) for t, rows in payload["daily_bars"].items()}
        e_counts: dict[str, int] = {}
        for rec in payload["earnings"]:
            e_counts[rec["ticker"]] = e_counts.get(rec["ticker"], 0) + 1
        print(f"Refreshed {args.out}")
        print(f"Daily bars by ticker: {counts}")
        print(f"Aligned earnings by ticker: {e_counts}")
        print(f"Dropped missing EPS rows: {meta['dropped_missing_eps_rows_by_ticker']}")
        return 0

    fx = load_public_semis_fixture(args.out)
    print(f"Loaded offline fixture: {args.out}")
    print(f"Tickers: {fx.metadata['tickers']}, earnings={len(fx.earnings)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
