"""Real public semiconductors dataset loader, offline fixture, and dual-layer evaluation.

Zero imports from ``src.sim`` or ``research``. Default loading and all evaluation
functions operate 100% offline from ``src/data/fixtures/public_semis.json``.
Network calls occur ONLY when explicitly running ``--refresh`` via CLI.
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
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast
from zoneinfo import ZoneInfo

import numpy as np
from scipy import stats

from src.models.ensemble import build_event_context, resolve_entry_date
from src.models.nig_peer import NIGPrior, fit_nig_posterior, predict_nig_mixture
from src.models.vol_stretch import compute_trailing_rv20
from src.pricing import bs_price, build_strike_grid
from src.risk import realize_decision_pnl
from src.schemas import (
    CVMode,
    DailyBar,
    EarningsReport,
    HistoricalEventRecord,
    OptionQuote,
    OptionType,
    ReportSession,
    is_announcement_public,
)
from src.strategy.kelly_optimizer import make_canonical_strategies, summarize_trade_pnls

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


def map_reporting_wave(ticker: str, report_date: date) -> str:
    """Map ``(ticker, report_date)`` to a collision-free reporting wave ``YYYYQ#``."""
    eff_date = report_date + timedelta(days=10) if ticker == "AVGO" else report_date
    if eff_date.month == 12:
        return f"{eff_date.year + 1}Q1"
    return f"{eff_date.year}Q{(eff_date.month % 12) // 3 + 1}"


def _parse_wave_key(wave: str) -> tuple[int, int]:
    year_str, q_str = wave.split("Q")
    return int(year_str), int(q_str)


def _build_yahoo_opener() -> tuple[urllib.request.OpenerDirector, str]:
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )
    opener.addheaders = [
        ("User-Agent", _YAHOO_USER_AGENT),
        ("Accept", "application/json,text/plain,*/*"),
    ]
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


def _yahoo_json(
    opener: urllib.request.OpenerDirector,
    req_or_url: urllib.request.Request | str,
    *,
    section: str,
    ticker: str,
) -> dict[str, Any]:
    with opener.open(req_or_url, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    block = payload.get(section, {})
    if block.get("error"):
        raise RuntimeError(f"Yahoo {section} error for {ticker}: {block['error']}")
    return cast(dict[str, Any], block)


def _fetch_yahoo_daily_bars(
    opener: urllib.request.OpenerDirector, ticker: str
) -> list[dict[str, Any]]:
    chart = _yahoo_json(
        opener,
        _YAHOO_CHART_ENDPOINT.format(ticker=urllib.parse.quote(ticker)),
        section="chart",
        ticker=ticker,
    )
    results = cast(list[dict[str, Any]], chart.get("result") or [])
    if not results:
        raise RuntimeError(f"Empty Yahoo chart result for {ticker}")

    res0 = results[0]
    indicators = cast(dict[str, Any], res0.get("indicators", {}))
    quote_list = cast(list[dict[str, Any]], indicators.get("quote") or [{}])
    quote = quote_list[0]
    series = [
        res0.get("timestamp"),
        *(quote.get(k) for k in ("open", "high", "low", "close", "volume")),
    ]
    by_date: dict[date, dict[str, Any]] = {}
    for ts, o_r, h_r, l_r, c_r, v_r in zip(
        *(cast(list[Any], s or []) for s in series), strict=True
    ):
        if any(x is None for x in (ts, o_r, h_r, l_r, c_r, v_r)):
            continue
        trade_d = datetime.fromtimestamp(int(ts), tz=UTC).astimezone(NY_TZ).date()
        if not (DATE_WINDOW_START <= trade_d <= DATE_WINDOW_END):
            continue
        o_v, h_v, l_v, c_v, v_v = float(o_r), float(h_r), float(l_r), float(c_r), int(v_r)
        if not all(math.isfinite(x) and x > 0.0 for x in (o_v, h_v, l_v, c_v)) or v_v < 0:
            raise ValueError(f"Invalid OHLCV for {ticker} on {trade_d}")
        min_oc, max_oc = min(o_v, c_v), max(o_v, c_v)
        if l_v > min_oc + 1e-4 or max_oc > h_v + 1e-4:
            raise ValueError(f"Invalid OHLC envelope for {ticker} on {trade_d}")
        by_date[trade_d] = {
            "trade_date": trade_d.isoformat(), "open": round(o_v, 6),
            "high": round(max(h_v, max_oc), 6), "low": round(min(l_v, min_oc), 6),
            "close": round(c_v, 6), "volume": v_v,
        }
    return [by_date[d] for d in sorted(by_date)]


def _fetch_yahoo_earnings(
    opener: urllib.request.OpenerDirector, crumb: str, ticker: str
) -> tuple[list[dict[str, Any]], int]:
    url = f"{_YAHOO_EARNINGS_ENDPOINT}?crumb={urllib.parse.quote(crumb)}&lang=en-US&region=US"
    body = json.dumps(
        {
            "entityIdType": "earnings",
            "includeFields": [
                "ticker", "companyshortname", "startdatetime",
                "startdatetimetype", "epsestimate", "epsactual", "epssurprisepct",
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
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    docs = _yahoo_json(opener, req, section="finance", ticker=ticker).get("result", [{}])[0].get(
        "documents", []
    )
    if not docs:
        raise RuntimeError(f"No earnings documents returned for {ticker}")

    columns = [col["id"] for col in docs[0].get("columns", [])]
    records: list[dict[str, Any]] = []
    dropped = 0
    w_start, w_end = _parse_wave_key(WAVE_WINDOW_START), _parse_wave_key(WAVE_WINDOW_END)

    for row in docs[0].get("rows", []):
        item = dict(zip(columns, row, strict=True))
        eps_est, eps_act, dt_raw = (
            item.get("epsestimate"),
            item.get("epsactual"),
            item.get("startdatetime"),
        )
        if eps_est is None or eps_act is None or dt_raw is None:
            dropped += 1
            continue
        eps_est_f, eps_act_f = float(eps_est), float(eps_act)
        if not (math.isfinite(eps_est_f) and math.isfinite(eps_act_f)):
            dropped += 1
            continue
        dt_ny = datetime.fromisoformat(str(dt_raw).replace("Z", "+00:00")).astimezone(NY_TZ)
        rep_date = dt_ny.date()
        wave = map_reporting_wave(ticker, rep_date)
        if not (w_start <= _parse_wave_key(wave) <= w_end):
            continue
        records.append(
            {
                "event_id": f"{ticker}_{wave}", "ticker": ticker,
                "role": "peer_primary" if ticker in PEER_LEADER_TICKERS else "target",
                "fiscal_quarter": wave, "report_date": rep_date.isoformat(),
                "session": "BMO" if dt_ny.hour < 12 else "AMC",
                "startdatetime_utc": str(dt_raw), "startdatetime_et": dt_ny.isoformat(),
                "eps_estimate_per_share": round(eps_est_f, 6),
                "eps_actual_per_share": round(eps_act_f, 6),
            }
        )
    records.sort(key=lambda r: (_parse_wave_key(r["fiscal_quarter"]), r["report_date"]))
    return records, dropped


def refresh_public_semis_fixture(out_path: Path = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    """Fetch public semiconductors data from Yahoo Finance and freeze to JSON."""
    opener, crumb = _build_yahoo_opener()
    daily_bars_out: dict[str, list[dict[str, Any]]] = {}
    earnings_out: list[dict[str, Any]] = []
    dropped_by_ticker: dict[str, int] = {}

    for ticker in PUBLIC_SEMIS_TICKERS:
        daily_bars_out[ticker] = _fetch_yahoo_daily_bars(opener, ticker)
        earns, dropped = _fetch_yahoo_earnings(opener, crumb, ticker)
        dropped_by_ticker[ticker] = dropped
        earnings_out.extend(earns)

    seen_keys: set[tuple[str, str]] = set()
    bar_dates = {t: {row["trade_date"] for row in rows} for t, rows in daily_bars_out.items()}
    for rec in earnings_out:
        key = (str(rec["ticker"]), str(rec["fiscal_quarter"]))
        if key in seen_keys:
            raise ValueError(f"Duplicate (ticker, fiscal_quarter) collision detected: {key}")
        seen_keys.add(key)
        if key[0] in TARGET_TICKERS and rec["report_date"] not in bar_dates[key[0]]:
            raise ValueError(f"Target {key[0]} report_date {rec['report_date']} missing from bars")

    earnings_out.sort(key=lambda r: (_parse_wave_key(r["fiscal_quarter"]), r["ticker"]))
    payload: dict[str, Any] = {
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
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def load_public_semis_fixture(fixture_path: Path = DEFAULT_FIXTURE_PATH) -> PublicSemisFixture:
    """Load the frozen offline public semiconductors fixture (zero network calls)."""
    raw = json.loads(fixture_path.read_text(encoding="utf-8"))
    daily_bars_by_ticker = {
        str(t): tuple(
            DailyBar(
                str(t), date.fromisoformat(row["trade_date"]), float(row["open"]),
                float(row["high"]), float(row["low"]), float(row["close"]), int(row["volume"]),
            )
            for row in rows
        )
        for t, rows in raw["daily_bars"].items()
    }

    seen_keys: set[tuple[str, str]] = set()
    earnings_list: list[EarningsReport] = []
    for row in raw["earnings"]:
        key = (str(row["ticker"]), str(row["fiscal_quarter"]))
        if key in seen_keys:
            raise ValueError(f"Duplicate (ticker, fiscal_quarter) in fixture: {key}")
        seen_keys.add(key)
        earnings_list.append(
            EarningsReport(
                str(row["event_id"]), key[0], cast(Any, str(row["role"])), key[1],
                date.fromisoformat(row["report_date"]), cast(ReportSession, str(row["session"])),
                float(row["eps_estimate_per_share"]), float(row["eps_actual_per_share"]),
            )
        )
    return PublicSemisFixture(dict(raw["metadata"]), daily_bars_by_ticker, tuple(earnings_list))


def _resolve_target_entry_exit_dates(
    report: EarningsReport, sorted_dates: list[date], bars_by_date: dict[date, DailyBar]
) -> tuple[date, date]:
    if report.report_date not in bars_by_date:
        raise ValueError(
            f"{report.session} report {report.event_id!r} missing daily bar on {report.report_date}"
        )
    entry_date = resolve_entry_date(report, sorted_dates, bars_by_date)
    if report.session == "BMO":
        return entry_date, report.report_date
    idx = bisect.bisect_right(sorted_dates, entry_date)
    if idx >= len(sorted_dates):
        raise ValueError(f"AMC report {report.event_id!r} has no trading day after {entry_date}")
    return entry_date, sorted_dates[idx]


def _build_target_history_records(
    fixture: PublicSemisFixture,
    target_ticker: str,
    peer_tickers: Sequence[str] = PEER_LEADER_TICKERS,
) -> tuple[list[tuple[EarningsReport, HistoricalEventRecord]], dict[date, DailyBar], list[date]]:
    bars_by_date = {b.trade_date: b for b in fixture.daily_bars_by_ticker[target_ticker]}
    sorted_dates, peer_set = sorted(bars_by_date), set(peer_tickers)
    target_reports = sorted(
        (r for r in fixture.earnings if r.ticker == target_ticker),
        key=lambda r: (r.report_date, r.event_id),
    )
    peer_pool = [
        replace(r, role="peer_primary")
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
        paired.append(
            (
                rep,
                HistoricalEventRecord(
                    rep.event_id, target_ticker, rep.fiscal_quarter, entry_d, exit_d,
                    bars_by_date[entry_d].close_per_share, bars_by_date[exit_d].close_per_share,
                    causal_peers,
                ),
            )
        )
    return paired, bars_by_date, sorted_dates


def _score_equity_readthrough_records(
    records: Sequence[HistoricalEventRecord], *, cv_mode: CVMode, prior: NIGPrior
) -> tuple[list[dict[str, Any]], float, float, float, float, int]:
    rows: list[dict[str, Any]] = []
    preds: list[float] = []
    rets: list[float] = []
    hits: list[float] = []
    signed_rets: list[float] = []

    for rec in records:
        if cv_mode == "pit":
            train = [obs for obs in records if obs.exit_date <= rec.entry_date]
        elif cv_mode == "loo":
            train = [obs for obs in records if obs.event_id != rec.event_id]
        else:
            train = list(records)

        pred = predict_nig_mixture(
            fit_nig_posterior(train, prior=prior), rec.peer_reports, p_null=0.0
        )
        r_val = rec.realized_log_return
        is_scored = len(train) >= 1 and len(rec.peer_reports) > 0
        if is_scored:
            preds.append(pred.nig_mean)
            rets.append(r_val)
            if pred.nig_mean != 0.0:
                signed_rets.append((1.0 if pred.nig_mean > 0.0 else -1.0) * r_val)
                if r_val != 0.0:
                    hits.append(1.0 if (pred.nig_mean * r_val) > 0.0 else 0.0)
            else:
                signed_rets.append(0.0)

        rows.append(
            {
                "event_id": rec.event_id, "fiscal_quarter": rec.fiscal_quarter,
                "entry_date": rec.entry_date.isoformat(), "exit_date": rec.exit_date.isoformat(),
                "n_train": len(train), "causal_peers": [p.ticker for p in rec.peer_reports],
                "peer_signal_x": round(pred.peer_signal_x, 6), "nig_mean": round(pred.nig_mean, 6),
                "realized_log_return": round(r_val, 6), "scored": is_scored,
            }
        )

    x_arr, y_arr = np.asarray(preds, dtype=np.float64), np.asarray(rets, dtype=np.float64)
    if x_arr.size >= 2 and float(np.std(x_arr)) > 1e-12 and float(np.std(y_arr)) > 1e-12:
        p_raw = float(np.corrcoef(x_arr, y_arr)[0, 1])
        s_raw = float(stats.spearmanr(x_arr, y_arr).statistic)  # type: ignore[union-attr]
        pearson_ic = p_raw if math.isfinite(p_raw) else 0.0
        spearman_ic = s_raw if math.isfinite(s_raw) else 0.0
    else:
        pearson_ic = spearman_ic = 0.0

    return (
        rows, pearson_ic, spearman_ic,
        float(np.mean(hits)) if hits else 0.0,
        float(np.mean(signed_rets)) if signed_rets else 0.0,
        len(preds),
    )


def _permute_peer_payloads(
    records: Sequence[HistoricalEventRecord], rng: np.random.Generator
) -> list[HistoricalEventRecord]:
    by_ticker: dict[str, list[tuple[float, float]]] = {}
    for rec in records:
        for p in rec.peer_reports:
            by_ticker.setdefault(p.ticker, []).append(
                (p.eps_estimate_per_share, p.eps_actual_per_share)
            )
    perm_queues = {
        t: [vals[int(i)] for i in rng.permutation(len(vals))] for t, vals in by_ticker.items()
    }
    cursors = {t: 0 for t in perm_queues}
    out: list[HistoricalEventRecord] = []
    for rec in records:
        new_peers: list[EarningsReport] = []
        for p in rec.peer_reports:
            idx = cursors[p.ticker]
            cursors[p.ticker] = idx + 1
            ee, ea = perm_queues[p.ticker][idx]
            new_peers.append(replace(p, eps_estimate_per_share=ee, eps_actual_per_share=ea))
        out.append(replace(rec, peer_reports=tuple(new_peers)))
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
            placebo_arr = np.asarray(
                [
                    _score_equity_readthrough_records(
                        _permute_peer_payloads(records, rng), cv_mode=mode, prior=prior
                    )[1]
                    for _ in range(n_shuffles)
                ],
                dtype=np.float64,
            )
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
                "placebo_p_value": round(
                    (1.0 + float(np.sum(placebo_arr >= obs_ic))) / float(n_shuffles + 1), 6
                ),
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
    opts: tuple[OptionType, OptionType] = ("call", "put")
    quotes: list[OptionQuote] = []
    s_arr = np.asarray(strikes, dtype=np.float64)
    mids = (
        {ot: bs_price(spot, s_arr, t_years, rate, iv_flat, ot) for ot in opts} if strikes else {}
    )

    for idx, strike in enumerate(strikes):
        for opt_type in opts:
            mid = float(mids[opt_type][idx])
            if dte == 0:
                bid = ask = round(mid, 4)
                iv_val = 0.0
            else:
                hs = max(_MODELED_MIN_ASK_DOLLARS, _MODELED_REL_HALF_SPREAD * mid)
                bid = max(0.0, round(mid - hs, 4))
                ask = max(_MODELED_MIN_ASK_DOLLARS, bid, round(mid + hs, 4))
                iv_val = round(iv_flat, 6)
            quotes.append(
                OptionQuote(
                    ticker, quote_date, expiration_date, snapshot, opt_type, float(strike),
                    float(bid), float(ask), float(iv_val), float(spot), dte, 100, 500,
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
    iv30_by_entry: dict[date, float] = {}
    all_chains: list[OptionQuote] = []
    valid_ids: list[str] = []
    skipped: list[tuple[str, str]] = []
    prior_completed: list[HistoricalEventRecord] = []
    date_to_idx = {d: i for i, d in enumerate(sorted_dates)}
    raw_target_bars = [bars_by_date[d] for d in sorted_dates]

    for _, hist in paired:
        daily_rv, _ = compute_trailing_rv20(
            raw_target_bars[: date_to_idx[hist.entry_date] + 1], window=20
        )
        if daily_rv is None or daily_rv <= 0.0:
            skipped.append((hist.event_id, "insufficient_trailing_rv20"))
            prior_completed.append(hist)
            continue

        causal_prior = [p for p in prior_completed if p.exit_date <= hist.entry_date]
        sigma_diff_pit = vrp_multiplier * daily_rv * math.sqrt(252.0)
        sigma_event_pit = vrp_multiplier * math.sqrt(
            (
                _PRIOR_EVENT_VOL_NU0 * (_PRIOR_EVENT_VOL_S0**2)
                + sum(p.realized_log_return**2 for p in causal_prior)
            )
            / (_PRIOR_EVENT_VOL_NU0 + float(len(causal_prior)))
        )

        exp_date = hist.exit_date + timedelta(days=(4 - hist.exit_date.weekday()) % 7)
        dte_entry = (exp_date - hist.entry_date).days
        if dte_entry <= 0:
            skipped.append((hist.event_id, "non_positive_dte_entry"))
            prior_completed.append(hist)
            continue

        t_w, t_30 = dte_entry / 365.0, 30.0 / 365.0
        iv_w_entry = math.sqrt((sigma_event_pit**2 + (sigma_diff_pit**2) * t_w) / t_w)
        iv30_by_entry[hist.entry_date] = math.sqrt(
            (sigma_event_pit**2 + (sigma_diff_pit**2) * t_30) / t_30
        )

        strikes = build_strike_grid(hist.entry_spot_per_share)
        for snap, qd, sp, iv in (
            ("entry", hist.entry_date, hist.entry_spot_per_share, iv_w_entry),
            ("exit", hist.exit_date, hist.exit_spot_per_share, sigma_diff_pit),
        ):
            all_chains.extend(
                _build_modeled_chain(
                    ticker=target_ticker, quote_date=qd, expiration_date=exp_date,
                    snapshot=cast(Literal["entry", "exit"], snap), spot=sp, iv_flat=iv,
                    strikes=strikes, rate=risk_free_rate_decimal,
                )
            )
        valid_ids.append(hist.event_id)
        prior_completed.append(hist)

    peer_set = set(peer_tickers)
    return ModeledSemisDataset(
        OVERLAY_KIND_LABEL, target_ticker, vrp_multiplier,
        tuple(
            replace(b, iv30_decimal=iv30_by_entry.get(b.trade_date, b.iv30_decimal))
            for b in raw_target_bars
        ),
        tuple(
            replace(r, role="target" if r.ticker == target_ticker else "peer_primary")
            for r in fx.earnings
            if r.ticker == target_ticker or (r.ticker in peer_set and r.ticker != target_ticker)
        ),
        tuple(all_chains), tuple(valid_ids), tuple(skipped),
    )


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
    strategies = make_canonical_strategies()

    by_target: dict[str, Any] = {}
    for target in targets:
        by_vrp: dict[str, Any] = {}
        for vrp in vrp_multipliers:
            ds = build_public_semis_modeled_dataset(
                fx, target_ticker=target, vrp_multiplier=vrp, peer_tickers=peer_tickers
            )
            exit_chains_by_key: dict[tuple[date, date], list[OptionQuote]] = {}
            for q in ds.option_chains:
                if q.snapshot == "exit":
                    exit_chains_by_key.setdefault((q.quote_date, q.expiration_date), []).append(q)

            strat_results: dict[str, Any] = {}
            for strat_name, engine in strategies.items():
                pnls: list[float] = []
                names: list[str] = []
                max_losses: list[float] = []
                for event_id in ds.target_event_ids:
                    ctx = build_event_context(
                        ds.daily_bars, ds.earnings, ds.option_chains,
                        target_event_id=event_id, cv_mode=cv_mode,
                    )
                    dec = engine.decide(ctx)
                    pnls.append(
                        realize_decision_pnl(
                            dec, exit_chains_by_key[(ctx.exit_date, ctx.expiration_date)],
                            max_risk_cap_dollars=ctx.max_risk_cap_dollars,
                            commission_per_contract_dollars=ctx.commission_per_contract_dollars,
                        )
                    )
                    names.append(dec.structure_name)
                    max_losses.append(dec.analytical_max_loss_dollars)

                strat_results[strat_name] = summarize_trade_pnls(pnls, names, max_losses)

            by_vrp[f"vrp_{vrp:.2f}"] = {
                "overlay_kind": OVERLAY_KIND_LABEL,
                "vrp_multiplier": vrp,
                "n_valid_events": len(ds.target_event_ids),
                "skipped_events": [
                    {"event_id": eid, "reason": r} for eid, r in ds.skipped_events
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
        description="Public semiconductors fixture manager and Yahoo refresher."
    )
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_FIXTURE_PATH)
    args = parser.parse_args(argv)
    if args.refresh:
        refresh_public_semis_fixture(out_path=args.out)
        print(f"Refreshed {args.out}")
        return 0
    fx = load_public_semis_fixture(args.out)
    print(f"Loaded offline fixture: {args.out} (earnings={len(fx.earnings)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
