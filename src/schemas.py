"""Pure-stdlib immutable domain schemas and point-in-time invariants.

Zero numpy/pandas imports. All dates are timezone-invariant ``datetime.date``
objects and all numerical fields carry explicit unit suffixes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Literal

OptionType = Literal["call", "put"]
ReportSession = Literal["BMO", "AMC"]
SnapshotKind = Literal["entry", "exit"]
CVMode = Literal["pit", "loo", "full_in_sample"]
CompanyRole = Literal["target", "peer_primary", "peer_secondary", "peer_supplier", "peer"]
WorldName = Literal[
    "world_a_full", "world_b_broken_peer", "world_c_fair_vol", "world_d_efficient_null"
]

CONTRACT_MULTIPLIER: int = 100
DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS: float = 0.65
DEFAULT_MAX_RISK_CAP_DOLLARS: float = 5_000.0

DAILY_BARS_COLUMNS: tuple[str, ...] = (
    "ticker", "trade_date", "open", "high", "low", "close", "volume", "iv30",
)
EARNINGS_COLUMNS: tuple[str, ...] = (
    "event_id", "ticker", "role", "fiscal_quarter", "report_date", "session",
    "eps_est", "eps_act", "rev_est_m", "rev_act_m", "guide_est_m", "guide_act_m",
)
OPTION_CHAINS_COLUMNS: tuple[str, ...] = (
    "event_id", "ticker", "quote_date", "expiration_date", "snapshot", "option_type",
    "strike", "bid", "ask", "iv", "underlying_spot", "dte_calendar", "volume", "open_interest",
)


class AuditCode(StrEnum):
    """Structured vendor-data anomaly identifiers emitted by forensics_loader."""

    DUPLICATE_BAR = "DUPLICATE_BAR"
    MISSING_TRADING_DAY = "MISSING_TRADING_DAY"
    UNADJUSTED_SPLIT = "UNADJUSTED_SPLIT"
    PRESPLIT_ROUNDING_TIE = "PRESPLIT_ROUNDING_TIE"
    TICKER_RENAME = "TICKER_RENAME"
    CROSSED_QUOTE = "CROSSED_QUOTE"


def is_announcement_public(report_date: date, session: ReportSession, as_of_date: date) -> bool:
    """Return True iff an earnings report is strictly public by close on ``as_of_date``."""
    return report_date < as_of_date or (report_date == as_of_date and session == "BMO")


def _check_num(
    value: float, name: str, *, positive: bool = False, non_negative: bool = False
) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    if non_negative and value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")


def _check_attrs(
    obj: object,
    *,
    non_empty: tuple[str, ...] = (),
    positive: tuple[str, ...] = (),
    non_negative: tuple[str, ...] = (),
    finite: tuple[str, ...] = (),
    int_ge0: tuple[str, ...] = (),
) -> None:
    for attr in non_empty:
        if not str(getattr(obj, attr)).strip():
            raise ValueError(f"{attr} must be a non-empty string")
    for attr in positive:
        _check_num(float(getattr(obj, attr)), attr, positive=True)
    for attr in non_negative:
        _check_num(float(getattr(obj, attr)), attr, non_negative=True)
    for attr in finite:
        _check_num(float(getattr(obj, attr)), attr)
    for attr in int_ge0:
        if (ival := int(getattr(obj, attr))) < 0:
            raise ValueError(f"{attr} must be >= 0, got {ival}")


def _check_paired_positive(est: float | None, act: float | None, prefix: str) -> None:
    if (est is not None) != (act is not None):
        raise ValueError(f"{prefix} est/act must be both None or both set")
    if est is not None:
        _check_num(est, f"{prefix}_estimate_millions", positive=True)
    if act is not None:
        _check_num(act, f"{prefix}_actual_millions", positive=True)


def _rel_surprise(est: float | None, act: float | None) -> float | None:
    return None if est is None or act is None else (act - est) / est


def _check_peer_reports(
    peer_reports: tuple[EarningsReport, ...], target_ticker: str, entry_date: date
) -> None:
    for rep in peer_reports:
        if rep.ticker == target_ticker:
            raise ValueError(f"peer_reports must not contain target ticker {target_ticker!r}")
        if not is_announcement_public(rep.report_date, rep.session, entry_date):
            raise ValueError(
                f"Non-public peer report {rep.event_id!r} "
                f"({rep.report_date} {rep.session}) > {entry_date}"
            )


@dataclass(frozen=True, slots=True)
class DailyBar:
    """Single daily OHLCV equity bar with optional 30-day implied volatility."""

    ticker: str
    trade_date: date
    open_per_share: float
    high_per_share: float
    low_per_share: float
    close_per_share: float
    volume_shares: int
    iv30_decimal: float | None = None

    def __post_init__(self) -> None:
        _check_attrs(
            self,
            non_empty=("ticker",),
            positive=("open_per_share", "high_per_share", "low_per_share", "close_per_share"),
            int_ge0=("volume_shares",),
        )
        min_oc = min(self.open_per_share, self.close_per_share)
        max_oc = max(self.open_per_share, self.close_per_share)
        if self.low_per_share > min_oc:
            raise ValueError(f"low_per_share ({self.low_per_share}) > min(open, close) ({min_oc})")
        if max_oc > self.high_per_share:
            raise ValueError(
                f"high_per_share ({self.high_per_share}) < max(open, close) ({max_oc})"
            )
        if self.iv30_decimal is not None:
            _check_num(self.iv30_decimal, "iv30_decimal", positive=True)


@dataclass(frozen=True, slots=True)
class EarningsReport:
    """Quarterly earnings release record for a target or peer issuer."""

    event_id: str
    ticker: str
    role: CompanyRole
    fiscal_quarter: str
    report_date: date
    session: ReportSession
    eps_estimate_per_share: float
    eps_actual_per_share: float
    revenue_estimate_millions: float | None = None
    revenue_actual_millions: float | None = None
    guidance_estimate_millions: float | None = None
    guidance_actual_millions: float | None = None

    def __post_init__(self) -> None:
        _check_attrs(
            self,
            non_empty=("event_id", "ticker", "fiscal_quarter"),
            finite=("eps_estimate_per_share", "eps_actual_per_share"),
        )
        _check_paired_positive(
            self.revenue_estimate_millions, self.revenue_actual_millions, "revenue"
        )
        _check_paired_positive(
            self.guidance_estimate_millions, self.guidance_actual_millions, "guidance"
        )

    @property
    def eps_surprise_decimal(self) -> float:
        return (self.eps_actual_per_share - self.eps_estimate_per_share) / max(
            abs(self.eps_estimate_per_share), 0.10
        )

    @property
    def revenue_surprise_decimal(self) -> float | None:
        return _rel_surprise(self.revenue_estimate_millions, self.revenue_actual_millions)

    @property
    def guidance_surprise_decimal(self) -> float | None:
        return _rel_surprise(self.guidance_estimate_millions, self.guidance_actual_millions)


@dataclass(frozen=True, slots=True)
class OptionQuote:
    """Single option contract quote at an entry or exit snapshot."""

    ticker: str
    quote_date: date
    expiration_date: date
    snapshot: SnapshotKind
    option_type: OptionType
    strike_per_share: float
    bid_per_share: float
    ask_per_share: float
    iv_decimal: float
    underlying_spot_per_share: float
    dte_calendar: int
    volume_contracts: int = 0
    open_interest_contracts: int = 0

    def __post_init__(self) -> None:
        _check_attrs(
            self,
            non_empty=("ticker",),
            positive=("strike_per_share", "underlying_spot_per_share"),
            non_negative=("bid_per_share", "ask_per_share", "iv_decimal"),
            int_ge0=("volume_contracts", "open_interest_contracts"),
        )
        if self.bid_per_share > self.ask_per_share:
            raise ValueError(
                f"Crossed quote: bid ({self.bid_per_share}) > ask ({self.ask_per_share})"
            )
        expected_dte = (self.expiration_date - self.quote_date).days
        if expected_dte < 0 or self.dte_calendar != expected_dte:
            raise ValueError(f"dte_calendar ({self.dte_calendar}) != ({expected_dte}) >= 0")

    @property
    def mid_per_share(self) -> float:
        return 0.5 * (self.bid_per_share + self.ask_per_share)

    @property
    def half_spread_per_share(self) -> float:
        return 0.5 * (self.ask_per_share - self.bid_per_share)

    @property
    def t_years(self) -> float:
        return self.dte_calendar / 365.0


@dataclass(frozen=True, slots=True)
class OptionLeg:
    """Single executed option leg within a defined-risk multi-leg structure."""

    option_type: OptionType
    strike_per_share: float
    expiration_date: date
    contracts: int
    entry_bid_per_share: float
    entry_ask_per_share: float
    entry_iv_decimal: float | None = None

    def __post_init__(self) -> None:
        if self.contracts == 0:
            raise ValueError("contracts must be non-zero")
        _check_attrs(
            self,
            positive=("strike_per_share",),
            non_negative=("entry_bid_per_share", "entry_ask_per_share"),
        )
        if self.entry_bid_per_share > self.entry_ask_per_share:
            raise ValueError(
                f"Crossed leg quote: {self.entry_bid_per_share} > {self.entry_ask_per_share}"
            )
        if self.entry_iv_decimal is not None:
            _check_num(self.entry_iv_decimal, "entry_iv_decimal", non_negative=True)

    @property
    def is_long(self) -> bool:
        return self.contracts > 0

    @property
    def abs_contracts(self) -> int:
        return abs(self.contracts)

    @property
    def execution_price_per_share(self) -> float:
        return self.entry_ask_per_share if self.contracts > 0 else self.entry_bid_per_share

    @property
    def entry_cashflow_dollars(self) -> float:
        return -self.contracts * self.execution_price_per_share * CONTRACT_MULTIPLIER


@dataclass(frozen=True, slots=True)
class HistoricalEventRecord:
    """Completed historical target earnings event used for causal model training."""

    event_id: str
    ticker: str
    fiscal_quarter: str
    entry_date: date
    exit_date: date
    entry_spot_per_share: float
    exit_spot_per_share: float
    peer_reports: tuple[EarningsReport, ...]
    entry_implied_move_decimal: float | None = None

    def __post_init__(self) -> None:
        _check_attrs(
            self,
            non_empty=("event_id", "ticker", "fiscal_quarter"),
            positive=("entry_spot_per_share", "exit_spot_per_share"),
        )
        if self.entry_date >= self.exit_date:
            raise ValueError(f"entry_date ({self.entry_date}) >= exit_date ({self.exit_date})")
        if self.entry_implied_move_decimal is not None:
            _check_num(self.entry_implied_move_decimal, "entry_implied_move_decimal", positive=True)
        _check_peer_reports(self.peer_reports, self.ticker, self.entry_date)

    @property
    def realized_log_return(self) -> float:
        return math.log(self.exit_spot_per_share / self.entry_spot_per_share)

    @property
    def realized_simple_return(self) -> float:
        return self.exit_spot_per_share / self.entry_spot_per_share - 1.0


@dataclass(frozen=True, slots=True)
class EventContext:
    """Strict point-in-time snapshot passed to strategy engines for an event decision."""

    event_id: str
    ticker: str
    fiscal_quarter: str
    report_date: date
    report_session: ReportSession
    entry_date: date
    exit_date: date
    expiration_date: date
    entry_spot_per_share: float
    entry_iv30_decimal: float
    price_history: tuple[DailyBar, ...]
    entry_chain: tuple[OptionQuote, ...]
    peer_reports: tuple[EarningsReport, ...]
    training_observations: tuple[HistoricalEventRecord, ...]
    risk_free_rate_decimal: float = 0.045
    bankroll_dollars: float = 100_000.0
    max_risk_cap_dollars: float = DEFAULT_MAX_RISK_CAP_DOLLARS
    commission_per_contract_dollars: float = DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS
    cv_mode: CVMode = "pit"

    def __post_init__(self) -> None:
        _check_attrs(
            self,
            non_empty=("event_id", "ticker", "fiscal_quarter"),
            positive=(
                "entry_spot_per_share", "entry_iv30_decimal",
                "bankroll_dollars", "max_risk_cap_dollars",
            ),
            non_negative=("commission_per_contract_dollars",),
            finite=("risk_free_rate_decimal",),
        )
        if not (self.entry_date < self.exit_date <= self.expiration_date):
            raise ValueError(
                f"Expected entry ({self.entry_date}) < exit ({self.exit_date}) "
                f"<= expiration ({self.expiration_date})"
            )
        if self.report_session == "AMC":
            if not (self.entry_date <= self.report_date < self.exit_date):
                raise ValueError(
                    f"AMC report requires {self.entry_date}<={self.report_date}<{self.exit_date}"
                )
        elif not (self.entry_date < self.report_date <= self.exit_date):
            raise ValueError(
                f"BMO report requires {self.entry_date} < {self.report_date} <= {self.exit_date}"
            )

        prev_date: date | None = None
        for bar in self.price_history:
            if bar.ticker != self.ticker:
                raise ValueError(f"price_history bar ticker {bar.ticker!r} != {self.ticker!r}")
            if bar.trade_date > self.entry_date:
                raise ValueError(f"Lookahead bar: {bar.trade_date} > {self.entry_date}")
            if prev_date is not None and bar.trade_date <= prev_date:
                raise ValueError(f"Non-increasing bar dates: {prev_date} then {bar.trade_date}")
            prev_date = bar.trade_date
        if self.price_history:
            last_bar = self.price_history[-1]
            if last_bar.trade_date != self.entry_date:
                raise ValueError(f"Last bar date {last_bar.trade_date} != {self.entry_date}")
            if not math.isclose(
                last_bar.close_per_share, self.entry_spot_per_share, rel_tol=1e-9, abs_tol=1e-9
            ):
                raise ValueError(
                    f"Last close {last_bar.close_per_share} != spot {self.entry_spot_per_share}"
                )

        for q in self.entry_chain:
            if (q.ticker, q.quote_date, q.expiration_date) != (
                self.ticker, self.entry_date, self.expiration_date
            ):
                raise ValueError(
                    f"entry_chain metadata mismatch for ({q.ticker!r}, {q.quote_date}, "
                    f"{q.expiration_date})"
                )
            if q.snapshot != "entry":
                raise ValueError(f"entry_chain contains non-entry snapshot {q.snapshot!r}")

        _check_peer_reports(self.peer_reports, self.ticker, self.entry_date)
        for obs in self.training_observations:
            if self.cv_mode == "pit":
                if obs.event_id == self.event_id:
                    raise ValueError(f"PIT training must exclude {self.event_id!r}")
                if obs.exit_date > self.entry_date:
                    raise ValueError(
                        f"Non-causal PIT training {obs.event_id!r}: "
                        f"{obs.exit_date} > {self.entry_date}"
                    )
            elif self.cv_mode == "loo" and (
                obs.event_id == self.event_id or obs.entry_date == self.entry_date
            ):
                raise ValueError(f"LOO training_observations must exclude {self.event_id!r}")

    @property
    def entry_dte_calendar(self) -> int:
        return (self.expiration_date - self.entry_date).days

    @property
    def exit_dte_calendar(self) -> int:
        return (self.expiration_date - self.exit_date).days


@dataclass(frozen=True, slots=True)
class SignalForecast:
    """Point-in-time volatility and null-shrunk NIG predictive distribution summary."""

    rv20_annualized_decimal: float
    rv20_sample_count: int
    weekly_atm_iv_decimal: float
    stretch_rv20: float
    peer_signal_x: float
    nig_mean: float
    nig_scale: float
    nig_df: float
    kappa_n: float
    n_train_events: int
    p_null: float
    null_scale: float
    null_df: float
    null_mean: float = 0.0

    def __post_init__(self) -> None:
        _check_attrs(
            self,
            positive=(
                "rv20_annualized_decimal", "weekly_atm_iv_decimal", "stretch_rv20",
                "nig_scale", "nig_df", "kappa_n", "null_scale", "null_df",
            ),
            finite=("peer_signal_x", "nig_mean", "null_mean"),
            int_ge0=("rv20_sample_count", "n_train_events"),
        )
        if not math.isfinite(self.p_null) or not (0.0 <= self.p_null <= 1.0):
            raise ValueError(f"p_null must be in [0, 1], got {self.p_null!r}")

    @property
    def mixture_mean(self) -> float:
        return (1.0 - self.p_null) * self.nig_mean + self.p_null * self.null_mean


@dataclass(frozen=True, slots=True)
class TradeDecision:
    """Audited defined-risk options trade decision for a single earnings event."""

    event_id: str
    ticker: str
    entry_date: date
    strategy_name: str
    structure_name: str
    quantity_units: int
    legs: tuple[OptionLeg, ...]
    entry_debit_dollars: float
    round_trip_commission_dollars: float
    analytical_max_loss_dollars: float
    net_call_contracts: int
    expected_pnl_dollars: float
    ce_log_wealth_bps: float
    forecast: SignalForecast | None = None
    rationale: str = ""

    def __post_init__(self) -> None:
        _check_attrs(
            self,
            non_empty=("event_id", "ticker", "strategy_name", "structure_name"),
            finite=("entry_debit_dollars", "expected_pnl_dollars", "ce_log_wealth_bps"),
            non_negative=("round_trip_commission_dollars", "analytical_max_loss_dollars"),
            int_ge0=("quantity_units",),
        )
        computed_net_calls = sum(leg.contracts for leg in self.legs if leg.option_type == "call")
        if self.net_call_contracts < 0:
            raise ValueError(
                f"Zero net short calls invariant violated: {self.net_call_contracts}"
            )
        if self.net_call_contracts != computed_net_calls:
            raise ValueError(
                f"net_call_contracts ({self.net_call_contracts}) != call sum ({computed_net_calls})"
            )
        if self.structure_name == "NO_TRADE":
            if (
                self.quantity_units != 0
                or self.legs
                or (
                    self.entry_debit_dollars,
                    self.round_trip_commission_dollars,
                    self.analytical_max_loss_dollars,
                )
                != (0.0, 0.0, 0.0)
            ):
                raise ValueError("NO_TRADE decision must have zero units, legs, debit, fee, loss")
        elif self.quantity_units <= 0 or not self.legs:
            raise ValueError("Active TradeDecision requires quantity_units > 0 and non-empty legs")


def make_no_trade_decision(
    ctx: EventContext,
    strategy_name: str,
    rationale: str,
    *,
    forecast: SignalForecast | None = None,
) -> TradeDecision:
    """Construct a zero-risk ``NO_TRADE`` decision for ``ctx``."""
    return TradeDecision(
        ctx.event_id, ctx.ticker, ctx.entry_date, strategy_name, "NO_TRADE",
        0, (), 0.0, 0.0, 0.0, 0, 0.0, 0.0, forecast, rationale,
    )


@dataclass(frozen=True, slots=True)
class AuditIssue:
    """Structured record of a detected and deterministically handled vendor-data anomaly."""

    code: str
    table_name: str
    affected_rows: int
    detection_rule: str
    deterministic_fix: str
    ticker: str | None = None
    date_range: tuple[date, date] | None = None
    details: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _check_attrs(
            self, non_empty=("code", "table_name", "detection_rule", "deterministic_fix")
        )
        if self.affected_rows <= 0:
            raise ValueError(f"affected_rows must be > 0, got {self.affected_rows}")
        if self.date_range is not None and self.date_range[0] > self.date_range[1]:
            raise ValueError(f"date_range start {self.date_range[0]} > end {self.date_range[1]}")
