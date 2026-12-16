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
    "world_a_full",
    "world_b_broken_peer",
    "world_c_fair_vol",
    "world_d_efficient_null",
]

CONTRACT_MULTIPLIER: int = 100
DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS: float = 0.65
DEFAULT_MAX_RISK_CAP_DOLLARS: float = 5_000.0


class AuditCode(StrEnum):
    """Structured vendor-data anomaly identifiers emitted by forensics_loader."""

    DUPLICATE_BAR = "DUPLICATE_BAR"
    MISSING_TRADING_DAY = "MISSING_TRADING_DAY"
    UNADJUSTED_SPLIT = "UNADJUSTED_SPLIT"
    PRESPLIT_ROUNDING_TIE = "PRESPLIT_ROUNDING_TIE"
    TICKER_RENAME = "TICKER_RENAME"
    CROSSED_QUOTE = "CROSSED_QUOTE"


def is_announcement_public(
    report_date: date,
    session: ReportSession,
    as_of_date: date,
) -> bool:
    """Return True iff an earnings report is strictly public by close on ``as_of_date``.

    Reports released before ``as_of_date`` are public. Same-day ``BMO`` (before
    market open) reports are public by entry close; same-day ``AMC`` (after
    market close) reports are strictly excluded.
    """
    return report_date < as_of_date or (report_date == as_of_date and session == "BMO")


def _require_non_empty(value: str, name: str) -> None:
    if not value or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_finite(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


def _require_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")


def _require_non_negative(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")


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
        _require_non_empty(self.ticker, "ticker")
        _require_positive(self.open_per_share, "open_per_share")
        _require_positive(self.high_per_share, "high_per_share")
        _require_positive(self.low_per_share, "low_per_share")
        _require_positive(self.close_per_share, "close_per_share")
        if self.low_per_share > min(self.open_per_share, self.close_per_share):
            raise ValueError(
                f"low_per_share ({self.low_per_share}) exceeds min(open, close) "
                f"({min(self.open_per_share, self.close_per_share)})"
            )
        if max(self.open_per_share, self.close_per_share) > self.high_per_share:
            raise ValueError(
                f"max(open, close) ({max(self.open_per_share, self.close_per_share)}) "
                f"exceeds high_per_share ({self.high_per_share})"
            )
        if self.volume_shares < 0:
            raise ValueError(f"volume_shares must be >= 0, got {self.volume_shares}")
        if self.iv30_decimal is not None:
            _require_positive(self.iv30_decimal, "iv30_decimal")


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
        _require_non_empty(self.event_id, "event_id")
        _require_non_empty(self.ticker, "ticker")
        _require_non_empty(self.fiscal_quarter, "fiscal_quarter")
        _require_finite(self.eps_estimate_per_share, "eps_estimate_per_share")
        _require_finite(self.eps_actual_per_share, "eps_actual_per_share")
        has_rev_est = self.revenue_estimate_millions is not None
        has_rev_act = self.revenue_actual_millions is not None
        if has_rev_est != has_rev_act:
            raise ValueError(
                "revenue_estimate_millions and revenue_actual_millions must be "
                "both None or both set"
            )
        if self.revenue_estimate_millions is not None:
            _require_positive(self.revenue_estimate_millions, "revenue_estimate_millions")
        if self.revenue_actual_millions is not None:
            _require_positive(self.revenue_actual_millions, "revenue_actual_millions")
        has_guide_est = self.guidance_estimate_millions is not None
        has_guide_act = self.guidance_actual_millions is not None
        if has_guide_est != has_guide_act:
            raise ValueError(
                "guidance_estimate_millions and guidance_actual_millions must be "
                "both None or both set"
            )
        if self.guidance_estimate_millions is not None:
            _require_positive(self.guidance_estimate_millions, "guidance_estimate_millions")
        if self.guidance_actual_millions is not None:
            _require_positive(self.guidance_actual_millions, "guidance_actual_millions")

    @property
    def eps_surprise_decimal(self) -> float:
        return (self.eps_actual_per_share - self.eps_estimate_per_share) / max(
            abs(self.eps_estimate_per_share), 0.10
        )

    @property
    def revenue_surprise_decimal(self) -> float | None:
        if self.revenue_estimate_millions is None or self.revenue_actual_millions is None:
            return None
        return (
            self.revenue_actual_millions - self.revenue_estimate_millions
        ) / self.revenue_estimate_millions

    @property
    def guidance_surprise_decimal(self) -> float | None:
        if self.guidance_estimate_millions is None or self.guidance_actual_millions is None:
            return None
        return (
            self.guidance_actual_millions - self.guidance_estimate_millions
        ) / self.guidance_estimate_millions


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
        _require_non_empty(self.ticker, "ticker")
        _require_positive(self.strike_per_share, "strike_per_share")
        _require_positive(self.underlying_spot_per_share, "underlying_spot_per_share")
        _require_non_negative(self.bid_per_share, "bid_per_share")
        _require_non_negative(self.ask_per_share, "ask_per_share")
        if self.bid_per_share > self.ask_per_share:
            raise ValueError(
                f"Crossed quote: bid_per_share ({self.bid_per_share}) > "
                f"ask_per_share ({self.ask_per_share})"
            )
        _require_non_negative(self.iv_decimal, "iv_decimal")
        expected_dte = (self.expiration_date - self.quote_date).days
        if expected_dte < 0 or self.dte_calendar != expected_dte:
            raise ValueError(
                f"dte_calendar ({self.dte_calendar}) must equal "
                f"(expiration_date - quote_date).days ({expected_dte}) >= 0"
            )
        if self.volume_contracts < 0:
            raise ValueError(f"volume_contracts must be >= 0, got {self.volume_contracts}")
        if self.open_interest_contracts < 0:
            raise ValueError(
                f"open_interest_contracts must be >= 0, got {self.open_interest_contracts}"
            )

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
        _require_positive(self.strike_per_share, "strike_per_share")
        _require_non_negative(self.entry_bid_per_share, "entry_bid_per_share")
        _require_non_negative(self.entry_ask_per_share, "entry_ask_per_share")
        if self.entry_bid_per_share > self.entry_ask_per_share:
            raise ValueError(
                f"Crossed leg quote: entry_bid_per_share ({self.entry_bid_per_share}) > "
                f"entry_ask_per_share ({self.entry_ask_per_share})"
            )
        if self.entry_iv_decimal is not None:
            _require_non_negative(self.entry_iv_decimal, "entry_iv_decimal")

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
        _require_non_empty(self.event_id, "event_id")
        _require_non_empty(self.ticker, "ticker")
        _require_non_empty(self.fiscal_quarter, "fiscal_quarter")
        if self.entry_date >= self.exit_date:
            raise ValueError(
                f"entry_date ({self.entry_date}) must be strictly before "
                f"exit_date ({self.exit_date})"
            )
        _require_positive(self.entry_spot_per_share, "entry_spot_per_share")
        _require_positive(self.exit_spot_per_share, "exit_spot_per_share")
        if self.entry_implied_move_decimal is not None:
            _require_positive(self.entry_implied_move_decimal, "entry_implied_move_decimal")
        for report in self.peer_reports:
            if report.ticker == self.ticker:
                raise ValueError(
                    f"peer_reports must not contain target ticker {self.ticker!r}"
                )
            if not is_announcement_public(report.report_date, report.session, self.entry_date):
                raise ValueError(
                    f"Non-public peer report {report.event_id!r} "
                    f"({report.report_date} {report.session}) for entry_date {self.entry_date}"
                )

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
        _require_non_empty(self.event_id, "event_id")
        _require_non_empty(self.ticker, "ticker")
        _require_non_empty(self.fiscal_quarter, "fiscal_quarter")
        _require_positive(self.entry_spot_per_share, "entry_spot_per_share")
        _require_positive(self.entry_iv30_decimal, "entry_iv30_decimal")
        _require_positive(self.bankroll_dollars, "bankroll_dollars")
        _require_positive(self.max_risk_cap_dollars, "max_risk_cap_dollars")
        _require_finite(self.risk_free_rate_decimal, "risk_free_rate_decimal")
        _require_non_negative(
            self.commission_per_contract_dollars, "commission_per_contract_dollars"
        )

        if not (self.entry_date < self.exit_date <= self.expiration_date):
            raise ValueError(
                f"Expected entry_date ({self.entry_date}) < exit_date ({self.exit_date}) "
                f"<= expiration_date ({self.expiration_date})"
            )
        if self.report_session == "AMC":
            if not (self.entry_date <= self.report_date < self.exit_date):
                raise ValueError(
                    f"AMC report requires entry_date ({self.entry_date}) <= "
                    f"report_date ({self.report_date}) < exit_date ({self.exit_date})"
                )
        elif not (self.entry_date < self.report_date <= self.exit_date):
            raise ValueError(
                f"BMO report requires entry_date ({self.entry_date}) < "
                f"report_date ({self.report_date}) <= exit_date ({self.exit_date})"
            )

        prev_date: date | None = None
        for bar in self.price_history:
            if bar.ticker != self.ticker:
                raise ValueError(
                    f"price_history bar ticker {bar.ticker!r} != target {self.ticker!r}"
                )
            if bar.trade_date > self.entry_date:
                raise ValueError(
                    f"Lookahead bar in price_history: {bar.trade_date} > {self.entry_date}"
                )
            if prev_date is not None and bar.trade_date <= prev_date:
                raise ValueError(
                    f"price_history dates must be strictly increasing: "
                    f"{prev_date} then {bar.trade_date}"
                )
            prev_date = bar.trade_date
        if self.price_history:
            last_bar = self.price_history[-1]
            if last_bar.trade_date != self.entry_date:
                raise ValueError(
                    f"Last price_history bar date ({last_bar.trade_date}) must equal "
                    f"entry_date ({self.entry_date})"
                )
            if not math.isclose(
                last_bar.close_per_share,
                self.entry_spot_per_share,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    f"Last price_history close ({last_bar.close_per_share}) does not match "
                    f"entry_spot_per_share ({self.entry_spot_per_share})"
                )

        for quote in self.entry_chain:
            if quote.ticker != self.ticker:
                raise ValueError(
                    f"entry_chain quote ticker {quote.ticker!r} != target {self.ticker!r}"
                )
            if quote.quote_date != self.entry_date:
                raise ValueError(
                    f"entry_chain quote_date ({quote.quote_date}) != entry_date ({self.entry_date})"
                )
            if quote.expiration_date != self.expiration_date:
                raise ValueError(
                    f"entry_chain expiration_date ({quote.expiration_date}) != "
                    f"context expiration_date ({self.expiration_date})"
                )
            if quote.snapshot != "entry":
                raise ValueError(
                    f"entry_chain contains non-entry snapshot {quote.snapshot!r}"
                )

        for report in self.peer_reports:
            if report.ticker == self.ticker:
                raise ValueError(
                    f"peer_reports must not contain target ticker {self.ticker!r}"
                )
            if not is_announcement_public(report.report_date, report.session, self.entry_date):
                raise ValueError(
                    f"Non-public peer report {report.event_id!r} "
                    f"({report.report_date} {report.session}) for entry_date {self.entry_date}"
                )

        for obs in self.training_observations:
            if self.cv_mode == "pit":
                if obs.event_id == self.event_id:
                    raise ValueError(
                        f"PIT training_observations must exclude current event {self.event_id!r}"
                    )
                if obs.exit_date > self.entry_date:
                    raise ValueError(
                        f"Non-causal PIT training observation {obs.event_id!r}: "
                        f"exit_date ({obs.exit_date}) > entry_date ({self.entry_date})"
                    )
            elif self.cv_mode == "loo" and (
                obs.event_id == self.event_id or obs.entry_date == self.entry_date
            ):
                raise ValueError(
                    f"LOO training_observations must exclude current event {self.event_id!r}"
                )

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
        _require_positive(self.rv20_annualized_decimal, "rv20_annualized_decimal")
        _require_positive(self.weekly_atm_iv_decimal, "weekly_atm_iv_decimal")
        _require_positive(self.stretch_rv20, "stretch_rv20")
        _require_finite(self.peer_signal_x, "peer_signal_x")
        _require_finite(self.nig_mean, "nig_mean")
        _require_positive(self.nig_scale, "nig_scale")
        _require_positive(self.nig_df, "nig_df")
        _require_positive(self.kappa_n, "kappa_n")
        _require_positive(self.null_scale, "null_scale")
        _require_positive(self.null_df, "null_df")
        _require_finite(self.null_mean, "null_mean")
        if not math.isfinite(self.p_null) or not (0.0 <= self.p_null <= 1.0):
            raise ValueError(f"p_null must be in [0, 1], got {self.p_null!r}")
        if self.rv20_sample_count < 0:
            raise ValueError(f"rv20_sample_count must be >= 0, got {self.rv20_sample_count}")
        if self.n_train_events < 0:
            raise ValueError(f"n_train_events must be >= 0, got {self.n_train_events}")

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
        _require_non_empty(self.event_id, "event_id")
        _require_non_empty(self.ticker, "ticker")
        _require_non_empty(self.strategy_name, "strategy_name")
        _require_non_empty(self.structure_name, "structure_name")
        _require_finite(self.entry_debit_dollars, "entry_debit_dollars")
        _require_non_negative(
            self.round_trip_commission_dollars, "round_trip_commission_dollars"
        )
        _require_non_negative(self.analytical_max_loss_dollars, "analytical_max_loss_dollars")
        _require_finite(self.expected_pnl_dollars, "expected_pnl_dollars")
        _require_finite(self.ce_log_wealth_bps, "ce_log_wealth_bps")
        if self.quantity_units < 0:
            raise ValueError(f"quantity_units must be >= 0, got {self.quantity_units}")
        computed_net_calls = sum(
            leg.contracts for leg in self.legs if leg.option_type == "call"
        )
        if self.net_call_contracts < 0:
            raise ValueError(
                "Zero net short calls invariant violated: "
                f"net_call_contracts={self.net_call_contracts}"
            )
        if self.net_call_contracts != computed_net_calls:
            raise ValueError(
                f"net_call_contracts ({self.net_call_contracts}) != "
                f"sum of call leg contracts ({computed_net_calls})"
            )
        if self.structure_name == "NO_TRADE":
            if self.quantity_units != 0 or len(self.legs) != 0:
                raise ValueError("NO_TRADE decision must have quantity_units == 0 and empty legs")
            if (
                self.entry_debit_dollars != 0.0
                or self.round_trip_commission_dollars != 0.0
                or self.analytical_max_loss_dollars != 0.0
            ):
                raise ValueError(
                    "NO_TRADE decision must have zero debit, commission, and max loss"
                )
        elif self.quantity_units <= 0 or len(self.legs) == 0:
            raise ValueError(
                "Active TradeDecision (structure_name != 'NO_TRADE') must have "
                "quantity_units > 0 and non-empty legs"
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
        _require_non_empty(self.code, "code")
        _require_non_empty(self.table_name, "table_name")
        _require_non_empty(self.detection_rule, "detection_rule")
        _require_non_empty(self.deterministic_fix, "deterministic_fix")
        if self.affected_rows <= 0:
            raise ValueError(f"affected_rows must be > 0, got {self.affected_rows}")
        if self.date_range is not None and self.date_range[0] > self.date_range[1]:
            raise ValueError(
                f"date_range start ({self.date_range[0]}) > end ({self.date_range[1]})"
            )
