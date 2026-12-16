"""Structural 4-quarter forward calibration conditioned on the frozen 16Q seed=42 posterior.

Evaluates 4-quarter out-of-sample forward P/L distributions across structural-break
regimes (``break_0pct``, ``break_25pct``, ``break_100pct``) using a vectorized
out-of-sample market-state pool where every pool state is solved ONCE against the
exact frozen 16-quarter ``world_a_full`` (seed=42) ``NIGPosterior`` and priced via
exact vectorized mark-to-market option grids.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from src.data.forensics_loader import to_daily_bars, to_earnings_reports, to_option_quotes
from src.models.ensemble import build_event_context
from src.models.nig_peer import (
    NIGPosterior,
    NIGPrior,
    compute_raw_peer_composite,
    fit_nig_posterior,
)
from src.pricing import SmileModel, fit_entry_smile, price_exit_option_grid
from src.risk import audit_structure_risk, evaluate_mark_to_market_pnl_grid
from src.schemas import (
    DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
    EventContext,
    HistoricalEventRecord,
    OptionLeg,
    TradeDecision,
)
from src.sim.market_generator import GeneratorConfig, generate_market
from src.strategy.continuous_vol_ramp import ContinuousVolRamp
from src.strategy.kelly_optimizer import KellyConfig, KellyStructureOptimizer

DEFAULT_OUT_PATH: Path = Path(__file__).resolve().parent / "artifacts" / "forward_calibration.json"

REGIMES: tuple[tuple[str, float], ...] = (
    ("break_0pct", 0.0),
    ("break_25pct", 0.25),
    ("break_100pct", 1.0),
)

VOL_STRUCTURES: frozenset[str] = frozenset(
    {
        "long_atm_straddle",
        "long_otm_strangle",
        "short_iron_condor",
        "short_iron_butterfly",
    }
)

_N_HISTOGRAM_BINS: int = 40
_FORWARD_RETURN_CLIP: float = 0.35


@dataclass(frozen=True, slots=True)
class PoolState:
    """Pre-solved out-of-sample forward market state conditioned on frozen ``hist_16``."""

    pool_index: int
    event_id: str
    entry_spot_per_share: float
    exit_dte_calendar: int
    risk_free_rate_decimal: float
    commission_per_contract_dollars: float
    peer_signal_x: float
    smile: SmileModel
    decisions: dict[str, TradeDecision]


def _extract_completed_history_16(
    *,
    seed: int = 42,
    n_quarters: int = 16,
) -> tuple[tuple[HistoricalEventRecord, ...], NIGPosterior]:
    """Generate ``world_a_full`` (16Q, seed=42) and extract all 16 completed observations."""
    market = generate_market(
        GeneratorConfig(
            world="world_a_full",
            n_quarters=n_quarters,
            seed=seed,
            start_year=2022,
            start_quarter=1,
        ),
        corrupt=False,
    )
    bars = to_daily_bars(market.daily_bars)
    earns = to_earnings_reports(market.earnings)
    chains = to_option_quotes(market.option_chains)

    target_events = sorted(
        (r for r in earns if r.role == "target"),
        key=lambda r: (r.report_date, r.event_id),
    )
    # Build the last event in full_in_sample mode to obtain all 16 HistoricalEventRecords cleanly.
    last_ctx = build_event_context(
        bars,
        earns,
        chains,
        target_event_id=target_events[-1].event_id,
        cv_mode="full_in_sample",
    )
    hist_16 = last_ctx.training_observations
    if len(hist_16) != n_quarters:
        raise RuntimeError(f"Expected {n_quarters} historical records, got {len(hist_16)}")
    posterior = fit_nig_posterior(hist_16, prior=NIGPrior())
    return hist_16, posterior


def _build_forward_pool(
    hist_16: tuple[HistoricalEventRecord, ...],
    posterior: NIGPosterior,
    *,
    pool_size: int,
) -> list[PoolState]:
    """Generate ``pool_size`` out-of-sample states and solve all 3 strategies once per state."""
    strategies: dict[str, ContinuousVolRamp | KellyStructureOptimizer] = {
        "continuous_vol_ramp": ContinuousVolRamp(),
        "kelly_naive": KellyStructureOptimizer(
            KellyConfig(p_null=0.0, strategy_name="kelly_naive")
        ),
        "kelly_null_shrunk": KellyStructureOptimizer(
            KellyConfig(p_null=0.30, strategy_name="kelly_null_shrunk")
        ),
    }

    n_blocks = math.ceil(pool_size / 16)
    pool_states: list[PoolState] = []

    for block_idx in range(n_blocks):
        if len(pool_states) >= pool_size:
            break
        block_seed = 10_000 + block_idx
        market = generate_market(
            GeneratorConfig(
                world="world_a_full",
                n_quarters=16,
                seed=block_seed,
                start_year=2026,
                start_quarter=2,
            ),
            corrupt=False,
        )
        bars = to_daily_bars(market.daily_bars)
        earns = to_earnings_reports(market.earnings)
        chains = to_option_quotes(market.option_chains)

        target_events = sorted(
            (r for r in earns if r.role == "target"),
            key=lambda r: (r.report_date, r.event_id),
        )
        for ev in target_events:
            if len(pool_states) >= pool_size:
                break
            raw_ctx = build_event_context(
                bars,
                earns,
                chains,
                target_event_id=ev.event_id,
                cv_mode="pit",
            )
            # Re-bind EventContext with the exact frozen hist_16 (NEVER the pool's own history).
            pool_ctx = EventContext(
                event_id=f"POOL{block_idx:02d}_{raw_ctx.event_id}",
                ticker=raw_ctx.ticker,
                fiscal_quarter=raw_ctx.fiscal_quarter,
                report_date=raw_ctx.report_date,
                report_session=raw_ctx.report_session,
                entry_date=raw_ctx.entry_date,
                exit_date=raw_ctx.exit_date,
                expiration_date=raw_ctx.expiration_date,
                entry_spot_per_share=raw_ctx.entry_spot_per_share,
                entry_iv30_decimal=raw_ctx.entry_iv30_decimal,
                price_history=raw_ctx.price_history,
                entry_chain=raw_ctx.entry_chain,
                peer_reports=raw_ctx.peer_reports,
                training_observations=hist_16,
                risk_free_rate_decimal=raw_ctx.risk_free_rate_decimal,
                bankroll_dollars=raw_ctx.bankroll_dollars,
                max_risk_cap_dollars=raw_ctx.max_risk_cap_dollars,
                commission_per_contract_dollars=raw_ctx.commission_per_contract_dollars,
                cv_mode="pit",
            )

            raw_comp = compute_raw_peer_composite(pool_ctx.peer_reports)
            x_val = raw_comp / posterior.composite_rms_scale
            smile = fit_entry_smile(
                pool_ctx.entry_chain,
                pool_ctx.entry_spot_per_share,
                pool_ctx.entry_iv30_decimal,
            )

            decisions: dict[str, TradeDecision] = {}
            for strat_name, engine in strategies.items():
                dec = engine.decide(pool_ctx)
                if dec.structure_name != "NO_TRADE":
                    audit_structure_risk(
                        dec.legs,
                        max_risk_cap_dollars=pool_ctx.max_risk_cap_dollars,
                        commission_per_contract_dollars=pool_ctx.commission_per_contract_dollars,
                        strict=True,
                    )
                decisions[strat_name] = dec

            pool_states.append(
                PoolState(
                    pool_index=len(pool_states),
                    event_id=pool_ctx.event_id,
                    entry_spot_per_share=pool_ctx.entry_spot_per_share,
                    exit_dte_calendar=pool_ctx.exit_dte_calendar,
                    risk_free_rate_decimal=pool_ctx.risk_free_rate_decimal,
                    commission_per_contract_dollars=pool_ctx.commission_per_contract_dollars,
                    peer_signal_x=x_val,
                    smile=smile,
                    decisions=decisions,
                )
            )

    return pool_states


def _price_strategy_legs_on_spots(
    state: PoolState,
    legs: tuple[OptionLeg, ...],
    exit_spots: np.ndarray,
) -> np.ndarray:
    """Vectorized mark-to-market net P/L for a state's solved legs across ``exit_spots``."""
    bids_rows: list[np.ndarray] = []
    asks_rows: list[np.ndarray] = []
    for leg in legs:
        b_grid, a_grid, _ = price_exit_option_grid(
            state.smile,
            leg.option_type,
            leg.strike_per_share,
            exit_spots,
            state.exit_dte_calendar,
            state.risk_free_rate_decimal,
            term_structure_crush_ratio=1.0,
        )
        bids_rows.append(b_grid)
        asks_rows.append(a_grid)

    return evaluate_mark_to_market_pnl_grid(
        legs,
        np.vstack(bids_rows),
        np.vstack(asks_rows),
        commission_per_contract_dollars=state.commission_per_contract_dollars,
    )


def _summarize_paths(
    pnl_4q: np.ndarray,
    trade_rate: float,
    directional_share: float,
) -> dict[str, Any]:
    std_val = float(np.std(pnl_4q))
    if std_val > 1e-12:
        skew_val = float(stats.skew(pnl_4q))
        if not math.isfinite(skew_val):
            skew_val = 0.0
    else:
        skew_val = 0.0

    counts, edges = np.histogram(pnl_4q, bins=_N_HISTOGRAM_BINS)
    return {
        "expected_pnl": round(float(np.mean(pnl_4q)), 2),
        "median": round(float(np.median(pnl_4q)), 2),
        "std": round(std_val, 2),
        "p05": round(float(np.percentile(pnl_4q, 5.0)), 2),
        "p25": round(float(np.percentile(pnl_4q, 25.0)), 2),
        "p75": round(float(np.percentile(pnl_4q, 75.0)), 2),
        "p95": round(float(np.percentile(pnl_4q, 95.0)), 2),
        "prob_loss": round(float(np.mean(pnl_4q < 0.0)), 6),
        "skewness": round(skew_val, 4),
        "trade_rate": round(trade_rate, 4),
        "directional_share": round(directional_share, 4),
        "histogram": {
            "bin_edges": [round(float(x), 2) for x in edges],
            "counts": [int(c) for c in counts],
        },
    }


def run_forward_calibration(
    *,
    n_paths: int = 10_000,
    pool_size: int = 128,
    seed: int = 42,
    out_path: Path | None = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    """Run 4-quarter structural-break forward calibration and optionally freeze to JSON."""
    if n_paths < 1:
        raise ValueError(f"n_paths must be >= 1, got {n_paths}")
    if pool_size < 1:
        raise ValueError(f"pool_size must be >= 1, got {pool_size}")

    hist_16, posterior = _extract_completed_history_16(seed=42, n_quarters=16)
    pool_states = _build_forward_pool(hist_16, posterior, pool_size=pool_size)

    x_pool = np.asarray([st.peer_signal_x for st in pool_states], dtype=np.float64)
    spot_pool = np.asarray([st.entry_spot_per_share for st in pool_states], dtype=np.float64)
    strat_names = ("continuous_vol_ramp", "kelly_naive", "kelly_null_shrunk")

    # Precompute static pool-level trade flags per strategy for fast vectorized rate computation.
    is_trade_pool: dict[str, np.ndarray] = {}
    is_dir_pool: dict[str, np.ndarray] = {}
    for s_name in strat_names:
        is_trade_pool[s_name] = np.asarray(
            [st.decisions[s_name].structure_name != "NO_TRADE" for st in pool_states],
            dtype=np.bool_,
        )
        is_dir_pool[s_name] = np.asarray(
            [
                st.decisions[s_name].structure_name != "NO_TRADE"
                and st.decisions[s_name].structure_name not in VOL_STRUCTURES
                for st in pool_states
            ],
            dtype=np.bool_,
        )

    regimes_out: dict[str, Any] = {}
    n_quarters_fwd = 4

    for r_idx, (regime_name, p_break) in enumerate(REGIMES):
        rng = np.random.default_rng(seed + r_idx * 1000)

        is_broken = rng.random(n_paths) < p_break
        pool_idx = rng.integers(0, pool_size, size=(n_paths, n_quarters_fwd))
        z_mat = rng.standard_normal(size=(n_paths, n_quarters_fwd))

        # Intact: sigma2 ~ InvGamma(nu_n/2, nu_n*s_n^2/2), beta ~ N(beta_n, sigma/sqrt(kappa_n))
        sigma2_intact = (0.5 * posterior.nu_n * (posterior.s_n**2)) / rng.gamma(
            shape=0.5 * posterior.nu_n, scale=1.0, size=n_paths
        )
        sigma_intact = np.sqrt(sigma2_intact)
        beta_intact = posterior.beta_n + rng.standard_normal(size=n_paths) * np.sqrt(
            sigma2_intact / posterior.kappa_n
        )

        # Broken: sigma2_null ~ InvGamma(null_df/2, null_df*null_scale^2/2), beta = 0
        sigma2_null = (0.5 * posterior.null_df * (posterior.null_scale**2)) / rng.gamma(
            shape=0.5 * posterior.null_df, scale=1.0, size=n_paths
        )
        sigma_null = np.sqrt(sigma2_null)

        beta_path = np.where(is_broken, 0.0, beta_intact)[:, None]
        sigma_path = np.where(is_broken, sigma_null, sigma_intact)[:, None]

        x_drawn = x_pool[pool_idx]
        r_drawn = np.clip(
            beta_path * x_drawn + sigma_path * z_mat,
            -_FORWARD_RETURN_CLIP,
            _FORWARD_RETURN_CLIP,
        )
        exit_spots_drawn = spot_pool[pool_idx] * np.exp(r_drawn)

        # Group flat indices by pool state m for vectorized mark-to-market option pricing.
        flat_pool_idx = pool_idx.ravel()
        flat_exit_spots = exit_spots_drawn.ravel()
        order = np.argsort(flat_pool_idx, kind="mergesort")
        sorted_pool_idx = flat_pool_idx[order]
        sorted_spots = flat_exit_spots[order]
        unique_m, split_starts, counts_m = np.unique(
            sorted_pool_idx, return_index=True, return_counts=True
        )

        regime_strats: dict[str, Any] = {}
        for s_name in strat_names:
            flat_pnl = np.zeros(flat_pool_idx.size, dtype=np.float64)
            for m_val, start_i, cnt in zip(unique_m, split_starts, counts_m, strict=True):
                state = pool_states[int(m_val)]
                dec = state.decisions[s_name]
                if dec.structure_name == "NO_TRADE" or not dec.legs:
                    continue
                end_i = int(start_i + cnt)
                spots_slice = sorted_spots[int(start_i) : end_i]
                pnl_slice = _price_strategy_legs_on_spots(state, dec.legs, spots_slice)
                flat_pnl[order[int(start_i) : end_i]] = pnl_slice

            pnl_4q = flat_pnl.reshape(n_paths, n_quarters_fwd).sum(axis=1)
            drawn_trades = is_trade_pool[s_name][pool_idx]
            drawn_dirs = is_dir_pool[s_name][pool_idx]
            total_slots = float(n_paths * n_quarters_fwd)
            total_trades = float(np.sum(drawn_trades))
            trade_rate = total_trades / total_slots if total_slots > 0 else 0.0
            dir_share = float(np.sum(drawn_dirs)) / total_trades if total_trades > 0 else 0.0

            regime_strats[s_name] = _summarize_paths(pnl_4q, trade_rate, dir_share)

        regimes_out[regime_name] = {
            "p_break": p_break,
            "realized_break_rate": round(float(np.mean(is_broken)), 6),
            "strategies": regime_strats,
        }

    payload: dict[str, Any] = {
        "metadata": {
            "generated_utc": datetime.now(tz=UTC).isoformat(),
            "conditioning_world": "world_a_full",
            "conditioning_seed": 42,
            "conditioning_n_quarters": len(hist_16),
            "conditioning_max_exit_date": max(obs.exit_date for obs in hist_16).isoformat(),
            "n_paths": n_paths,
            "n_quarters_forward": n_quarters_fwd,
            "pool_size": pool_size,
            "seed": seed,
            "return_clip": _FORWARD_RETURN_CLIP,
            "commission_per_contract_dollars": DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
        },
        "posterior": {
            "n_obs": posterior.n_obs,
            "beta_n": round(posterior.beta_n, 6),
            "kappa_n": round(posterior.kappa_n, 6),
            "nu_n": round(posterior.nu_n, 6),
            "s_n": round(posterior.s_n, 6),
            "null_scale": round(posterior.null_scale, 6),
            "null_df": round(posterior.null_df, 6),
            "composite_rms_scale": round(posterior.composite_rms_scale, 6),
        },
        "regimes": regimes_out,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return payload


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run 4-quarter structural-break forward calibration."
    )
    parser.add_argument("--n-paths", type=int, default=10_000)
    parser.add_argument("--pool-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args(argv)

    res = run_forward_calibration(
        n_paths=args.n_paths,
        pool_size=args.pool_size,
        seed=args.seed,
        out_path=args.out,
    )
    print(f"Wrote forward calibration results to {args.out}")
    for regime_name, rdata in res["regimes"].items():
        strats = rdata["strategies"]
        summary = ", ".join(
            f"{s}: E[PnL]=${strats[s]['expected_pnl']:,.0f}, p05=${strats[s]['p05']:,.0f}, "
            f"P(<0)={strats[s]['prob_loss']:.3f}"
            for s in ("continuous_vol_ramp", "kelly_naive", "kelly_null_shrunk")
        )
        print(f"  {regime_name}: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
