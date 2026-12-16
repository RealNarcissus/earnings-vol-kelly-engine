"""Structural 4-quarter forward calibration across multi-seed 16-quarter conditioning histories.

Conditioning defaults to **12 independent 16-quarter World-A histories** (``seeds=42..53``).
Each forward pool state is bound to one complete ``hist_16`` snapshot under ``cv_mode="pit"``
so every strategy decision carries exact schema-valid ``n_train = 16`` estimation uncertainty
(``nu_n = 20``) without artificial history pooling and without single-seed (``seed=42``) luck.

Four explicit regimes separate peer-signal breaks from full market efficiency:

- ``break_0pct``: Intact World-A pool (active peer signal + volatility recency), realized
  ``(sigma^2, beta)`` drawn from each conditioning seed's posterior.
- ``break_25pct``: 25% peer-break mixture on the World-A pool. Broken paths set ``beta = 0``
  and draw posterior null Student-t shocks whose variance is matched to the unconditional
  true event standard deviation ``UNCONDITIONAL_JUMP_STD`` (``0.0684``).
- ``break_100pct_peer``: 100% peer break (``beta = 0``) on the World-A pool with
  variance-matched World-B null shocks (marginal std ``0.0684``), isolating residual
  volatility-timing P/L under broken peer read-through.
- ``break_100pct_full_efficiency``: True World-D full-efficiency null pool
  (``world_d_efficient_null``, fair vol and zero peer signal) with realized holding returns
  drawn at each state's exact market-implied holding variance ``var_hold`` and centered
  martingale-wise around ``r_f * dt_hold`` (zero volatility-mismatch subsidy).
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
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
from src.pricing import (
    SmileModel,
    fit_entry_smile,
    predict_exit_atm_iv,
    price_exit_option_grid,
)
from src.risk import evaluate_mark_to_market_pnl_grid
from src.schemas import (
    DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
    EventContext,
    HistoricalEventRecord,
    OptionLeg,
    TradeDecision,
    WorldName,
)
from src.sim.market_generator import (
    UNCONDITIONAL_JUMP_STD,
    GeneratorConfig,
    generate_market,
)
from src.strategy.continuous_vol_ramp import ContinuousVolRamp
from src.strategy.kelly_optimizer import KellyConfig, KellyStructureOptimizer

DEFAULT_OUT_PATH: Path = Path(__file__).resolve().parent / "artifacts" / "forward_calibration.json"

DEFAULT_CONDITIONING_SEEDS: tuple[int, ...] = tuple(range(42, 54))
DEFAULT_POOL_SIZE: int = 128

_FORWARD_START_YEAR: int = 2026
_FORWARD_START_QUARTER: int = 2
_FORWARD_BLOCK_SEED_BASE: int = 10_000
_FORWARD_N_QUARTERS: int = 4
_VARIANCE_MATCH_TARGET_STD: float = float(UNCONDITIONAL_JUMP_STD)

REGIMES: tuple[tuple[str, float], ...] = (
    ("break_0pct", 0.0),
    ("break_25pct", 0.25),
    ("break_100pct_peer", 1.0),
    ("break_100pct_full_efficiency", 1.0),
)

_POOL_WORLD_BY_REGIME: dict[str, WorldName] = {
    "break_0pct": "world_a_full",
    "break_25pct": "world_a_full",
    "break_100pct_peer": "world_a_full",
    "break_100pct_full_efficiency": "world_d_efficient_null",
}

_SHOCK_MODEL_BY_REGIME: dict[str, str] = {
    "break_0pct": "posterior_intact",
    "break_25pct": "mixture_posterior_and_variance_matched_null",
    "break_100pct_peer": "variance_matched_world_b_null",
    "break_100pct_full_efficiency": "market_implied_holding_variance_martingale",
}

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
class ConditioningSnapshot:
    """One independent 16-quarter completed history and its fitted NIG posterior."""

    conditioning_seed: int
    hist_16: tuple[HistoricalEventRecord, ...]
    posterior: NIGPosterior


@dataclass(frozen=True, slots=True)
class PoolState:
    """Pre-solved out-of-sample forward market state conditioned on one ``hist_16`` snapshot."""

    pool_index: int
    conditioning_seed: int
    event_id: str
    entry_spot_per_share: float
    exit_dte_calendar: int
    holding_dt_years: float
    holding_var: float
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
    """Generate ``world_a_full`` (16Q, ``seed``) and extract all completed observations."""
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
    # Build the last event in full_in_sample mode to obtain all n_quarters records cleanly.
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


def _extract_conditioning_snapshots(
    *,
    conditioning_seeds: Sequence[int] = DEFAULT_CONDITIONING_SEEDS,
    n_quarters: int = 16,
) -> tuple[ConditioningSnapshot, ...]:
    """Extract one complete ``hist_16`` snapshot per conditioning seed."""
    seeds = tuple(int(s) for s in conditioning_seeds)
    if not seeds:
        raise ValueError("conditioning_seeds must contain at least one seed")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"conditioning_seeds must be unique, got {seeds}")

    snapshots: list[ConditioningSnapshot] = []
    for seed in seeds:
        hist_16, posterior = _extract_completed_history_16(seed=seed, n_quarters=n_quarters)
        snapshots.append(
            ConditioningSnapshot(
                conditioning_seed=seed,
                hist_16=hist_16,
                posterior=posterior,
            )
        )
    return tuple(snapshots)


def _variance_matched_null_scale(
    null_df: float,
    *,
    target_std: float = _VARIANCE_MATCH_TARGET_STD,
) -> float:
    """Student-t scale whose marginal std matches ``target_std`` for ``null_df``."""
    if not math.isfinite(null_df) or null_df <= 0.0:
        raise ValueError(f"null_df must be finite and > 0, got {null_df!r}")
    if not math.isfinite(target_std) or target_std <= 0.0:
        raise ValueError(f"target_std must be finite and > 0, got {target_std!r}")
    if null_df <= 2.0:
        return float(target_std)
    return float(target_std) * math.sqrt((null_df - 2.0) / null_df)


def _market_implied_holding_variance(
    smile: SmileModel,
    *,
    entry_dte_calendar: int,
    exit_dte_calendar: int,
) -> float:
    """Market-implied variance of the ``entry_date -> exit_date`` holding period."""
    if entry_dte_calendar <= 0:
        raise ValueError(f"entry_dte_calendar must be > 0, got {entry_dte_calendar}")
    if exit_dte_calendar < 0 or exit_dte_calendar > entry_dte_calendar:
        raise ValueError(
            f"exit_dte_calendar ({exit_dte_calendar}) must be in "
            f"[0, entry_dte_calendar={entry_dte_calendar}]"
        )
    exit_iv = predict_exit_atm_iv(smile, exit_dte_calendar, term_structure_crush_ratio=1.0)
    t_entry = entry_dte_calendar / 365.0
    t_exit = exit_dte_calendar / 365.0
    entry_total_var = (smile.iv0_entry_decimal**2) * t_entry
    exit_remaining_var = (exit_iv**2) * t_exit
    return max(0.0, entry_total_var - exit_remaining_var)


def _build_forward_pool(
    hist_16: tuple[HistoricalEventRecord, ...],
    posterior: NIGPosterior,
    *,
    pool_size: int,
    pool_world: WorldName = "world_a_full",
    conditioning_seed: int = 42,
    forward_seed: int = _FORWARD_BLOCK_SEED_BASE,
) -> list[PoolState]:
    """Generate ``pool_size`` out-of-sample states and solve all 3 strategies once per state."""
    if pool_size < 1:
        raise ValueError(f"pool_size must be >= 1, got {pool_size}")
    if posterior.n_obs != len(hist_16):
        raise ValueError(
            f"posterior.n_obs ({posterior.n_obs}) must match len(hist_16) ({len(hist_16)})"
        )

    strategies: dict[str, ContinuousVolRamp | KellyStructureOptimizer] = {
        "continuous_vol_ramp": ContinuousVolRamp(),
        "kelly_naive": KellyStructureOptimizer(
            KellyConfig(p_null=0.0, strategy_name="kelly_naive")
        ),
        "kelly_null_shrunk": KellyStructureOptimizer(
            KellyConfig(p_null=0.30, strategy_name="kelly_null_shrunk")
        ),
    }

    market = generate_market(
        GeneratorConfig(
            world=pool_world,
            n_quarters=pool_size,
            seed=forward_seed,
            start_year=_FORWARD_START_YEAR,
            start_quarter=_FORWARD_START_QUARTER,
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
    if len(target_events) < pool_size:
        raise RuntimeError(
            f"Expected {pool_size} target events in forward market, got {len(target_events)}"
        )

    pool_states: list[PoolState] = []
    for ev in target_events[:pool_size]:
        raw_ctx = build_event_context(
            bars,
            earns,
            chains,
            target_event_id=ev.event_id,
            cv_mode="pit",
        )
        # Re-bind EventContext with the exact conditioning snapshot (NEVER the pool's own history).
        pool_ctx = EventContext(
            event_id=f"POOL{conditioning_seed:03d}_{raw_ctx.event_id}",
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
        holding_var = _market_implied_holding_variance(
            smile,
            entry_dte_calendar=pool_ctx.entry_dte_calendar,
            exit_dte_calendar=pool_ctx.exit_dte_calendar,
        )
        holding_dt_years = (pool_ctx.exit_date - pool_ctx.entry_date).days / 365.0

        decisions: dict[str, TradeDecision] = {}
        for strat_name, engine in strategies.items():
            # Strategy engines run strict defined-risk audits internally on every executed trade.
            decisions[strat_name] = engine.decide(pool_ctx)

        pool_states.append(
            PoolState(
                pool_index=len(pool_states),
                conditioning_seed=conditioning_seed,
                event_id=pool_ctx.event_id,
                entry_spot_per_share=pool_ctx.entry_spot_per_share,
                exit_dte_calendar=pool_ctx.exit_dte_calendar,
                holding_dt_years=holding_dt_years,
                holding_var=holding_var,
                risk_free_rate_decimal=pool_ctx.risk_free_rate_decimal,
                commission_per_contract_dollars=pool_ctx.commission_per_contract_dollars,
                peer_signal_x=x_val,
                smile=smile,
                decisions=decisions,
            )
        )

    return pool_states


def _build_multi_seed_forward_pool(
    snapshots: Sequence[ConditioningSnapshot],
    *,
    pool_world: WorldName,
    pool_size: int,
) -> list[PoolState]:
    """Build a forward pool stratified evenly across independent conditioning snapshots."""
    if not snapshots:
        raise ValueError("snapshots must be non-empty")
    if pool_size < 1:
        raise ValueError(f"pool_size must be >= 1, got {pool_size}")

    n_snapshots = len(snapshots)
    base_count, remainder = divmod(pool_size, n_snapshots)
    pool_states: list[PoolState] = []
    for snapshot_idx, snapshot in enumerate(snapshots):
        block_size = base_count + (1 if snapshot_idx < remainder else 0)
        if block_size <= 0:
            continue
        block_states = _build_forward_pool(
            snapshot.hist_16,
            snapshot.posterior,
            pool_size=block_size,
            pool_world=pool_world,
            conditioning_seed=snapshot.conditioning_seed,
            forward_seed=_FORWARD_BLOCK_SEED_BASE + snapshot_idx,
        )
        for state in block_states:
            pool_states.append(replace(state, pool_index=len(pool_states)))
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
        bid_grid, ask_grid, _ = price_exit_option_grid(
            state.smile,
            leg.option_type,
            leg.strike_per_share,
            exit_spots,
            state.exit_dte_calendar,
            state.risk_free_rate_decimal,
            term_structure_crush_ratio=1.0,
        )
        bids_rows.append(bid_grid)
        asks_rows.append(ask_grid)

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


def _format_posterior(posterior: NIGPosterior) -> dict[str, Any]:
    return {
        "n_obs": int(posterior.n_obs),
        "beta_n": round(posterior.beta_n, 6),
        "kappa_n": round(posterior.kappa_n, 6),
        "nu_n": round(posterior.nu_n, 6),
        "s_n": round(posterior.s_n, 6),
        "null_scale": round(posterior.null_scale, 6),
        "null_df": round(posterior.null_df, 6),
        "composite_rms_scale": round(posterior.composite_rms_scale, 6),
    }


def _aggregate_posterior(snapshots: Sequence[ConditioningSnapshot]) -> dict[str, Any]:
    """Multi-seed average posterior summary normalized to per-state ``n_effective = 16``."""
    posteriors = [snapshot.posterior for snapshot in snapshots]
    if len(posteriors) == 1:
        return _format_posterior(posteriors[0])
    return {
        "n_obs": int(round(float(np.mean([p.n_obs for p in posteriors])))),
        "beta_n": round(float(np.mean([p.beta_n for p in posteriors])), 6),
        "kappa_n": round(float(np.mean([p.kappa_n for p in posteriors])), 6),
        "nu_n": round(float(np.mean([p.nu_n for p in posteriors])), 6),
        "s_n": round(float(np.mean([p.s_n for p in posteriors])), 6),
        "null_scale": round(float(np.mean([p.null_scale for p in posteriors])), 6),
        "null_df": round(float(np.mean([p.null_df for p in posteriors])), 6),
        "composite_rms_scale": round(
            float(np.mean([p.composite_rms_scale for p in posteriors])), 6
        ),
    }


def _posterior_diagnostics(snapshots: Sequence[ConditioningSnapshot]) -> dict[str, Any]:
    per_seed: list[dict[str, Any]] = []
    seed_42_entry: dict[str, Any] | None = None
    for snapshot in snapshots:
        posterior = snapshot.posterior
        if posterior.null_df > 2.0:
            null_marginal_std = posterior.null_scale * math.sqrt(
                posterior.null_df / (posterior.null_df - 2.0)
            )
        else:
            null_marginal_std = None
        entry = {
            "conditioning_seed": snapshot.conditioning_seed,
            **_format_posterior(posterior),
            "null_marginal_std": (
                round(null_marginal_std, 6) if null_marginal_std is not None else None
            ),
            "variance_matched_null_scale": round(
                _variance_matched_null_scale(posterior.null_df), 6
            ),
        }
        per_seed.append(entry)
        if snapshot.conditioning_seed == 42:
            seed_42_entry = entry
    return {
        "seed_42": seed_42_entry,
        "multi_seed_mean": _aggregate_posterior(snapshots),
        "per_seed": per_seed,
        "variance_match_target_std": round(_VARIANCE_MATCH_TARGET_STD, 6),
    }


def _pool_blocks_by_snapshot_seed(
    pool_states: Sequence[PoolState],
    snapshots: Sequence[ConditioningSnapshot],
) -> tuple[list[list[int]], np.ndarray]:
    """Return non-empty global-index blocks aligned with their snapshot indices."""
    by_seed: dict[int, list[int]] = {snap.conditioning_seed: [] for snap in snapshots}
    for state in pool_states:
        by_seed.setdefault(state.conditioning_seed, []).append(state.pool_index)

    blocks: list[list[int]] = []
    snapshot_indices: list[int] = []
    for snapshot_idx, snapshot in enumerate(snapshots):
        indices = by_seed[snapshot.conditioning_seed]
        if indices:
            blocks.append(indices)
            snapshot_indices.append(snapshot_idx)
    if not blocks:
        raise ValueError("pool_states contains no states matching the conditioning snapshots")
    return blocks, np.asarray(snapshot_indices, dtype=np.int64)


def _draw_pool_paths(
    rng: np.random.Generator,
    *,
    n_paths: int,
    n_quarters: int,
    blocks: Sequence[Sequence[int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Choose a conditioning block per path and sample its pool states over 4 quarters."""
    block_pick = rng.integers(0, len(blocks), size=n_paths)
    pool_idx = np.empty((n_paths, n_quarters), dtype=np.int64)
    for block_idx, global_indices in enumerate(blocks):
        rows = np.flatnonzero(block_pick == block_idx)
        if rows.size == 0:
            continue
        arr = np.asarray(global_indices, dtype=np.int64)
        local_idx = rng.integers(0, int(arr.size), size=(int(rows.size), n_quarters))
        pool_idx[rows] = arr[local_idx]
    return pool_idx, block_pick


def run_forward_calibration(
    *,
    n_paths: int = 10_000,
    pool_size: int = DEFAULT_POOL_SIZE,
    seed: int = 42,
    conditioning_seeds: Sequence[int] | None = None,
    out_path: Path | None = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    """Run 4-quarter structural-break forward calibration and optionally freeze to JSON."""
    if n_paths < 1:
        raise ValueError(f"n_paths must be >= 1, got {n_paths}")
    if pool_size < 1:
        raise ValueError(f"pool_size must be >= 1, got {pool_size}")

    seeds = (
        DEFAULT_CONDITIONING_SEEDS
        if conditioning_seeds is None
        else tuple(int(s) for s in conditioning_seeds)
    )
    snapshots = _extract_conditioning_snapshots(conditioning_seeds=seeds, n_quarters=16)
    if not snapshots:
        raise RuntimeError("conditioning snapshots must be non-empty")
    conditioning_n_quarters = len(snapshots[0].hist_16)

    # Solve both forward market pools once: World A (active vol recency) and World D (fair vol).
    pool_a = _build_multi_seed_forward_pool(
        snapshots, pool_world="world_a_full", pool_size=pool_size
    )
    pool_d = _build_multi_seed_forward_pool(
        snapshots, pool_world="world_d_efficient_null", pool_size=pool_size
    )
    pools_by_world: dict[WorldName, list[PoolState]] = {
        "world_a_full": pool_a,
        "world_d_efficient_null": pool_d,
    }

    strat_names = ("continuous_vol_ramp", "kelly_naive", "kelly_null_shrunk")
    regimes_out: dict[str, Any] = {}

    for r_idx, (regime_name, p_break) in enumerate(REGIMES):
        rng = np.random.default_rng(seed + r_idx * 1000)
        pool_world = _POOL_WORLD_BY_REGIME[regime_name]
        pool_states = pools_by_world[pool_world]

        x_pool = np.asarray([st.peer_signal_x for st in pool_states], dtype=np.float64)
        spot_pool = np.asarray([st.entry_spot_per_share for st in pool_states], dtype=np.float64)
        holding_var_pool = np.asarray([st.holding_var for st in pool_states], dtype=np.float64)
        holding_dt_pool = np.asarray([st.holding_dt_years for st in pool_states], dtype=np.float64)
        rf_pool = np.asarray(
            [st.risk_free_rate_decimal for st in pool_states], dtype=np.float64
        )

        blocks, block_snapshot_indices = _pool_blocks_by_snapshot_seed(pool_states, snapshots)
        pool_idx, block_pick = _draw_pool_paths(
            rng,
            n_paths=n_paths,
            n_quarters=_FORWARD_N_QUARTERS,
            blocks=blocks,
        )
        z_mat = rng.standard_normal(size=(n_paths, _FORWARD_N_QUARTERS))

        regime_diag: dict[str, Any] = {
            "p_break": p_break,
            "pool_world": pool_world,
            "shock_model": _SHOCK_MODEL_BY_REGIME[regime_name],
            "variance_match_target_std": round(_VARIANCE_MATCH_TARGET_STD, 6),
        }

        if regime_name == "break_100pct_full_efficiency":
            is_broken = np.ones(n_paths, dtype=np.bool_)
            var_hold_drawn = holding_var_pool[pool_idx]
            dt_hold_drawn = holding_dt_pool[pool_idx]
            rf_drawn = rf_pool[pool_idx]
            r_drawn = (
                rf_drawn * dt_hold_drawn
                - 0.5 * var_hold_drawn
                + np.sqrt(var_hold_drawn) * z_mat
            )
            r_drawn = np.clip(r_drawn, -_FORWARD_RETURN_CLIP, _FORWARD_RETURN_CLIP)
            regime_diag["holding_var_mean"] = round(float(np.mean(holding_var_pool)), 6)
            regime_diag["holding_dt_years_mean"] = round(float(np.mean(holding_dt_pool)), 6)
            regime_diag["martingale_center"] = "risk_free_rate * holding_dt_years"
            regime_diag["realized_return_mean"] = round(float(np.mean(r_drawn)), 6)
            regime_diag["realized_return_std"] = round(float(np.std(r_drawn)), 6)
        else:
            is_broken = rng.random(n_paths) < p_break
            snap_idx_for_path = block_snapshot_indices[block_pick]

            beta_n_arr = np.asarray(
                [snap.posterior.beta_n for snap in snapshots], dtype=np.float64
            )
            s_n_arr = np.asarray([snap.posterior.s_n for snap in snapshots], dtype=np.float64)
            nu_n_arr = np.asarray([snap.posterior.nu_n for snap in snapshots], dtype=np.float64)
            kappa_n_arr = np.asarray(
                [snap.posterior.kappa_n for snap in snapshots], dtype=np.float64
            )
            null_df_arr = np.asarray(
                [snap.posterior.null_df for snap in snapshots], dtype=np.float64
            )

            beta_n_path = beta_n_arr[snap_idx_for_path]
            s_n_path = s_n_arr[snap_idx_for_path]
            nu_n_path = nu_n_arr[snap_idx_for_path]
            kappa_n_path = kappa_n_arr[snap_idx_for_path]
            null_df_path = null_df_arr[snap_idx_for_path]

            # Intact: sigma2 ~ InvGamma(nu_n/2, nu_n*s_n^2/2), beta ~ N(beta_n, sigma^2/kappa_n).
            sigma2_intact = (0.5 * nu_n_path * (s_n_path**2)) / rng.gamma(
                shape=0.5 * nu_n_path, scale=1.0, size=n_paths
            )
            sigma_intact = np.sqrt(sigma2_intact)
            beta_intact = beta_n_path + rng.standard_normal(size=n_paths) * np.sqrt(
                sigma2_intact / kappa_n_path
            )

            # Broken: posterior null Student-t rescaled so marginal std == 0.0684 exactly.
            matched_scale = np.where(
                null_df_path > 2.0,
                _VARIANCE_MATCH_TARGET_STD
                * np.sqrt(np.maximum(null_df_path - 2.0, 0.0) / null_df_path),
                _VARIANCE_MATCH_TARGET_STD,
            )
            sigma2_null = (0.5 * null_df_path * (matched_scale**2)) / rng.gamma(
                shape=0.5 * null_df_path, scale=1.0, size=n_paths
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
            regime_diag["matched_null_scale_mean"] = round(float(np.mean(matched_scale)), 6)

        regime_diag["realized_break_rate"] = round(float(np.mean(is_broken)), 6)
        exit_spots_drawn = spot_pool[pool_idx] * np.exp(r_drawn)

        # Precompute static pool-level trade flags per strategy for vectorized rate computation.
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

            pnl_4q = flat_pnl.reshape(n_paths, _FORWARD_N_QUARTERS).sum(axis=1)
            drawn_trades = is_trade_pool[s_name][pool_idx]
            drawn_dirs = is_dir_pool[s_name][pool_idx]
            total_slots = float(n_paths * _FORWARD_N_QUARTERS)
            total_trades = float(np.sum(drawn_trades))
            trade_rate = total_trades / total_slots if total_slots > 0 else 0.0
            dir_share = float(np.sum(drawn_dirs)) / total_trades if total_trades > 0 else 0.0

            regime_strats[s_name] = _summarize_paths(pnl_4q, trade_rate, dir_share)

        regime_diag["strategies"] = regime_strats
        regimes_out[regime_name] = regime_diag

    conditioning_seed_list = [snap.conditioning_seed for snap in snapshots]
    conditioning_max_exit = max(
        max(obs.exit_date for obs in snap.hist_16) for snap in snapshots
    )
    payload: dict[str, Any] = {
        "metadata": {
            "generated_utc": datetime.now(tz=UTC).isoformat(),
            "conditioning_world": "world_a_full",
            "conditioning_mode": "multi_seed" if len(snapshots) > 1 else "single_seed",
            "conditioning_seed": 42 if 42 in conditioning_seed_list else conditioning_seed_list[0],
            "conditioning_seeds": conditioning_seed_list,
            "n_conditioning_seeds": len(snapshots),
            "conditioning_n_quarters": conditioning_n_quarters,
            "conditioning_n_effective": conditioning_n_quarters,
            "conditioning_max_exit_date": conditioning_max_exit.isoformat(),
            "forward_start_year": _FORWARD_START_YEAR,
            "forward_start_quarter": _FORWARD_START_QUARTER,
            "n_paths": n_paths,
            "n_quarters_forward": _FORWARD_N_QUARTERS,
            "pool_size": pool_size,
            "n_pool_states_world_a": len(pool_a),
            "n_pool_states_world_d": len(pool_d),
            "seed": seed,
            "return_clip": _FORWARD_RETURN_CLIP,
            "commission_per_contract_dollars": DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
            "variance_match_target_std": round(_VARIANCE_MATCH_TARGET_STD, 6),
        },
        "posterior": _aggregate_posterior(snapshots),
        "posterior_diagnostics": _posterior_diagnostics(snapshots),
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
    parser.add_argument("--pool-size", type=int, default=DEFAULT_POOL_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--conditioning-seeds",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Optional explicit conditioning seeds (default: 42 43 ... 53 multi-seed; "
            "pass --conditioning-seeds 42 for seed-42-only diagnostics)."
        ),
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args(argv)

    conditioning_seeds = (
        tuple(args.conditioning_seeds)
        if args.conditioning_seeds is not None
        else DEFAULT_CONDITIONING_SEEDS
    )
    res = run_forward_calibration(
        n_paths=args.n_paths,
        pool_size=args.pool_size,
        seed=args.seed,
        conditioning_seeds=conditioning_seeds,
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
