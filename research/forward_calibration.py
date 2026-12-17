"""Structural 4-quarter forward calibration across multi-seed 16-quarter conditioning histories."""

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

from research.run_benchmark import generate_typed_world
from src.models.ensemble import build_event_context
from src.models.nig_peer import (
    NIGPosterior,
    NIGPrior,
    compute_raw_peer_composite,
    fit_nig_posterior,
)
from src.numeric import require_int, student_t_scale_correction
from src.pricing import (
    SmileModel,
    fit_entry_smile,
    market_implied_holding_variance,
    price_exit_legs_matrices,
)
from src.risk import evaluate_mark_to_market_pnl_grid
from src.schemas import (
    DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
    HistoricalEventRecord,
    TradeDecision,
    WorldName,
)
from src.sim.market_generator import UNCONDITIONAL_JUMP_STD
from src.strategy.kelly_optimizer import VOL_STRUCTURES, make_canonical_strategies

DEFAULT_OUT_PATH: Path = Path(__file__).resolve().parent / "artifacts" / "forward_calibration.json"
DEFAULT_CONDITIONING_SEEDS: tuple[int, ...] = tuple(range(42, 54))
DEFAULT_POOL_SIZE: int = 128

_FORWARD_START_YEAR: int = 2026
_FORWARD_START_QUARTER: int = 2
_FORWARD_BLOCK_SEED_BASE: int = 10_000
_FORWARD_N_QUARTERS: int = 4
_VARIANCE_MATCH_TARGET_STD: float = float(UNCONDITIONAL_JUMP_STD)
_N_HISTOGRAM_BINS: int = 40
_FORWARD_RETURN_CLIP: float = 0.35

REGIMES: tuple[tuple[str, float, WorldName, str], ...] = (
    ("break_0pct", 0.0, "world_a_full", "posterior_intact"),
    ("break_25pct", 0.25, "world_a_full", "mixture_posterior_and_variance_matched_null"),
    ("break_100pct_peer", 1.0, "world_a_full", "variance_matched_world_b_null"),
    (
        "break_100pct_full_efficiency",
        1.0,
        "world_d_efficient_null",
        "market_implied_holding_variance_martingale",
    ),
)
_POSTERIOR_FIELDS: tuple[str, ...] = (
    "beta_n",
    "kappa_n",
    "nu_n",
    "s_n",
    "null_scale",
    "null_df",
    "composite_rms_scale",
)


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


def extract_completed_history_16(
    *, seed: int = 42, n_quarters: int = 16
) -> tuple[tuple[HistoricalEventRecord, ...], NIGPosterior]:
    """Generate ``world_a_full`` (16Q, ``seed``) and extract all completed observations."""
    bars, earns, chains = generate_typed_world("world_a_full", n_quarters=n_quarters, seed=seed)
    target_events = sorted(
        (r for r in earns if r.role == "target"), key=lambda r: (r.report_date, r.event_id)
    )
    last_ctx = build_event_context(
        bars, earns, chains, target_event_id=target_events[-1].event_id, cv_mode="full_in_sample"
    )
    hist_16 = last_ctx.training_observations
    if len(hist_16) != n_quarters:
        raise RuntimeError(f"Expected {n_quarters} historical records, got {len(hist_16)}")
    return hist_16, fit_nig_posterior(hist_16, prior=NIGPrior())


def build_forward_pool(
    hist_16: tuple[HistoricalEventRecord, ...],
    posterior: NIGPosterior,
    *,
    pool_size: int,
    pool_world: WorldName = "world_a_full",
    conditioning_seed: int = 42,
    forward_seed: int = _FORWARD_BLOCK_SEED_BASE,
) -> list[PoolState]:
    """Generate ``pool_size`` out-of-sample states and solve all 3 strategies once per state."""
    require_int(pool_size, "pool_size", min_value=1)
    if posterior.n_obs != len(hist_16):
        raise ValueError(f"posterior.n_obs ({posterior.n_obs}) != len(hist_16) ({len(hist_16)})")

    strategies = make_canonical_strategies()
    bars, earns, chains = generate_typed_world(
        pool_world, n_quarters=pool_size, seed=forward_seed,
        start_year=_FORWARD_START_YEAR, start_quarter=_FORWARD_START_QUARTER,
    )
    target_events = sorted(
        (r for r in earns if r.role == "target"), key=lambda r: (r.report_date, r.event_id)
    )
    if len(target_events) < pool_size:
        raise RuntimeError(f"Expected {pool_size} target events, got {len(target_events)}")

    pool_states: list[PoolState] = []
    for ev in target_events[:pool_size]:
        raw_ctx = build_event_context(
            bars, earns, chains, target_event_id=ev.event_id, cv_mode="pit"
        )
        # Keep the pool strictly disjoint from conditioning history via explicit replacement.
        pool_ctx = replace(
            raw_ctx,
            event_id=f"POOL{conditioning_seed:03d}_{raw_ctx.event_id}",
            training_observations=hist_16,
        )
        smile = fit_entry_smile(
            pool_ctx.entry_chain, pool_ctx.entry_spot_per_share, pool_ctx.entry_iv30_decimal
        )
        holding_var = market_implied_holding_variance(
            smile,
            entry_dte_calendar=pool_ctx.entry_dte_calendar,
            exit_dte_calendar=pool_ctx.exit_dte_calendar,
        )
        pool_states.append(
            PoolState(
                pool_index=len(pool_states),
                conditioning_seed=conditioning_seed,
                event_id=pool_ctx.event_id,
                entry_spot_per_share=pool_ctx.entry_spot_per_share,
                exit_dte_calendar=pool_ctx.exit_dte_calendar,
                holding_dt_years=(pool_ctx.exit_date - pool_ctx.entry_date).days / 365.0,
                holding_var=holding_var,
                risk_free_rate_decimal=pool_ctx.risk_free_rate_decimal,
                commission_per_contract_dollars=pool_ctx.commission_per_contract_dollars,
                peer_signal_x=compute_raw_peer_composite(pool_ctx.peer_reports)
                / posterior.composite_rms_scale,
                smile=smile,
                decisions={name: eng.decide(pool_ctx) for name, eng in strategies.items()},
            )
        )
    return pool_states


def _summarize_posterior(snapshots: Sequence[ConditioningSnapshot]) -> dict[str, Any]:
    posteriors = [s.posterior for s in snapshots]
    out: dict[str, Any] = {"n_obs": int(round(float(np.mean([p.n_obs for p in posteriors]))))}
    for field in _POSTERIOR_FIELDS:
        out[field] = round(float(np.mean([getattr(p, field) for p in posteriors])), 6)
    return out


def _posterior_diagnostics(snapshots: Sequence[ConditioningSnapshot]) -> dict[str, Any]:
    per_seed: list[dict[str, Any]] = []
    seed_42: dict[str, Any] | None = None
    for snap in snapshots:
        p = snap.posterior
        std = p.null_scale * math.sqrt(p.null_df / (p.null_df - 2.0)) if p.null_df > 2.0 else None
        entry = {
            "conditioning_seed": snap.conditioning_seed,
            **_summarize_posterior([snap]),
            "null_marginal_std": round(std, 6) if std is not None else None,
            "variance_matched_null_scale": round(
                _VARIANCE_MATCH_TARGET_STD * student_t_scale_correction(p.null_df), 6
            ),
        }
        per_seed.append(entry)
        if snap.conditioning_seed == 42:
            seed_42 = entry
    return {
        "seed_42": seed_42,
        "multi_seed_mean": _summarize_posterior(snapshots),
        "per_seed": per_seed,
        "variance_match_target_std": round(_VARIANCE_MATCH_TARGET_STD, 6),
    }


def _summarize_paths(pnl_4q: np.ndarray, trade_rate: float, dir_share: float) -> dict[str, Any]:
    std_val = float(np.std(pnl_4q))
    skew_raw = float(stats.skew(pnl_4q)) if std_val > 1e-12 else 0.0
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
        "skewness": round(skew_raw if math.isfinite(skew_raw) else 0.0, 4),
        "trade_rate": round(trade_rate, 4),
        "directional_share": round(dir_share, 4),
        "histogram": {
            "bin_edges": [round(float(x), 2) for x in edges],
            "counts": [int(c) for c in counts],
        },
    }


def run_forward_calibration(
    *,
    n_paths: int = 10_000,
    pool_size: int = DEFAULT_POOL_SIZE,
    seed: int = 42,
    conditioning_seeds: Sequence[int] | None = None,
    out_path: Path | None = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    """Run 4-quarter structural-break forward calibration and optionally freeze to JSON."""
    require_int(n_paths, "n_paths", min_value=1)
    require_int(pool_size, "pool_size", min_value=1)
    raw_seeds = DEFAULT_CONDITIONING_SEEDS if conditioning_seeds is None else conditioning_seeds
    seeds = tuple(int(s) for s in raw_seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"conditioning_seeds must be non-empty and unique, got {seeds}")

    snapshots: list[ConditioningSnapshot] = []
    for s in seeds:
        hist_16, post = extract_completed_history_16(seed=s, n_quarters=16)
        snapshots.append(ConditioningSnapshot(s, hist_16, post))

    def _build_world_pool(world: WorldName) -> list[PoolState]:
        base, rem = divmod(pool_size, len(snapshots))
        out: list[PoolState] = []
        for idx, snap in enumerate(snapshots):
            blk = base + (1 if idx < rem else 0)
            if blk <= 0:
                continue
            for st in build_forward_pool(
                snap.hist_16,
                snap.posterior,
                pool_size=blk,
                pool_world=world,
                conditioning_seed=snap.conditioning_seed,
                forward_seed=_FORWARD_BLOCK_SEED_BASE + idx,
            ):
                out.append(replace(st, pool_index=len(out)))
        return out

    pools_by_world: dict[WorldName, list[PoolState]] = {
        "world_a_full": _build_world_pool("world_a_full"),
        "world_d_efficient_null": _build_world_pool("world_d_efficient_null"),
    }
    strat_names = ("continuous_vol_ramp", "kelly_naive", "kelly_null_shrunk")
    regimes_out: dict[str, Any] = {}

    for r_idx, (regime_name, p_break, pool_world, shock_model) in enumerate(REGIMES):
        rng = np.random.default_rng(seed + r_idx * 1000)
        pool_states = pools_by_world[pool_world]
        x_pool = np.asarray([st.peer_signal_x for st in pool_states], dtype=np.float64)
        spot_pool = np.asarray([st.entry_spot_per_share for st in pool_states], dtype=np.float64)
        var_pool = np.asarray([st.holding_var for st in pool_states], dtype=np.float64)
        dt_pool = np.asarray([st.holding_dt_years for st in pool_states], dtype=np.float64)
        rf_pool = np.asarray([st.risk_free_rate_decimal for st in pool_states], dtype=np.float64)

        by_seed: dict[int, list[int]] = {snap.conditioning_seed: [] for snap in snapshots}
        for st in pool_states:
            by_seed.setdefault(st.conditioning_seed, []).append(st.pool_index)
        active_snaps = [
            (s_idx, np.asarray(by_seed[snap.conditioning_seed], dtype=np.int64))
            for s_idx, snap in enumerate(snapshots)
            if by_seed[snap.conditioning_seed]
        ]
        blocks = [idx_arr for _, idx_arr in active_snaps]
        snap_idx_arr = np.asarray([s_idx for s_idx, _ in active_snaps], dtype=np.int64)

        block_pick = rng.integers(0, len(blocks), size=n_paths)
        pool_idx = np.empty((n_paths, _FORWARD_N_QUARTERS), dtype=np.int64)
        for b_idx, idx_arr in enumerate(blocks):
            rows = np.flatnonzero(block_pick == b_idx)
            if rows.size > 0:
                draw = rng.integers(
                    0, int(idx_arr.size), size=(int(rows.size), _FORWARD_N_QUARTERS)
                )
                pool_idx[rows] = idx_arr[draw]
        z_mat = rng.standard_normal(size=(n_paths, _FORWARD_N_QUARTERS))

        regime_diag: dict[str, Any] = {
            "p_break": p_break,
            "pool_world": pool_world,
            "shock_model": shock_model,
            "variance_match_target_std": round(_VARIANCE_MATCH_TARGET_STD, 6),
        }
        if regime_name == "break_100pct_full_efficiency":
            is_broken = np.ones(n_paths, dtype=np.bool_)
            v_draw = var_pool[pool_idx]
            r_drawn = np.clip(
                rf_pool[pool_idx] * dt_pool[pool_idx] - 0.5 * v_draw + np.sqrt(v_draw) * z_mat,
                -_FORWARD_RETURN_CLIP,
                _FORWARD_RETURN_CLIP,
            )
            regime_diag.update(
                {
                    "holding_var_mean": round(float(np.mean(var_pool)), 6),
                    "holding_dt_years_mean": round(float(np.mean(dt_pool)), 6),
                    "martingale_center": "risk_free_rate * holding_dt_years",
                    "realized_return_mean": round(float(np.mean(r_drawn)), 6),
                    "realized_return_std": round(float(np.std(r_drawn)), 6),
                }
            )
        else:
            is_broken = rng.random(n_paths) < p_break
            si = snap_idx_arr[block_pick]
            beta_p = np.asarray([s.posterior.beta_n for s in snapshots])[si]
            s_p = np.asarray([s.posterior.s_n for s in snapshots])[si]
            nu_p = np.asarray([s.posterior.nu_n for s in snapshots])[si]
            kap_p = np.asarray([s.posterior.kappa_n for s in snapshots])[si]
            ndf_p = np.asarray([s.posterior.null_df for s in snapshots])[si]

            sig2_i = (0.5 * nu_p * (s_p**2)) / rng.gamma(shape=0.5 * nu_p, scale=1.0, size=n_paths)
            beta_i = beta_p + rng.standard_normal(size=n_paths) * np.sqrt(sig2_i / kap_p)
            matched_scale = np.asarray(
                [_VARIANCE_MATCH_TARGET_STD * student_t_scale_correction(float(d)) for d in ndf_p]
            )
            sig2_0 = (0.5 * ndf_p * (matched_scale**2)) / rng.gamma(
                shape=0.5 * ndf_p, scale=1.0, size=n_paths
            )

            beta_path = np.where(is_broken, 0.0, beta_i)[:, None]
            sigma_path = np.where(is_broken, np.sqrt(sig2_0), np.sqrt(sig2_i))[:, None]
            r_drawn = np.clip(
                beta_path * x_pool[pool_idx] + sigma_path * z_mat,
                -_FORWARD_RETURN_CLIP,
                _FORWARD_RETURN_CLIP,
            )
            regime_diag["matched_null_scale_mean"] = round(float(np.mean(matched_scale)), 6)

        regime_diag["realized_break_rate"] = round(float(np.mean(is_broken)), 6)
        flat_pool_idx = pool_idx.ravel()
        flat_spots = (spot_pool[pool_idx] * np.exp(r_drawn)).ravel()
        order = np.argsort(flat_pool_idx, kind="mergesort")
        unique_m, starts, counts_m = np.unique(
            flat_pool_idx[order], return_index=True, return_counts=True
        )
        sorted_spots = flat_spots[order]

        regime_strats: dict[str, Any] = {}
        total_slots = float(n_paths * _FORWARD_N_QUARTERS)
        for s_name in strat_names:
            flat_pnl = np.zeros(flat_pool_idx.size, dtype=np.float64)
            for m_val, start_i, cnt in zip(unique_m, starts, counts_m, strict=True):
                st = pool_states[int(m_val)]
                dec = st.decisions[s_name]
                if dec.structure_name == "NO_TRADE" or not dec.legs:
                    continue
                end_i = int(start_i + cnt)
                bids, asks = price_exit_legs_matrices(
                    st.smile,
                    dec.legs,
                    sorted_spots[int(start_i) : end_i],
                    st.exit_dte_calendar,
                    st.risk_free_rate_decimal,
                    term_structure_crush_ratio=1.0,
                )
                flat_pnl[order[int(start_i) : end_i]] = evaluate_mark_to_market_pnl_grid(
                    dec.legs,
                    bids,
                    asks,
                    commission_per_contract_dollars=st.commission_per_contract_dollars,
                )
            is_trade = np.asarray(
                [st.decisions[s_name].structure_name != "NO_TRADE" for st in pool_states]
            )[pool_idx]
            is_dir = np.asarray(
                [
                    st.decisions[s_name].structure_name != "NO_TRADE"
                    and st.decisions[s_name].structure_name not in VOL_STRUCTURES
                    for st in pool_states
                ]
            )[pool_idx]
            total_t = float(np.sum(is_trade))
            regime_strats[s_name] = _summarize_paths(
                flat_pnl.reshape(n_paths, _FORWARD_N_QUARTERS).sum(axis=1),
                total_t / total_slots if total_slots > 0 else 0.0,
                float(np.sum(is_dir)) / total_t if total_t > 0 else 0.0,
            )

        regime_diag["strategies"] = regime_strats
        regimes_out[regime_name] = regime_diag

    payload: dict[str, Any] = {
        "metadata": {
            "generated_utc": datetime.now(tz=UTC).isoformat(),
            "conditioning_world": "world_a_full",
            "conditioning_mode": "multi_seed" if len(snapshots) > 1 else "single_seed",
            "conditioning_seed": 42 if 42 in seeds else seeds[0],
            "conditioning_seeds": list(seeds),
            "n_conditioning_seeds": len(snapshots),
            "conditioning_n_quarters": len(snapshots[0].hist_16),
            "conditioning_n_effective": len(snapshots[0].hist_16),
            "conditioning_max_exit_date": max(
                obs.exit_date for snap in snapshots for obs in snap.hist_16
            ).isoformat(),
            "forward_start_year": _FORWARD_START_YEAR,
            "forward_start_quarter": _FORWARD_START_QUARTER,
            "n_paths": n_paths,
            "n_quarters_forward": _FORWARD_N_QUARTERS,
            "pool_size": pool_size,
            "n_pool_states_world_a": len(pools_by_world["world_a_full"]),
            "n_pool_states_world_d": len(pools_by_world["world_d_efficient_null"]),
            "seed": seed,
            "return_clip": _FORWARD_RETURN_CLIP,
            "commission_per_contract_dollars": DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
            "variance_match_target_std": round(_VARIANCE_MATCH_TARGET_STD, 6),
        },
        "posterior": _summarize_posterior(snapshots),
        "posterior_diagnostics": _posterior_diagnostics(snapshots),
        "regimes": regimes_out,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 4Q structural-break forward calibration.")
    parser.add_argument("--n-paths", type=int, default=10_000)
    parser.add_argument("--pool-size", type=int, default=DEFAULT_POOL_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conditioning-seeds", type=int, nargs="+", default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args(argv)

    res = run_forward_calibration(
        n_paths=args.n_paths,
        pool_size=args.pool_size,
        seed=args.seed,
        conditioning_seeds=(
            tuple(args.conditioning_seeds)
            if args.conditioning_seeds is not None
            else DEFAULT_CONDITIONING_SEEDS
        ),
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
