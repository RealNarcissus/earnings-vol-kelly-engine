"""4-World multi-seed stress benchmark, peer placebo, execution stress, and public semis runner.

Reproduces all five frozen empirical benchmark sections into
``research/artifacts/benchmark_results.json``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.data.forensics_loader import to_daily_bars, to_earnings_reports, to_option_quotes
from src.data.public_semis import (
    evaluate_public_semis_equity_readthrough,
    evaluate_public_semis_options_overlay,
    load_public_semis_fixture,
)
from src.models.ensemble import build_event_context
from src.models.vol_stretch import compute_vol_stretch
from src.pricing import (
    SmileModel,
    bs_price,
    evaluate_smile_iv,
    fit_entry_smile,
    predict_exit_atm_iv,
)
from src.risk import realize_decision_pnl
from src.schemas import (
    DEFAULT_MAX_RISK_CAP_DOLLARS,
    CVMode,
    DailyBar,
    EarningsReport,
    OptionQuote,
    TradeDecision,
    WorldName,
)
from src.sim.market_generator import GeneratorConfig, generate_market
from src.strategy.kelly_optimizer import (
    BEARISH_STRUCTURES,
    BULLISH_STRUCTURES,
    VOL_STRUCTURES,
    classify_structure_regime,
    make_canonical_strategies,
    summarize_trade_pnls,
)

__all__ = [
    "ALL_WORLDS", "BEARISH_STRUCTURES", "BULLISH_STRUCTURES", "DEFAULT_OUT_PATH",
    "VOL_STRUCTURES", "classify_structure_regime", "evaluate_world_run",
    "generate_typed_world", "make_canonical_strategies", "run_benchmark",
    "run_execution_stress_world_a", "run_multi_seed_stress_matrix",
    "run_placebo_world_a", "stress_exit_chain",
]

ALL_WORLDS: tuple[WorldName, ...] = (
    "world_a_full",
    "world_b_broken_peer",
    "world_c_fair_vol",
    "world_d_efficient_null",
)
DEFAULT_OUT_PATH: Path = Path(__file__).resolve().parent / "artifacts" / "benchmark_results.json"


def generate_typed_world(
    world: WorldName, *, n_quarters: int, seed: int, start_year: int = 2022, start_quarter: int = 1
) -> tuple[tuple[DailyBar, ...], tuple[EarningsReport, ...], tuple[OptionQuote, ...]]:
    cfg = GeneratorConfig(
        world=world, n_quarters=n_quarters, seed=seed,
        start_year=start_year, start_quarter=start_quarter,
    )
    market = generate_market(cfg, corrupt=False)
    return (
        to_daily_bars(market.daily_bars),
        to_earnings_reports(market.earnings),
        to_option_quotes(market.option_chains),
    )


def stress_exit_chain(
    exit_chain: Sequence[OptionQuote],
    smile: SmileModel,
    risk_free_rate_decimal: float,
    *,
    realized_crush_ratio: float = 0.85,
    spread_multiplier: float = 2.0,
) -> list[OptionQuote]:
    """Apply partial IV crush and widened half-spreads to live exit quotes (0-DTE exact)."""
    stressed: list[OptionQuote] = []
    for q in exit_chain:
        if q.dte_calendar == 0:
            stressed.append(q)
            continue
        base_hs = q.half_spread_per_share
        if realized_crush_ratio >= 1.0:
            mid_new, iv_new, hs_new = q.mid_per_share, q.iv_decimal, base_hs * spread_multiplier
        else:
            iv0_exit = predict_exit_atm_iv(
                smile, q.dte_calendar, term_structure_crush_ratio=realized_crush_ratio
            )
            iv_new = float(
                evaluate_smile_iv(
                    iv0_exit, smile.skew_rel_a, smile.curv_rel_b,
                    q.strike_per_share, q.underlying_spot_per_share,
                )
            )
            mid_new = float(
                bs_price(
                    q.underlying_spot_per_share, q.strike_per_share,
                    q.t_years, risk_free_rate_decimal, iv_new, q.option_type,
                )
            )
            rel_hs = (base_hs / q.mid_per_share) if q.mid_per_share > 0.0 else 0.0
            hs_new = max(base_hs, mid_new * rel_hs) * spread_multiplier
        bid_new = max(0.0, round(mid_new - hs_new, 4))
        ask_new = max(bid_new, round(mid_new + hs_new, 4))
        stressed.append(
            replace(q, bid_per_share=bid_new, ask_per_share=ask_new, iv_decimal=round(iv_new, 6))
        )
    return stressed


def _aggregate_ledger(ledger: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return summarize_trade_pnls(
        [float(r["realized_net_pnl_dollars"]) for r in ledger],
        [str(r["structure_name"]) for r in ledger],
        [float(r["analytical_max_loss_dollars"]) for r in ledger],
        include_sharpe=True,
    )


def evaluate_world_run(
    daily_bars: Sequence[DailyBar],
    earnings: Sequence[EarningsReport],
    option_chains: Sequence[OptionQuote],
    *,
    cv_mode: CVMode,
    include_ledger: bool = True,
    execution_stress: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Run all three canonical strategies on a generated market dataset."""
    strategies = make_canonical_strategies()
    target_events = sorted(
        (r for r in earnings if r.role == "target"), key=lambda r: (r.report_date, r.event_id)
    )
    exit_map: dict[tuple[str, date, date], list[OptionQuote]] = {}
    for q in option_chains:
        if q.snapshot == "exit":
            exit_map.setdefault((q.ticker, q.quote_date, q.expiration_date), []).append(q)

    contexts = [
        build_event_context(
            daily_bars, earnings, option_chains, target_event_id=ev.event_id, cv_mode=cv_mode
        )
        for ev in target_events
    ]
    stretches: list[float] = []
    exit_chains_for_eval: list[list[OptionQuote]] = []
    for ctx in contexts:
        vol_est = compute_vol_stretch(ctx)
        stretches.append(vol_est.stretch_rv20 if vol_est.stretch_rv20 is not None else 0.0)
        base_exit = exit_map[(ctx.ticker, ctx.exit_date, ctx.expiration_date)]
        if execution_stress is not None:
            crush_ratio, spread_mult = execution_stress
            smile = fit_entry_smile(
                ctx.entry_chain, ctx.entry_spot_per_share, ctx.entry_iv30_decimal
            )
            exit_chains_for_eval.append(
                stress_exit_chain(
                    base_exit, smile, ctx.risk_free_rate_decimal,
                    realized_crush_ratio=crush_ratio, spread_multiplier=spread_mult,
                )
            )
        else:
            exit_chains_for_eval.append(base_exit)

    out: dict[str, Any] = {}
    for strat_name, engine in strategies.items():
        ledger: list[dict[str, Any]] = []
        cum_pnl = 0.0
        for idx, ctx in enumerate(contexts):
            dec: TradeDecision = engine.decide(ctx)
            net_pnl = realize_decision_pnl(
                dec, exit_chains_for_eval[idx], max_risk_cap_dollars=ctx.max_risk_cap_dollars,
                commission_per_contract_dollars=ctx.commission_per_contract_dollars,
            )
            cum_pnl += net_pnl
            peer_x = dec.forecast.peer_signal_x if dec.forecast is not None else 0.0
            ledger.append(
                {
                    "event_id": ctx.event_id, "fiscal_quarter": ctx.fiscal_quarter,
                    "entry_date": ctx.entry_date.isoformat(),
                    "exit_date": ctx.exit_date.isoformat(),
                    "structure_name": dec.structure_name, "quantity_units": dec.quantity_units,
                    "analytical_max_loss_dollars": round(dec.analytical_max_loss_dollars, 2),
                    "realized_net_pnl_dollars": round(net_pnl, 2),
                    "cumulative_pnl_dollars": round(cum_pnl, 2),
                    "peer_signal_x": round(peer_x, 6), "stretch_rv20": round(stretches[idx], 4),
                    "regime": classify_structure_regime(dec.structure_name),
                }
            )
        summary = _aggregate_ledger(ledger)
        out[strat_name] = (
            {"summary": summary, "ledger": ledger} if include_ledger else {"summary": summary}
        )
    return out


def _permute_market_peer_earnings(
    earnings: Sequence[EarningsReport], rng: np.random.Generator
) -> tuple[EarningsReport, ...]:
    by_ticker_indices: dict[str, list[int]] = {}
    for idx, rep in enumerate(earnings):
        if rep.role != "target":
            by_ticker_indices.setdefault(rep.ticker, []).append(idx)

    out = list(earnings)
    for indices in by_ticker_indices.values():
        perm = rng.permutation(len(indices))
        src_reps = [earnings[i] for i in indices]
        for dst_pos, dst_idx in enumerate(indices):
            src = src_reps[int(perm[dst_pos])]
            out[dst_idx] = replace(
                earnings[dst_idx],
                eps_estimate_per_share=src.eps_estimate_per_share,
                eps_actual_per_share=src.eps_actual_per_share,
                revenue_estimate_millions=src.revenue_estimate_millions,
                revenue_actual_millions=src.revenue_actual_millions,
                guidance_estimate_millions=src.guidance_estimate_millions,
                guidance_actual_millions=src.guidance_actual_millions,
            )
    return tuple(out)


def run_placebo_world_a(
    *, n_quarters: int = 16, n_shuffles: int = 100, seed: int = 42
) -> dict[str, Any]:
    """Run deterministic peer permutation placebo on ``world_a_full`` (PIT)."""
    bars, earnings, chains = generate_typed_world("world_a_full", n_quarters=n_quarters, seed=seed)
    obs = evaluate_world_run(bars, earnings, chains, cv_mode="pit", include_ledger=False)
    strat_names = list(obs.keys())
    placebo_pnls: dict[str, list[float]] = {name: [] for name in strat_names}

    rng = np.random.default_rng(seed + 7777)
    for _ in range(n_shuffles):
        perm_e = _permute_market_peer_earnings(earnings, rng)
        res = evaluate_world_run(bars, perm_e, chains, cv_mode="pit", include_ledger=False)
        for name in strat_names:
            placebo_pnls[name].append(float(res[name]["summary"]["total_pnl"]))

    strats_out: dict[str, Any] = {}
    for name in strat_names:
        obs_pnl = float(obs[name]["summary"]["total_pnl"])
        arr = np.asarray(placebo_pnls[name], dtype=np.float64)
        p_std = float(np.std(arr)) if arr.size > 0 else 0.0
        if name == "continuous_vol_ramp" and p_std != 0.0:
            raise AssertionError(f"ContinuousVolRamp placebo variance != 0: std={p_std}")
        strats_out[name] = {
            "observed_pnl": round(obs_pnl, 2),
            "placebo_mean": round(float(np.mean(arr)) if arr.size > 0 else 0.0, 2),
            "placebo_std": round(p_std, 6),
            "placebo_p95": round(float(np.percentile(arr, 95.0)) if arr.size > 0 else 0.0, 2),
            "p_value": round((1.0 + float(np.sum(arr >= obs_pnl))) / float(n_shuffles + 1), 6),
            "n_shuffles": n_shuffles,
        }
    return {
        "world": "world_a_full",
        "seed": seed,
        "cv_mode": "pit",
        "n_quarters": n_quarters,
        "n_shuffles": n_shuffles,
        "strategies": strats_out,
    }


def run_multi_seed_stress_matrix(
    *, n_seeds: int = 12, n_quarters: int = 16, base_seed: int = 42
) -> dict[str, Any]:
    """Run multi-seed PIT stress matrix across all four research worlds."""
    seeds = [base_seed + i for i in range(n_seeds)]
    strat_names = list(make_canonical_strategies().keys())
    total_quarters = n_seeds * n_quarters
    worlds_out: dict[str, Any] = {}

    for world in ALL_WORLDS:
        per_strat: dict[str, list[dict[str, Any]]] = {name: [] for name in strat_names}
        for s in seeds:
            bars, earns, chains = generate_typed_world(world, n_quarters=n_quarters, seed=s)
            res = evaluate_world_run(bars, earns, chains, cv_mode="pit", include_ledger=False)
            for name in strat_names:
                per_strat[name].append(res[name]["summary"])

        world_summary: dict[str, Any] = {}
        for name in strat_names:
            runs = per_strat[name]
            totals = np.asarray([float(r["total_pnl"]) for r in runs], dtype=np.float64)
            dds = np.asarray([float(r["max_drawdown"]) for r in runs], dtype=np.float64)
            total_trades = sum(int(r["trade_count"]) for r in runs)
            total_dir = sum(int(r["directional_count"]) for r in runs)
            total_vol = sum(int(r["vol_count"]) for r in runs)
            deployed = sum(float(r["trade_count"]) * float(r["avg_max_loss"]) for r in runs)
            world_summary[name] = {
                "n_seeds": n_seeds, "total_quarters": total_quarters,
                "mean_total_pnl": round(float(np.mean(totals)), 2),
                "median_total_pnl": round(float(np.median(totals)), 2),
                "std_total_pnl": round(float(np.std(totals, ddof=1)) if n_seeds >= 2 else 0.0, 2),
                "mean_pnl_per_event": round(float(np.sum(totals)) / float(total_quarters), 2),
                "mean_ex_best_trade_pnl": round(
                    float(np.mean([float(r["ex_best_trade_pnl"]) for r in runs])), 2
                ),
                "mean_max_drawdown": round(float(np.mean(dds)), 2),
                "positive_seed_rate": round(float(np.mean(totals > 0.0)), 4),
                "mean_trade_count": round(float(total_trades) / float(n_seeds), 2),
                "directional_share": (
                    round(total_dir / total_trades, 4) if total_trades > 0 else 0.0
                ),
                "vol_share": round(total_vol / total_trades, 4) if total_trades > 0 else 0.0,
                "mean_risk_utilization": round(
                    deployed / (float(total_quarters) * DEFAULT_MAX_RISK_CAP_DOLLARS), 4
                )
                if total_quarters > 0
                else 0.0,
                "per_seed_total_pnls": [round(float(x), 2) for x in totals],
            }
        worlds_out[world] = world_summary

    return {
        "cv_mode": "pit",
        "n_seeds": n_seeds,
        "n_quarters_per_seed": n_quarters,
        "total_quarters_per_world": total_quarters,
        "seeds": seeds,
        "worlds": worlds_out,
    }


def run_execution_stress_world_a(
    *,
    n_quarters: int = 16,
    seed: int = 42,
    realized_crush_ratio: float = 0.85,
    spread_multiplier: float = 2.0,
) -> dict[str, Any]:
    """Compare baseline vs. realized stressed exit execution on ``world_a_full`` (PIT)."""
    bars, earns, chains = generate_typed_world("world_a_full", n_quarters=n_quarters, seed=seed)
    base = evaluate_world_run(bars, earns, chains, cv_mode="pit", include_ledger=False)
    stressed = evaluate_world_run(
        bars,
        earns,
        chains,
        cv_mode="pit",
        include_ledger=False,
        execution_stress=(realized_crush_ratio, spread_multiplier),
    )
    strategies_out = {
        name: {
            "baseline": base[name]["summary"],
            "stressed": stressed[name]["summary"],
            "delta_total_pnl": round(
                float(stressed[name]["summary"]["total_pnl"])
                - float(base[name]["summary"]["total_pnl"]),
                2,
            ),
        }
        for name in base
    }
    return {
        "world": "world_a_full",
        "seed": seed,
        "cv_mode": "pit",
        "n_quarters": n_quarters,
        "realized_crush_ratio": realized_crush_ratio,
        "spread_multiplier": spread_multiplier,
        "strategies": strategies_out,
    }


def run_benchmark(
    *,
    n_seeds: int = 12,
    n_quarters: int = 16,
    n_shuffles: int = 100,
    skip_public_semis: bool = False,
    out_path: Path | None = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    """Execute the complete 5-section empirical benchmark and optionally freeze to JSON."""
    canonical_seed42: dict[str, Any] = {}
    for world in ALL_WORLDS:
        bars, earns, chains = generate_typed_world(world, n_quarters=n_quarters, seed=42)
        canonical_seed42[world] = {
            mode: evaluate_world_run(bars, earns, chains, cv_mode=mode, include_ledger=True)
            for mode in ("pit", "loo")
        }

    public_semis_out: dict[str, Any] | None = None
    if not skip_public_semis:
        fx = load_public_semis_fixture()
        public_semis_out = {
            "fixture_metadata": fx.metadata,
            "real_equity_readthrough": evaluate_public_semis_equity_readthrough(
                fx, n_shuffles=n_shuffles, seed=42
            ),
            "modeled_bs_overlay": evaluate_public_semis_options_overlay(
                fx, vrp_multipliers=(1.00, 1.15), cv_mode="pit"
            ),
        }

    payload: dict[str, Any] = {
        "metadata": {
            "generated_utc": datetime.now(tz=UTC).isoformat(),
            "n_seeds": n_seeds,
            "n_quarters": n_quarters,
            "n_shuffles": n_shuffles,
            "worlds": list(ALL_WORLDS),
            "strategies": list(make_canonical_strategies().keys()),
        },
        "canonical_seed42": canonical_seed42,
        "placebo_world_a_seed42": run_placebo_world_a(
            n_quarters=n_quarters, n_shuffles=n_shuffles, seed=42
        ),
        "multi_seed_stress_matrix": run_multi_seed_stress_matrix(
            n_seeds=n_seeds, n_quarters=n_quarters, base_seed=42
        ),
        "execution_stress_world_a_seed42": run_execution_stress_world_a(
            n_quarters=n_quarters, seed=42, realized_crush_ratio=0.85, spread_multiplier=2.0
        ),
        "public_semis": public_semis_out,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 4-world stress benchmark and public semis.")
    parser.add_argument("--n-seeds", type=int, default=12)
    parser.add_argument("--n-quarters", type=int, default=16)
    parser.add_argument("--n-shuffles", type=int, default=100)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--skip-public-semis", action="store_true", default=False)
    args = parser.parse_args(argv)

    res = run_benchmark(
        n_seeds=args.n_seeds,
        n_quarters=args.n_quarters,
        n_shuffles=args.n_shuffles,
        skip_public_semis=args.skip_public_semis,
        out_path=args.out,
    )
    print(f"Wrote benchmark results to {args.out}")
    matrix = res["multi_seed_stress_matrix"]["worlds"]
    for world in ALL_WORLDS:
        row_str = ", ".join(
            f"{s}: ${matrix[world][s]['mean_total_pnl']:,.0f}"
            for s in ("continuous_vol_ramp", "kelly_naive", "kelly_null_shrunk")
        )
        print(f"  {world}: {row_str}")
    placebo = res["placebo_world_a_seed42"]["strategies"]
    print(
        "  Placebo World A (seed 42): "
        + ", ".join(f"{s} p={placebo[s]['p_value']:.4f}" for s in placebo)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
