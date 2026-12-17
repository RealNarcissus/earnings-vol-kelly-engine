"""Artifact-only publication figure generator for earnings-vol-kelly-engine.

Reads exclusively from frozen JSON artifacts under ``research/artifacts/`` and
produces four deterministic 180-DPI PNG figures under ``docs/figures/``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK_PATH: Path = REPO_ROOT / "research" / "artifacts" / "benchmark_results.json"
DEFAULT_FORWARD_PATH: Path = REPO_ROOT / "research" / "artifacts" / "forward_calibration.json"
DEFAULT_OUTPUT_DIR: Path = REPO_ROOT / "docs" / "figures"

FIGURE_DPI: int = 180
PNG_METADATA: dict[str, str] = {"Software": "earnings-vol-kelly-engine"}

STRATEGIES: tuple[str, ...] = (
    "continuous_vol_ramp",
    "kelly_naive",
    "kelly_null_shrunk",
)
STRATEGY_LABELS: dict[str, str] = {
    "continuous_vol_ramp": "Continuous Vol Ramp",
    "kelly_naive": "Kelly Naive (p_null=0.00)",
    "kelly_null_shrunk": "Kelly Null-Shrunk (p_null=0.30)",
}
STRATEGY_SHORT_LABELS: dict[str, str] = {
    "continuous_vol_ramp": "Vol Ramp",
    "kelly_naive": "Kelly Naive",
    "kelly_null_shrunk": "Kelly Shrunk",
}
STRATEGY_COLORS: dict[str, str] = {
    "continuous_vol_ramp": "#4C78A8",
    "kelly_naive": "#E45756",
    "kelly_null_shrunk": "#1B9E77",
}

WORLD_ORDER: tuple[str, ...] = (
    "world_a_full",
    "world_b_broken_peer",
    "world_c_fair_vol",
    "world_d_efficient_null",
)
WORLD_LABELS: dict[str, str] = {
    "world_a_full": "World A\nFull DGP",
    "world_b_broken_peer": "World B\nBroken Peer",
    "world_c_fair_vol": "World C\nFair Vol",
    "world_d_efficient_null": "World D\nEfficient Null",
}

REGIME_ORDER: tuple[str, ...] = (
    "break_0pct",
    "break_25pct",
    "break_100pct_peer",
    "break_100pct_full_efficiency",
)
REGIME_LABELS: dict[str, str] = {
    "break_0pct": "0% Break\n(Posterior Intact)",
    "break_25pct": "25% Break\n(Mixture)",
    "break_100pct_peer": "100% Peer Break\n(Vol Active)",
    "break_100pct_full_efficiency": "100% Full\nEfficiency",
}
REGIME_TITLES: dict[str, str] = {
    "break_0pct": "0% Break (Posterior Intact)",
    "break_25pct": "25% Break (Mixture)",
    "break_100pct_peer": "100% Peer Break (Vol Active)",
    "break_100pct_full_efficiency": "100% Full Efficiency (Gaussian Martingale)",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#4B5563",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#D1D5DB",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.7,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D1D5DB",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _fmt_dollars_k(val: float, _pos: int | None = None) -> str:
    if abs(val) >= 1000.0:
        sign = "-" if val < 0 else ""
        k_val = abs(val) / 1000.0
        if math.isclose(k_val, round(k_val), abs_tol=1e-6):
            return f"{sign}${k_val:.0f}k"
        return f"{sign}${k_val:.1f}k"
    if math.isclose(val, 0.0, abs_tol=1e-9):
        return "$0"
    sign = "-" if val < 0 else ""
    return f"{sign}${abs(val):.0f}"


def _fmt_signed_dollars(val: float) -> str:
    if val < 0:
        return f"-${abs(val):,.2f}"
    return f"${val:,.2f}"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_figure(fig: Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path,
        dpi=FIGURE_DPI,
        facecolor="white",
        edgecolor="none",
        metadata=PNG_METADATA,
    )
    plt.close(fig)
    return out_path


def plot_world_stress_matrix(benchmark: dict[str, Any], out_path: Path) -> Path:
    """Figure 1: 4-world 12-seed PIT stress matrix (P/L, MaxDD, efficiency, risk util)."""
    _configure_style()
    matrix = benchmark["multi_seed_stress_matrix"]
    worlds = matrix["worlds"]
    n_seeds = int(matrix["n_seeds"])
    n_quarters = int(matrix["n_quarters_per_seed"])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15.8, 6.5))
    fig.subplots_adjust(left=0.065, right=0.935, top=0.80, bottom=0.14, wspace=0.26)

    x = np.arange(len(WORLD_ORDER), dtype=np.float64)

    # Panel A: Mean 16Q Total P/L (+/- 1 std) alongside Mean MaxDD (hatched companion bar)
    strat_spacing = 0.27
    bar_w = 0.115
    for s_idx, strat in enumerate(STRATEGIES):
        center_offset = (s_idx - 1) * strat_spacing
        pnl_means = np.array(
            [float(worlds[w][strat]["mean_total_pnl"]) for w in WORLD_ORDER], dtype=np.float64
        )
        pnl_stds = np.array(
            [float(worlds[w][strat]["std_total_pnl"]) for w in WORLD_ORDER], dtype=np.float64
        )
        max_dds = np.array(
            [float(worlds[w][strat]["mean_max_drawdown"]) for w in WORLD_ORDER], dtype=np.float64
        )
        color = STRATEGY_COLORS[strat]

        ax_a.bar(
            x + center_offset - bar_w / 2.0,
            pnl_means,
            width=bar_w,
            color=color,
            edgecolor="#1F2937",
            linewidth=0.6,
            zorder=3,
        )
        ax_a.errorbar(
            x + center_offset - bar_w / 2.0,
            pnl_means,
            yerr=pnl_stds,
            fmt="none",
            ecolor="#1F2937",
            elinewidth=1.0,
            capsize=2.5,
            capthick=0.9,
            zorder=4,
        )
        ax_a.bar(
            x + center_offset + bar_w / 2.0,
            max_dds,
            width=bar_w,
            color=color,
            alpha=0.38,
            hatch="///",
            edgecolor=color,
            linewidth=0.8,
            zorder=3,
        )

    ax_a.axhline(0.0, color="#111827", linewidth=1.0, zorder=2)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([WORLD_LABELS[w] for w in WORLD_ORDER])
    ax_a.set_ylabel("Dollars ($ per 16Q run)")
    ax_a.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_dollars_k))
    ax_a.set_title("A. Mean 16Q Total P/L (±1σ) vs. Mean Max Drawdown", pad=10)
    ax_a.set_axisbelow(True)

    style_handles = [
        mpatches.Patch(
            facecolor="#6B7280",
            edgecolor="#1F2937",
            linewidth=0.6,
            label="Solid: Mean 16Q P/L (±1σ)",
        ),
        mpatches.Patch(
            facecolor="#6B7280",
            alpha=0.38,
            hatch="///",
            edgecolor="#4B5563",
            label="Hatched: Mean MaxDD ($)",
        ),
    ]
    ax_a.legend(handles=style_handles, loc="upper right", fontsize=8.2)

    # Panel B: P/L / MaxDD efficiency ratio (bars) + Risk Utilization % (diamonds, right axis)
    ax_b_right = ax_b.twinx()
    ax_b_right.grid(False)

    ratio_w = 0.25
    all_ratios: list[float] = []
    for s_idx, strat in enumerate(STRATEGIES):
        offset = (s_idx - 1) * ratio_w
        ratios = np.array(
            [
                float(worlds[w][strat]["mean_total_pnl"])
                / float(worlds[w][strat]["mean_max_drawdown"])
                for w in WORLD_ORDER
            ],
            dtype=np.float64,
        )
        utils_pct = np.array(
            [float(worlds[w][strat]["mean_risk_utilization"]) * 100.0 for w in WORLD_ORDER],
            dtype=np.float64,
        )
        all_ratios.extend(ratios.tolist())
        color = STRATEGY_COLORS[strat]

        bars = ax_b.bar(
            x + offset,
            ratios,
            width=ratio_w * 0.88,
            color=color,
            edgecolor="#1F2937",
            linewidth=0.6,
            zorder=3,
        )
        for rect, r_val in zip(bars, ratios, strict=True):
            y_pos = r_val + 0.16 if r_val >= 0 else r_val - 0.18
            va = "bottom" if r_val >= 0 else "top"
            ax_b.text(
                rect.get_x() + rect.get_width() / 2.0,
                y_pos,
                f"{r_val:.2f}x",
                ha="center",
                va=va,
                fontsize=7.6,
                fontweight="bold",
                color="#111827",
                zorder=5,
            )

        ax_b_right.scatter(
            x + offset,
            utils_pct,
            marker="D",
            s=36,
            facecolor="white",
            edgecolor=color,
            linewidth=1.8,
            zorder=6,
        )

    ax_b.axhline(0.0, color="#111827", linewidth=1.0, zorder=2)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([WORLD_LABELS[w] for w in WORLD_ORDER])
    ax_b.set_ylabel("Efficiency Ratio: Mean 16Q P/L / Mean MaxDD (x)")
    y_min_b = min(all_ratios) - 1.15
    y_max_b = max(all_ratios) + 1.15
    ax_b.set_ylim(y_min_b, y_max_b)
    ax_b.set_title("B. P/L-to-MaxDD Efficiency & Risk Utilization (%)", pad=10)
    ax_b.set_axisbelow(True)

    ax_b_right.set_ylabel("Mean Risk Utilization (% of $5,000 Cap)")
    ax_b_right.set_ylim(-5.0, 95.0)
    ax_b_right.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))

    b_handles = [
        mpatches.Patch(
            facecolor="#6B7280",
            edgecolor="#1F2937",
            linewidth=0.6,
            label="Bars: P/L / MaxDD (left)",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="none",
            markersize=6,
            markerfacecolor="white",
            markeredgecolor="#111827",
            markeredgewidth=1.6,
            label="Diamonds: Risk Util % (right)",
        ),
    ]
    ax_b.legend(handles=b_handles, loc="upper right", fontsize=8.2)

    strat_handles = [
        mpatches.Patch(
            facecolor=STRATEGY_COLORS[s],
            edgecolor="#1F2937",
            linewidth=0.6,
            label=STRATEGY_LABELS[s],
        )
        for s in STRATEGIES
    ]
    fig.legend(
        handles=strat_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=3,
        frameon=True,
        fontsize=9.2,
    )
    fig.suptitle(
        f"4-World Point-in-Time Stress Matrix ({n_seeds} Seeds × {n_quarters}Q, $5,000 Risk Cap)",
        fontsize=13.0,
        fontweight="bold",
        y=0.975,
    )
    return _save_figure(fig, out_path)


def plot_placebo_and_equity(benchmark: dict[str, Any], out_path: Path) -> Path:
    """Figure 2: World A seed-42 PIT equity curves + execution stress & placebo test."""
    _configure_style()
    pit_world_a = benchmark["canonical_seed42"]["world_a_full"]["pit"]
    exec_stress = benchmark["execution_stress_world_a_seed42"]
    placebo = benchmark["placebo_world_a_seed42"]

    crush_ratio = float(exec_stress["realized_crush_ratio"])
    spread_mult = float(exec_stress["spread_multiplier"])
    n_shuffles = int(placebo["n_shuffles"])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15.8, 6.4))
    fig.subplots_adjust(left=0.065, right=0.965, top=0.80, bottom=0.16, wspace=0.22)

    # Panel A: 16Q cumulative PIT equity curves + stressed endpoint markers
    sample_ledger = pit_world_a[STRATEGIES[0]]["ledger"]
    quarters = [str(row["fiscal_quarter"]) for row in sample_ledger]
    qx = np.arange(len(quarters), dtype=np.float64)
    last_x = float(qx[-1])

    all_y_a: list[float] = []
    label_positions: list[tuple[float, str, str]] = []
    for strat in STRATEGIES:
        ledger = pit_world_a[strat]["ledger"]
        cum_pnl = np.array(
            [float(row["cumulative_pnl_dollars"]) for row in ledger], dtype=np.float64
        )
        stressed_end = float(exec_stress["strategies"][strat]["stressed"]["total_pnl"])
        base_end = float(cum_pnl[-1])
        color = STRATEGY_COLORS[strat]

        all_y_a.extend(cum_pnl.tolist())
        all_y_a.append(stressed_end)

        ax_a.plot(
            qx,
            cum_pnl,
            color=color,
            linewidth=2.2,
            marker="o",
            markersize=4.2,
            label=STRATEGY_LABELS[strat],
            zorder=4,
        )
        ax_a.plot(
            [last_x, last_x + 0.55],
            [base_end, stressed_end],
            color=color,
            linestyle=":",
            linewidth=1.5,
            zorder=3,
        )
        ax_a.scatter(
            [last_x + 0.55],
            [stressed_end],
            marker="X",
            s=72,
            color=color,
            edgecolor="#111827",
            linewidth=0.8,
            zorder=6,
        )
        label_positions.append(
            (
                stressed_end,
                f"{STRATEGY_SHORT_LABELS[strat]}\nStress: {_fmt_signed_dollars(stressed_end)}",
                color,
            )
        )

    for y_val, text, color in label_positions:
        y_offset = 0.0
        if y_val < 5000.0:
            y_offset = -600.0
        ax_a.text(
            last_x + 0.9,
            y_val + y_offset,
            text,
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color=color,
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": "white",
                "edgecolor": color,
                "alpha": 0.92,
                "linewidth": 0.8,
            },
            zorder=7,
        )

    ax_a.axhline(0.0, color="#111827", linewidth=0.9, zorder=2)
    ax_a.set_xticks(qx[::2])
    ax_a.set_xticklabels(quarters[::2], rotation=35, ha="right")
    ax_a.set_xlim(-0.5, last_x + 4.9)
    y_span = max(all_y_a) - min(all_y_a)
    ax_a.set_ylim(min(all_y_a) - 0.14 * y_span, max(all_y_a) + 0.12 * y_span)
    ax_a.set_ylabel("Cumulative Net P/L ($)")
    ax_a.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_dollars_k))
    ax_a.set_title(
        f"A. 16Q PIT Equity & Execution Stress "
        f"({crush_ratio:.2f}x Crush, {spread_mult:.1f}x Spread)",
        pad=10,
    )

    stress_marker_handle = Line2D(
        [0],
        [0],
        marker="X",
        linestyle=":",
        color="#374151",
        markerfacecolor="#6B7280",
        markeredgecolor="#111827",
        markersize=7.5,
        label=f"Stressed Endpoint ({crush_ratio:.2f}x / {spread_mult:.1f}x)",
    )
    ax_a.legend(handles=[stress_marker_handle], loc="upper left", fontsize=8.3)

    # Panel B: Placebo summary stats (observed vs placebo_mean +/- std + placebo_p95 + p-values)
    px = np.arange(len(STRATEGIES), dtype=np.float64)
    pw = 0.30
    all_y_b: list[float] = []

    for idx, strat in enumerate(STRATEGIES):
        p_stats = placebo["strategies"][strat]
        obs = float(p_stats["observed_pnl"])
        p_mean = float(p_stats["placebo_mean"])
        p_std = float(p_stats["placebo_std"])
        p_95 = float(p_stats["placebo_p95"])
        p_val = float(p_stats["p_value"])
        color = STRATEGY_COLORS[strat]

        all_y_b.extend([obs, p_mean + p_std, p_mean - p_std, p_95])

        ax_b.bar(
            idx - pw / 2.0,
            obs,
            width=pw,
            color=color,
            edgecolor="#1F2937",
            linewidth=0.7,
            zorder=3,
        )
        ax_b.bar(
            idx + pw / 2.0,
            p_mean,
            width=pw,
            color="#9CA3AF",
            alpha=0.75,
            edgecolor="#374151",
            linewidth=0.7,
            zorder=3,
        )
        if p_std > 0.0:
            ax_b.errorbar(
                idx + pw / 2.0,
                p_mean,
                yerr=p_std,
                fmt="none",
                ecolor="#111827",
                elinewidth=1.2,
                capsize=4.0,
                capthick=1.0,
                zorder=5,
            )
        ax_b.scatter(
            [idx + pw / 2.0],
            [p_95],
            marker="^",
            s=62,
            color="#D97706",
            edgecolor="#111827",
            linewidth=0.8,
            zorder=6,
        )

        top_y = max(obs, p_mean + p_std, p_95)
        p_str = f"p = {p_val:.3f}" if p_val >= 0.1 else f"p = {p_val:.4f}"
        note = f"Obs: {_fmt_signed_dollars(obs)}\n{p_str}"
        if math.isclose(p_std, 0.0, abs_tol=1e-9):
            note += " (exact inv.)"
        ax_b.text(
            idx,
            top_y + 1800.0,
            note,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#111827",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "#F9FAFB",
                "edgecolor": "#D1D5DB",
                "linewidth": 0.8,
            },
            zorder=7,
        )

    ax_b.axhline(0.0, color="#111827", linewidth=0.9, zorder=2)
    ax_b.set_xticks(px)
    ax_b.set_xticklabels([STRATEGY_SHORT_LABELS[s] for s in STRATEGIES])
    ax_b.set_ylabel("16Q Cumulative P/L ($)")
    ax_b.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_dollars_k))
    ax_b.set_ylim(min(min(all_y_b) - 3500.0, -3500.0), max(all_y_b) + 9500.0)
    ax_b.set_title(
        f"B. Peer Permutation Placebo ({n_shuffles} Shuffles, Phipson–Smyth p)",
        pad=10,
    )

    placebo_handles = [
        mpatches.Patch(facecolor="#4B5563", edgecolor="#1F2937", label="Observed 16Q P/L"),
        mpatches.Patch(
            facecolor="#9CA3AF",
            alpha=0.75,
            edgecolor="#374151",
            label="Placebo Mean (±1σ)",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            linestyle="none",
            markersize=7,
            markerfacecolor="#D97706",
            markeredgecolor="#111827",
            label="Placebo 95th Pct (p95)",
        ),
    ]
    ax_b.legend(handles=placebo_handles, loc="upper left", fontsize=8.2)

    strat_handles = [
        mpatches.Patch(
            facecolor=STRATEGY_COLORS[s],
            edgecolor="#1F2937",
            linewidth=0.6,
            label=STRATEGY_LABELS[s],
        )
        for s in STRATEGIES
    ]
    fig.legend(
        handles=strat_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=3,
        frameon=True,
        fontsize=9.2,
    )
    fig.suptitle(
        "World A (Seed 42, PIT): Execution Stress Resilience & Peer Permutation Placebo",
        fontsize=13.0,
        fontweight="bold",
        y=0.975,
    )
    return _save_figure(fig, out_path)


def plot_forward_calibration_4q(forward: dict[str, Any], out_path: Path) -> Path:
    """Figure 3: 4Q forward Monte Carlo calibration (n_paths=10,000) across 4 regimes."""
    _configure_style()
    meta = forward["metadata"]
    regimes = forward["regimes"]
    n_paths = int(meta["n_paths"])
    n_q_fwd = int(meta["n_quarters_forward"])

    fig = plt.figure(figsize=(15.8, 9.6))
    outer = gridspec.GridSpec(
        2,
        1,
        height_ratios=[1.0, 1.38],
        hspace=0.34,
        left=0.065,
        right=0.97,
        top=0.845,
        bottom=0.075,
    )

    # Panel A: Grouped expected_pnl with p05-p95 interval across 4 regimes
    ax_a = fig.add_subplot(outer[0])
    rx = np.arange(len(REGIME_ORDER), dtype=np.float64)
    offset_step = 0.25

    all_y_a: list[float] = []
    for s_idx, strat in enumerate(STRATEGIES):
        offset = (s_idx - 1) * offset_step
        means = np.array(
            [float(regimes[r]["strategies"][strat]["expected_pnl"]) for r in REGIME_ORDER],
            dtype=np.float64,
        )
        p05s = np.array(
            [float(regimes[r]["strategies"][strat]["p05"]) for r in REGIME_ORDER],
            dtype=np.float64,
        )
        p95s = np.array(
            [float(regimes[r]["strategies"][strat]["p95"]) for r in REGIME_ORDER],
            dtype=np.float64,
        )
        prob_losses = np.array(
            [float(regimes[r]["strategies"][strat]["prob_loss"]) * 100.0 for r in REGIME_ORDER],
            dtype=np.float64,
        )
        all_y_a.extend(p05s.tolist())
        all_y_a.extend(p95s.tolist())
        color = STRATEGY_COLORS[strat]

        # p05-p95 interval whiskers
        ax_a.vlines(
            rx + offset,
            p05s,
            p95s,
            color=color,
            linewidth=2.4,
            alpha=0.55,
            zorder=3,
        )
        ax_a.scatter(
            rx + offset,
            p05s,
            marker="_",
            s=95,
            color=color,
            linewidth=2.0,
            zorder=4,
        )
        ax_a.scatter(
            rx + offset,
            p95s,
            marker="_",
            s=95,
            color=color,
            linewidth=2.0,
            zorder=4,
        )
        # Expected P/L marker
        ax_a.scatter(
            rx + offset,
            means,
            marker="o",
            s=68,
            facecolor=color,
            edgecolor="#111827",
            linewidth=0.9,
            zorder=5,
        )

        for r_idx, (m_val, p95_val, pl_pct) in enumerate(
            zip(means, p95s, prob_losses, strict=True)
        ):
            m_lbl = f"{m_val / 1000.0:+.1f}k" if abs(m_val) >= 1000.0 else f"{m_val:+.0f}"
            ax_a.text(
                rx[r_idx] + offset,
                p95_val + 2200.0,
                f"E={m_lbl}\nL={pl_pct:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.4,
                color="#1F2937",
            )

    ax_a.axhline(0.0, color="#111827", linewidth=1.0, zorder=2)
    ax_a.set_xticks(rx)
    ax_a.set_xticklabels([REGIME_LABELS[r] for r in REGIME_ORDER])
    ax_a.set_ylabel(f"{n_q_fwd}Q Terminal P/L ($)")
    ax_a.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_dollars_k))
    ax_a.set_ylim(min(all_y_a) - 6500.0, max(all_y_a) + 16500.0)
    ax_a.set_title(
        f"A. {n_q_fwd}Q Expected P/L (●) with 5th–95th Percentile Interval "
        "(p05–p95) & Loss Prob (L)",
        pad=10,
    )

    # Panel B: 2x2 grid of 40-bin saved terminal P/L histograms
    hist_grid = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=outer[1], hspace=0.42, wspace=0.18
    )

    for r_idx, regime in enumerate(REGIME_ORDER):
        ax_h = fig.add_subplot(hist_grid[r_idx // 2, r_idx % 2])
        r_strats = regimes[regime]["strategies"]

        p05_min = min(float(r_strats[s]["p05"]) for s in STRATEGIES)
        p95_max = max(float(r_strats[s]["p95"]) for s in STRATEGIES)
        x_lo = min(p05_min * 1.35, -3500.0)
        x_hi = max(p95_max * 1.20, 4000.0)

        for strat in STRATEGIES:
            s_data = r_strats[strat]
            edges = np.asarray(s_data["histogram"]["bin_edges"], dtype=np.float64)
            counts = np.asarray(s_data["histogram"]["counts"], dtype=np.float64)
            probs_pct = (counts / float(np.sum(counts))) * 100.0
            color = STRATEGY_COLORS[strat]

            ax_h.stairs(
                probs_pct,
                edges,
                fill=True,
                color=color,
                alpha=0.14,
                zorder=2,
            )
            ax_h.stairs(
                probs_pct,
                edges,
                fill=False,
                color=color,
                linewidth=1.7,
                zorder=4,
            )

        ax_h.axvline(0.0, color="#111827", linestyle="--", linewidth=0.9, zorder=5)
        ax_h.set_xlim(x_lo, x_hi)
        ax_h.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_dollars_k))
        ax_h.set_title(f"B{r_idx + 1}. {REGIME_TITLES[regime]}", fontsize=10.0, pad=6)
        if r_idx % 2 == 0:
            ax_h.set_ylabel("Paths per Bin (%)")
        if r_idx >= 2:
            ax_h.set_xlabel(f"Terminal {n_q_fwd}Q P/L ($)")

        if regime == "break_100pct_full_efficiency":
            drag_lines = [
                "Full-Efficiency Drag (E[4Q P/L]):",
                *(
                    f"  {STRATEGY_SHORT_LABELS[s]}: "
                    f"{_fmt_signed_dollars(float(r_strats[s]['expected_pnl']))}"
                    for s in STRATEGIES
                ),
            ]
            ax_h.text(
                0.975,
                0.94,
                "\n".join(drag_lines),
                transform=ax_h.transAxes,
                ha="right",
                va="top",
                fontsize=8.0,
                fontweight="bold",
                color="#111827",
                bbox={
                    "boxstyle": "round,pad=0.32",
                    "facecolor": "#FEF3C7",
                    "edgecolor": "#D97706",
                    "linewidth": 1.0,
                },
                zorder=7,
            )

    strat_handles = [
        mpatches.Patch(
            facecolor=STRATEGY_COLORS[s],
            edgecolor="#1F2937",
            linewidth=0.6,
            label=STRATEGY_LABELS[s],
        )
        for s in STRATEGIES
    ]
    fig.legend(
        handles=strat_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.942),
        ncol=3,
        frameon=True,
        fontsize=9.2,
    )
    fig.suptitle(
        f"{n_q_fwd}-Quarter Forward Monte Carlo Calibration "
        f"({n_paths:,} Paths, 40-Bin Saved Histograms)",
        fontsize=13.0,
        fontweight="bold",
        y=0.975,
    )
    return _save_figure(fig, out_path)


def plot_public_semis_dual_layer(benchmark: dict[str, Any], out_path: Path) -> Path:
    """Figure 4: Strictly separated dual-layer public_semis (Layer A real vs Layer B modeled)."""
    _configure_style()
    ps = benchmark["public_semis"]
    layer_a = ps["real_equity_readthrough"]
    layer_b = ps["modeled_bs_overlay"]
    overlay_kind = str(layer_b["overlay_kind"])

    targets = ("NVDA", "AMD")

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(15.8, 6.7), gridspec_kw={"width_ratios": [1.0, 1.35]}
    )
    fig.subplots_adjust(left=0.065, right=0.97, top=0.78, bottom=0.14, wspace=0.22)

    # Panel A: Layer A Real Equity Read-Through (PIT Pearson/Spearman IC, Placebo, Hit Rate)
    tx = np.arange(len(targets), dtype=np.float64)
    w_a = 0.24

    pearson_vals = [float(layer_a["targets"][t]["pit"]["pearson_ic"]) for t in targets]
    spearman_vals = [float(layer_a["targets"][t]["pit"]["spearman_ic"]) for t in targets]
    placebo_means = [float(layer_a["targets"][t]["pit"]["placebo_ic_mean"]) for t in targets]
    placebo_stds = [float(layer_a["targets"][t]["pit"]["placebo_ic_std"]) for t in targets]

    b_p = ax_a.bar(
        tx - w_a,
        pearson_vals,
        width=w_a,
        color="#2563EB",
        edgecolor="#1F2937",
        linewidth=0.7,
        label="Pearson IC (PIT)",
        zorder=3,
    )
    b_s = ax_a.bar(
        tx,
        spearman_vals,
        width=w_a,
        color="#7C3AED",
        edgecolor="#1F2937",
        linewidth=0.7,
        label="Spearman IC (PIT)",
        zorder=3,
    )
    ax_a.bar(
        tx + w_a,
        placebo_means,
        width=w_a,
        color="#9CA3AF",
        alpha=0.75,
        edgecolor="#374151",
        linewidth=0.7,
        label="Placebo Null IC (±1σ)",
        zorder=3,
    )
    ax_a.errorbar(
        tx + w_a,
        placebo_means,
        yerr=placebo_stds,
        fmt="none",
        ecolor="#111827",
        elinewidth=1.2,
        capsize=4.0,
        capthick=1.0,
        zorder=5,
    )

    for rect, val in zip(b_p, pearson_vals, strict=True):
        y_pos = val + 0.025 if val >= 0 else val - 0.025
        va = "bottom" if val >= 0 else "top"
        ax_a.text(
            rect.get_x() + rect.get_width() / 2.0,
            y_pos,
            f"{val:+.3f}",
            ha="center",
            va=va,
            fontsize=8.2,
            fontweight="bold",
            color="#1E3A8A",
        )
    for rect, val in zip(b_s, spearman_vals, strict=True):
        y_pos = val + 0.025 if val >= 0 else val - 0.025
        va = "bottom" if val >= 0 else "top"
        ax_a.text(
            rect.get_x() + rect.get_width() / 2.0,
            y_pos,
            f"{val:+.3f}",
            ha="center",
            va=va,
            fontsize=8.2,
            fontweight="bold",
            color="#4C1D95",
        )

    for idx, t in enumerate(targets):
        pit_t = layer_a["targets"][t]["pit"]
        hit_pct = float(pit_t["directional_hit_rate"]) * 100.0
        p_val = float(pit_t["placebo_p_value"])
        n_scored = int(pit_t["n_scored"])
        n_events = int(pit_t["n_events"])
        box_y = 0.36 if idx == 0 else 0.36
        ax_a.text(
            idx,
            box_y,
            f"{t} (n={n_scored}/{n_events})\nHit Rate: {hit_pct:.1f}%\nPlacebo p = {p_val:.3f}",
            ha="center",
            va="top",
            fontsize=8.3,
            fontweight="bold",
            color="#111827",
            bbox={
                "boxstyle": "round,pad=0.30",
                "facecolor": "#F8FAFC",
                "edgecolor": "#94A3B8",
                "linewidth": 0.9,
            },
            zorder=7,
        )

    ax_a.axhline(0.0, color="#111827", linewidth=1.0, zorder=2)
    ax_a.set_xticks(tx)
    ax_a.set_xticklabels([f"{t}\n(Real Equity)" for t in targets])
    ax_a.set_ylabel("Information Coefficient (IC)")
    ax_a.set_ylim(-0.62, 0.52)
    ax_a.set_title(
        "Layer A: Real Equity Read-Through (PIT)\nYahoo Finance Daily Bars & EPS Surprises",
        pad=10,
    )
    ax_a.legend(loc="lower left", fontsize=8.0)

    # Panel B: Layer B Modeled BS Options Overlay (NOT OPRA)
    groups: list[tuple[str, str, str]] = [
        ("NVDA", "vrp_1.00", "NVDA\nVRP 1.00x"),
        ("NVDA", "vrp_1.15", "NVDA\nVRP 1.15x"),
        ("AMD", "vrp_1.00", "AMD\nVRP 1.00x"),
        ("AMD", "vrp_1.15", "AMD\nVRP 1.15x"),
    ]
    gx = np.arange(len(groups), dtype=np.float64)
    strat_spacing_b = 0.27
    bar_w_b = 0.115
    all_y_b: list[float] = []

    for s_idx, strat in enumerate(STRATEGIES):
        center_offset = (s_idx - 1) * strat_spacing_b
        pnls = np.array(
            [
                float(layer_b["targets"][t][vrp]["strategies"][strat]["total_pnl"])
                for t, vrp, _ in groups
            ],
            dtype=np.float64,
        )
        dds = np.array(
            [
                float(layer_b["targets"][t][vrp]["strategies"][strat]["max_drawdown"])
                for t, vrp, _ in groups
            ],
            dtype=np.float64,
        )
        all_y_b.extend(pnls.tolist())
        all_y_b.extend(dds.tolist())
        color = STRATEGY_COLORS[strat]

        ax_b.bar(
            gx + center_offset - bar_w_b / 2.0,
            pnls,
            width=bar_w_b,
            color=color,
            edgecolor="#1F2937",
            linewidth=0.6,
            zorder=3,
        )
        ax_b.bar(
            gx + center_offset + bar_w_b / 2.0,
            dds,
            width=bar_w_b,
            color=color,
            alpha=0.38,
            hatch="///",
            edgecolor=color,
            linewidth=0.8,
            zorder=3,
        )

    ax_b.axhline(0.0, color="#111827", linewidth=1.0, zorder=2)
    ax_b.axvline(1.5, color="#9CA3AF", linestyle=":", linewidth=1.2, zorder=2)
    ax_b.set_xticks(gx)
    ax_b.set_xticklabels([lbl for _, _, lbl in groups])
    ax_b.set_ylabel("Modeled Overlay Dollars ($)")
    ax_b.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_dollars_k))
    ax_b.set_ylim(min(all_y_b) - 1800.0, max(all_y_b) + 3800.0)
    ax_b.set_title(
        f"Layer B: Modeled BS Options Overlay (PIT)\n{overlay_kind} — NOT OPRA",
        pad=10,
    )

    ax_b.text(
        0.50,
        0.965,
        f"SYNTHETIC CHAIN: {overlay_kind} — NOT OPRA",
        transform=ax_b.transAxes,
        ha="center",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        color="#92400E",
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": "#FEF3C7",
            "edgecolor": "#D97706",
            "linewidth": 1.1,
        },
        zorder=8,
    )

    b_style_handles = [
        mpatches.Patch(
            facecolor="#6B7280", edgecolor="#1F2937", linewidth=0.6, label="Solid: Total P/L ($)"
        ),
        mpatches.Patch(
            facecolor="#6B7280",
            alpha=0.38,
            hatch="///",
            edgecolor="#4B5563",
            label="Hatched: MaxDD ($)",
        ),
    ]
    ax_b.legend(handles=b_style_handles, loc="lower left", fontsize=8.0)

    strat_handles = [
        mpatches.Patch(
            facecolor=STRATEGY_COLORS[s],
            edgecolor="#1F2937",
            linewidth=0.6,
            label=STRATEGY_LABELS[s],
        )
        for s in STRATEGIES
    ]
    fig.legend(
        handles=strat_handles,
        loc="upper center",
        bbox_to_anchor=(0.68, 0.905),
        ncol=3,
        frameon=True,
        fontsize=8.6,
    )

    n_waves = int(layer_a["targets"]["NVDA"]["pit"]["n_events"])
    fig.suptitle(
        "Public Semiconductors Dual-Layer Validation "
        f"(TSM + AVGO → NVDA / AMD, 2020Q1–2025Q2, n={n_waves})",
        fontsize=12.8,
        fontweight="bold",
        y=0.975,
    )
    return _save_figure(fig, out_path)


def generate_all_figures(
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    forward_path: Path = DEFAULT_FORWARD_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Path]:
    """Generate all four 180-DPI publication PNGs strictly from frozen JSON artifacts."""
    benchmark = _load_json(Path(benchmark_path))
    forward = _load_json(Path(forward_path))
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    return {
        "world_stress_matrix": plot_world_stress_matrix(
            benchmark, out_dir / "world_stress_matrix.png"
        ),
        "placebo_and_equity": plot_placebo_and_equity(
            benchmark, out_dir / "placebo_and_equity.png"
        ),
        "forward_calibration_4q": plot_forward_calibration_4q(
            forward, out_dir / "forward_calibration_4q.png"
        ),
        "public_semis_dual_layer": plot_public_semis_dual_layer(
            benchmark, out_dir / "public_semis_dual_layer.png"
        ),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 180-DPI publication figures strictly from frozen JSON artifacts."
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_BENCHMARK_PATH,
        help="Path to benchmark_results.json",
    )
    parser.add_argument(
        "--forward",
        type=Path,
        default=DEFAULT_FORWARD_PATH,
        help="Path to forward_calibration.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for generated PNG figures",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    outputs = generate_all_figures(
        benchmark_path=args.benchmark,
        forward_path=args.forward,
        output_dir=args.out_dir,
    )
    for name, path in outputs.items():
        print(f"wrote {name}: {path}")


if __name__ == "__main__":
    main()
