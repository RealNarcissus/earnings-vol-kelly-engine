"""Artifact-only publication figure generator for earnings-vol-kelly-engine.

Reads exclusively from frozen JSON artifacts under ``research/artifacts/`` and
produces four deterministic 180-DPI PNG figures under ``docs/figures/``.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK_PATH: Path = REPO_ROOT / "research" / "artifacts" / "benchmark_results.json"
DEFAULT_FORWARD_PATH: Path = REPO_ROOT / "research" / "artifacts" / "forward_calibration.json"
DEFAULT_OUTPUT_DIR: Path = REPO_ROOT / "docs" / "figures"

FIGURE_DPI: int = 180
PNG_METADATA: dict[str, str] = {"Software": "earnings-vol-kelly-engine"}

STRATEGIES: tuple[str, ...] = ("continuous_vol_ramp", "kelly_naive", "kelly_null_shrunk")
STRATEGY_LABELS: dict[str, str] = {
    "continuous_vol_ramp": "Continuous Vol Ramp",
    "kelly_naive": "Kelly Naive (p_null=0.00)",
    "kelly_null_shrunk": "Kelly Null-Shrunk (p_null=0.30)",
}
STRATEGY_SHORT: dict[str, str] = {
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
            "font.family": "DejaVu Sans", "font.size": 9.5,
            "axes.titlesize": 11.0, "axes.titleweight": "bold", "axes.labelsize": 9.5,
            "axes.edgecolor": "#4B5563", "axes.linewidth": 0.8, "axes.grid": True,
            "grid.color": "#D1D5DB", "grid.linestyle": "--", "grid.linewidth": 0.6,
            "grid.alpha": 0.7, "xtick.labelsize": 8.8, "ytick.labelsize": 8.8,
            "legend.fontsize": 8.5, "legend.frameon": True,
            "legend.facecolor": "white", "legend.edgecolor": "#D1D5DB",
            "figure.facecolor": "white", "axes.facecolor": "white",
        }
    )


def _strat_series(
    mapping: dict[str, Any], keys: Sequence[str], metric: str, scale: float = 1.0
) -> dict[str, np.ndarray]:
    return {
        s: np.array([float(mapping[k][s][metric]) * scale for k in keys], dtype=np.float64)
        for s in STRATEGIES
    }


def _fmt_dollars_k(val: float, _pos: int | None = None) -> str:
    sign = "-" if val < 0 else ""
    if abs(val) >= 1000.0:
        kv = abs(val) / 1000.0
        dec = 0 if math.isclose(kv, round(kv), abs_tol=1e-6) else 1
        return f"{sign}${kv:.{dec}f}k"
    return "$0" if math.isclose(val, 0.0, abs_tol=1e-9) else f"{sign}${abs(val):.0f}"


def _fmt_signed_dollars(val: float) -> str:
    return f"-${abs(val):,.2f}" if val < 0 else f"${val:,.2f}"


_LineStyle = Literal["-", "--", "-.", ":", "None"]


def _patch(
    color: str,
    label: str,
    *,
    ec: str = "#1F2937",
    lw: float = 0.6,
    alpha: float = 1.0,
    hatch: str | None = None,
) -> mpatches.Patch:
    return mpatches.Patch(
        facecolor=color, edgecolor=ec, linewidth=lw, alpha=alpha, hatch=hatch, label=label
    )


def _marker_handle(
    marker: str,
    label: str,
    *,
    color: str = "#111827",
    mfc: str = "white",
    ls: _LineStyle = "None",
    size: float = 6.5,
) -> Line2D:
    return Line2D(
        [0], [0], marker=marker, linestyle=ls, color=color, markerfacecolor=mfc,
        markeredgecolor="#111827", markersize=size, markeredgewidth=1.4, label=label,
    )


def _label_bars(
    ax: Axes,
    bars: Any,
    vals: Sequence[float] | np.ndarray,
    fmt: str,
    offset: float,
    *,
    color: str = "#111827",
    fontsize: float = 7.6,
) -> None:
    for rect, val in zip(bars, vals, strict=True):
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            val + offset if val >= 0 else val - offset,
            fmt.format(val), ha="center", va="bottom" if val >= 0 else "top",
            fontsize=fontsize, fontweight="bold", color=color, zorder=5,
        )


def _style_axis(
    ax: Axes, *, xticks: np.ndarray | None = None, labels: Sequence[str] | None = None,
    ylabel: str = "", title: str = "", zero_line: bool = True, dollars_y: bool = True,
) -> None:
    if zero_line:
        ax.axhline(0.0, color="#111827", linewidth=1.0, zorder=2)
    if xticks is not None:
        ax.set_xticks(xticks)
    if labels is not None:
        ax.set_xticklabels(list(labels))
    if ylabel:
        ax.set_ylabel(ylabel)
    if dollars_y:
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_dollars_k))
    if title:
        ax.set_title(title, pad=10)


def _finish_figure(
    fig: Figure,
    suptitle: str,
    out_path: Path,
    *,
    legend_y: float = 0.915,
    legend_x: float = 0.5,
    legend_fs: float = 9.2,
) -> Path:
    handles = [_patch(STRATEGY_COLORS[s], STRATEGY_LABELS[s]) for s in STRATEGIES]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(legend_x, legend_y),
        ncol=3, frameon=True, fontsize=legend_fs,
    )
    fig.suptitle(suptitle, fontsize=12.8, fontweight="bold", y=0.975)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path, dpi=FIGURE_DPI, facecolor="white", edgecolor="none", metadata=PNG_METADATA
    )
    plt.close(fig)
    return out_path


def _solid_hatched_handles(solid_lbl: str, hatched_lbl: str) -> list[mpatches.Patch]:
    return [
        _patch("#6B7280", solid_lbl),
        _patch("#6B7280", hatched_lbl, ec="#4B5563", lw=1.0, alpha=0.38, hatch="///"),
    ]


def _plot_solid_hatched_bars(
    ax: Axes, x: np.ndarray, primary_by_strat: dict[str, np.ndarray],
    dd_by_strat: dict[str, np.ndarray], *, std_by_strat: dict[str, np.ndarray] | None = None,
    spacing: float = 0.27, bar_w: float = 0.115,
) -> tuple[float, float]:
    all_vals: list[float] = []
    for s_idx, strat in enumerate(STRATEGIES):
        offset = (s_idx - 1) * spacing
        vals, dds, color = primary_by_strat[strat], dd_by_strat[strat], STRATEGY_COLORS[strat]
        all_vals.extend(vals.tolist() + dds.tolist())
        ax.bar(
            x + offset - bar_w / 2.0, vals, width=bar_w, color=color,
            edgecolor="#1F2937", linewidth=0.6, zorder=3,
        )
        if std_by_strat is not None:
            ax.errorbar(
                x + offset - bar_w / 2.0, vals, yerr=std_by_strat[strat], fmt="none",
                ecolor="#1F2937", elinewidth=1.0, capsize=2.5, capthick=0.9, zorder=4,
            )
        ax.bar(
            x + offset + bar_w / 2.0, dds, width=bar_w, color=color, alpha=0.38,
            hatch="///", edgecolor=color, linewidth=0.8, zorder=3,
        )
    return min(all_vals), max(all_vals)


def _text_box(
    ax: Axes, x: float, y: float, text: str, *, ha: str = "center", va: str = "center",
    fontsize: float = 8.2, color: str = "#111827", facecolor: str = "#F9FAFB",
    edgecolor: str = "#D1D5DB", pad: float = 0.25, use_axes_coords: bool = False, zorder: int = 7,
) -> None:
    kwargs: dict[str, Any] = {"transform": ax.transAxes} if use_axes_coords else {}
    bbox = {
        "boxstyle": f"round,pad={pad}", "facecolor": facecolor,
        "edgecolor": edgecolor, "alpha": 0.94, "linewidth": 0.9,
    }
    ax.text(
        x, y, text, ha=ha, va=va, fontsize=fontsize, fontweight="bold",
        color=color, zorder=zorder, bbox=bbox, **kwargs,
    )


def plot_world_stress_matrix(benchmark: dict[str, Any], out_path: Path) -> Path:
    """Figure 1: 4-world 12-seed PIT stress matrix (P/L, MaxDD, efficiency, risk util)."""
    _configure_style()
    matrix = benchmark["multi_seed_stress_matrix"]
    worlds = matrix["worlds"]
    n_seeds, n_q = int(matrix["n_seeds"]), int(matrix["n_quarters_per_seed"])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15.8, 6.5))
    fig.subplots_adjust(left=0.065, right=0.935, top=0.80, bottom=0.14, wspace=0.26)
    x = np.arange(len(WORLD_ORDER), dtype=np.float64)

    pnls = _strat_series(worlds, WORLD_ORDER, "mean_total_pnl")
    stds = _strat_series(worlds, WORLD_ORDER, "std_total_pnl")
    dds = _strat_series(worlds, WORLD_ORDER, "mean_max_drawdown")
    _plot_solid_hatched_bars(ax_a, x, pnls, dds, std_by_strat=stds)

    labels = [WORLD_LABELS[w] for w in WORLD_ORDER]
    _style_axis(
        ax_a, xticks=x, labels=labels, ylabel="Dollars ($ per 16Q run)",
        title="A. Mean 16Q Total P/L (±1σ) vs. Mean Max Drawdown",
    )
    ax_a.legend(
        handles=_solid_hatched_handles("Solid: Mean 16Q P/L (±1σ)", "Hatched: Mean MaxDD ($)"),
        loc="upper right", fontsize=8.2,
    )

    ax_b_right = ax_b.twinx()
    ax_b_right.grid(False)
    ratio_w = 0.25
    utils = _strat_series(worlds, WORLD_ORDER, "mean_risk_utilization", scale=100.0)
    all_ratios: list[float] = []
    for s_idx, strat in enumerate(STRATEGIES):
        offset, color = (s_idx - 1) * ratio_w, STRATEGY_COLORS[strat]
        ratios = pnls[strat] / dds[strat]
        all_ratios.extend(ratios.tolist())
        bars = ax_b.bar(
            x + offset, ratios, width=ratio_w * 0.88, color=color,
            edgecolor="#1F2937", linewidth=0.6, zorder=3,
        )
        _label_bars(ax_b, bars, ratios, "{:.2f}x", 0.16)
        ax_b_right.scatter(
            x + offset, utils[strat], marker="D", s=36,
            facecolor="white", edgecolor=color, linewidth=1.8, zorder=6,
        )

    _style_axis(
        ax_b, xticks=x, labels=labels,
        ylabel="Efficiency Ratio: Mean 16Q P/L / Mean MaxDD (x)",
        title="B. P/L-to-MaxDD Efficiency & Risk Utilization (%)", dollars_y=False,
    )
    ax_b.set_ylim(min(all_ratios) - 1.15, max(all_ratios) + 1.15)
    ax_b_right.set_ylabel("Mean Risk Utilization (% of $5,000 Cap)")
    ax_b_right.set_ylim(-5.0, 95.0)
    ax_b_right.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax_b.legend(
        handles=[
            _patch("#6B7280", "Bars: P/L / MaxDD (left)"),
            _marker_handle("D", "Diamonds: Risk Util % (right)", size=6.0),
        ],
        loc="upper right", fontsize=8.2,
    )
    return _finish_figure(
        fig,
        f"4-World Point-in-Time Stress Matrix ({n_seeds} Seeds × {n_q}Q, $5,000 Risk Cap)",
        out_path,
    )


def plot_placebo_and_equity(benchmark: dict[str, Any], out_path: Path) -> Path:
    """Figure 2: World A seed-42 PIT equity curves + execution stress & placebo test."""
    _configure_style()
    pit_a = benchmark["canonical_seed42"]["world_a_full"]["pit"]
    exec_stress = benchmark["execution_stress_world_a_seed42"]
    placebo = benchmark["placebo_world_a_seed42"]
    crush_ratio = float(exec_stress["realized_crush_ratio"])
    spread_mult = float(exec_stress["spread_multiplier"])
    n_shuffles = int(placebo["n_shuffles"])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15.8, 6.4))
    fig.subplots_adjust(left=0.065, right=0.965, top=0.80, bottom=0.16, wspace=0.22)

    quarters = [str(r["fiscal_quarter"]) for r in pit_a[STRATEGIES[0]]["ledger"]]
    qx = np.arange(len(quarters), dtype=np.float64)
    last_x = float(qx[-1])
    all_y_a: list[float] = []

    for strat in STRATEGIES:
        cum_pnl = np.array([float(r["cumulative_pnl_dollars"]) for r in pit_a[strat]["ledger"]])
        stressed_end = float(exec_stress["strategies"][strat]["stressed"]["total_pnl"])
        color = STRATEGY_COLORS[strat]
        all_y_a.extend(cum_pnl.tolist() + [stressed_end])

        ax_a.plot(qx, cum_pnl, color=color, linewidth=2.2, marker="o", markersize=4.2, zorder=4)
        ax_a.plot(
            [last_x, last_x + 0.55], [float(cum_pnl[-1]), stressed_end],
            color=color, linestyle=":", linewidth=1.5, zorder=3,
        )
        ax_a.scatter(
            [last_x + 0.55], [stressed_end], marker="X", s=72,
            color=color, edgecolor="#111827", linewidth=0.8, zorder=6,
        )
        _text_box(
            ax_a, last_x + 0.9, stressed_end - (600.0 if stressed_end < 5000.0 else 0.0),
            f"{STRATEGY_SHORT[strat]}\nStress: {_fmt_signed_dollars(stressed_end)}",
            ha="left", fontsize=8.0, color=color, facecolor="white", edgecolor=color, pad=0.22,
        )

    _style_axis(
        ax_a, xticks=qx[::2], ylabel="Cumulative Net P/L ($)",
        title=f"A. 16Q PIT Equity & Stress ({crush_ratio:.2f}x Crush, {spread_mult:.1f}x Spread)",
    )
    ax_a.set_xticklabels(quarters[::2], rotation=35, ha="right")
    ax_a.set_xlim(-0.5, last_x + 4.9)
    y_span = max(all_y_a) - min(all_y_a)
    ax_a.set_ylim(min(all_y_a) - 0.14 * y_span, max(all_y_a) + 0.12 * y_span)
    ax_a.legend(
        handles=[
            _marker_handle(
                "X", f"Stressed Endpoint ({crush_ratio:.2f}x / {spread_mult:.1f}x)",
                color="#374151", mfc="#6B7280", ls=":", size=7.5,
            )
        ],
        loc="upper left", fontsize=8.3,
    )

    px, pw = np.arange(len(STRATEGIES), dtype=np.float64), 0.30
    all_y_b: list[float] = []
    for idx, strat in enumerate(STRATEGIES):
        ps = placebo["strategies"][strat]
        obs, p_mean, p_std, p_95, p_val = (
            float(ps["observed_pnl"]), float(ps["placebo_mean"]),
            float(ps["placebo_std"]), float(ps["placebo_p95"]), float(ps["p_value"]),
        )
        all_y_b.extend([obs, p_mean + p_std, p_mean - p_std, p_95])
        ax_b.bar(
            idx - pw / 2.0, obs, width=pw, color=STRATEGY_COLORS[strat],
            edgecolor="#1F2937", linewidth=0.7, zorder=3,
        )
        ax_b.bar(
            idx + pw / 2.0, p_mean, width=pw, color="#9CA3AF", alpha=0.75,
            edgecolor="#374151", linewidth=0.7, zorder=3,
        )
        if p_std > 0.0:
            ax_b.errorbar(
                idx + pw / 2.0, p_mean, yerr=p_std, fmt="none",
                ecolor="#111827", elinewidth=1.2, capsize=4.0, zorder=5,
            )
        ax_b.scatter(
            [idx + pw / 2.0], [p_95], marker="^", s=62, color="#D97706",
            edgecolor="#111827", linewidth=0.8, zorder=6,
        )
        p_str = f"p = {p_val:.3f}" if p_val >= 0.1 else f"p = {p_val:.4f}"
        note = f"Obs: {_fmt_signed_dollars(obs)}\n{p_str}"
        if math.isclose(p_std, 0.0, abs_tol=1e-9):
            note += " (exact inv.)"
        _text_box(ax_b, idx, max(obs, p_mean + p_std, p_95) + 1800.0, note, va="bottom")

    _style_axis(
        ax_b, xticks=px, labels=[STRATEGY_SHORT[s] for s in STRATEGIES],
        ylabel="16Q Cumulative P/L ($)",
        title=f"B. Peer Permutation Placebo ({n_shuffles} Shuffles, Phipson–Smyth p)",
    )
    ax_b.set_ylim(min(min(all_y_b) - 3500.0, -3500.0), max(all_y_b) + 9500.0)
    ax_b.legend(
        handles=[
            _patch("#4B5563", "Observed 16Q P/L"),
            _patch("#9CA3AF", "Placebo Mean (±1σ)", ec="#374151", lw=1.0, alpha=0.75),
            _marker_handle("^", "Placebo 95th Pct (p95)", mfc="#D97706", size=7.0),
        ],
        loc="upper left", fontsize=8.2,
    )
    return _finish_figure(
        fig,
        "World A (Seed 42, PIT): Execution Stress Resilience & Peer Permutation Placebo",
        out_path,
    )


def plot_forward_calibration_4q(forward: dict[str, Any], out_path: Path) -> Path:
    """Figure 3: 4Q forward Monte Carlo calibration (n_paths=10,000) across 4 regimes."""
    _configure_style()
    meta, regimes = forward["metadata"], forward["regimes"]
    n_paths, n_q_fwd = int(meta["n_paths"]), int(meta["n_quarters_forward"])

    fig = plt.figure(figsize=(15.8, 9.6))
    outer = gridspec.GridSpec(
        2, 1, height_ratios=[1.0, 1.38], hspace=0.34,
        left=0.065, right=0.97, top=0.845, bottom=0.075,
    )
    ax_a = fig.add_subplot(outer[0])
    rx, offset_step = np.arange(len(REGIME_ORDER), dtype=np.float64), 0.25
    all_y_a: list[float] = []

    for s_idx, strat in enumerate(STRATEGIES):
        offset, color = (s_idx - 1) * offset_step, STRATEGY_COLORS[strat]
        r_strats = [regimes[r]["strategies"][strat] for r in REGIME_ORDER]
        means = [float(d["expected_pnl"]) for d in r_strats]
        p05s = [float(d["p05"]) for d in r_strats]
        p95s = [float(d["p95"]) for d in r_strats]
        losses = [float(d["prob_loss"]) * 100.0 for d in r_strats]
        all_y_a.extend(p05s + p95s)

        ax_a.vlines(rx + offset, p05s, p95s, color=color, linewidth=2.4, alpha=0.55, zorder=3)
        for vals_lim in (p05s, p95s):
            ax_a.scatter(rx + offset, vals_lim, marker="_", s=95, color=color, lw=2.0, zorder=4)
        ax_a.scatter(
            rx + offset, means, marker="o", s=68,
            facecolor=color, edgecolor="#111827", linewidth=0.9, zorder=5,
        )
        for r_idx, (m_val, p95_val, pl_pct) in enumerate(zip(means, p95s, losses, strict=True)):
            m_lbl = f"{m_val / 1000.0:+.1f}k" if abs(m_val) >= 1000.0 else f"{m_val:+.0f}"
            ax_a.text(
                rx[r_idx] + offset, p95_val + 2200.0, f"E={m_lbl}\nL={pl_pct:.0f}%",
                ha="center", va="bottom", fontsize=7.4, color="#1F2937",
            )

    _style_axis(
        ax_a, xticks=rx, labels=[REGIME_LABELS[r] for r in REGIME_ORDER],
        ylabel=f"{n_q_fwd}Q Terminal P/L ($)",
        title=f"A. {n_q_fwd}Q Expected P/L (●) with p05–p95 Interval & Loss Prob (L)",
    )
    ax_a.set_ylim(min(all_y_a) - 6500.0, max(all_y_a) + 16500.0)

    hist_grid = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=outer[1], hspace=0.42, wspace=0.18
    )
    for r_idx, regime in enumerate(REGIME_ORDER):
        ax_h = fig.add_subplot(hist_grid[r_idx // 2, r_idx % 2])
        r_strats = regimes[regime]["strategies"]
        max_pct = 0.0
        for strat in STRATEGIES:
            edges = np.asarray(r_strats[strat]["histogram"]["bin_edges"], dtype=np.float64)
            counts = np.asarray(r_strats[strat]["histogram"]["counts"], dtype=np.float64)
            probs_pct = (counts / float(np.sum(counts))) * 100.0
            max_pct = max(max_pct, float(np.max(probs_pct)))
            col = STRATEGY_COLORS[strat]
            ax_h.stairs(probs_pct, edges, fill=True, color=col, alpha=0.14, zorder=2)
            ax_h.stairs(probs_pct, edges, fill=False, color=col, lw=1.7, zorder=4)

        ax_h.axvline(0.0, color="#111827", linestyle="--", linewidth=0.9, zorder=5)
        ax_h.set_xlim(
            min(min(float(r_strats[s]["p05"]) for s in STRATEGIES) * 1.35, -3500.0),
            max(max(float(r_strats[s]["p95"]) for s in STRATEGIES) * 1.20, 4000.0),
        )
        ax_h.set_ylim(0.0, max_pct * 1.12)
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
                    f"  {STRATEGY_SHORT[s]}: "
                    f"{_fmt_signed_dollars(float(r_strats[s]['expected_pnl']))}"
                    for s in STRATEGIES
                ),
            ]
            _text_box(
                ax_h, 0.975, 0.94, "\n".join(drag_lines), ha="right", va="top",
                fontsize=8.0, facecolor="#FEF3C7", edgecolor="#D97706",
                pad=0.32, use_axes_coords=True,
            )

    return _finish_figure(
        fig,
        f"{n_q_fwd}Q Forward Monte Carlo Calibration ({n_paths:,} Paths, 40-Bin Histograms)",
        out_path, legend_y=0.942,
    )


def plot_public_semis_dual_layer(benchmark: dict[str, Any], out_path: Path) -> Path:
    """Figure 4: Strictly separated dual-layer public_semis (Layer A real vs Layer B modeled)."""
    _configure_style()
    ps = benchmark["public_semis"]
    layer_a, layer_b = ps["real_equity_readthrough"], ps["modeled_bs_overlay"]
    overlay_kind = str(layer_b["overlay_kind"])
    targets = ("NVDA", "AMD")

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(15.8, 6.7), gridspec_kw={"width_ratios": [1.0, 1.35]}
    )
    fig.subplots_adjust(left=0.065, right=0.97, top=0.78, bottom=0.14, wspace=0.22)

    tx, w_a = np.arange(len(targets), dtype=np.float64), 0.24
    pit_targets = [layer_a["targets"][t]["pit"] for t in targets]
    p_vals = [float(d["pearson_ic"]) for d in pit_targets]
    s_vals = [float(d["spearman_ic"]) for d in pit_targets]
    pm_vals = [float(d["placebo_ic_mean"]) for d in pit_targets]
    ps_vals = [float(d["placebo_ic_std"]) for d in pit_targets]

    b_p = ax_a.bar(
        tx - w_a, p_vals, width=w_a, color="#2563EB", edgecolor="#1F2937",
        linewidth=0.7, label="Pearson IC (PIT)", zorder=3,
    )
    b_s = ax_a.bar(
        tx, s_vals, width=w_a, color="#7C3AED", edgecolor="#1F2937",
        linewidth=0.7, label="Spearman IC (PIT)", zorder=3,
    )
    ax_a.bar(
        tx + w_a, pm_vals, width=w_a, color="#9CA3AF", alpha=0.75,
        edgecolor="#374151", linewidth=0.7, label="Placebo Null IC (±1σ)", zorder=3,
    )
    ax_a.errorbar(
        tx + w_a, pm_vals, yerr=ps_vals, fmt="none",
        ecolor="#111827", elinewidth=1.2, capsize=4.0, zorder=5,
    )
    _label_bars(ax_a, b_p, p_vals, "{:+.3f}", 0.025, color="#1E3A8A", fontsize=8.2)
    _label_bars(ax_a, b_s, s_vals, "{:+.3f}", 0.025, color="#4C1D95", fontsize=8.2)

    for idx, (t, pit_t) in enumerate(zip(targets, pit_targets, strict=True)):
        note = (
            f"{t} (n={int(pit_t['n_scored'])}/{int(pit_t['n_events'])})\n"
            f"Hit Rate: {float(pit_t['directional_hit_rate']) * 100.0:.1f}%\n"
            f"Placebo p = {float(pit_t['placebo_p_value']):.3f}"
        )
        _text_box(
            ax_a, idx, 0.36, note, va="top", fontsize=8.3,
            facecolor="#F8FAFC", edgecolor="#94A3B8", pad=0.30,
        )

    _style_axis(
        ax_a, xticks=tx, labels=[f"{t}\n(Real Equity)" for t in targets],
        ylabel="Information Coefficient (IC)",
        title="Layer A: Real Equity Read-Through (PIT)\nYahoo Finance Daily Bars & EPS Surprises",
        dollars_y=False,
    )
    ax_a.set_ylim(-0.62, 0.52)
    ax_a.legend(loc="lower left", fontsize=8.0)

    groups = [
        ("NVDA", "vrp_1.00", "NVDA\nVRP 1.00x"), ("NVDA", "vrp_1.15", "NVDA\nVRP 1.15x"),
        ("AMD", "vrp_1.00", "AMD\nVRP 1.00x"), ("AMD", "vrp_1.15", "AMD\nVRP 1.15x"),
    ]
    gx = np.arange(len(groups), dtype=np.float64)
    flat_b = {f"{t}_{v}": layer_b["targets"][t][v]["strategies"] for t, v, _ in groups}
    keys_b = [f"{t}_{v}" for t, v, _ in groups]
    pnls_b = _strat_series(flat_b, keys_b, "total_pnl")
    dds_b = _strat_series(flat_b, keys_b, "max_drawdown")
    y_lo_b, y_hi_b = _plot_solid_hatched_bars(ax_b, gx, pnls_b, dds_b)

    ax_b.axvline(1.5, color="#9CA3AF", linestyle=":", linewidth=1.2, zorder=2)
    _style_axis(
        ax_b, xticks=gx, labels=[lbl for _, _, lbl in groups],
        ylabel="Modeled Overlay Dollars ($)",
        title=f"Layer B: Modeled BS Options Overlay (PIT)\n{overlay_kind} — NOT OPRA",
    )
    ax_b.set_ylim(y_lo_b - 1800.0, y_hi_b + 3800.0)
    _text_box(
        ax_b, 0.50, 0.965, f"SYNTHETIC CHAIN: {overlay_kind} — NOT OPRA", va="top",
        fontsize=8.3, color="#92400E", facecolor="#FEF3C7", edgecolor="#D97706",
        pad=0.28, use_axes_coords=True, zorder=8,
    )
    ax_b.legend(
        handles=_solid_hatched_handles("Solid: Total P/L ($)", "Hatched: MaxDD ($)"),
        loc="lower left", fontsize=8.0,
    )
    n_ev = int(layer_a["targets"]["NVDA"]["pit"]["n_events"])
    return _finish_figure(
        fig,
        f"Public Semis Dual-Layer (TSM + AVGO → NVDA / AMD, 2020Q1–2025Q2, n={n_ev})",
        out_path, legend_y=0.905, legend_x=0.68, legend_fs=8.6,
    )


def generate_all_figures(
    benchmark_path: Path = DEFAULT_BENCHMARK_PATH,
    forward_path: Path = DEFAULT_FORWARD_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Path]:
    """Generate all four 180-DPI publication PNGs strictly from frozen JSON artifacts."""
    benchmark = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    forward = json.loads(Path(forward_path).read_text(encoding="utf-8"))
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
    parser = argparse.ArgumentParser(description="Generate 180-DPI PNGs from frozen artifacts.")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--forward", type=Path, default=DEFAULT_FORWARD_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    for name, path in generate_all_figures(args.benchmark, args.forward, args.out_dir).items():
        print(f"wrote {name}: {path}")


if __name__ == "__main__":
    main()
