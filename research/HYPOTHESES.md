# Pre-Registered Empirical Research Hypotheses (Slice 4)

> **Pre-Registration Discipline:** This document is committed on the worktree branch **strictly prior** to executing `research.run_benchmark` and `research.forward_calibration`. All strategy configurations, world parameters, and evaluation metrics are frozen before observing benchmark outputs.

## Core Thesis

Parametric fractional-Kelly options structuring (`KellyStructureOptimizer`) amplifies genuine predictive density edge when both directional peer read-through and volatility mispricing are present, but without explicit null-model mixture shrinkage ($p_{\text{null}} > 0$) and a model-free continuous volatility fallback (`ContinuousVolRamp`), it amplifies specification error and small-sample noise faster than alpha.

## Frozen Strategy Specifications

All experiments compare three fixed, un-tuned canonical engines under strict defined-risk accounting (`max_risk_cap = $5,000`, `bankroll = $100,000`, bid/ask execution + `$0.65/contract` each way, zero net short calls):

1. **`continuous_vol_ramp`** — `ContinuousVolRamp()` (model-free `stretch_rv20` ramp, zero peer or training-history inputs).
2. **`kelly_naive`** — `KellyStructureOptimizer(KellyConfig(p_null=0.0, strategy_name="kelly_naive"))`.
3. **`kelly_null_shrunk`** — `KellyStructureOptimizer(KellyConfig(p_null=0.30, strategy_name="kelly_null_shrunk"))`.

## Evaluation Metrics & Statistical Bars

- **Point-in-Time Walk-Forward (`pit`):** Primary out-of-sample protocol; every event uses only prior completed events (`exit_date <= entry_date`) and strictly public peer announcements (`is_announcement_public`).
- **Leave-One-Out Cross-Validation (`loo`):** Secondary diagnostic reported alongside `pit` to quantify small-sample estimation drag vs. full-sample power.
- **Robustness & Tail Metrics:** Cumulative net P/L, mean P/L per event, **ex-best-trade P/L** (total P/L minus single largest winning event), max peak-to-trough drawdown, win rate, directional vs. volatility structure share, and risk utilization (`avg_max_loss / max_risk_cap`).
- **Permutation Placebo Test:** Phipson–Smyth exact finite-sample $p$-value, computed by permuting quarterly peer fundamental payloads across quarters while holding announcement timestamps and PIT visibility masks fixed:

```math
p = \frac{1 + \sum_{b=1}^{B} \mathbf{1}\{\text{stat}_b \ge \text{stat}_{\text{obs}}\}}{B + 1}, \quad B = 100, \quad \alpha = 0.05
```

---

## Pre-Registered Falsifiable Hypotheses (H1–H6)

### H1 — World A (Full DGP: Active Peer Signal $\beta = 0.042$ + Active Vol Recency Bias $0.65$)
- **Prediction:** Across the 12-seed PIT stress matrix (`192` quarters) and canonical `seed=42`, both `kelly_naive` and `kelly_null_shrunk` outperform `continuous_vol_ramp` on cumulative net P/L and mean P/L per event.
- **Null-Shrinkage Tradeoff:** `kelly_null_shrunk` (`p_null=0.30`) retains the majority of `kelly_naive`'s directional alpha while achieving lower mean max drawdown.
- **Placebo Bar:** On canonical `seed=42` (`pit`), both Kelly engines pass the `100`-shuffle peer permutation placebo at `p < 0.05`, whereas `continuous_vol_ramp` exhibits exact invariance (`placebo_std == 0.0`).
- **Falsification:** Falsified if Kelly engines fail to beat `continuous_vol_ramp` in multi-seed mean P/L or fail the `p < 0.05` placebo bar on `world_a_full`.

### H2 — World B (Broken Peer Signal $\beta = 0.000$ + Active Vol Recency Bias $0.65$)
- **Prediction:** When the peer signal is pure noise ($\beta = 0$), `kelly_naive` (`p_null=0.0`) leaks risk into spurious directional bets in early quarters and suffers higher directional share and higher mean max drawdown (or lower risk-adjusted P/L) than `kelly_null_shrunk` (`p_null=0.30`).
- **Model-Free Fallback:** `continuous_vol_ramp` ignores peer signals completely and continues capturing the active volatility recency anomaly unharmed (positive multi-seed mean P/L).
- **Falsification:** Falsified if `kelly_null_shrunk` takes *more* directional trades or suffers strictly worse multi-seed drawdown than `kelly_naive` under $\beta = 0$, or if `continuous_vol_ramp` degrades relative to World A.

### H3 — World C (Fair Volatility `vol_recency_bias = 0.00` + Active Peer Signal $\beta = 0.042$)
- **Prediction:** With fair implied volatility and no recency mispricing, pure vol-timing (`continuous_vol_ramp`) earns near-zero or noise P/L (small or sporadic VRP/spread drag), whereas directional peer read-through separates the Kelly engines from `continuous_vol_ramp` across the multi-seed matrix.
- **Small-Sample Shrinkage Note:** Because early PIT quarters (`n_train = 0..4`) have high posterior uncertainty on $\hat{\beta}_n$, `kelly_null_shrunk` will trade more selectively than `kelly_naive` in small samples while preserving positive multi-seed directional separation over `continuous_vol_ramp`.
- **Falsification:** Falsified if `continuous_vol_ramp` systematically outperforms Kelly engines across the 12-seed `world_c_fair_vol` matrix.

### H4 — World D (Pure Market Efficiency Null: $\beta = 0.000$, `vol_recency_bias = 0.00`)
- **Prediction:** Under fair volatility and zero peer edge, no strategy should exhibit genuine positive alpha; small-sample heavy-tailed Student $t_{\nu_n}$ ($\nu_n = 4\text{--}10$, $s_0 = 0.075$) can induce Kelly optimizers to pay bid-ask spread and commission friction.
- **Shrinkage Protection:** `kelly_null_shrunk` (`p_null=0.30`) cuts spurious directional trades and reduces drawdown/friction drag relative to `kelly_naive` (`p_null=0.0`), while `continuous_vol_ramp` maintains the smallest drawdowns and lowest friction exposure.
- **Falsification:** Falsified if `kelly_null_shrunk` exhibits higher directional share or worse multi-seed drawdown than `kelly_naive` in `world_d_efficient_null`.

### H5 — Execution Stress & Structural 4-Quarter Forward Calibration
- **Execution Stress (`world_a_full`, `seed=42`, `pit`):** Applying realized partial IV crush (`realized_crush_ratio = 0.85` on live exit quotes) combined with `2.0x` live exit half-spreads degrades realized net P/L consistently across active strategies relative to baseline execution, without violating any risk invariant.
- **4-Quarter Forward Calibration (`10,000` paths conditioned on frozen 16Q `seed=42` posterior):**
  - Under `0%` structural break (`break_0pct`), Kelly engines achieve higher expected 4Q P/L than under `100%` structural break (`break_100pct`).
  - Under `25%` (`break_25pct`) and `100%` (`break_100pct`) structural-break regimes, `kelly_null_shrunk` improves left-tail protection (`p05` and strict `prob_loss = P(4Q_PnL < 0.0)`) relative to `kelly_naive`.
- **Falsification:** Falsified if `kelly_null_shrunk` fails to improve `p05` or `prob_loss` over `kelly_naive` under `break_100pct`, or if `break_0pct` fails to separate from `break_100pct`.

### H6 — Real Public Semiconductors Read-Through & Explicitly Separated BS Overlay (`TSM`, `AVGO` $\to$ `NVDA`, `AMD`)
- **Layer A (Real Equity Read-Through):** Report real close-to-close earnings log-return Pearson IC, Spearman IC, directional hit rate, mean signed return, and `100`-shuffle permutation placebo $p$-value honestly across `2020Q1`–`2025Q2` (`22` aligned waves, EPS surprises only — zero fabricated revenue/guidance consensus). Expect modest positive or noisy real-sample correlation across `~20–22` quarters without post-hoc tuning, and report negative/insignificant results transparently if observed (e.g., `AMD` vs `NVDA`).
- **Layer B (Modeled BS-Reconstructed Options Overlay):** Explicitly segregated and labeled `modeled_bs_reconstructed_not_opra` (`vrp_multiplier in {1.00, 1.15}`, `2.5%` half-spread, strictly PIT variance decomposition). Never conflate modeled overlay P/L with historical OPRA options fills.
- **Falsification:** Any failure to maintain strict Layer A / Layer B separation, any lookahead peer inclusion (e.g., same-day AMC or post-entry `AVGO`), or any post-hoc tuning of hyperparameters on the public semis sample invalidates the test.
