# Earnings Volatility & Null-Shrunk Kelly Options Engine

[![CI](https://github.com/RealNarcissus/earnings-vol-kelly-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/RealNarcissus/earnings-vol-kelly-engine/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Point-in-time earnings volatility pricing, defined-risk options accounting, and null-shrunk CRRA fractional-Kelly structure optimization.**

> **Executive Summary:** Under a strict point-in-time (PIT) walk-forward engine across **4 synthetic market regimes (12 seeds × 16 quarters)**, **10,000-path forward stress calibrations**, and **real semiconductor earnings (`TSM` + `AVGO` → `NVDA` / `AMD`, `2020Q1–2025Q2`)**, explicit null-model mixture shrinkage (`p_null = 0.30`) preserves **`83.0%`** of naive Kelly P/L in full-edge regimes while cutting mean max drawdown by **`-27.0%`** (reaching **`6.71x` P/L-to-MaxDD**) and slashing friction drawdown by **`-53.1%`** under pure market efficiency (`World D`). When peer predictability fails (`World B`), a model-free implied-vs-diffusive carry engine delivers **`5.47x` P/L-to-MaxDD** without consulting peer data.

---

## 1. Research Thesis & Strategy Taxonomy

Cross-sectional earnings read-throughs (upstream bellwethers reporting ahead of downstream targets) and short-horizon implied-volatility recency stretch are orthogonal return drivers with asymmetric failure modes. Treating a small-sample (`n <= 16`) predictive regression as exact inside a leveraged options optimizer amplifies specification error and bid-ask slippage faster than alpha.

This repository isolates and evaluates **three un-tuned canonical engines** under strict PIT causality, **defined-risk payoff accounting** (`net_calls >= 0`, exact ask-on-buy / bid-on-sell execution, `$0.65`/contract each-way fees, `$5,000` per-event max-loss cap, `$100,000` bankroll), and **zero-lookahead vendor forensics**:

1. **`continuous_vol_ramp`** — Model-free implied-event vs. diffusive volatility carry engine (`stretch_rv20` ramp); strictly invariant to peer reports and training history.
2. **`kelly_naive`** — Conjugate Normal–Inverse-Gamma (NIG) Bayesian peer-dispersion optimizer with von Neumann–Morgenstern CRRA utility (`gamma = 2.0`) and zero efficiency shrinkage (`p_null = 0.00`).
3. **`kelly_null_shrunk`** — Identical conjugate NIG + VNM CRRA (`gamma = 2.0`) optimizer incorporating explicit efficiency-null mixture shrinkage (`p_null = 0.30`).

---

## 2. Mathematical Formulation & Microstructure Accounting

### 2.1 Conjugate NIG Peer-Dispersion Predictor ([`src/models/nig_peer.py`](src/models/nig_peer.py))
- **Strictly Causal Peer Standardization:** Raw equal-weighted peer surprise composites `c_t` (using strictly public announcements: `BMO` allowed on `entry_date`, same-day `AMC` excluded) are normalized by a PIT regularized RMS scale computed solely from completed training events `exit_i <= entry_date`:
  $$\hat{s}_{c,t} = \sqrt{\frac{\nu_{c,0} s_{c,0}^2 + \sum_{i=1}^{n} c_i^2}{\nu_{c,0} + n}}, \qquad x_t = \frac{c_t}{\hat{s}_{c,t}}$$
- **Conjugate Normal–Inverse-Gamma Posterior:** Starting from an uninformative prior ($\beta_0 = 0$, $\kappa_0 = 4$, $\nu_0 = 4$, $s_0 = 0.075$, zero simulator leakage), exact conjugate regression updates yield posterior parameters $(\hat{\beta}_n, \kappa_n, \nu_n, s_n)$ and leverage-widened Student-$t_{\nu_n}$ predictive density plus an unconditional variance-matched null component:
  $$r_{t+1} \mid \mathcal{F}_t, x_t \sim (1 - p_{\text{null}})\, t_{\nu_n}\!\left(\hat{\beta}_n x_t,\; s_n \sqrt{\frac{\nu_n - 2}{\nu_n}\left(1 + \frac{x_t^2}{\kappa_n}\right)}\right) + p_{\text{null}}\, \mathcal{N}\!\left(\mu_{\text{null}},\; V_{\text{hold}}\right)$$
  Discrete quadrature grids for both components are numerically centered post-clipping so $\mathbb{E}_{\text{grid}}[e^{r - \mu}] = e^{r_f \Delta t}$, eliminating phantom Jensen drift.

### 2.2 Tower-Property Term Structure & Exit-Smile Pricer ([`src/pricing/smile_pricer.py`](src/pricing/smile_pricer.py), [`src/models/vol_stretch.py`](src/models/vol_stretch.py))
- **Bounded PIT Entry Smile:** Fits $\sigma_{\text{entry}}(k) = \sigma_0 (1 + a k + b k^2)$ ($k = \ln(K/S_0)$) with automatic $2 \to 1 \to 0$ polynomial degradation whenever OLS intercepts leave `[0.02, 5.0]` or extreme one-sided OTM fits exceed `|a| <= 2.5`, `|b| <= 6.0`.
- **Variance Conservation & Dimensionless Stretch:** Decomposes weekly (`T_w`) and 30-day (`T_30`) variance into daily diffusive vol and priced earnings event variance:
  $$\sigma_{\text{diff}}^2 = \frac{\sigma_{30}^2 T_{30} - \sigma_0^2 T_w}{T_{30} - T_w}, \qquad V_{\text{event}} = \max\!\left(0,\; \sigma_0^2 T_w - \sigma_{\text{diff}}^2 T_w\right), \qquad \text{stretch} = \frac{\sqrt{V_{\text{event}}}}{\sigma_{\text{diff}} / \sqrt{252}}$$
  `ContinuousVolRamp` maps `stretch` linearly around fair anchor `pivot = 3.0` (`deadzone = 0.5`, `ramp_span = 1.8`) into `short_iron_condor` or `long_otm_strangle`.
- **Market-Anchored Holding Variance:** Repricing post-event option grids with $\sigma_{\text{exit}}^2 T_{\text{exit}} = (1 - \lambda_{\text{crush}}) V_{\text{event}} + \sigma_{\text{diff}}^2 T_{\text{exit}}$ and anchoring the null holding variance to $V_{\text{hold}} = \max(10^{-8},\; \sigma_0^2 T_w - \sigma_{\text{exit}}^2 T_{\text{exit}})$ preserves fair option martingales, yielding an exact **No-Trade-Under-Efficiency Theorem** (`NO_TRADE` whenever `p_null = 1.0` on fair Black–Scholes chains, proven across contango and partial-crush regimes).

### 2.3 VNM CRRA Null-Shrunk Fractional-Kelly Optimizer ([`src/strategy/kelly_optimizer.py`](src/strategy/kelly_optimizer.py))
- For each of **14 canonical defined-risk structures** (bullish, bearish, and volatility regimes), evaluates exact von Neumann–Morgenstern CRRA certainty-equivalent log wealth in centered cumulant / log-sum-exp space (eliminating $\gamma \to 1^+$ catastrophic cancellation):
  $$u_{\text{mix}}(q) = \begin{cases} \mathbb{E}_{\text{mix}}[\ln W(q)], & \gamma = 1 \\ \dfrac{1}{1 - \gamma} \ln \mathbb{E}_{\text{mix}}\!\left[W(q)^{1-\gamma}\right], & \gamma > 1 \end{cases}$$
- Maximizes scaled certainty equivalent $f_{\text{kelly}} \cdot u_{\text{mix}}(q)$ (`f_kelly = 0.25`, `gamma = 2.0`, `min_edge_bps = 10.0`) over discrete integers $q \in \{0, \dots, q_{\max}\}$ in $O(\log q_{\max})$ evaluations via exact discrete concavity search.

### 2.4 Defined-Risk Payoff Engine & Zero-Lookahead Forensics ([`src/risk/payoff_engine.py`](src/risk/payoff_engine.py), [`src/data/forensics_loader.py`](src/data/forensics_loader.py))
- **Analytical Vertex-Minimum Margin:** Enforces `sum(call contracts) >= 0` (bounding downside as $S_T \to \infty$) and verifies exact worst-case loss over all piecewise-linear vertices $\{0\} \cup \{K_i\}$ including round-trip `$1.30`/contract fees against the `$5,000` risk cap.
- **Autonomous Forensics Pipeline:** Audits raw vendor tables with zero silent row drops across 6 structured `AuditCode` regimes: `DUPLICATE_BAR`, `MISSING_TRADING_DAY`, `UNADJUSTED_SPLIT` (4:1 bars/earnings/options repair without future leakage), `PRESPLIT_ROUNDING_TIE`, `TICKER_RENAME`, and `CROSSED_QUOTE` quarantine.

---

## 3. Empirical Results

### 3.1 Four-World PIT Stress Matrix (12 Seeds × 16Q, `$5,000` Risk Cap)

All figures are read from [`research/artifacts/benchmark_results.json`](research/artifacts/benchmark_results.json). Here **`P/L-to-MaxDD`** is defined strictly as **`Mean 16Q Total P/L / Mean Max Drawdown`**:

| World (DGP Regime) | Strategy | Mean 16Q P/L | Std 16Q P/L | Mean MaxDD | P/L-to-MaxDD | Risk Util | Trades/16Q | Dir Share |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **World A** (`world_a_full`: peer $\beta=0.042$, vol bias `0.65`) | `continuous_vol_ramp` | `$10,587.39` | `$7,998.58` | `$3,377.96` | `3.13x` | `30.2%` | `11.42` | `0.0%` |
| | `kelly_naive` | `$37,431.26` | `$20,098.31` | `$6,336.50` | `5.91x` | `68.4%` | `13.58` | `49.7%` |
| | `kelly_null_shrunk` | `$31,054.06` | `$20,812.58` | `$4,627.23` | **`6.71x`** | `50.5%` | `11.50` | `48.6%` |
| **World B** (`world_b_broken_peer`: peer $\beta=0.000$, vol bias `0.65`) | `continuous_vol_ramp` | `$12,216.99` | `$9,625.24` | `$2,233.74` | **`5.47x`** | `27.1%` | `10.75` | `0.0%` |
| | `kelly_naive` | `$12,809.10` | `$15,903.31` | `$7,440.67` | `1.72x` | `61.8%` | `12.58` | `29.1%` |
| | `kelly_null_shrunk` | `$10,836.63` | `$13,431.14` | `$5,360.83` | `2.02x` | `44.0%` | `10.42` | `31.2%` |
| **World C** (`world_c_fair_vol`: peer $\beta=0.042$, vol bias `0.00`) | `continuous_vol_ramp` | `$62.52` | `$1,016.99` | `$754.87` | `0.08x` | `4.0%` | `2.25` | `0.0%` |
| | `kelly_naive` | `$10,137.77` | `$17,531.01` | `$5,749.47` | `1.76x` | `49.4%` | `9.67` | `76.7%` |
| | `kelly_null_shrunk` | `$7,489.99` | `$14,207.57` | `$4,083.17` | **`1.83x`** | `26.3%` | `6.00` | `87.5%` |
| **World D** (`world_d_efficient_null`: peer $\beta=0.000$, vol bias `0.00`) | `continuous_vol_ramp` | `$792.27` | `$1,028.85` | `$291.06` | `2.72x` | `4.1%` | `2.25` | `0.0%` |
| | `kelly_naive` | `-$3,722.23` | `$5,953.99` | `$7,878.56` | `-0.47x` | `36.9%` | `8.17` | `56.1%` |
| | `kelly_null_shrunk` | `-$2,243.68` | `$3,866.61` | `$3,694.32` | `-0.61x` | `12.9%` | `3.92` | `63.8%` |

![4-World PIT Stress Matrix](docs/figures/world_stress_matrix.png)
*Figure 1: 12-seed × 16Q PIT stress matrix across Worlds A–D. Panel A compares mean 16Q total P/L (±1σ) against mean max drawdown; Panel B compares P/L-to-MaxDD efficiency against mean risk utilization.*

### 3.2 World A (Seed 42, PIT): Execution Stress & Peer Permutation Placebo

**Execution Stress (`realized_crush_ratio = 0.85`, `spread_multiplier = 2.0`):**

| Strategy | Baseline 16Q P/L | Stressed 16Q P/L | Execution Delta | Baseline MaxDD | Stressed MaxDD |
|---|---:|---:|---:|---:|---:|
| `continuous_vol_ramp` | `$1,351.93` | `-$433.81` | `-$1,785.74` | `$2,978.57` | `$2,992.93` |
| `kelly_naive` | `$33,707.42` | `$29,020.37` | `-$4,687.05` | `$4,967.59` | `$4,994.05` |
| `kelly_null_shrunk` | `$24,208.72` | `$21,751.73` | `-$2,456.99` | `$2,787.84` | `$2,805.76` |

**Peer Permutation Placebo (`n_shuffles = 100`, exact Phipson–Smyth $p$-value):**

| Strategy | Observed 16Q P/L | Placebo Mean | Placebo Std | Placebo p95 | Phipson–Smyth $p$ |
|---|---:|---:|---:|---:|---:|
| `continuous_vol_ramp` | `$1,351.93` | `$1,351.93` | `$0.00` | `$1,351.93` | `1.000` (exact invariance) |
| `kelly_naive` | `$33,707.42` | `$5,656.81` | `$7,679.07` | `$18,998.42` | `0.0198` |
| `kelly_null_shrunk` | `$24,208.72` | `$2,753.23` | `$5,387.66` | `$14,027.57` | `0.0198` |

![World A Seed 42 Equity Stress and Placebo](docs/figures/placebo_and_equity.png)
*Figure 2: World A (`seed=42`, PIT) cumulative equity trajectories with `0.85x` crush / `2.0x` spread stressed endpoints (Panel A) and `100`-shuffle peer permutation placebo results (Panel B).*

### 3.3 Four-Quarter Forward Monte Carlo Calibration (`10,000` Paths)

From [`research/artifacts/forward_calibration.json`](research/artifacts/forward_calibration.json), conditioned across **12 independent 16-quarter World A histories** (`seeds 42–53`, each evaluated at `n_effective = 16`, `nu_n = 20`) with variance-matched null shocks (`0.0684` marginal jump vol) and explicit Gaussian-martingale full efficiency across 4 structural-break regimes:

| Regime | `continuous_vol_ramp` E[4Q P/L] (p05, Loss%) | `kelly_naive` E[4Q P/L] (p05, Loss%) | `kelly_null_shrunk` E[4Q P/L] (p05, Loss%) |
|---|---:|---:|---:|
| `break_0pct` | `$2,896.13` (`-$3,285.87`, `30.2%`) | `$14,792.24` (`-$7,050.49`, `23.7%`) | `$12,318.23` (`-$5,291.26`, `22.4%`) |
| `break_25pct` | `$3,037.05` (`-$3,333.38`, `30.3%`) | `$13,051.19` (`-$8,547.25`, `27.0%`) | `$10,840.31` (`-$6,681.08`, `25.9%`) |
| `break_100pct_peer` | `$2,908.39` (`-$3,414.42`, `30.1%`) | `$5,491.93` (`-$11,445.20`, `39.7%`) | `$4,528.58` (`-$9,218.73`, `38.9%`) |
| `break_100pct_full_efficiency` | `-$77.74` (`-$2,082.82`, `28.8%`) | `-$851.30` (`-$12,170.94`, `52.9%`) | `-$519.84` (`-$9,475.20`, `43.2%`) |

![4Q Forward Monte Carlo Calibration](docs/figures/forward_calibration_4q.png)
*Figure 3: 4Q forward Monte Carlo calibration (`10,000` paths). Panel A shows expected 4Q P/L with 5th–95th percentile intervals and loss probabilities; Panel B renders the saved 40-bin terminal P/L histograms across all four regimes, highlighting full-efficiency friction drag.*

### 3.4 Real Public Semiconductors Dual-Layer Validation (`TSM` + `AVGO` → `NVDA` / `AMD`, `2020Q1–2025Q2`, `n=22`)

**Layer A — Real Equity Read-Through (PIT, Yahoo Finance daily bars & EPS surprises only):**

| Target | Scored Events | Pearson IC | Spearman IC | Directional Hit Rate | Placebo $p$-value |
|---|---:|---:|---:|---:|---:|
| `NVDA` | `21 / 22` | `+0.162` | `+0.127` | `61.9%` | `0.119` |
| `AMD` | `21 / 22` | `-0.388` | `-0.403` | `42.9%` | `0.832` |

**Layer B — Modeled BS Options Overlay (`modeled_bs_reconstructed_not_opra` — NOT OPRA, `2.5%` rel half-spread, `min_ask = $0.02`):**

| Target & VRP | `continuous_vol_ramp` P/L (MaxDD) | `kelly_naive` P/L (MaxDD) | `kelly_null_shrunk` P/L (MaxDD) |
|---|---:|---:|---:|
| `NVDA` (`vrp_1.00`) | `$1,596.93` (`$4,349.39`) | `$11,819.57` (`$6,990.86`) | `$9,009.60` (`$2,986.27`) |
| `NVDA` (`vrp_1.15`) | `-$2,207.94` (`$5,135.30`) | `$2,783.67` (`$5,489.34`) | `$5,401.72` (`$2,180.78`) |
| `AMD` (`vrp_1.00`) | `-$1,628.70` (`$3,120.84`) | `-$2,449.77` (`$2,562.69`) | `-$1,971.30` (`$1,971.30`) |
| `AMD` (`vrp_1.15`) | `-$4,309.13` (`$4,324.49`) | `-$2,164.82` (`$7,331.98`) | `-$1,103.28` (`$1,316.10`) |

![Public Semiconductors Dual-Layer Validation](docs/figures/public_semis_dual_layer.png)
*Figure 4: Strictly separated dual-layer public semiconductors validation. Layer A reports real Yahoo Finance equity read-through IC, hit rates, and permutation placebo $p$-values; Layer B reports the synthetic `modeled_bs_reconstructed_not_opra` options overlay.*

---

## 4. Architecture & Formal Verification

- **[`src/`](src/schemas.py)** — Production library with AST-enforced isolation (`data`, `pricing`, `risk`, `models`, `strategy` cannot import `src.sim` or `research`):
  - [`src/schemas.py`](src/schemas.py) — Pure-stdlib immutable data contracts, accounting constants (`$0.65`/ct, `$5,000` cap, `100` multiplier), and `AuditCode` enum.
  - [`src/numeric.py`](src/numeric.py) — Shared finite/bool/integer scalar guards, Student-$t$ scale helper, and chain uniformity validators.
  - [`src/sim/market_generator.py`](src/sim/market_generator.py) — 4-world synthetic market DGP (`world_a_full`, `world_b_broken_peer`, `world_c_fair_vol`, `world_d_efficient_null`) with optional vendor corruption injector.
  - [`src/data/forensics_loader.py`](src/data/forensics_loader.py) & [`src/data/public_semis.py`](src/data/public_semis.py) — Zero-lookahead vendor audit/repair pipeline and frozen offline `public_semis` fixture loader ([`src/data/fixtures/public_semis.json`](src/data/fixtures/public_semis.json)).
  - [`src/pricing/black_scholes.py`](src/pricing/black_scholes.py) & [`src/pricing/smile_pricer.py`](src/pricing/smile_pricer.py) — Vectorized Black–Scholes pricing/Greeks (`0-DTE`, subnormal, and `+inf` vol limits), quadratic smile fitting, calendar variance conservation, and post-earnings IV crush projection.
  - [`src/risk/payoff_engine.py`](src/risk/payoff_engine.py) — Exact piecewise-linear vertex-minimum defined-risk auditor (`net_calls >= 0`), ask/bid & commission accounting, and integer contract risk-cap scaling.
  - [`src/models/nig_peer.py`](src/models/nig_peer.py), [`src/models/vol_stretch.py`](src/models/vol_stretch.py), [`src/models/ensemble.py`](src/models/ensemble.py) — Conjugate NIG Bayesian peer regression, `stretch_rv20` volatility estimator, and PIT event context builder.
  - [`src/strategy/continuous_vol_ramp.py`](src/strategy/continuous_vol_ramp.py) & [`src/strategy/kelly_optimizer.py`](src/strategy/kelly_optimizer.py) — Model-free vol ramp and 14-structure CRRA (`gamma = 2.0`) null-shrunk fractional-Kelly optimizer.
- **`research/`** — Pre-registered hypotheses ([`research/HYPOTHESES.md`](research/HYPOTHESES.md)), benchmark runner ([`research/run_benchmark.py`](research/run_benchmark.py)), 4Q forward Monte Carlo calibration ([`research/forward_calibration.py`](research/forward_calibration.py)), frozen JSON artifacts ([`research/artifacts/`](research/artifacts/benchmark_results.json)), and strictly artifact-only figure generator ([`research/figures.py`](research/figures.py)).
- **`tests/`** — 100% offline verification suite (**181** tests total: **153** fast inner-loop tests via `-m "not slow"` plus **28** heavy `1,000`-example Hypothesis and multi-seed tests, enforced via [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):
  - [`tests/test_math_invariants.py`](tests/test_math_invariants.py): **23** Hypothesis property-based mathematical proofs (`1,000` examples each) + **2** counterexample regression suites (**25** tests total) covering Black–Scholes parity/PDE/convexity, smile no-arbitrage, payoff vertex minimum & scaling homogeneity, NIG conjugate identities, and Kelly No-Trade-Under-Efficiency & `p_null` shrinkage.
  - [`tests/test_historical_regressions.py`](tests/test_historical_regressions.py): **43** fast minimal regression + Hypothesis fuzz tests locking every historical bug, Cold Gate blocker, and edge case (`R01`–`R22`), protected by an AST presence ratchet in `tests/test_repo_invariants.py`.
  - [`tests/test_repo_invariants.py`](tests/test_repo_invariants.py): **11** executable repository invariants enforcing AST package isolation, zero network imports, zero hardcoded DGP constants in core `src/`, zero wall-clock/local-TZ calls, defined-risk guarantees across all 14 canonical structures, and mandatory adversarial lookahead/forensics oracles.
  - [`tests/test_report_and_hygiene.py`](tests/test_report_and_hygiene.py): Artifact-only AST isolation for `research/figures.py`, deterministic PNG regeneration checks, `README.md` ↔ JSON numerical parity, and link/license hygiene.

---

## 5. Pre-Registered H1–H6 Scorecard

Evaluated strictly against the hypotheses pre-registered in [`research/HYPOTHESES.md`](research/HYPOTHESES.md) prior to executing `research.run_benchmark` and `research.forward_calibration`:

| Hypothesis | Verdict | Quantitative Evidence |
|---|---|---|
| **H1 (World A Full DGP)** | **Supported** | Both Kelly engines beat `continuous_vol_ramp` (`$37,431.26` & `$31,054.06` vs `$10,587.39`); `kelly_null_shrunk` retains `83.0%` of naive P/L while cutting Mean MaxDD `-27.0%` (`$6,336.50` → `$4,627.23`, highest `6.71x` ratio). Seed-42 placebo passes at `p = 0.0198` for both Kelly engines; `continuous_vol_ramp` has exact invariance (`placebo_std = $0.00`, `p = 1.000`). |
| **H2 (World B Broken Peer)** | **Supported (nuanced on share)** | `continuous_vol_ramp` is unharmed (`$12,216.99`, `5.47x` P/L-to-MaxDD). Comparing `kelly_naive` → `kelly_null_shrunk`: absolute directional trades drop **`3.67` → `3.25`** (vol trades `8.91` → `7.17`, total `12.58` → `10.42`), risk utilization drops **`61.8%` → `44.0%`**, and Mean MaxDD drops **`$7,440.67` → `$5,360.83` (`-28.0%`)** (P/L-to-MaxDD improves `1.72x` → `2.02x`). However, `directional_share` ticks up slightly (`29.1%` → `31.2%`) because `p_null = 0.30` prunes marginal vol/overall trades faster than highest-conviction directional setups. |
| **H3 (World C Fair Vol)** | **Supported** | `continuous_vol_ramp` collapses to near-zero noise (`$62.52`, `0.08x`), while `kelly_naive` (`$10,137.77`, `1.76x`) and `kelly_null_shrunk` (`$7,489.99`, `1.83x`) preserve positive directional separation across 12 seeds. |
| **H4 (World D Efficient Null)** | **Supported (nuanced on share)** | Under zero peer edge and fair vol, both Kelly engines pay spread/commission friction (`-$3,722.23` naive vs `-$2,243.68` shrunk). Comparing `kelly_naive` → `kelly_null_shrunk`: absolute directional trades drop **`4.59` → `2.50`** (vol trades `3.58` → `1.42`, total `8.17` → `3.92`), risk utilization drops **`36.9%` → `12.9%`**, and Mean MaxDD slashes **`$7,878.56` → `$3,694.32` (`-53.1%`)**. As in World B, `directional_share` ticks up (`56.1%` → `63.8%`) because `p_null = 0.30` prunes marginal vol trades even faster than directional trades. See Section 6 for `continuous_vol_ramp`'s `+$792.27` Student-$t_5$ note. |
| **H5 (Execution Stress & 4Q Forward)** | **Supported** | Execution stress (`0.85x` crush, `2.0x` spread) degrades all three strategies cleanly (`-$1,785.74`, `-$4,687.05`, `-$2,456.99`) with zero risk violations. Across `10,000` forward paths, `break_0pct` separates cleanly from `break_100pct_peer` and `break_100pct_full_efficiency`, and `kelly_null_shrunk` improves both `p05` and `prob_loss` over `kelly_naive` in every break regime (`break_25pct`: `-$6,681.08` vs `-$8,547.25`, `25.9%` vs `27.0%`; `break_100pct_peer`: `-$9,218.73` vs `-$11,445.20`, `38.9%` vs `39.7%`; `break_100pct_full_efficiency`: `-$9,475.20` vs `-$12,170.94`, `43.2%` vs `52.9%`). |
| **H6 (Public Semis Dual-Layer)** | **Supported (honest mixed signal)** | Strict Layer A / Layer B separation and PIT visibility maintained with zero tuning. Layer A real equity read-through is modest and statistically noisy on `NVDA` (`pearson_ic = +0.162`, `p = 0.119`) and negative on `AMD` (`pearson_ic = -0.388`, `p = 0.832`). Layer B (`modeled_bs_reconstructed_not_opra`) is explicitly isolated and never presented as OPRA fills. |

---

## 6. Honest Limitations & Methodological Boundaries

1. **Synthetic Layer B Option Chains (NOT OPRA):** Layer B of `public_semis` uses `modeled_bs_reconstructed_not_opra` synthetic option chains (`2.5%` relative half-spread, `min_ask = $0.02`) derived from PIT realized/implied variance decomposition, **not** historical OPRA option quotes or live liquidity. Layer B P/L cannot be treated as realized historical options execution.
2. **Negative `AMD` Real Equity Read-Through:** On real Yahoo Finance data (`2020Q1–2025Q2`), the `TSM + AVGO` → `AMD` PIT read-through is negative (`pearson_ic = -0.388`, `directional_hit_rate = 42.9%`, `placebo_p_value = 0.832`).
3. **Modest, Statistically Noisy `NVDA` Read-Through:** `NVDA` Layer A read-through is positive but modest and not statistically significant at `n = 21` scored events (`pearson_ic = +0.162`, `directional_hit_rate = 61.9%`, `placebo_p_value = 0.119`).
4. **World D `continuous_vol_ramp` Student-$t_5$ Tail-Cap Artifact:** In the 12-seed synthetic World D (`world_d_efficient_null`), `continuous_vol_ramp` posts `+$792.27` at `4.1%` risk utilization (`2.25` trades/16Q). This is not free alpha—it reflects (a) standardized Student-$t_5$ idiosyncratic shocks (`sqrt(3/5) * t_5`) placing `37.16%` vs `31.02%` Normal density inside `±0.5x` short iron-condor strikes while `±1.5x` wings cap extreme tails (`15.70%` lower expected condor payout than under Gaussian shocks), plus (b) transient AR(1) `sigma_diff` dip sampling noise over `2.25` trades/16Q. Under `10,000`-path Gaussian martingale shocks (`break_100pct_full_efficiency`), `continuous_vol_ramp` drops cleanly to `-$77.74` (alongside `kelly_null_shrunk` `-$519.84` and `kelly_naive` `-$851.30`).

---

## 7. Reproducibility & Verification

All tests, benchmarks, forward calibrations, and figures run 100% offline with pinned dependencies via `uv`:

```bash
# Fast inner-loop suite (153 passed / 28 slow deselected, ~20s)
uv run pytest -m "not slow" -q

# Full offline test suite across UTC and non-UTC timezones (181 tests total)
uv run pytest tests/test_report_and_hygiene.py -q
TZ=UTC uv run pytest -q && TZ=Asia/Seoul uv run pytest -q

# Lint and strict static type check
uv run ruff check . && uv run pyright --warnings

# Regenerate 180-DPI figures strictly from frozen JSON artifacts
uv run python -m research.figures

# Re-run full benchmark suite (optional; frozen artifacts are already committed)
uv run python -m research.run_benchmark
```

## License

Released under the [MIT License](LICENSE).
