# AGENTS.md

Repository law for `earnings-vol-kelly-engine`. Core research thesis: parametric Kelly structuring amplifies genuine predictive density edge, but without explicit null-model shrinkage and a model-free continuous volatility fallback, it amplifies specification error faster than alpha. Mathematical correctness, strict point-in-time isolation, exact options accounting, and statistical honesty override backtest P/L. Multi-agent routing lives in `docs/ORCHESTRATION.md`.

## Repository Map
- `src/` — Production modules (`schemas`, `sim`, `data`, `pricing`, `risk`, `models`, `strategy`). Strict typing, zero lookahead, full test coverage.
- `research/` — Reproducible empirical benchmarks, 4-world stress runs, calibration scripts, and figures. `src/` must never import from `research/`.
- `tests/` — Unit, Hypothesis property-fuzzing, future-poisoning lookahead, and statistical validation tests. All tests must run 100% offline.
- `/tmp/` — Ephemeral diagnostic probes only; never commit into the repo.

## Exact Verification Commands
Run from repository root inside your assigned worktree (never hardcode machine-specific paths):
- Targeted test run: `uv run pytest tests/path/to/test_file.py -q`
- Mandatory dual-timezone suite:
  - `TZ=UTC uv run pytest -q`
  - `TZ=Asia/Seoul uv run pytest -q`
- End-to-end 4-world benchmark reproduction: `uv run python -m research.run_benchmark`
- Lint & static typecheck: `uv run ruff check . && uv run pyright`

## Non-Negotiable Domain Invariants
Violating any invariant below is an automatic `BLOCKER`:
1. **Strict Point-in-Time Isolation (Zero Lookahead):** Event decisions at `entry_date` may consume only data strictly public at or before that snapshot. Same-day `AMC` earnings actuals/guidance for the target stock and any unannounced peer reports must be strictly excluded.
2. **No Silent Data Cleaning:** Vendor ingestion (`src/data/forensics_loader.py`) must never silently drop rows, forward-fill missing bars, or swap crossed quotes. Every detected anomaly must emit a structured `AuditIssue` (`code`, `affected_rows`, `detection_rule`, `deterministic_fix`).
3. **Exact Defined-Risk Options Accounting:**
   - Buys execute at `ask`, sells execute at `bid` (`1 contract = 100 shares`), plus `$0.65` per contract each way (`$1.30` round-trip).
   - **Zero net short calls:** Total net call quantity across all legs must be `>= 0` (asymptotic expiry payoff slope as $S \to \infty$ must be `>= 0`).
   - **Analytical expiry max loss:** Verified across all piecewise-linear payoff vertices ($S = 0$ and every strike $K_i$ in the structure) plus round-trip commissions, strictly bounded by `max_risk_cap` (`<= $5,000` default).
4. **Zero Hardcoded Smile, Spread, or DGP Constants:** `src/pricing/`, `src/models/`, and `src/strategy/` must never import or hardcode true DGP parameters from `src/sim/`. Entry volatility skew/curvature `(a, b)`, near-ATM half-spreads, and predictive parameters $(\hat{\beta}_n, s_n, \nu_n, \kappa_n)$ must be estimated strictly point-in-time from `entry` chains and prior training events.
5. **Smooth Sizing & Null-Model Discipline:**
   - `ContinuousVolRamp` must size risk continuously across conviction without cliff discontinuities (`0 -> max_risk_cap` linear/smooth ramp on both cheap-vol long strangles and rich-vol short iron condors).
   - `KellyStructureOptimizer` must evaluate expected log-wealth against an explicit **null-model mixture weight $p_{\text{null}} \in [0, 1]$** (mixing the NIG predictive density with a zero-drift unconditional null density) so weak or noisy directional signals automatically scale down or default to neutral structures/skips.
6. **4-World Statistical Honesty:** Every benchmark must compare `ContinuousVolRamp`, Naive `KellyStructureOptimizer` ($p_{\text{null}} = 0$), and Null-Shrunk `KellyStructureOptimizer` ($p_{\text{null}} > 0$) across all four worlds (**A: Full DGP**, **B: Broken Peer Signal $\beta = 0$**, **C: Fair Vol / Peer Active**, **D: Pure Efficiency / 100-Shuffle Placebo**), reporting expanding walk-forward, LOO-CV, ex-best-trade P/L, and placebo $p$-values.

## Mandatory Adversarial Oracles (Must Exist & Pass)
1. **Future-Poisoning Lookahead Test:** Clone all event inputs, violently corrupt all post-entry data (exit chains, post-event prices, future IVs, and same-day `AMC` earnings actuals), and assert both strategy engines return bit-for-bit identical trades.
2. **Hypothesis Payoff-Vertex Fuzz Test:** Property-test `src/risk/payoff_engine.py` across randomized synthetic chains and multi-leg combinations to prove analytical vertex max loss matches dense numerical spot-grid evaluation and never admits `max_loss > max_risk_cap` or `net_calls < 0`.
3. **Null-Mixture Monotonicity & Domain Guard Test:** Verify `KellyStructureOptimizer` never triggers `log(<= 0)` or `NaN` on extreme outliers (`x = ±50`, `n = 0, 1`), widens predictive scale monotonically with `|x|` via leverage $\sqrt{1 + x^2/\kappa_n}$, and reduces directional allocation monotonically as $p_{\text{null}}$ increases.
4. **Vendor-Forensics Regression Ratchet:** Verify `forensics_loader.py` deterministically repairs all injected vendor flaws (duplicate bars, missing day handling, unadjusted splits, ticker renames, rounding ties) while leaving pristine forward data 100% untouched.

## Engineering Principles
- **No backward compatibility:** Delete dead code paths and superseded branches outright.
- **Simplest complete implementation:** Favor flat, typed functions, explicit units (`dollars`, `per_share`, `contracts`, `decimal_iv`), and vectorized `numpy` operations.
- **Grow in working vertical slices:** `(1) Schemas, 4-World DGP & Forensics Loader -> (2) BS/Smile Pricer & Payoff Risk Engine -> (3) Signal Models, ContinuousVolRamp & Null-Shrunk KellyOptimizer -> (4) 4-World Stress Matrix, Public Semis Benchmark & Forward Calibration -> (5) Publication Figures & Portfolio README`.
- **No blind acceptance in review:** Verify every reviewer critique against actual code, math, and `pytest`. Push back with exact `file:line` and command output if a critique is wrong.

## Definition of Done (Required Slice Handoff)
Before handing off any slice, run all verification checks and provide:
- **Changed files:** Exact paths and 1-line purpose per file.
- **Mathematical / economic intent (3–5 lines):** Why this design was chosen, degrees of freedom introduced, and out-of-sample failure modes.
- **Verification evidence:** Exact commands run (`TZ=UTC pytest -q`, `TZ=Asia/Seoul pytest -q`, `ruff`, `pyright`) with pass/fail counts.
- **Open risks / callouts:** Any edge cases or assumptions to inspect before merging.