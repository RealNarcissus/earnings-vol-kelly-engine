"""Fast offline tests for Slice 4: optional revenue, public semis, 4-world benchmark,
forward calibration, and AST import hygiene.
"""

from __future__ import annotations

import ast
import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.forward_calibration import (
    build_forward_pool,
    extract_completed_history_16,
    run_forward_calibration,
)
from research.run_benchmark import (
    ALL_WORLDS,
    evaluate_world_run,
    generate_typed_world,
    run_benchmark,
)
from src.data.forensics_loader import to_earnings_reports
from src.data.public_semis import (
    OVERLAY_KIND_LABEL,
    PUBLIC_SEMIS_TICKERS,
    build_public_semis_modeled_dataset,
    evaluate_public_semis_equity_readthrough,
    evaluate_public_semis_options_overlay,
    load_public_semis_fixture,
    map_reporting_wave,
)
from src.models.nig_peer import compute_raw_peer_composite
from src.schemas import DEFAULT_MAX_RISK_CAP_DOLLARS, EarningsReport

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Optional paired revenue fields, non-dilution, and NaN loader support
# ---------------------------------------------------------------------------


def test_optional_paired_revenue_fields_and_non_dilution() -> None:
    # EPS-only report (revenue and guidance both None)
    rep_eps_only = EarningsReport(
        event_id="TSM_2024Q1",
        ticker="TSM",
        role="peer_primary",
        fiscal_quarter="2024Q1",
        report_date=date(2024, 1, 18),
        session="BMO",
        eps_estimate_per_share=1.35,
        eps_actual_per_share=1.485,
    )
    assert rep_eps_only.revenue_estimate_millions is None
    assert rep_eps_only.revenue_actual_millions is None
    assert rep_eps_only.revenue_surprise_decimal is None
    assert rep_eps_only.guidance_surprise_decimal is None

    # Non-dilution: composite equals exact EPS surprise when revenue & guidance are None
    comp = compute_raw_peer_composite([rep_eps_only])
    assert math.isclose(comp, rep_eps_only.eps_surprise_decimal, rel_tol=1e-12, abs_tol=1e-12)

    # Positional backward compatibility with all 12 fields
    rep_full = EarningsReport(
        "PEER_A_2024Q1",
        "PEER_A",
        "peer_primary",
        "2024Q1",
        date(2024, 1, 18),
        "AMC",
        2.00,
        2.20,
        10_000.0,
        10_500.0,
        10_200.0,
        10_404.0,
    )
    assert rep_full.revenue_surprise_decimal is not None
    assert math.isclose(rep_full.revenue_surprise_decimal, 0.05, rel_tol=1e-12)
    expected_full_comp = (0.10 + 0.05 + 0.02) / 3.0
    assert math.isclose(compute_raw_peer_composite([rep_full]), expected_full_comp, rel_tol=1e-12)

    # Half-set revenue fields must be rejected
    with pytest.raises(ValueError, match="both None or both set"):
        EarningsReport(
            event_id="BAD_1",
            ticker="TSM",
            role="peer_primary",
            fiscal_quarter="2024Q1",
            report_date=date(2024, 1, 18),
            session="BMO",
            eps_estimate_per_share=1.0,
            eps_actual_per_share=1.1,
            revenue_estimate_millions=1000.0,
            revenue_actual_millions=None,
        )
    with pytest.raises(ValueError, match="both None or both set"):
        EarningsReport(
            event_id="BAD_2",
            ticker="TSM",
            role="peer_primary",
            fiscal_quarter="2024Q1",
            report_date=date(2024, 1, 18),
            session="BMO",
            eps_estimate_per_share=1.0,
            eps_actual_per_share=1.1,
            revenue_estimate_millions=None,
            revenue_actual_millions=1000.0,
        )

    # forensics_loader.to_earnings_reports converts NaN rev_est_m / rev_act_m to None
    df = pd.DataFrame(
        [
            {
                "event_id": "TSM_2024Q1",
                "ticker": "TSM",
                "role": "peer_primary",
                "fiscal_quarter": "2024Q1",
                "report_date": "2024-01-18",
                "session": "BMO",
                "eps_est": 1.35,
                "eps_act": 1.485,
                "rev_est_m": np.nan,
                "rev_act_m": np.nan,
                "guide_est_m": np.nan,
                "guide_act_m": np.nan,
            }
        ]
    )
    loaded = to_earnings_reports(df)
    assert len(loaded) == 1
    assert loaded[0].revenue_estimate_millions is None
    assert loaded[0].revenue_actual_millions is None
    assert loaded[0].revenue_surprise_decimal is None


# ---------------------------------------------------------------------------
# 2. Public semiconductors offline fixture + Layer A & Layer B
# ---------------------------------------------------------------------------


def test_public_semis_fixture_and_dual_layers_offline() -> None:
    fx = load_public_semis_fixture()

    # Complete provenance metadata
    required_meta = {
        "source",
        "chart_endpoint",
        "earnings_endpoint",
        "fetched_utc",
        "tickers",
        "date_window",
        "wave_window",
        "dropped_missing_eps_rows_by_ticker",
        "eps_split_basis_note",
        "guidance_available",
        "revenue_consensus_available",
    }
    assert required_meta.issubset(fx.metadata.keys())
    assert fx.metadata["guidance_available"] is False
    assert fx.metadata["revenue_consensus_available"] is False
    assert set(fx.daily_bars_by_ticker.keys()) == set(PUBLIC_SEMIS_TICKERS)

    # Strict (ticker, fiscal_quarter) uniqueness and 22 aligned waves
    keys = [(r.ticker, r.fiscal_quarter) for r in fx.earnings]
    assert len(keys) == len(set(keys))
    for ticker in PUBLIC_SEMIS_TICKERS:
        t_rows = [r for r in fx.earnings if r.ticker == ticker]
        assert len(t_rows) == 22

    # AVGO 2022-05-26 shifted wave mapping -> 2022Q3 (zero collision)
    assert map_reporting_wave("AVGO", date(2022, 5, 26)) == "2022Q3"
    assert map_reporting_wave("AVGO", date(2023, 8, 31)) == "2023Q4"
    assert map_reporting_wave("AVGO", date(2019, 12, 12)) == "2020Q1"
    avgo_may22 = [
        r for r in fx.earnings if r.ticker == "AVGO" and r.report_date == date(2022, 5, 26)
    ]
    assert len(avgo_may22) == 1
    assert avgo_may22[0].fiscal_quarter == "2022Q3"

    # Layer A: real equity read-through (pit & loo + fast 10-shuffle placebo)
    layer_a = evaluate_public_semis_equity_readthrough(fx, n_shuffles=10, seed=42)
    assert layer_a["layer"] == "real_equity_readthrough"
    assert layer_a["revenue_consensus_available"] is False
    assert layer_a["guidance_available"] is False
    for target in ("NVDA", "AMD"):
        for mode in ("pit", "loo"):
            entry = layer_a["targets"][target][mode]
            assert entry["n_events"] == 22
            assert entry["n_scored"] >= 18
            assert -1.0 <= entry["pearson_ic"] <= 1.0
            assert -1.0 <= entry["spearman_ic"] <= 1.0
            assert 0.0 <= entry["directional_hit_rate"] <= 1.0
            assert 0.0 < entry["placebo_p_value"] <= 1.0

    # Layer B: explicitly labeled BS-reconstructed overlay
    ds_nvda = build_public_semis_modeled_dataset(fx, target_ticker="NVDA", vrp_multiplier=1.15)
    assert ds_nvda.overlay_kind == OVERLAY_KIND_LABEL
    assert len(ds_nvda.target_event_ids) >= 20
    # Valid entry_iv30_decimal populated on entry bars
    populated_iv30 = [b for b in ds_nvda.daily_bars if b.iv30_decimal is not None]
    assert len(populated_iv30) == len(ds_nvda.target_event_ids)
    # 2.5% half-spread and $0.02 min ask floor on live quotes
    live_quotes = [q for q in ds_nvda.option_chains if q.dte_calendar > 0]
    assert len(live_quotes) > 0
    for q in live_quotes[:50]:
        assert q.ask_per_share >= 0.02
        assert q.bid_per_share <= q.ask_per_share

    layer_b = evaluate_public_semis_options_overlay(
        fx, targets=("NVDA",), vrp_multipliers=(1.00, 1.15), cv_mode="pit"
    )
    assert layer_b["overlay_kind"] == OVERLAY_KIND_LABEL
    assert layer_b["rel_half_spread"] == 0.025
    assert "vrp_1.00" in layer_b["targets"]["NVDA"]
    assert "vrp_1.15" in layer_b["targets"]["NVDA"]


# ---------------------------------------------------------------------------
# 3. Fast end-to-end 4-world benchmark + placebo invariance + spread stress
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_run_benchmark_fast_end_to_end(tmp_path: Path) -> None:
    out_file = tmp_path / "bench.json"
    res = run_benchmark(
        n_seeds=2,
        n_quarters=8,
        n_shuffles=10,
        skip_public_semis=True,
        out_path=out_file,
    )
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    for key in (
        "canonical_seed42",
        "placebo_world_a_seed42",
        "multi_seed_stress_matrix",
        "execution_stress_world_a_seed42",
        "public_semis",
    ):
        assert key in loaded

    # Exact peer-invariance of ContinuousVolRamp in placebo
    cvr_placebo = res["placebo_world_a_seed42"]["strategies"]["continuous_vol_ramp"]
    assert cvr_placebo["placebo_std"] == 0.0

    # Every executed trade respects max_risk_cap
    for world in ALL_WORLDS:
        for mode in ("pit", "loo"):
            for strat_data in res["canonical_seed42"][world][mode].values():
                for row in strat_data["ledger"]:
                    assert 0.0 <= row["analytical_max_loss_dollars"] <= DEFAULT_MAX_RISK_CAP_DOLLARS

    # Pure 2x spread monotonicity (keeping crush=1.0 fixed): 2x spread hurts or equals baseline
    bars, earns, chains = generate_typed_world("world_a_full", n_quarters=8, seed=42)
    base_eval = evaluate_world_run(
        bars, earns, chains, cv_mode="pit", include_ledger=False, execution_stress=None
    )
    spread_2x_eval = evaluate_world_run(
        bars, earns, chains, cv_mode="pit", include_ledger=False, execution_stress=(1.0, 2.0)
    )
    for strat_name in base_eval:
        assert (
            spread_2x_eval[strat_name]["summary"]["total_pnl"]
            <= base_eval[strat_name]["summary"]["total_pnl"] + 1e-6
        )


# ---------------------------------------------------------------------------
# 4. Fast end-to-end forward calibration + frozen hist_16 + determinism
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_forward_calibration_fast_end_to_end(tmp_path: Path) -> None:
    hist_16, posterior = extract_completed_history_16(seed=42, n_quarters=16)
    assert len(hist_16) == 16
    pool = build_forward_pool(hist_16, posterior, pool_size=24)
    assert len(pool) == 24
    # Every Kelly decision in the pool was conditioned on exact frozen n_train_events == 16
    for st in pool:
        assert st.conditioning_seed == 42
        assert st.holding_var > 0.0
        assert st.holding_dt_years > 0.0
        for k_name in ("kelly_naive", "kelly_null_shrunk"):
            fcast = st.decisions[k_name].forecast
            assert fcast is not None
            assert fcast.n_train_events == 16

    out_a = tmp_path / "fwd_a.json"
    out_b = tmp_path / "fwd_b.json"
    res_a = run_forward_calibration(n_paths=500, pool_size=24, seed=42, out_path=out_a)
    res_b = run_forward_calibration(n_paths=500, pool_size=24, seed=42, out_path=out_b)

    # Seed determinism
    assert res_a["posterior"] == res_b["posterior"]
    assert res_a["regimes"] == res_b["regimes"]

    # Default 12-seed 16Q conditioning is schema-valid per state and unbiased vs seed=42 alone
    meta = res_a["metadata"]
    assert meta["conditioning_mode"] == "multi_seed"
    assert meta["conditioning_seeds"] == list(range(42, 54))
    assert meta["n_conditioning_seeds"] == 12
    assert meta["conditioning_n_effective"] == 16
    assert meta["n_pool_states_world_a"] == 24
    assert meta["n_pool_states_world_d"] == 24
    assert meta["variance_match_target_std"] == 0.0684
    assert res_a["posterior"]["n_obs"] == 16
    assert res_a["posterior"]["nu_n"] == 20.0
    assert res_a["posterior"]["null_scale"] > 0.06
    assert (
        res_a["posterior"]["null_scale"]
        > res_a["posterior_diagnostics"]["seed_42"]["null_scale"]
    )

    regime_names = (
        "break_0pct",
        "break_25pct",
        "break_100pct_peer",
        "break_100pct_full_efficiency",
    )
    for regime_name in regime_names:
        assert regime_name in res_a["regimes"]
        assert res_a["regimes"][regime_name]["variance_match_target_std"] == 0.0684
        for s_name in ("continuous_vol_ramp", "kelly_naive", "kelly_null_shrunk"):
            s = res_a["regimes"][regime_name]["strategies"][s_name]
            for metric in ("expected_pnl", "median", "std", "p05", "p25", "p75", "p95", "skewness"):
                assert math.isfinite(float(s[metric]))
            assert s["p05"] <= s["p25"] <= s["median"] <= s["p75"] <= s["p95"]
            assert 0.0 <= s["prob_loss"] <= 1.0
            assert len(s["histogram"]["counts"]) == 40
            assert len(s["histogram"]["bin_edges"]) == 41

    # Peer break vs. full-efficiency break separation and zero-subsidy invariants
    e_0_naive = res_a["regimes"]["break_0pct"]["strategies"]["kelly_naive"]["expected_pnl"]
    e_peer_naive = res_a["regimes"]["break_100pct_peer"]["strategies"]["kelly_naive"][
        "expected_pnl"
    ]
    assert e_0_naive > e_peer_naive
    assert e_0_naive > res_a["regimes"]["break_25pct"]["strategies"]["kelly_naive"][
        "expected_pnl"
    ]

    fair_eff = res_a["regimes"]["break_100pct_full_efficiency"]
    assert fair_eff["pool_world"] == "world_d_efficient_null"
    e_eff_ramp = fair_eff["strategies"]["continuous_vol_ramp"]["expected_pnl"]
    e_eff_naive = fair_eff["strategies"]["kelly_naive"]["expected_pnl"]
    e_eff_shrunk = fair_eff["strategies"]["kelly_null_shrunk"]["expected_pnl"]
    assert e_eff_ramp <= 250.0
    assert e_eff_naive <= 250.0
    assert e_eff_shrunk <= 250.0

    # World-A peer break retains residual vol-timing P/L vs. true full-efficiency null
    peer_ramp = res_a["regimes"]["break_100pct_peer"]["strategies"]["continuous_vol_ramp"][
        "expected_pnl"
    ]
    assert peer_ramp > e_eff_ramp


# ---------------------------------------------------------------------------
# 5. AST import hygiene guard across all src/**/*.py
# ---------------------------------------------------------------------------


def _collect_imported_modules(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
    return imported


def test_ast_import_hygiene_src_and_data() -> None:
    src_dir = REPO_ROOT / "src"
    data_dir = src_dir / "data"

    py_files = sorted(src_dir.rglob("*.py"))
    assert len(py_files) > 0

    for py_file in py_files:
        mods = _collect_imported_modules(py_file)
        for mod in mods:
            assert mod != "research" and not mod.startswith("research."), (
                f"Forbidden import of {mod!r} inside {py_file.relative_to(REPO_ROOT)}"
            )
            if data_dir in py_file.parents:
                assert mod != "src.sim" and not mod.startswith("src.sim."), (
                    f"Forbidden import of {mod!r} inside {py_file.relative_to(REPO_ROOT)}"
                )
