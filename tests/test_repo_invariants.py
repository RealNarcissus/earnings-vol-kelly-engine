"""Executable repository-invariant ratchets replacing prose rules.

Verifies package isolation, zero hardcoded DGP constants or local machine paths,
gitignored orchestration docs, core accounting defaults, defined-risk structure
guarantees, No-Trade-Under-Efficiency, AuditCode hygiene, and mandatory oracles.
"""

from __future__ import annotations

import ast
import math
import subprocess
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from research.run_benchmark import (
    BEARISH_STRUCTURES,
    BULLISH_STRUCTURES,
    VOL_STRUCTURES,
    classify_structure_regime,
)
from src.data.forensics_loader import (
    load_and_audit_market,
    to_daily_bars,
    to_earnings_reports,
    to_option_quotes,
)
from src.models.ensemble import build_event_context
from src.pricing import bs_price
from src.risk import audit_structure_risk
from src.schemas import (
    CONTRACT_MULTIPLIER,
    DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
    DEFAULT_MAX_RISK_CAP_DOLLARS,
    AuditCode,
    DailyBar,
    EventContext,
    OptionQuote,
)
from src.sim.market_generator import GeneratorConfig, generate_market
from src.strategy.kelly_optimizer import (
    CANONICAL_STRUCTURES,
    KellyConfig,
    KellyStructureOptimizer,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]

_FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "/" + "home/",
    "/" + "Users/",
    "C:" + "\\Users\\",
    ".t3/" + "worktrees",
)
_NETWORK_MODULES: frozenset[str] = frozenset(
    {"urllib", "urllib3", "requests", "httpx", "aiohttp", "socket", "http.client"}
)
_FORBIDDEN_DGP_NAMES: frozenset[str] = frozenset(
    {
        "UNCONDITIONAL_JUMP_STD",
        "WORLD_PRESETS",
        "GeneratorConfig",
        "WorldParams",
        "vol_recency_bias",
        "peer_beta",
    }
)
_FORBIDDEN_DGP_FLOATS: tuple[float, ...] = (0.0684, 0.054, 0.042)


def _git_ls_files() -> list[str]:
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _imported_modules(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


def test_zero_hardcoded_local_paths_or_worktree_strings() -> None:
    for rel_path in _git_ls_files():
        if rel_path == "uv.lock":
            continue
        file_path = REPO_ROOT / rel_path
        if not file_path.is_file():
            continue
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        for token in _FORBIDDEN_PATH_TOKENS:
            assert token not in text, f"Forbidden local path token {token!r} found in {rel_path}"


def test_orchestration_doc_gitignored() -> None:
    ignore_proc = subprocess.run(
        ["git", "check-ignore", "--no-index", "-q", "docs/ORCHESTRATION.md"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert ignore_proc.returncode == 0, "docs/ORCHESTRATION.md must remain matched by .gitignore"

    tracked = _git_ls_files()
    assert "docs/ORCHESTRATION.md" not in tracked, (
        "docs/ORCHESTRATION.md must never be tracked in git"
    )
    for rel_path in tracked:
        assert not rel_path.startswith("tmp/"), f"Ephemeral file tracked in git: {rel_path}"
        assert not rel_path.startswith("/tmp/"), f"Ephemeral file tracked in git: {rel_path}"
        assert Path(rel_path).name != ".env", f".env file must never be tracked: {rel_path}"


def test_ast_package_isolation_and_offline_boundaries() -> None:
    src_dir = REPO_ROOT / "src"
    tests_dir = REPO_ROOT / "tests"
    isolated_from_sim = {"data", "pricing", "risk", "models", "strategy"}
    non_network_src = {"pricing", "risk", "models", "strategy"}

    for py_file in sorted(src_dir.rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT)
        mods = _imported_modules(py_file)
        for mod in mods:
            assert mod != "research", f"Forbidden research import in {rel}"
            assert not mod.startswith("research."), f"Forbidden research import {mod!r} in {rel}"

        top_sub = py_file.relative_to(src_dir).parts[0]
        if top_sub in isolated_from_sim:
            for mod in mods:
                assert mod != "src.sim", f"Forbidden src.sim import in {rel}"
                assert not mod.startswith("src.sim."), f"Forbidden src.sim import {mod!r} in {rel}"

        if top_sub in non_network_src:
            for mod in mods:
                root_mod = mod.split(".", 1)[0]
                assert mod not in _NETWORK_MODULES, f"Forbidden network import {mod!r} in {rel}"
                assert root_mod not in _NETWORK_MODULES, (
                    f"Forbidden network import {mod!r} in {rel}"
                )

    schemas_mods = _imported_modules(src_dir / "schemas.py")
    for heavy in ("numpy", "pandas", "scipy", "matplotlib"):
        assert all(m != heavy and not m.startswith(f"{heavy}.") for m in schemas_mods), (
            f"src/schemas.py must stay pure stdlib, found {heavy!r}"
        )

    ramp_mods = _imported_modules(src_dir / "strategy" / "continuous_vol_ramp.py")
    for mod in ramp_mods:
        assert mod != "src.models", "continuous_vol_ramp.py must not import src.models package"
        assert "nig_peer" not in mod, f"Forbidden peer import {mod!r} in continuous_vol_ramp.py"
        assert "ensemble" not in mod, f"Forbidden ensemble import {mod!r} in continuous_vol_ramp.py"

    for test_file in sorted(tests_dir.rglob("*.py")):
        rel = test_file.relative_to(REPO_ROOT)
        for mod in _imported_modules(test_file):
            root_mod = mod.split(".", 1)[0]
            assert mod not in _NETWORK_MODULES, f"Forbidden network import {mod!r} in {rel}"
            assert root_mod not in _NETWORK_MODULES, f"Forbidden network import {mod!r} in {rel}"


def test_no_hardcoded_dgp_constants_in_pricing_models_strategy() -> None:
    for sub in ("pricing", "models", "strategy"):
        for py_file in sorted((REPO_ROOT / "src" / sub).rglob("*.py")):
            rel = py_file.relative_to(REPO_ROOT)
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    assert node.id not in _FORBIDDEN_DGP_NAMES, (
                        f"Forbidden DGP identifier {node.id!r} in {rel}:{node.lineno}"
                    )
                elif isinstance(node, ast.Constant) and isinstance(node.value, float):
                    for dgp_val in _FORBIDDEN_DGP_FLOATS:
                        assert not math.isclose(node.value, dgp_val, rel_tol=0.0, abs_tol=1e-9), (
                            f"Forbidden DGP float literal {node.value!r} in {rel}:{node.lineno}"
                        )


def test_no_wall_clock_or_local_timezone_calls_in_core_src() -> None:
    core_files: list[Path] = [
        REPO_ROOT / "src" / "schemas.py",
        REPO_ROOT / "src" / "data" / "forensics_loader.py",
    ]
    for sub in ("pricing", "risk", "models", "strategy"):
        core_files.extend(sorted((REPO_ROOT / "src" / sub).rglob("*.py")))

    forbidden_calls = {"now", "today", "localtime", "mktime"}
    for py_file in core_files:
        rel = py_file.relative_to(REPO_ROOT)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in forbidden_calls
            ):
                raise AssertionError(
                    f"Forbidden wall-clock/local-TZ call .{node.func.attr}() in {rel}:{node.lineno}"
                )


def _build_fair_flat_bs_ctx() -> EventContext:
    entry_date = date(2025, 7, 15)
    exit_date = date(2025, 7, 16)
    exp_date = date(2025, 7, 17)
    spot = 100.0
    sigma_event = 0.0684
    sigma_diff = 0.36
    t_w = 2.0 / 365.0
    t_30 = 30.0 / 365.0
    iv_w = math.sqrt((sigma_event**2 + (sigma_diff**2) * t_w) / t_w)
    iv30 = math.sqrt((sigma_event**2 + (sigma_diff**2) * t_30) / t_30)
    daily_step = sigma_diff / math.sqrt(252.0)
    closes = [spot * math.exp(daily_step * (0.5 if i % 2 == 0 else -0.5)) for i in range(25)]
    scale = spot / closes[-1]
    closes = [c * scale for c in closes]
    bars = tuple(
        DailyBar(
            ticker="INV",
            trade_date=entry_date - timedelta(days=len(closes) - 1 - idx),
            open_per_share=c,
            high_per_share=c * 1.01,
            low_per_share=c * 0.99,
            close_per_share=c,
            volume_shares=1_000_000,
            iv30_decimal=iv30,
        )
        for idx, c in enumerate(closes)
    )
    strikes = [80.0, 85.0, 90.0, 95.0, 97.5, 100.0, 102.5, 105.0, 110.0, 115.0, 120.0]
    quotes: list[OptionQuote] = []
    for k in strikes:
        for opt in ("call", "put"):
            mid = float(bs_price(spot, k, t_w, 0.04, iv_w, opt))
            hs = max(0.01, mid * 0.025)
            bid = max(0.0, round(mid - hs, 4))
            ask = max(0.01, bid + 1e-4, round(mid + hs, 4))
            quotes.append(
                OptionQuote(
                    ticker="INV",
                    quote_date=entry_date,
                    expiration_date=exp_date,
                    snapshot="entry",
                    option_type=opt,
                    strike_per_share=k,
                    bid_per_share=bid,
                    ask_per_share=ask,
                    iv_decimal=round(iv_w, 6),
                    underlying_spot_per_share=spot,
                    dte_calendar=2,
                )
            )
    return EventContext(
        event_id="INV_FAIR_BS",
        ticker="INV",
        fiscal_quarter="2025Q3",
        report_date=entry_date,
        report_session="AMC",
        entry_date=entry_date,
        exit_date=exit_date,
        expiration_date=exp_date,
        entry_spot_per_share=spot,
        entry_iv30_decimal=iv30,
        price_history=bars,
        entry_chain=tuple(quotes),
        peer_reports=(),
        training_observations=(),
        risk_free_rate_decimal=0.04,
    )


def test_accounting_constants_and_all_canonical_structures_defined_risk() -> None:
    assert CONTRACT_MULTIPLIER == 100
    assert DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS == 0.65
    assert DEFAULT_MAX_RISK_CAP_DOLLARS == 5_000.0
    assert len(CANONICAL_STRUCTURES) >= 14
    assert len(set(CANONICAL_STRUCTURES)) == len(CANONICAL_STRUCTURES)

    market = generate_market(GeneratorConfig(world="world_a_full", n_quarters=16, seed=42))
    bars = to_daily_bars(market.daily_bars)
    earns = to_earnings_reports(market.earnings)
    chains = to_option_quotes(market.option_chains)
    first_target = next(r for r in earns if r.role == "target")
    ctx = build_event_context(bars, earns, chains, target_event_id=first_target.event_id)

    opt = KellyStructureOptimizer(KellyConfig(p_null=0.30))
    _, evals = opt.evaluate_all_structures(ctx)
    assert tuple(e.structure_name for e in evals) == CANONICAL_STRUCTURES

    non_empty_evals = [ev for ev in evals if ev.unit_legs]
    assert len(non_empty_evals) == len(CANONICAL_STRUCTURES)
    for ev in non_empty_evals:
        unit_audit = audit_structure_risk(
            ev.unit_legs,
            max_risk_cap_dollars=ctx.max_risk_cap_dollars,
            commission_per_contract_dollars=ctx.commission_per_contract_dollars,
            strict=True,
        )
        assert unit_audit.net_call_contracts >= 0
        assert unit_audit.analytical_max_loss_dollars <= ctx.max_risk_cap_dollars

    assert KellyStructureOptimizer(KellyConfig(p_null=1.0)).decide(
        _build_fair_flat_bs_ctx()
    ).structure_name == "NO_TRADE"


def test_audit_code_enum_hygiene() -> None:
    members = list(AuditCode)
    assert len(members) >= 6
    for member in members:
        assert member.value == member.name
        assert member.name.isascii()
        assert member.name == member.name.upper()


def test_mandatory_adversarial_oracles_present() -> None:
    lookahead_tree = ast.parse(
        (REPO_ROOT / "tests" / "test_lookahead_and_worlds.py").read_text(encoding="utf-8")
    )
    lookahead_funcs = {
        n.name for n in ast.walk(lookahead_tree) if isinstance(n, ast.FunctionDef)
    }
    for req in (
        "test_future_poisoning_lookahead_oracle_bit_for_bit_identical",
        "test_p_null_monotonicity_oracle_fixed_and_full_14_structures",
        "test_no_trade_under_efficiency_theorem_hypothesis",
    ):
        assert req in lookahead_funcs, (
            f"Missing required oracle {req!r} in test_lookahead_and_worlds.py"
        )

    forensics_tree = ast.parse(
        (REPO_ROOT / "tests" / "test_data_forensics.py").read_text(encoding="utf-8")
    )
    forensics_funcs = {
        n.name for n in ast.walk(forensics_tree) if isinstance(n, ast.FunctionDef)
    }
    for req in (
        "test_corrupted_dgp_forensics_ratchet_all_worlds",
        "test_pristine_zero_false_positives",
    ):
        assert req in forensics_funcs, f"Missing required oracle {req!r} in test_data_forensics.py"

    payoff_tree = ast.parse(
        (REPO_ROOT / "tests" / "test_payoff_and_risk.py").read_text(encoding="utf-8")
    )
    has_hypothesis_given = any(
        isinstance(n, ast.FunctionDef)
        and any(
            isinstance(d, ast.Call)
            and isinstance(d.func, ast.Name)
            and d.func.id == "given"
            for d in n.decorator_list
        )
        for n in ast.walk(payoff_tree)
    )
    assert has_hypothesis_given, "Missing @given Hypothesis fuzz oracle in test_payoff_and_risk.py"

    hist_tree = ast.parse(
        (REPO_ROOT / "tests" / "test_historical_regressions.py").read_text(encoding="utf-8")
    )
    hist_funcs = [
        n
        for n in ast.walk(hist_tree)
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
    ]
    for idx in range(1, 23):
        tag = f"_r{idx:02d}_"
        matching = [fn for fn in hist_funcs if tag in fn.name]
        assert any(
            not any(
                isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "given"
                for d in fn.decorator_list
            )
            for fn in matching
        ), f"Missing deterministic minimal regression for {tag}"
        assert any(
            any(
                isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "given"
                for d in fn.decorator_list
            )
            for fn in matching
        ), f"Missing @given Hypothesis fuzz test for {tag}"


def test_benchmark_regime_partition_matches_canonical_structures() -> None:
    assert BULLISH_STRUCTURES.isdisjoint(BEARISH_STRUCTURES)
    assert BULLISH_STRUCTURES.isdisjoint(VOL_STRUCTURES)
    assert BEARISH_STRUCTURES.isdisjoint(VOL_STRUCTURES)
    partition = BULLISH_STRUCTURES | BEARISH_STRUCTURES | VOL_STRUCTURES
    canonical = set(CANONICAL_STRUCTURES)
    assert partition == canonical

    for s in BULLISH_STRUCTURES:
        assert classify_structure_regime(s) == "bullish"
    for s in BEARISH_STRUCTURES:
        assert classify_structure_regime(s) == "bearish"
    for s in VOL_STRUCTURES:
        assert classify_structure_regime(s) == "neutral_vol"
    assert classify_structure_regime("NO_TRADE") == "no_trade"


def test_forensics_large_non_split_rally_zero_false_positives() -> None:
    m = generate_market(GeneratorConfig(world="world_a_full", n_quarters=8, seed=42), corrupt=False)
    bars = m.daily_bars.copy()
    earns = m.earnings.copy()
    chains = m.option_chains.copy()

    t_dates = sorted(set(bars.loc[bars["ticker"] == "TARGET", "trade_date"]))
    q_dates = set(chains.loc[chains["ticker"] == "TARGET", "quote_date"])
    clean_rally = [d for d in t_dates[len(t_dates) // 2 :] if d not in q_dates]
    rally_date = clean_rally[0]

    b_mask = (bars["ticker"] == "TARGET") & (bars["trade_date"] >= rally_date)
    for col in ("open", "high", "low", "close"):
        bars.loc[b_mask, col] = bars.loc[b_mask, col] * 1.45

    c_mask = (chains["ticker"] == "TARGET") & (chains["quote_date"] >= rally_date)
    for col in ("underlying_spot", "strike", "bid", "ask"):
        chains.loc[c_mask, col] = chains.loc[c_mask, col] * 1.45

    res = load_and_audit_market(bars, earns, chains)
    assert res.audit_issues == []
    pd.testing.assert_frame_equal(res.daily_bars, bars)
    pd.testing.assert_frame_equal(res.earnings, earns)
    pd.testing.assert_frame_equal(res.option_chains, chains)


def test_agents_md_conciseness_ratchet() -> None:
    assert (REPO_ROOT / "AGENTS.md").stat().st_size <= 1024

