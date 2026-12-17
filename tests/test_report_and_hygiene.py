"""Offline tests for artifact-only figure generation, README numerical parity, and repo hygiene."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

from research.figures import (
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_FORWARD_PATH,
    DEFAULT_OUTPUT_DIR,
    generate_all_figures,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
FIGURES_PY: Path = REPO_ROOT / "research" / "figures.py"
README_MD: Path = REPO_ROOT / "README.md"
HYPOTHESES_MD: Path = REPO_ROOT / "research" / "HYPOTHESES.md"
LICENSE_FILE: Path = REPO_ROOT / "LICENSE"

PNG_SIGNATURE: bytes = b"\x89PNG\r\n\x1a\n"
EXPECTED_FIGURES: tuple[str, ...] = (
    "world_stress_matrix.png",
    "placebo_and_equity.png",
    "forward_calibration_4q.png",
    "public_semis_dual_layer.png",
)
_NETWORK_MODULES: frozenset[str] = frozenset(
    {"requests", "urllib", "urllib3", "httpx", "aiohttp", "socket", "http", "http.client"}
)
_FORBIDDEN_LEAK_TOKENS: tuple[str, ...] = (
    "sidecar" + "://",
    "/" + "home/",
    "/" + "Users/",
    "C:" + "\\Users\\",
    ".t3/" + "worktrees",
)
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _fmt_dollars(val: float) -> str:
    if val < 0:
        return f"-${abs(val):,.2f}"
    return f"${val:,.2f}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_figures_ast_artifact_only_isolation_and_agg_backend() -> None:
    source = FIGURES_PY.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(FIGURES_PY))

    allowed_third_party = {"matplotlib", "numpy"}
    stdlib_names = set(sys.stdlib_module_names)

    agg_call_line: int | None = None
    pyplot_import_line: int | None = None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                root = mod.split(".", 1)[0]
                assert root != "src", f"Forbidden src import {mod!r} in research/figures.py"
                assert root != "research", (
                    f"Forbidden research import {mod!r} in research/figures.py"
                )
                assert mod not in _NETWORK_MODULES and root not in _NETWORK_MODULES, (
                    f"Forbidden network import {mod!r} in research/figures.py"
                )
                assert root in stdlib_names or root in allowed_third_party, (
                    f"Non-allowlisted import {mod!r} in research/figures.py"
                )
                if mod == "matplotlib.pyplot":
                    pyplot_import_line = (
                        node.lineno
                        if pyplot_import_line is None
                        else min(pyplot_import_line, node.lineno)
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".", 1)[0]
            assert node.level == 0, "Relative imports forbidden in research/figures.py"
            assert root != "src", f"Forbidden src import {mod!r} in research/figures.py"
            assert root != "research", (
                f"Forbidden research import {mod!r} in research/figures.py"
            )
            assert mod not in _NETWORK_MODULES and root not in _NETWORK_MODULES, (
                f"Forbidden network import {mod!r} in research/figures.py"
            )
            assert root in stdlib_names or root in allowed_third_party, (
                f"Non-allowlisted import {mod!r} in research/figures.py"
            )
            if mod == "matplotlib.pyplot" or (
                mod == "matplotlib" and any(a.name == "pyplot" for a in node.names)
            ):
                pyplot_import_line = (
                    node.lineno
                    if pyplot_import_line is None
                    else min(pyplot_import_line, node.lineno)
                )
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "matplotlib"
            and node.func.attr == "use"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "Agg"
        ):
            agg_call_line = (
                node.lineno if agg_call_line is None else min(agg_call_line, node.lineno)
            )

    assert agg_call_line is not None, 'research/figures.py must call matplotlib.use("Agg")'
    assert pyplot_import_line is not None, "research/figures.py must import matplotlib.pyplot"
    assert agg_call_line < pyplot_import_line, (
        'matplotlib.use("Agg") must execute before importing matplotlib.pyplot'
    )


def test_generate_all_figures_and_frozen_artifact_immutability(tmp_path: Path) -> None:
    bench_hash_before = _sha256(DEFAULT_BENCHMARK_PATH)
    fwd_hash_before = _sha256(DEFAULT_FORWARD_PATH)

    generated = generate_all_figures(
        benchmark_path=DEFAULT_BENCHMARK_PATH,
        forward_path=DEFAULT_FORWARD_PATH,
        output_dir=tmp_path,
    )

    assert _sha256(DEFAULT_BENCHMARK_PATH) == bench_hash_before
    assert _sha256(DEFAULT_FORWARD_PATH) == fwd_hash_before
    assert len(generated) == len(EXPECTED_FIGURES)

    for filename in EXPECTED_FIGURES:
        tmp_png = tmp_path / filename
        committed_png = DEFAULT_OUTPUT_DIR / filename
        for png_path in (tmp_png, committed_png):
            assert png_path.is_file(), f"Missing PNG figure: {png_path}"
            raw = png_path.read_bytes()
            assert raw.startswith(PNG_SIGNATURE), f"Invalid PNG header in {png_path}"
            assert len(raw) >= 20_000, f"Suspiciously small PNG ({len(raw)} bytes): {png_path}"


def test_readme_numerical_parity_with_frozen_json_artifacts() -> None:
    readme = README_MD.read_text(encoding="utf-8")
    benchmark = json.loads(DEFAULT_BENCHMARK_PATH.read_text(encoding="utf-8"))
    forward = json.loads(DEFAULT_FORWARD_PATH.read_text(encoding="utf-8"))

    # 1. Four-world 12-seed PIT stress matrix: mean_total_pnl, mean_max_drawdown, P/L-to-MaxDD
    worlds = benchmark["multi_seed_stress_matrix"]["worlds"]
    for world_name, strat_map in worlds.items():
        assert world_name in readme, f"Missing world {world_name!r} in README.md"
        for strat_name, stats in strat_map.items():
            mean_pnl = float(stats["mean_total_pnl"])
            mean_dd = float(stats["mean_max_drawdown"])
            ratio = mean_pnl / mean_dd
            assert _fmt_dollars(mean_pnl) in readme, (
                f"Missing {world_name}/{strat_name} mean_total_pnl {_fmt_dollars(mean_pnl)}"
            )
            assert _fmt_dollars(mean_dd) in readme, (
                f"Missing {world_name}/{strat_name} mean_max_drawdown {_fmt_dollars(mean_dd)}"
            )
            assert f"{ratio:.2f}x" in readme, (
                f"Missing {world_name}/{strat_name} P/L-to-MaxDD {ratio:.2f}x"
            )

    # 2. World A seed-42 execution stress totals and deltas
    exec_stress = benchmark["execution_stress_world_a_seed42"]["strategies"]
    for strat_name, sdata in exec_stress.items():
        base_pnl = float(sdata["baseline"]["total_pnl"])
        stressed_pnl = float(sdata["stressed"]["total_pnl"])
        delta_pnl = float(sdata["delta_total_pnl"])
        for label, val in (
            ("baseline", base_pnl),
            ("stressed", stressed_pnl),
            ("delta", delta_pnl),
        ):
            assert _fmt_dollars(val) in readme, (
                f"Missing exec stress {strat_name} {label} {_fmt_dollars(val)}"
            )

    # 3. World A seed-42 placebo summary stats & Phipson-Smyth p-values
    placebo = benchmark["placebo_world_a_seed42"]["strategies"]
    for strat_name, pdata in placebo.items():
        assert _fmt_dollars(float(pdata["observed_pnl"])) in readme
        assert _fmt_dollars(float(pdata["placebo_mean"])) in readme
        assert _fmt_dollars(float(pdata["placebo_std"])) in readme
        assert _fmt_dollars(float(pdata["placebo_p95"])) in readme
        p_val = float(pdata["p_value"])
        p_tok = f"{p_val:.3f}" if p_val >= 0.1 else f"{p_val:.4f}"
        assert p_tok in readme, f"Missing placebo p-value {p_tok} for {strat_name}"

    # 4. 4-regime forward calibration expected_pnl & p05
    for regime_name, rdata in forward["regimes"].items():
        assert regime_name in readme, f"Missing forward regime {regime_name!r} in README.md"
        for strat_name, sdata in rdata["strategies"].items():
            exp_pnl = float(sdata["expected_pnl"])
            p05 = float(sdata["p05"])
            assert _fmt_dollars(exp_pnl) in readme, (
                f"Missing forward {regime_name}/{strat_name} expected_pnl {_fmt_dollars(exp_pnl)}"
            )
            assert _fmt_dollars(p05) in readme, (
                f"Missing forward {regime_name}/{strat_name} p05 {_fmt_dollars(p05)}"
            )

    # 5. Public semis Layer A (real equity read-through) ICs, hit rates, placebo p-values
    layer_a = benchmark["public_semis"]["real_equity_readthrough"]["targets"]
    for ticker, tdata in layer_a.items():
        pit = tdata["pit"]
        p_ic = float(pit["pearson_ic"])
        s_ic = float(pit["spearman_ic"])
        hit_pct = float(pit["directional_hit_rate"]) * 100.0
        p_val = float(pit["placebo_p_value"])
        assert f"{p_ic:+.3f}" in readme, f"Missing Layer A {ticker} pearson_ic {p_ic:+.3f}"
        assert f"{s_ic:+.3f}" in readme, f"Missing Layer A {ticker} spearman_ic {s_ic:+.3f}"
        assert f"{hit_pct:.1f}%" in readme, f"Missing Layer A {ticker} hit rate {hit_pct:.1f}%"
        assert f"{p_val:.3f}" in readme, f"Missing Layer A {ticker} placebo p {p_val:.3f}"

    # 6. Public semis Layer B (modeled_bs_reconstructed_not_opra) vrp_1.00 & vrp_1.15 totals
    layer_b = benchmark["public_semis"]["modeled_bs_overlay"]
    assert str(layer_b["overlay_kind"]) in readme
    for ticker, vrp_map in layer_b["targets"].items():
        for vrp_key in ("vrp_1.00", "vrp_1.15"):
            for strat_name, sdata in vrp_map[vrp_key]["strategies"].items():
                tot = float(sdata["total_pnl"])
                dd = float(sdata["max_drawdown"])
                assert _fmt_dollars(tot) in readme, (
                    f"Missing Layer B {ticker}/{vrp_key}/{strat_name} total_pnl {_fmt_dollars(tot)}"
                )
                assert _fmt_dollars(dd) in readme, (
                    f"Missing Layer B {ticker}/{vrp_key}/{strat_name} "
                    f"max_drawdown {_fmt_dollars(dd)}"
                )


def test_markdown_links_mit_license_and_zero_path_leaks() -> None:
    # Check MIT LICENSE
    assert LICENSE_FILE.is_file(), "LICENSE file missing at repo root"
    license_text = LICENSE_FILE.read_text(encoding="utf-8")
    assert "MIT License" in license_text
    assert "Permission is hereby granted, free of charge" in license_text
    assert 'THE SOFTWARE IS PROVIDED "AS IS"' in license_text

    # Check README embeds all 4 figures via clean relative paths
    readme_text = README_MD.read_text(encoding="utf-8")
    for filename in EXPECTED_FIGURES:
        rel_fig = f"docs/figures/{filename}"
        assert rel_fig in readme_text, f"README.md must link {rel_fig}"

    # Validate all relative markdown links/images in README.md and research/HYPOTHESES.md
    for md_file in (README_MD, HYPOTHESES_MD):
        text = md_file.read_text(encoding="utf-8")
        for token in _FORBIDDEN_LEAK_TOKENS:
            assert token not in text, f"Forbidden leak token {token!r} found in {md_file.name}"

        for raw_target in _MD_LINK_RE.findall(text):
            target = raw_target.strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            assert not target.startswith("file://"), f"Absolute file:// link in {md_file.name}"
            assert not target.startswith("/"), (
                f"Absolute filesystem link in {md_file.name}: {target}"
            )
            rel_path = target.split("#", 1)[0]
            resolved = (md_file.parent / rel_path).resolve()
            assert resolved.exists(), (
                f"Broken relative markdown link {target!r} in {md_file.relative_to(REPO_ROOT)}"
            )

    # Ensure research/figures.py and LICENSE also contain zero forbidden leak tokens
    for check_file in (FIGURES_PY, LICENSE_FILE):
        text = check_file.read_text(encoding="utf-8")
        for token in _FORBIDDEN_LEAK_TOKENS:
            assert token not in text, f"Forbidden leak token {token!r} found in {check_file.name}"
