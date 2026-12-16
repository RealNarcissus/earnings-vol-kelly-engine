# AGENTS.md

## Repository Map
- `src/` — `schemas`, `sim`, `data`, `pricing`, `risk`, `models`, `strategy`
- `research/` — Benchmarks, calibration, figures
- `tests/` — Offline test suite

## Verification Commands
- `uv run pytest tests/path/to/test_file.py -q`
- `TZ=UTC uv run pytest -q && TZ=Asia/Seoul uv run pytest -q`
- `uv run ruff check . && uv run pyright`
- `uv run python -m research.run_benchmark`
