"""Defined-risk earnings options strategy engines."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.strategy.continuous_vol_ramp import (
        ContinuousVolRamp,
        ContinuousVolRampConfig,
        VolRegime,
        build_long_otm_strangle,
        build_short_iron_condor,
        compute_ramp_target_budget,
        index_entry_chain_by_strike,
        quote_to_leg,
        select_anchor_strike,
        select_directional_strike,
    )
    from src.strategy.kelly_optimizer import (
        CANONICAL_STRUCTURES,
        KellyConfig,
        KellyStructureOptimizer,
        StructureEvaluation,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "CANONICAL_STRUCTURES": ("src.strategy.kelly_optimizer", "CANONICAL_STRUCTURES"),
    "ContinuousVolRamp": ("src.strategy.continuous_vol_ramp", "ContinuousVolRamp"),
    "ContinuousVolRampConfig": ("src.strategy.continuous_vol_ramp", "ContinuousVolRampConfig"),
    "KellyConfig": ("src.strategy.kelly_optimizer", "KellyConfig"),
    "KellyStructureOptimizer": ("src.strategy.kelly_optimizer", "KellyStructureOptimizer"),
    "StructureEvaluation": ("src.strategy.kelly_optimizer", "StructureEvaluation"),
    "VolRegime": ("src.strategy.continuous_vol_ramp", "VolRegime"),
    "build_long_otm_strangle": ("src.strategy.continuous_vol_ramp", "build_long_otm_strangle"),
    "build_short_iron_condor": ("src.strategy.continuous_vol_ramp", "build_short_iron_condor"),
    "compute_ramp_target_budget": (
        "src.strategy.continuous_vol_ramp",
        "compute_ramp_target_budget",
    ),
    "index_entry_chain_by_strike": (
        "src.strategy.continuous_vol_ramp",
        "index_entry_chain_by_strike",
    ),
    "quote_to_leg": ("src.strategy.continuous_vol_ramp", "quote_to_leg"),
    "select_anchor_strike": ("src.strategy.continuous_vol_ramp", "select_anchor_strike"),
    "select_directional_strike": ("src.strategy.continuous_vol_ramp", "select_directional_strike"),
}

__all__ = [
    "CANONICAL_STRUCTURES",
    "ContinuousVolRamp",
    "ContinuousVolRampConfig",
    "KellyConfig",
    "KellyStructureOptimizer",
    "StructureEvaluation",
    "VolRegime",
    "build_long_otm_strangle",
    "build_short_iron_condor",
    "compute_ramp_target_budget",
    "index_entry_chain_by_strike",
    "quote_to_leg",
    "select_anchor_strike",
    "select_directional_strike",
]


def __getattr__(name: str) -> object:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    mod = importlib.import_module(module_name)
    return getattr(mod, attr_name)
