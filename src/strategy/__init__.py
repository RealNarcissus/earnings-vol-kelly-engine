"""Defined-risk earnings options strategy engines."""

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
