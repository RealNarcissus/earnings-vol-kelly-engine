"""Point-in-time volatility stretch, conjugate NIG peer model, and event context builders."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.models.ensemble import build_event_context, build_signal_forecast
    from src.models.nig_peer import (
        NIGPosterior,
        NIGPredictive,
        NIGPrior,
        compute_raw_peer_composite,
        fit_nig_posterior,
        predict_nig_mixture,
    )
    from src.models.vol_stretch import (
        VolStretchEstimate,
        compute_trailing_rv20,
        compute_vol_stretch,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "NIGPosterior": ("src.models.nig_peer", "NIGPosterior"),
    "NIGPredictive": ("src.models.nig_peer", "NIGPredictive"),
    "NIGPrior": ("src.models.nig_peer", "NIGPrior"),
    "VolStretchEstimate": ("src.models.vol_stretch", "VolStretchEstimate"),
    "build_event_context": ("src.models.ensemble", "build_event_context"),
    "build_signal_forecast": ("src.models.ensemble", "build_signal_forecast"),
    "compute_raw_peer_composite": ("src.models.nig_peer", "compute_raw_peer_composite"),
    "compute_trailing_rv20": ("src.models.vol_stretch", "compute_trailing_rv20"),
    "compute_vol_stretch": ("src.models.vol_stretch", "compute_vol_stretch"),
    "fit_nig_posterior": ("src.models.nig_peer", "fit_nig_posterior"),
    "predict_nig_mixture": ("src.models.nig_peer", "predict_nig_mixture"),
}

__all__ = [
    "NIGPosterior",
    "NIGPredictive",
    "NIGPrior",
    "VolStretchEstimate",
    "build_event_context",
    "build_signal_forecast",
    "compute_raw_peer_composite",
    "compute_trailing_rv20",
    "compute_vol_stretch",
    "fit_nig_posterior",
    "predict_nig_mixture",
]


def __getattr__(name: str) -> object:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    mod = importlib.import_module(module_name)
    return getattr(mod, attr_name)
