"""Environment-driven configuration for Adaption AI integration (zero hardcoded secrets)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from backend.utils.config import ROOT_DIR

ADAPTION_EXP_DIR = ROOT_DIR / "experiments" / "adaption"
ADAPTION_RAW_EXPORT = ADAPTION_EXP_DIR / "echotrace_observations_raw.jsonl"
ADAPTION_CLEAN_EXPORT = ADAPTION_EXP_DIR / "echotrace_observations_cleaned.jsonl"
ADAPTION_SYNTH_EXPORT = ADAPTION_EXP_DIR / "echotrace_synthetic_reasoning.jsonl"
ADAPTION_COMBINED_TRAIN = ADAPTION_EXP_DIR / "echotrace_autoscientist_train.jsonl"
ADAPTION_REPORT_JSON = ADAPTION_EXP_DIR / "adaption_pipeline_report.json"


@dataclass(frozen=True)
class AdaptionConfig:
    api_key_present: bool
    base_url: str | None
    default_training_method: str
    max_iterations: int
    target_win_rate: float
    estimate_only: bool
    timeout_s: float

    @classmethod
    def from_env(cls) -> "AdaptionConfig":
        key = os.getenv("ADAPTION_API_KEY", "").strip()
        estimate_raw = os.getenv("ADAPTION_ESTIMATE_ONLY", "true").strip().lower()
        return cls(
            api_key_present=bool(key),
            base_url=os.getenv("ADAPTION_BASE_URL") or None,
            default_training_method=os.getenv("ADAPTION_TRAINING_METHOD", "instruction"),
            max_iterations=max(1, min(5, int(os.getenv("ADAPTION_MAX_ITERATIONS", "2")))),
            target_win_rate=float(os.getenv("ADAPTION_TARGET_WIN_RATE", "0.80")),
            estimate_only=estimate_raw in ("1", "true", "yes"),
            timeout_s=float(os.getenv("ADAPTION_TIMEOUT_S", "60")),
        )

    def get_api_key(self) -> str:
        key = os.getenv("ADAPTION_API_KEY", "").strip()
        if not key:
            raise RuntimeError(
                "ADAPTION_API_KEY is not set in the environment. "
                "Set it before calling live Adaption cloud APIs: "
                "PowerShell: $env:ADAPTION_API_KEY='pt_live_...'"
            )
        return key
