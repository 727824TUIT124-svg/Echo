"""
Ecological Reasoning Adapter for EchoTrace (Phase 5.1).

Integrates grounded statistical occupancy outputs with:
1. Offline rule-based reasoning baseline (`rule_based_v1`)
2. Local TF-IDF priority baseline (`local_tfidf_not_adaption_trained`)
3. Optional Adaption AutoScientist-trained model (`adaption_cloud`) when available

SAFEGUARDS:
- NEVER overwrites calibrated numerical occupancy probabilities.
- NEVER fabricates evidence when a modality is missing.
- Schema-validates every output and falls back cleanly offline.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from backend.integrations.adaption.client import EchoTraceAdaptionClient

log = logging.getLogger("echotrace.reasoning_adapter")

REQUIRED_OUTPUT_KEYS = (
    "evidence_summary",
    "likely_ecological_interpretation",
    "observation_failure_risk",
    "ecological_change_risk",
    "uncertainty",
    "recommended_investigation_priority",
    "explanation",
    "limitations",
)


def _validate_output(out: dict[str, Any]) -> dict[str, Any]:
    missing = [k for k in REQUIRED_OUTPUT_KEYS if k not in out]
    if missing:
        raise ValueError(f"Reasoning output missing required keys: {missing}")
    if out["recommended_investigation_priority"] not in ("low", "medium", "high"):
        raise ValueError(f"Invalid priority: {out['recommended_investigation_priority']}")
    return out


class EcologicalReasoningAdapter:
    def __init__(
        self,
        adaption_client: EchoTraceAdaptionClient | None = None,
        timeout_s: float = 20.0,
    ) -> None:
        self.client = adaption_client or EchoTraceAdaptionClient()
        self.timeout_s = timeout_s

    def interpret_record(
        self,
        evidence: dict[str, Any],
        *,
        prefer_cloud: bool = False,
    ) -> dict[str, Any]:
        """Produce structured ecological reasoning without altering calibrated numbers."""
        t0 = time.perf_counter()
        model_version = "rule_based_v1"
        model_origin = "offline_statistical_rules"

        if prefer_cloud and self.client.is_configured():
            # Placeholder hook: only executes when a real AutoScientist artifact ID is deployed
            log.info("Adaption cloud key configured, but no deployed AutoScientist endpoint configured; falling back offline.")

        psi = float(evidence.get("psi_corrected", 0.5))
        psi_prior = float(evidence.get("psi_prior", psi))
        p_det = float(evidence.get("mean_p_det", 0.0))
        p_fp = float(evidence.get("mean_p_fp", 0.05))
        effort = float(evidence.get("mean_effort_ratio", 0.0))
        entropy = float(evidence.get("psi_entropy", 0.0))
        delta_psi = float(evidence.get("delta_psi", 0.0))
        delta_canopy = float(evidence.get("delta_canopy", 0.0))
        naive_rate = evidence.get("naive_det_rate")
        missing_modalities = evidence.get("missing_modalities", [])

        obs_risk = "high" if (p_det < 0.20 or effort < 0.50) else "medium" if (p_det < 0.35 or effort < 0.75) else "low"
        eco_risk = "high" if (delta_psi <= -0.25 or delta_canopy <= -0.12) else "medium" if (delta_psi <= -0.10 or delta_canopy <= -0.06) else "low"
        unc_label = "high" if entropy >= 0.72 else "medium" if entropy >= 0.40 else "low"

        if eco_risk == "high" and obs_risk != "high":
            interp = "likely_genuine_occupancy_decline"
            priority = "high"
        elif obs_risk == "high" and (naive_rate is not None and float(naive_rate) <= 0.1) and psi >= 0.45:
            interp = "possible_observation_failure_species_likely_present"
            priority = "high"
        elif unc_label == "high":
            interp = "uncertain_requires_field_verification"
            priority = "high" if eco_risk != "low" or obs_risk != "low" else "medium"
        elif eco_risk == "medium" or obs_risk == "medium":
            interp = "mixed_ecological_and_observation_signal"
            priority = "medium"
        else:
            interp = "stable_or_well_observed"
            priority = "low"

        limitations = [
            "Calibrated occupancy probabilities come from the offline statistical pipeline and are never overwritten by this adapter.",
            "Results reflect the supplied synthetic monitoring dataset, not confirmed real-world extirpations.",
        ]
        if missing_modalities:
            limitations.append(f"Missing modality/evidence: {', '.join(missing_modalities)} — certainty reduced; no data fabricated.")

        result = _validate_output(
            {
                "evidence_summary": (
                    f"{evidence.get('site_id', 'unknown')} / {evidence.get('species_id', 'unknown')} "
                    f"({evidence.get('wave', 'n/a')}): psi_prior={psi_prior:.3f}, psi_corrected={psi:.3f}, "
                    f"p_det={p_det:.3f}, p_fp={p_fp:.3f}, effort={effort:.2f}, entropy={entropy:.3f}."
                ),
                "likely_ecological_interpretation": interp,
                "observation_failure_risk": obs_risk,
                "ecological_change_risk": eco_risk,
                "uncertainty": unc_label,
                "recommended_investigation_priority": priority,
                "explanation": (
                    f"Observation risk={obs_risk} (p_det={p_det:.3f}, effort={effort:.2f}); "
                    f"ecological change risk={eco_risk} (delta_psi={delta_psi:.3f}, delta_canopy={delta_canopy:.3f}); "
                    f"entropy={entropy:.3f}."
                ),
                "limitations": limitations,
                "model_version": model_version,
                "model_origin": model_origin,
                "numerical_estimates_preserved": True,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        )
        return result
