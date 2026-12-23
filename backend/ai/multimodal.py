"""
Scientifically honest Multimodal Evidence Fusion engine for EchoTrace.

Supports:
- audio_only
- image_only
- independent_aggregation
- calibrated_late_fusion
- confidence_aware_fusion

CRITICAL INTEGRITY RULE:
EchoTrace bundles NO paired wildlife audio+image recordings from the same animal event.
Never assume independently uploaded audio and image files came from the same organism.
This module fuses structured evidence strictly for review prioritization and conflict
surfacing, and explicitly marks `paired_event_validated: False` unless caller supplies
verified pairing metadata.
"""
from __future__ import annotations

from typing import Any

from backend.ai.ecological import assess_ecological_plausibility


def fuse_multimodal_evidence(
    *,
    audio_result: dict[str, Any] | None = None,
    image_result: dict[str, Any] | None = None,
    site: str | None = None,
    timestamp: str | None = None,
    habitat: str | None = None,
    verified_same_event: bool = False,
    strategy: str = "confidence_aware_fusion",
) -> dict[str, Any]:
    """Combine audio, image, and ecological evidence without fabricating missing modalities."""
    if not audio_result and not image_result:
        raise ValueError("At least one modality result (audio_result or image_result) is required.")

    modalities_present = []
    if audio_result:
        modalities_present.append("audio")
    if image_result:
        modalities_present.append("image")

    a_cls = audio_result.get("predicted_class") or audio_result.get("closest_prediction") if audio_result else None
    i_cls = image_result.get("predicted_class") or image_result.get("closest_prediction") if image_result else None
    a_conf = float(audio_result.get("calibrated_confidence", audio_result.get("confidence", audio_result.get("score", 0.0)))) if audio_result else None
    i_conf = float(image_result.get("calibrated_confidence", image_result.get("confidence", image_result.get("score", 0.0)))) if image_result else None
    a_nov = float(audio_result.get("novelty_score", 1.0 - a_conf)) if (audio_result and a_conf is not None) else None
    i_nov = float(image_result.get("novelty_score", 1.0 - i_conf)) if (image_result and i_conf is not None) else None
    a_rev = bool(audio_result.get("requires_review", audio_result.get("status") in ("unfamiliar_review", "ambiguous", "uncertain"))) if audio_result else False
    i_rev = bool(image_result.get("requires_review", image_result.get("status") in ("unfamiliar_review", "ambiguous", "uncertain"))) if image_result else False
    a_status = audio_result.get("status") if audio_result else None
    i_status = image_result.get("status") if image_result else None

    eco = assess_ecological_plausibility(
        audio_label=a_cls,
        image_label=i_cls,
        site=site,
        timestamp=timestamp,
        habitat=habitat,
        audio_requires_review=a_rev,
        image_requires_review=i_rev,
    )

    # Prior weights reflect audited Phase 3 reliability (audio F1 ~0.87 CV vs image ~0.58 site-disjoint CV)
    BASE_AUDIO_W = 0.60
    BASE_IMAGE_W = 0.40

    if audio_result and not image_result:
        fused_mode = "audio_only"
        fused_conf = a_conf or 0.0
        fused_nov = a_nov or 0.0
        final_status = (
            "environmental_noise" if a_status == "noise"
            else "unfamiliar_biological" if a_status == "unfamiliar_review"
            else "ambiguous" if a_rev
            else "known_species"
        )
    elif image_result and not audio_result:
        fused_mode = "image_only"
        fused_conf = i_conf or 0.0
        fused_nov = i_nov or 0.0
        final_status = (
            "environmental_noise" if i_status == "empty_frame"
            else "unfamiliar_biological" if i_status == "unfamiliar_review"
            else "ambiguous" if i_rev
            else "known_species"
        )
    else:
        fused_mode = strategy
        assert a_conf is not None and i_conf is not None and a_nov is not None and i_nov is not None
        if strategy == "independent_aggregation":
            fused_conf = 0.5 * (a_conf + i_conf)
            fused_nov = max(a_nov, i_nov)
        elif strategy == "calibrated_late_fusion":
            fused_conf = BASE_AUDIO_W * a_conf + BASE_IMAGE_W * i_conf
            fused_nov = BASE_AUDIO_W * a_nov + BASE_IMAGE_W * i_nov
        else:  # confidence_aware_fusion
            wa = BASE_AUDIO_W * (0.5 + a_conf)
            wi = BASE_IMAGE_W * (0.5 + i_conf)
            wsum = wa + wi
            fused_conf = (wa * a_conf + wi * i_conf) / wsum
            fused_nov = (wa * a_nov + wi * i_nov) / wsum

        # Conservative status aggregation handling noise, joint unfamiliarity, conflict, and ambiguity
        if a_status == "noise" and i_status == "empty_frame":
            final_status = "environmental_noise"
        elif a_status == "unfamiliar_review" and i_status == "unfamiliar_review":
            # Do not let low-confidence closest guesses masquerade as a high-confidence taxonomic conflict
            final_status = "unfamiliar_biological"
        elif eco["cross_modal_consistency"] == "taxonomic_conflict" and not (a_rev and i_rev):
            final_status = "requires_expert_review"
        elif a_rev or i_rev:
            final_status = "ambiguous"
        else:
            final_status = "known_species"

    # Scale confidence honestly by ecological metadata certainty factor only when metadata context matters
    adjusted_conf = round(max(0.0, min(1.0, fused_conf * (0.85 + 0.15 * eco["certainty_factor"]))), 4)

    return {
        "fusion_strategy": fused_mode,
        "modalities_present": modalities_present,
        "caller_asserted_same_event": bool(verified_same_event),
        "verified_same_event": False,
        "paired_event_validated": False,
        "fusion_score_is_calibrated_probability": False,
        "confidence_semantics": "heuristic_priority_score_not_calibrated_probability",
        "final_status": final_status,
        "requires_expert_review": final_status in ("unfamiliar_biological", "ambiguous", "requires_expert_review"),
        "fused_confidence": round(fused_conf, 4),
        "metadata_adjusted_confidence": adjusted_conf,
        "fused_novelty_score": round(fused_nov, 4),
        "audio_evidence": {"class": a_cls, "confidence": a_conf, "novelty": a_nov, "status": a_status} if audio_result else None,
        "image_evidence": {"class": i_cls, "confidence": i_conf, "novelty": i_nov, "status": i_status} if image_result else None,
        "ecological_assessment": eco,
        "scientific_caveat": (
            "Experimental multimodal fusion for evidence prioritization only. "
            "No paired wildlife audio+image benchmark is bundled with EchoTrace; "
            "caller_asserted_same_event cannot be verified and paired_event_validated is always False. "
            "fused_confidence is a heuristic weighted score, NOT a calibrated species-presence probability. "
            "Unfamiliar biological flags require expert review and do not confirm new species."
        ),
    }
