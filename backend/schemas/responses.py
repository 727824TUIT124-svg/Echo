from typing import Any


def build_decision_record(
    *,
    status: str,
    closest_prediction: str,
    score: float,
    distance: float,
    margin: float,
    score_floor: float,
    threshold: float,
    margin_threshold: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build a standardized open-set decision record that preserves every legacy
    field expected by the original frontend/Streamlit UI while adding clearer
    scientific review fields.
    """
    requires_review = status in ("unfamiliar_review", "ambiguous", "uncertain")
    novelty_score = round(max(0.0, min(1.0, 1.0 - score)), 4)

    if status == "unfamiliar_review":
        explanation = (
            f"Top class score ({score:.4f}) is below the calibrated review floor ({score_floor:.4f}). "
            "Flagged as an unfamiliar observation for expert review — does not confirm a new species."
        )
    elif status in ("ambiguous", "uncertain"):
        if distance > threshold:
            explanation = (
                f"Centroid distance ({distance:.4f}) exceeds the validation threshold ({threshold:.4f}). "
                "Requires expert review."
            )
        elif margin < margin_threshold:
            explanation = (
                f"Top-two probability margin ({margin:.4f}) is below the minimum margin ({margin_threshold:.4f}). "
                "Requires expert review."
            )
        else:
            explanation = "Low signal amplitude or short duration window; marked uncertain for review."
    elif status == "noise":
        explanation = f"Matched environmental or interference class '{closest_prediction}' above review floor."
    elif status == "empty_frame":
        explanation = "Matched empty background frame above review floor."
    else:
        explanation = (
            f"Matched reference class '{closest_prediction}' above floor ({score_floor:.4f}) "
            f"and within distance threshold ({threshold:.4f})."
        )

    record: dict[str, Any] = {
        # Legacy fields (preserved for backward compatibility)
        "status": status,
        "closest_prediction": str(closest_prediction),
        "score": round(float(score), 4),
        "distance": round(float(distance), 4),
        "score_floor": round(float(score_floor), 4),
        "threshold": round(float(threshold), 4),
        # Upgraded standardized open-set fields
        "predicted_class": str(closest_prediction),
        "confidence": round(float(score), 4),
        "novelty_score": novelty_score,
        "margin": round(float(margin), 4),
        "margin_threshold": round(float(margin_threshold), 4),
        "requires_review": requires_review,
        "explanation": explanation,
    }
    if extra:
        record.update(extra)
    return record
