"""
Evidence-based Ecological Intelligence engine for EchoTrace.

Strict integrity rules:
- Uses only verified taxonomic mappings and caller-provided site/timestamp metadata.
- Never invents habitat, geography, or seasonality when metadata is missing.
- Missing ecological metadata explicitly reduces assessment certainty.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

TAXONOMY: dict[str, dict[str, str]] = {
    # Audio / ESC-50 fauna & non-biological classes
    "cow": {"kingdom": "Animalia", "class": "Mammalia", "order": "Artiodactyla", "family": "Bovidae", "type": "fauna"},
    "dog": {"kingdom": "Animalia", "class": "Mammalia", "order": "Carnivora", "family": "Canidae", "type": "fauna"},
    "cat": {"kingdom": "Animalia", "class": "Mammalia", "order": "Carnivora", "family": "Felidae", "type": "fauna"},
    "rooster": {"kingdom": "Animalia", "class": "Aves", "order": "Galliformes", "family": "Phasianidae", "type": "fauna"},
    "crow": {"kingdom": "Animalia", "class": "Aves", "order": "Passeriformes", "family": "Corvidae", "type": "fauna"},
    "frog": {"kingdom": "Animalia", "class": "Amphibia", "order": "Anura", "family": "Unspecified", "type": "fauna"},
    "rain": {"kingdom": "Non-biological", "class": "Weather", "order": "Precipitation", "family": "Noise", "type": "environmental_noise"},
    "wind": {"kingdom": "Non-biological", "class": "Weather", "order": "Atmospheric", "family": "Noise", "type": "environmental_noise"},
    "thunderstorm": {"kingdom": "Non-biological", "class": "Weather", "order": "Storm", "family": "Noise", "type": "environmental_noise"},
    "engine": {"kingdom": "Non-biological", "class": "Anthropogenic", "order": "Mechanical", "family": "Interference", "type": "environmental_noise"},
    # Image / Caltech Camera Traps
    "bobcat": {"kingdom": "Animalia", "class": "Mammalia", "order": "Carnivora", "family": "Felidae", "type": "fauna"},
    "coyote": {"kingdom": "Animalia", "class": "Mammalia", "order": "Carnivora", "family": "Canidae", "type": "fauna"},
    "raccoon": {"kingdom": "Animalia", "class": "Mammalia", "order": "Carnivora", "family": "Procyonidae", "type": "fauna"},
    "opossum": {"kingdom": "Animalia", "class": "Mammalia", "order": "Didelphimorphia", "family": "Didelphidae", "type": "fauna"},
    "skunk": {"kingdom": "Animalia", "class": "Mammalia", "order": "Carnivora", "family": "Mephitidae", "type": "fauna"},
    "rabbit": {"kingdom": "Animalia", "class": "Mammalia", "order": "Lagomorpha", "family": "Leporidae", "type": "fauna"},
    "squirrel": {"kingdom": "Animalia", "class": "Mammalia", "order": "Rodentia", "family": "Sciuridae", "type": "fauna"},
    "empty": {"kingdom": "Non-biological", "class": "Background", "order": "EmptyFrame", "family": "None", "type": "empty"},
    # Frog / UCI Anuran Calls
    "AdenomeraAndre": {"kingdom": "Animalia", "class": "Amphibia", "order": "Anura", "family": "Leptodactylidae", "genus": "Adenomera", "type": "fauna"},
    "AdenomeraHylaedactylus": {"kingdom": "Animalia", "class": "Amphibia", "order": "Anura", "family": "Leptodactylidae", "genus": "Adenomera", "type": "fauna"},
    "Ameeregatrivittata": {"kingdom": "Animalia", "class": "Amphibia", "order": "Anura", "family": "Dendrobatidae", "genus": "Ameerega", "type": "fauna"},
    "HylaMinuta": {"kingdom": "Animalia", "class": "Amphibia", "order": "Anura", "family": "Hylidae", "genus": "Dendropsophus", "type": "fauna"},
    "HypsiboasCinerascens": {"kingdom": "Animalia", "class": "Amphibia", "order": "Anura", "family": "Hylidae", "genus": "Boana", "type": "fauna"},
    "HypsiboasCordobae": {"kingdom": "Animalia", "class": "Amphibia", "order": "Anura", "family": "Hylidae", "genus": "Boana", "type": "fauna"},
    "LeptodactylusFuscus": {"kingdom": "Animalia", "class": "Amphibia", "order": "Anura", "family": "Leptodactylidae", "genus": "Leptodactylus", "type": "fauna"},
    "OsteocephalusOophagus": {"kingdom": "Animalia", "class": "Amphibia", "order": "Anura", "family": "Hylidae", "genus": "Osteocephalus", "type": "fauna"},
    "Rhinellagranulosa": {"kingdom": "Animalia", "class": "Amphibia", "order": "Anura", "family": "Bufonidae", "genus": "Rhinella", "type": "fauna"},
    "ScinaxRuber": {"kingdom": "Animalia", "class": "Amphibia", "order": "Anura", "family": "Hylidae", "genus": "Scinax", "type": "fauna"},
}


def lookup_taxonomy(label: str | None) -> dict[str, str]:
    if not label:
        return {"type": "missing", "family": "Unknown"}
    return TAXONOMY.get(label, {"kingdom": "Unknown", "class": "Unknown", "order": "Unknown", "family": "Unknown", "type": "unrecognized"})


def parse_temporal_context(timestamp: str | None) -> dict[str, Any]:
    """Parse ISO/Caltech timestamp into coarse diel window & month without guessing."""
    if not timestamp:
        return {"provided": False, "month": None, "diel_period": None}
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(timestamp.strip(), fmt)
            hour = dt.hour if fmt != "%Y-%m-%d" else None
            diel = (
                None if hour is None
                else "night" if (hour >= 20 or hour < 5)
                else "dawn" if 5 <= hour < 8
                else "day" if 8 <= hour < 17
                else "dusk"
            )
            return {"provided": True, "month": dt.month, "hour": hour, "diel_period": diel}
        except ValueError:
            continue
    return {"provided": False, "month": None, "diel_period": None, "parse_error": "unrecognized_format"}


def assess_ecological_plausibility(
    *,
    audio_label: str | None = None,
    image_label: str | None = None,
    site: str | None = None,
    timestamp: str | None = None,
    habitat: str | None = None,
    audio_requires_review: bool = False,
    image_requires_review: bool = False,
) -> dict[str, Any]:
    """Assess ecological context, taxonomic compatibility, and investigation priority."""
    a_tax = lookup_taxonomy(audio_label)
    i_tax = lookup_taxonomy(image_label)
    temp = parse_temporal_context(timestamp)

    provided_fields = {
        "site": bool(site),
        "timestamp": bool(temp["provided"]),
        "habitat": bool(habitat),
    }
    completeness = sum(provided_fields.values()) / 3.0
    # Missing metadata explicitly reduces certainty (capped between 0.35 and 1.0)
    certainty_factor = round(0.35 + 0.65 * completeness, 3)

    reasons: list[str] = []
    priority_score = 0.0

    # Cross-modal taxonomic consistency (only when both modalities are fauna)
    cross_modal = "single_modality_or_missing"
    if audio_label and image_label:
        if a_tax["type"] == "environmental_noise" and i_tax["type"] == "empty":
            cross_modal = "consistent_non_biological"
        elif a_tax["type"] == "fauna" and i_tax["type"] == "fauna":
            if audio_label.lower() == image_label.lower():
                cross_modal = "exact_species_agreement"
            elif a_tax.get("family") == i_tax.get("family") and a_tax.get("family") not in ("Unknown", "Unspecified"):
                cross_modal = "same_family_partial_agreement"
                priority_score += 0.3
                reasons.append("Different species within the same taxonomic family detected across sensors.")
            else:
                cross_modal = "taxonomic_conflict"
                priority_score += 0.65
                reasons.append(
                    f"Cross-modal conflict: audio indicates '{audio_label}' ({a_tax.get('family')}) "
                    f"while image indicates '{image_label}' ({i_tax.get('family')}). "
                    "Do not assume both sensors observed the same individual."
                )
        elif a_tax["type"] == "fauna" and i_tax["type"] == "empty":
            cross_modal = "off_frame_or_masked_fauna"
            priority_score += 0.25
            reasons.append("Acoustic fauna signal detected with empty visual frame (possible off-frame caller).")
        elif a_tax["type"] == "environmental_noise" and i_tax["type"] == "fauna":
            cross_modal = "silent_animal_with_noise"
            priority_score += 0.2
            reasons.append("Camera trap detected fauna while audio captured background environmental noise.")

    if audio_requires_review:
        priority_score += 0.55
        reasons.append("Audio signal flagged for review (unfamiliar or ambiguous).")
    if image_requires_review:
        priority_score += 0.55
        reasons.append("Visual observation flagged for review (unfamiliar or ambiguous).")
    if completeness < 1.0:
        missing = [k for k, v in provided_fields.items() if not v]
        reasons.append(f"Missing ecological metadata ({', '.join(missing)}); certainty reduced.")

    priority_score = round(min(1.0, priority_score), 3)
    priority_label = "high" if priority_score >= 0.7 else "medium" if priority_score >= 0.3 else "low"

    return {
        "audio_taxonomy": a_tax,
        "image_taxonomy": i_tax,
        "temporal_context": temp,
        "habitat_provided": habitat,
        "site_provided": site,
        "metadata_completeness": round(completeness, 3),
        "certainty_factor": certainty_factor,
        "cross_modal_consistency": cross_modal,
        "investigation_priority": priority_label,
        "priority_score": priority_score,
        "reasons": reasons or ["Known reference observation within expected parameters."],
    }
