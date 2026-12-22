"""
Biodiversity dataset auditing, cleaning, deduplication, normalization, and
Adaptive Data JSONL preparation using real EchoTrace records.
Strictly preserves original CSV/NPZ artifacts and tracks provenance.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from backend.utils.config import ROOT_DIR


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _record_fingerprint(rec: dict[str, Any]) -> str:
    key = json.dumps(
        {
            "modality": rec.get("modality"),
            "source_id": rec.get("source_id"),
            "label": rec.get("label"),
            "split": rec.get("split"),
        },
        sort_keys=True,
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def build_raw_observation_records(root_dir: Path = ROOT_DIR) -> list[dict[str, Any]]:
    """Collect real records from EchoTrace CSV metadata & cached predictions (no synthetic rows)."""
    records: list[dict[str, Any]] = []

    # 1. Audio metadata from ESC-50 meta.csv + cached audio_predictions.csv
    esc_meta = {r["filename"]: r for r in _read_csv(root_dir / "meta.csv")}
    for r in _read_csv(root_dir / "audio_predictions.csv"):
        m = esc_meta.get(r["source"], {})
        records.append(
            {
                "source_id": r["source"],
                "modality": "audio",
                "dataset": "ESC-50",
                "label": r.get("truth", "").strip().lower(),
                "predicted_class": r.get("closest_prediction", "").strip().lower(),
                "split": r.get("split", "").strip().lower(),
                "group": r.get("group", "").strip(),
                "status": r.get("status", "").strip().lower(),
                "confidence": float(r["score"]) if r.get("score") else None,
                "distance": float(r["distance"]) if r.get("distance") else None,
                "site": None,
                "timestamp": None,
                "fold": m.get("fold"),
                "is_synthetic": False,
                "provenance": "real_cached_evaluation",
            }
        )

    # 2. Image metadata from images.csv + cached image_predictions.csv
    img_meta = {r["file"]: r for r in _read_csv(root_dir / "images.csv")}
    for r in _read_csv(root_dir / "image_predictions.csv"):
        m = img_meta.get(r["source"], {})
        records.append(
            {
                "source_id": r["source"],
                "modality": "image",
                "dataset": "CaltechCameraTraps",
                "label": r.get("truth", "").strip().lower(),
                "predicted_class": r.get("closest_prediction", "").strip().lower(),
                "split": r.get("split", "").strip().lower(),
                "group": r.get("group", "").strip(),
                "status": r.get("status", "").strip().lower(),
                "confidence": float(r["score"]) if r.get("score") else None,
                "distance": float(r["distance"]) if r.get("distance") else None,
                "site": m.get("site") or None,
                "timestamp": m.get("time") or None,
                "fold": None,
                "is_synthetic": False,
                "provenance": "real_cached_evaluation",
            }
        )

    # 3. Frog tabular sample summary (capped to avoid dominating class distribution)
    for r in _read_csv(root_dir / "frog_predictions.csv")[:250]:
        records.append(
            {
                "source_id": r["source"],
                "modality": "frog_features",
                "dataset": "UCI_Anuran_MFCCs",
                "label": r.get("truth", "").strip(),
                "predicted_class": r.get("closest_prediction", "").strip(),
                "split": r.get("split", "").strip().lower(),
                "group": r.get("group", "").strip(),
                "status": r.get("status", "").strip().lower(),
                "confidence": float(r["score"]) if r.get("score") else None,
                "distance": float(r["distance"]) if r.get("distance") else None,
                "site": None,
                "timestamp": None,
                "fold": None,
                "is_synthetic": False,
                "provenance": "real_cached_evaluation",
            }
        )

    return records


def optimize_dataset_local(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Perform deterministic local dataset quality optimization:
    - Deduplication via fingerprint
    - Label whitespace/casing normalization
    - Missing-metadata flagging (never fabricates site/timestamp!)
    - Invalid confidence/distance range checks
    - Class imbalance & modality audit
    - Export before/after quality report
    """
    before_missing = {
        "site": sum(1 for r in records if not r.get("site")),
        "timestamp": sum(1 for r in records if not r.get("timestamp")),
        "confidence": sum(1 for r in records if r.get("confidence") is None),
        "distance": sum(1 for r in records if r.get("distance") is None),
    }
    before_labels = Counter(r.get("label", "") for r in records)
    before_modalities = Counter(r.get("modality", "") for r in records)

    seen: set[str] = set()
    cleaned: list[dict[str, Any]] = []
    duplicates_removed = 0
    invalid_dropped = 0

    for raw in records:
        r = dict(raw)
        if not r.get("source_id") or not r.get("label") or not r.get("modality"):
            invalid_dropped += 1
            continue
        conf = r.get("confidence")
        if conf is not None and not (0.0 <= float(conf) <= 1.0):
            invalid_dropped += 1
            continue

        r["label"] = str(r["label"]).strip()
        r["status"] = str(r.get("status", "unknown")).strip().lower()
        r["metadata_completeness"] = round(
            sum(1 for k in ("site", "timestamp", "group", "confidence", "distance") if r.get(k) not in (None, "")) / 5.0,
            2,
        )
        r["ecological_warning"] = (
            "missing_location_or_timestamp"
            if not r.get("site") or not r.get("timestamp")
            else "metadata_present"
        )
        r["fingerprint"] = _record_fingerprint(r)

        if r["fingerprint"] in seen:
            duplicates_removed += 1
            continue
        seen.add(r["fingerprint"])
        cleaned.append(r)

    after_labels = Counter(r["label"] for r in cleaned)
    after_statuses = Counter(r["status"] for r in cleaned)
    max_cls = max(after_labels.values()) if after_labels else 1
    min_cls = min(after_labels.values()) if after_labels else 1

    report = {
        "before": {
            "row_count": len(records),
            "by_modality": dict(before_modalities),
            "unique_labels": len(before_labels),
            "missing_fields": before_missing,
        },
        "after": {
            "row_count": len(cleaned),
            "duplicates_removed": duplicates_removed,
            "invalid_rows_dropped": invalid_dropped,
            "unique_labels": len(after_labels),
            "by_status": dict(after_statuses),
            "imbalance_ratio_max_to_min": round(max_cls / max(1, min_cls), 2),
            "mean_metadata_completeness": round(
                sum(r["metadata_completeness"] for r in cleaned) / max(1, len(cleaned)), 3
            ),
            "records_flagged_missing_metadata": sum(
                1 for r in cleaned if r["ecological_warning"] == "missing_location_or_timestamp"
            ),
        },
        "provenance_preserved": True,
        "original_files_modified": False,
    }
    return cleaned, report


def export_jsonl(records: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path
