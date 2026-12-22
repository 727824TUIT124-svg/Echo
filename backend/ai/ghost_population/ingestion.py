"""Read-only ingestion of the 6 supplied Ghost Population CSV files with SHA-256 provenance."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from backend.utils.config import ROOT_DIR

DEFAULT_DATA_DIR = ROOT_DIR / "data" / "ghost_population"
REQUIRED_FILES = (
    "sites.csv",
    "species.csv",
    "habitat_by_wave.csv",
    "reference_occupancy.csv",
    "surveys.csv",
    "detector_outputs.csv",
)


@dataclass
class RawGhostBundle:
    sites: pd.DataFrame
    species: pd.DataFrame
    habitat: pd.DataFrame
    reference_occupancy: pd.DataFrame
    surveys: pd.DataFrame
    detector_outputs: pd.DataFrame
    sha256: dict[str, str]
    data_dir: Path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw_ghost_data(data_dir: Path = DEFAULT_DATA_DIR) -> RawGhostBundle:
    missing = [name for name in REQUIRED_FILES if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing Ghost Population CSV files in {data_dir}: {missing}")

    hashes = {name: _sha256(data_dir / name) for name in REQUIRED_FILES}
    return RawGhostBundle(
        sites=pd.read_csv(data_dir / "sites.csv"),
        species=pd.read_csv(data_dir / "species.csv"),
        habitat=pd.read_csv(data_dir / "habitat_by_wave.csv"),
        reference_occupancy=pd.read_csv(data_dir / "reference_occupancy.csv"),
        surveys=pd.read_csv(data_dir / "surveys.csv"),
        detector_outputs=pd.read_csv(data_dir / "detector_outputs.csv"),
        sha256=hashes,
        data_dir=data_dir,
    )
