"""Locations and the expected source file."""

import hashlib
import os
from pathlib import Path

DEV_DIR = Path(__file__).resolve().parents[2]
RAW = DEV_DIR / "data" / "train.csv"
SOURCE = Path(os.environ.get("P02_SOURCE", DEV_DIR / "data" / "train_clean_v2.csv"))
SPECIALTY_MAPPING = DEV_DIR / "data" / "specialty_mapping.csv"
ARTIFACTS = DEV_DIR / "artifacts"
RUNS = DEV_DIR / "runs"          # local outputs, never committed
RESULTS = DEV_DIR / "results"    # approved aggregated results, for reading and comparison
PROTOCOL = DEV_DIR / "config" / "evaluation_protocol.json"

RAW_SHA256 = "43a8fe0e37356bfc86fc2876c3c36e9ea777c21180d64a21d56d7d3f0956f42f"
SOURCE_SHA256 = "8e4b5b40f6a48d9ad5afe3e51afe71ebd03343b568bc993455ea12c4ef5d8288"


def sha256(data):
    return hashlib.sha256(data).hexdigest()
