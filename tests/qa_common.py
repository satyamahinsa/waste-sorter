"""Shared paths and readers for the QA tests. Nothing here changes project files."""
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SITE = Path(os.environ.get("SITE_DIR", ROOT.parent.parent / "portfolio_website")).resolve()
SITE_MODEL_DIR = SITE / "public" / "models" / "waste-sorter"
CLASSES = ["battery", "biological", "cardboard", "clothes", "glass", "metal", "paper", "plastic", "shoes", "trash"]
SPLITS = ["train", "val", "test"]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def split(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "splits" / f"{name}.csv")


def claude_md() -> str:
    return (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
