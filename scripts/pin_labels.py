#!/usr/bin/env python3
"""Write data/labels.jsonl from pinned dataset revisions instead of the live Hugging Face rows.

train-main-v2 gained Skywork rows on 2026-10-15 (9 more labeled small-track rows, 3 to 12), after
every analysis in the report except the black-box validation entry (Codabench 1021767), so the live dataset no longer matches the 34 official small-track rows the report uses.
Pinning the revision keeps the official-row numbers reproducible offline once this file exists.
"""

import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aimo_interp.data import LABEL_SOURCES, _to_labeled_rows, write_rows  # noqa: E402

OUTPUT = ROOT / "data" / "labels.jsonl"
# Last train-main-v2 revision before the 2026-10-15 additions; the report's 34 official rows.
PINNED_FILES = {
    "aimo-interp/train-main-v2": ("23791d9b120132087877b0459f953d5959fc8455", "data/train-00000-of-00001.parquet"),
    "aimo-interp/augmented-sample-math-agg": ("f972ced0705096f8d7ca7fac30825900b8b7fb6a", "data/validation-00000-of-00001.parquet"),
}


def pinned_url(dataset: str) -> str:
    revision, filename = PINNED_FILES[dataset]
    return f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{filename}"


def main() -> None:
    seen: set[tuple[str, str]] = set()
    rows = []
    for source in LABEL_SOURCES:
        raw_rows = pd.read_parquet(pinned_url(source.dataset)).to_dict("records")
        for row in _to_labeled_rows(source, raw_rows):
            key = (row.model_id, row.problem_id)
            if key not in seen:
                seen.add(key)
                rows.append(row)
    write_rows(rows, OUTPUT)
    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    official = [r for r in rows if r.source == "train-main-v2"]
    print(f"{OUTPUT.relative_to(ROOT)}: {len(rows)} rows ({len(official)} official), sha256 {digest}")


if __name__ == "__main__":
    main()
