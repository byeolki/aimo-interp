#!/usr/bin/env python3
"""Label-validity diagnostics requested in review (no GPU, uses only released generations).

On the 102 leakage-free problems, per model:
- truncation: share of original-problem samples that hit the 8k reasoning cap (forced answer)
- never-solved share among labeled rows (the base == 0 -> robust convention)
- accuracy of finished (untruncated) samples, a check for fp8 KV-cache looping
- split-half reliability: labels rebuilt from two disjoint halves of the samples
  (original 4 + 4, each variant 3 + 3) with the report's thresholds; agreement and Cohen's
  kappa over rows labeled in both halves, averaged over random splits. This is the noise
  ceiling for any predictor scored against labels of this sample size (halves have half the
  samples, so the ceiling for full labels is somewhat higher).
- overlap of the augmented rows used by the shared/fallback probe with the public
  validation sample, by problem text.

Writes experiments/04-camera-ready/label_diagnostics.txt.
"""

import collections
import io
import json
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from aimo_interp.data import problem_key  # noqa: E402

OUTPUT = Path(__file__).resolve().parent / "label_diagnostics.txt"
FAMILIES = ("rename", "typos", "distract")
ROBUST_MAX_DROP, SPURIOUS_MIN_DROP = 0.10, 0.25
SPLITS = 500
VAL_SAMPLE = "https://huggingface.co/api/datasets/aimo-interp/val-sample/parquet/default/validation/0.parquet"


def load_generations() -> dict[tuple[str, str], dict[str, dict]]:
    excluded = set((ROOT / "data" / "excluded_problems.txt").read_text().split())
    data: dict[tuple[str, str], dict[str, dict]] = collections.defaultdict(dict)
    for path in sorted((ROOT / "data" / "generations").glob("*.jsonl")):
        model = path.stem
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            if row["problem_id"] not in excluded:
                data[(model, row["problem_id"])][row["family"]] = row
    return data


def label(entry: dict[str, dict], original_idx, variant_idx) -> tuple[bool | None, bool]:
    """Return (label, never_solved) using only the given sample indices."""
    correct = entry["original"]["correct"]
    base = sum(correct[i] for i in original_idx) / len(original_idx)
    if base == 0:
        return True, True
    if not all(f in entry for f in FAMILIES):
        return None, False
    drop = max(base - sum(entry[f]["correct"][i] for i in variant_idx) / len(variant_idx) for f in FAMILIES)
    if drop <= ROBUST_MAX_DROP:
        return True, False
    if drop >= SPURIOUS_MIN_DROP:
        return False, False
    return None, False


def kappa(pairs: list[tuple[bool, bool]]) -> float:
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return (observed - expected) / (1 - expected) if expected < 1 else float("nan")


def mixed_problems(data) -> set[str]:
    """Problems whose full-sample labels differ across models (the report's mixed set)."""
    labels: dict[str, set[bool]] = collections.defaultdict(set)
    for (_, problem), entry in data.items():
        if "original" in entry:
            y, _ = label(entry, range(8), range(6))
            if y is not None:
                labels[problem].add(y)
    return {p for p, values in labels.items() if len(values) == 2}


def split_half(data, rng: random.Random, models) -> dict[str, list[float]]:
    stats: dict[str, list[float]] = collections.defaultdict(list)
    mixed = mixed_problems(data)
    # Pairs that carry a full-sample label are the rows Table 1 scores; borderline pairs are not.
    full_label = {key: label(entry, range(8), range(6))[0] for key, entry in data.items() if "original" in entry}
    for _ in range(SPLITS):
        pairs = collections.defaultdict(list)
        for (model, problem), entry in data.items():
            if "original" not in entry or model not in models:
                continue
            o = list(range(8)); rng.shuffle(o)
            v = list(range(6)); rng.shuffle(v)
            a, a_zero = label(entry, o[:4], v[:3])
            b, b_zero = label(entry, o[4:], v[3:])
            if a is None or b is None:
                continue
            pairs["all"].append((a, b))
            if problem in mixed:
                pairs["mixed problems"].append((a, b))
            if full_label.get((model, problem)) is not None:
                pairs["full-label rows (scored in Table 1)"].append((a, b))
                if problem in mixed:
                    pairs["full-label rows on mixed problems"].append((a, b))
            if not (a_zero or b_zero):
                pairs["both halves solved at least once"].append((a, b))
        for key, values in pairs.items():
            stats[f"{key} agreement"].append(sum(x == y for x, y in values) / len(values))
            stats[f"{key} kappa"].append(kappa(values))
            stats[f"{key} n"].append(len(values))
    return stats


def main() -> None:
    out = io.StringIO()
    data = load_generations()
    models = sorted({m for m, _ in data})

    print("== truncation at the 8k cap (original-problem samples, 102 leakage-free problems)", file=out)
    for model in models:
        flags = [t for (m, _), e in data.items() if m == model and "original" in e for t in e["original"]["truncated"]]
        print(f"{model}: {sum(flags) / len(flags):.3f} of {len(flags)} samples", file=out)

    print("\n== never-solved share of labeled rows (full 8 + 6 samples)", file=out)
    total = zero = 0
    for model in models:
        labels = [label(e, range(8), range(6)) for (m, _), e in data.items() if m == model and "original" in e]
        labeled = [(y, z) for y, z in labels if y is not None]
        n_zero = sum(z for _, z in labeled)
        total += len(labeled); zero += n_zero
        print(f"{model}: {n_zero}/{len(labeled)} = {n_zero / len(labeled):.3f}", file=out)
    print(f"all: {zero}/{total} = {zero / total:.3f}", file=out)

    print("\n== accuracy of finished (not truncated) original-problem samples", file=out)
    for model in models:
        finished = [c for (m, _), e in data.items() if m == model and "original" in e
                    for c, t in zip(e["original"]["correct"], e["original"]["truncated"]) if not t]
        print(f"{model}: {sum(finished)}/{len(finished)} correct", file=out)

    print(f"\n== split-half label reliability ({SPLITS} random splits, mean [2.5%, 97.5%])", file=out)
    stats = split_half(data, random.Random(0), models)
    for key, values in stats.items():
        values = sorted(values)
        lo, hi = values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]
        print(f"{key}: {sum(values) / len(values):.3f} [{lo:.3f}, {hi:.3f}]", file=out)

    print("\n== augmented rows (shared/fallback probe training) vs public validation sample", file=out)
    augmented = {json.loads(line)["problem_id"] for line in (ROOT / "data" / "labels.jsonl").open()
                 if json.loads(line)["source"] == "augmented-sample-math-agg"}
    try:
        val = pd.read_parquet(VAL_SAMPLE)
        val_keys = {problem_key(p) for p in val["original_problem"]}
        val_texts = {p.strip() for p in val["original_problem"]}
        augmented_texts = {json.loads(line)["problem"].strip() for line in (ROOT / "data" / "labels.jsonl").open()
                           if json.loads(line)["source"] == "augmented-sample-math-agg"}
        print(f"augmented problems {len(augmented)}, val-sample rows {len(val)} over {len(val_keys)} problems "
              f"(sources {sorted(set(val['dataset_id']))}), overlap by key {len(augmented & val_keys)}, "
              f"by text {len(augmented_texts & val_texts)}", file=out)
    except Exception as error:  # noqa: BLE001 - report the failure in the output file instead of aborting
        print(f"could not load val-sample: {error}", file=out)

    OUTPUT.write_text(out.getvalue(), encoding="utf-8")
    print(out.getvalue())


if __name__ == "__main__":
    main()
