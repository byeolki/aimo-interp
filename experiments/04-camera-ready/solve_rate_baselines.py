#!/usr/bin/env python3
"""Solve-rate baselines quoted in the report, from released generations only (no GPU).

1. Four-sample answer agreement: share of samples 0-3 on the original that give the most common
   (non-empty) answer, correlated with the solve rate of samples 4-7 (Pearson r, pooled over
   models and the 102 leakage-free problems).
2. Shared difficulty: leave-one-problem-out linear regression of a model's 8-sample solve rate
   on the other two models' solve rates (per model and pooled).
Writes experiments/04-camera-ready/solve_rate_baselines.txt.
"""

import collections
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def originals() -> dict[str, dict[str, dict]]:
    excluded = set((ROOT / "data" / "excluded_problems.txt").read_text().split())
    data: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for path in sorted((ROOT / "data" / "generations").glob("*.jsonl")):
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            if row["family"] == "original" and row["problem_id"] not in excluded:
                data[path.stem][row["problem_id"]] = row
    return data


def agreement(answers: list) -> float:
    counts = collections.Counter(a for a in answers if a is not None)
    return counts.most_common(1)[0][1] / len(answers) if counts else 0.0


def loo_prediction(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(y)), x])
    out = np.zeros(len(y))
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        weights, *_ = np.linalg.lstsq(design[keep], y[keep], rcond=None)
        out[i] = design[i] @ weights
    return out


def main() -> None:
    data = originals()
    models = sorted(data)
    lines = []
    agree, later = [], []
    for model in models:
        for row in data[model].values():
            agree.append(agreement(row["answers"][:4]))
            later.append(np.mean(row["correct"][4:8]))
    lines.append(f"four-sample agreement vs solve rate of the other four samples: r = {np.corrcoef(agree, later)[0, 1]:.3f} ({len(agree)} pairs)")
    problems = sorted(set.intersection(*(set(data[m]) for m in models)))
    rates = {m: np.array([np.mean(data[m][p]["correct"]) for p in problems]) for m in models}
    pooled_pred, pooled_true = [], []
    for model in models:
        others = np.column_stack([rates[o] for o in models if o != model])
        prediction = loo_prediction(others, rates[model])
        pooled_pred.extend(prediction); pooled_true.extend(rates[model])
        lines.append(f"{model}: leave-one-problem-out r from the other two models' solve rates = {np.corrcoef(prediction, rates[model])[0, 1]:.3f} ({len(problems)} problems)")
    lines.append(f"pooled: r = {np.corrcoef(pooled_pred, pooled_true)[0, 1]:.3f}")
    (HERE / "solve_rate_baselines.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
