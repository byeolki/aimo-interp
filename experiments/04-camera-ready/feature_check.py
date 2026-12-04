#!/usr/bin/env python3
"""Check re-extracted features against the original GPU features via the submitted artifacts.

The original features (GPU, bf16) were not kept, but every submitted head stores the training
mean of its inputs. Recomputing that mean from runs/features-mps over the same training rows
shows whether the re-extraction reproduces the original features:
- self-probe v1 heads: mean-pooled hidden state averaged over the head's layers, ridge route,
  trained on every pool problem the model was sampled on (all 150, as v1 was fit before the
  leakage exclusion);
- layer-probe (shared) head: DeepSeek-8B last token at layer 34 over the 171 pinned label rows
  (34 official + 137 augmented), followed by the model one-hot.
Writes experiments/04-camera-ready/feature_check.txt.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aimo_interp.models import safe_model_id  # noqa: E402

FEATURES = ROOT / "runs" / "features-mps"
ARTIFACTS = ROOT / "submissions"
EXTRACTOR = {
    "Qwen/Qwen3.5-4B": "stock forward, MPS bfloat16",
    "Skywork/Skywork-OR1-Math-7B": "layer by layer, CPU float32",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": "layer by layer, CPU float32",
}


def load(model: str, pooling: str) -> tuple[np.ndarray, dict[str, int]]:
    path = FEATURES / f"{safe_model_id(model)}.npz"
    with np.load(path) as arrays:
        return arrays[pooling].astype(np.float32), {str(p): i for i, p in enumerate(arrays["problem_ids"])}


def compare(name: str, ours: np.ndarray, stored: np.ndarray) -> str:
    relative = np.abs(ours - stored).mean() / np.abs(stored).mean()
    corr = np.corrcoef(ours, stored)[0, 1]
    return f"{name}: mean relative error {relative:.1e}, correlation {corr:.6f}"


def self_heads(lines: list[str]) -> None:
    spec = json.loads((ARTIFACTS / "self-probe" / "artifacts" / "self_heads.json").read_text())
    generated = [json.loads(line) for line in (ROOT / "data" / "self_labels.jsonl").open()]
    for model, head in spec["heads"].items():
        if not (FEATURES / f"{safe_model_id(model)}.npz").exists():
            lines.append(f"{model}: features missing")
            continue
        stored = np.load(ARTIFACTS / "self-probe" / "artifacts" / head["file"])
        values, index = load(model, head["pooling"])
        problems = sorted({r["problem_id"] for r in generated if r["model_id"] == model})
        band = values[np.array(head["layers"])][:, [index[p] for p in problems]].mean(axis=0)
        lines.append(compare(f"self-probe v1 {model} ({EXTRACTOR[model]}), {len(problems)} problems, "
                             f"layers {head['layers'][0]}-{head['layers'][-1]}", band.mean(axis=0), stored["ridge_mean"]))


def shared_head(lines: list[str]) -> None:
    model = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"
    if not (FEATURES / f"{safe_model_id(model)}.npz").exists():
        lines.append("shared probe: DeepSeek features missing")
        return
    stored = np.load(ARTIFACTS / "layer-probe" / "artifacts" / "shared_probe.npz")["mean"]
    spec = json.loads((ARTIFACTS / "layer-probe" / "artifacts" / "spec.json").read_text())["heads"]["*"]
    values, index = load(model, spec["pooling"])
    rows = [json.loads(line) for line in (ROOT / "data" / "labels.jsonl").open()]
    hidden = values[spec["layer"]][[index[r["problem_id"]] for r in rows]].mean(axis=0)
    lines.append(compare(f"layer-probe shared head ({EXTRACTOR[model]}), layer {spec['layer']}, {len(rows)} rows",
                         hidden, stored[: hidden.shape[0]]))


def main() -> None:
    lines: list[str] = []
    self_heads(lines)
    shared_head(lines)
    (HERE / "feature_check.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
