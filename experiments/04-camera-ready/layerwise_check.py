#!/usr/bin/env python3
"""Check extract_layerwise.py against the stock forward pass (aimo_interp.features) on CPU.

Uses Qwen/Qwen3-0.6B (same decoder architecture as DeepSeek-R1-0528-Qwen3-8B; Qwen2-style
layers as Skywork) on the first 5 problems, float32. Writes layerwise_check.txt.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import extract_layerwise as layerwise  # noqa: E402
from aimo_interp.features import LoadedModel, extract_hidden_states  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B"
N_PROBLEMS = 5


def main() -> None:
    problem_ids, problems = layerwise.all_problems()
    subset = (problem_ids[:N_PROBLEMS], problems[:N_PROBLEMS])
    layerwise.all_problems = lambda: subset
    layerwise.OUTPUT_DIR = Path(tempfile.mkdtemp())
    sys.argv = ["layerwise", MODEL]
    layerwise.main()
    ours = np.load(layerwise.OUTPUT_DIR / "Qwen_Qwen3-0.6B.npz")

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    reference = extract_hidden_states(LoadedModel(MODEL, tokenizer, model), subset[1], batch_size=1)
    lines = [f"{MODEL}, {N_PROBLEMS} problems, CPU float32; layerwise output stored as float16"]
    for pooling in ("last", "mean"):
        x, y = ours[pooling].astype(np.float32), reference[pooling]
        relative = [float(np.abs(x[l] - y[l]).max() / np.abs(y[l]).max()) for l in range(len(y))]
        lines.append(f"{pooling}: shapes {x.shape} vs {y.shape}; max relative error over layers {max(relative):.2e}")
    (HERE / "layerwise_check.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
