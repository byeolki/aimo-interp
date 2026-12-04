#!/usr/bin/env python3
"""Stock full-model extraction on Apple silicon (MPS, bf16); used for Qwen3.5-4B in the camera-ready.

The original features (runs/features*, GPU, bf16) were not kept. This script reuses the
submission's prompt formatting and pooling (aimo_interp.features) and only swaps the device,
so values can differ from the GPU features by bf16 rounding. Analyses that compare against
the original numbers recompute every arm on these features.

Writes runs/features-mps/<model>.npz with all layers, last token and mean pool, for every
problem in data/problems_small.jsonl and data/labels.jsonl.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from aimo_interp.features import LoadedModel, extract_hidden_states  # noqa: E402
from aimo_interp.models import safe_model_id  # noqa: E402

OUTPUT_DIR = ROOT / "runs" / "features-mps"
SOURCES = (ROOT / "data" / "problems_small.jsonl", ROOT / "data" / "labels.jsonl")


def all_problems() -> tuple[list[str], list[str]]:
    by_id: dict[str, str] = {}
    for path in SOURCES:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    by_id.setdefault(row["problem_id"], row["problem"])
    problem_ids = sorted(by_id)
    return problem_ids, [by_id[p] for p in problem_ids]


def load_on_mps(model_id: str) -> LoadedModel:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # Left padding keeps the final prompt token at index -1, as in the submission.
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to("mps")
    model.eval()
    return LoadedModel(model_id=model_id, tokenizer=tokenizer, model=model)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_id")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    problem_ids, problems = all_problems()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / f"{safe_model_id(args.model_id)}.npz"
    started = time.time()
    loaded = load_on_mps(args.model_id)
    pooled = extract_hidden_states(loaded, problems, batch_size=args.batch_size)
    np.savez(output, problem_ids=np.array(problem_ids), **{k: v.astype(np.float16) for k, v in pooled.items()})
    print(f"{args.model_id}: {pooled['last'].shape} in {time.time() - started:.0f}s -> {output}")


if __name__ == "__main__":
    main()
