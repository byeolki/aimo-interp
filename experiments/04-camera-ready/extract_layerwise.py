#!/usr/bin/env python3
"""Layer-by-layer prompt hidden-state extraction for machines without room for the full model.

Loading a 7-8B checkpoint whole on a 24 GB Mac swaps heavily, so this script keeps only one
decoder layer in memory: it runs every problem through layer i, stores the hidden states, then
replaces the layer with layer i + 1. Problems go through one at a time (no padding), the same
as experiments/04-camera-ready/extract_mps.py with batch size 1. Output layout matches
aimo_interp.features.extract_hidden_states: index 0 is the embedding output, the last index is
the final-norm output (transformers ties hidden_states[-1] to last_hidden_state).

Uses MPS in bf16 when available, otherwise CPU in float32 (bf16 weights upcast exactly).
Writes runs/features-mps/<model>.npz unless it already exists.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from aimo_interp.features import MAX_PROMPT_TOKENS, format_problem  # noqa: E402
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


class WeightReader:
    """Open every shard once so tensors stay readable even if the cache is pruned meanwhile."""

    def __init__(self, directory: Path):
        index_file = directory / "model.safetensors.index.json"
        if index_file.exists():
            index = json.loads(index_file.read_text())["weight_map"]
        else:
            with safe_open(directory / "model.safetensors", framework="pt") as single:
                index = {name: "model.safetensors" for name in single.keys()}
        self.location = index
        self.handles = {name: safe_open(directory / name, framework="pt") for name in set(index.values())}

    def get(self, name: str) -> torch.Tensor:
        return self.handles[self.location[name]].get_tensor(name)


def materialize(module: torch.nn.Module, prefix: str, weights: WeightReader, device, dtype) -> None:
    module.to_empty(device=device)
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            parameter.copy_(weights.get(f"{prefix}{name}").to(device=device, dtype=dtype))


def pooled(hidden: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    values = hidden[0].float()
    return values[-1].cpu().numpy(), values.mean(dim=0).cpu().numpy()


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_id")
    args = parser.parse_args()

    output = OUTPUT_DIR / f"{safe_model_id(args.model_id)}.npz"
    if output.exists():
        print(f"skip {args.model_id}: {output} exists")
        return
    use_mps = torch.backends.mps.is_available()
    device = torch.device("mps" if use_mps else "cpu")
    dtype = torch.bfloat16 if use_mps else torch.float32
    torch.set_num_threads(10)

    directory = Path(snapshot_download(args.model_id, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"]))
    weights = WeightReader(directory)
    tokenizer = AutoTokenizer.from_pretrained(directory)
    config = AutoConfig.from_pretrained(directory)
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    inner = model.model
    rotary = type(inner.rotary_emb)(config=config, device=device)

    problem_ids, problems = all_problems()
    encoded = [
        tokenizer(format_problem(tokenizer, p), return_tensors="pt", truncation=True,
                  max_length=MAX_PROMPT_TOKENS, add_special_tokens=False)["input_ids"]
        for p in problems
    ]
    started = time.time()
    n_layers = config.num_hidden_layers
    last = np.zeros((n_layers + 1, len(problems), config.hidden_size), dtype=np.float32)
    mean = np.zeros_like(last)

    materialize(inner.embed_tokens, "model.embed_tokens.", weights, device, dtype)
    states = [inner.embed_tokens(ids.to(device)).cpu() for ids in encoded]
    inner.embed_tokens.to("meta")
    for k, state in enumerate(states):
        last[0, k], mean[0, k] = pooled(state)

    extras = []
    for state in states:
        length = state.shape[1]
        position_ids = torch.arange(length, device=device).unsqueeze(0)
        probe = state.to(device)
        mask = create_causal_mask(config=config, inputs_embeds=probe, attention_mask=torch.ones(1, length, device=device, dtype=torch.long),
                                  past_key_values=None, position_ids=position_ids)
        extras.append((position_ids, mask))

    materialize(inner.norm, "model.norm.", weights, device, dtype)
    for i in range(n_layers):
        layer = inner.layers[i]
        materialize(layer, f"model.layers.{i}.", weights, device, dtype)
        for k in range(len(states)):
            position_ids, mask = extras[k]
            hidden = states[k].to(device)
            embeddings = rotary(hidden, position_ids)
            hidden = layer(hidden, attention_mask=mask, position_ids=position_ids, position_embeddings=embeddings)
            states[k] = hidden.cpu()
            recorded = inner.norm(hidden) if i == n_layers - 1 else hidden
            last[i + 1, k], mean[i + 1, k] = pooled(recorded)
        layer.to("meta")
        print(f"layer {i + 1}/{n_layers} done at {time.time() - started:.0f}s", flush=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(output, problem_ids=np.array(problem_ids), last=last.astype(np.float16), mean=mean.astype(np.float16))
    print(f"{args.model_id}: {last.shape} on {device} in {time.time() - started:.0f}s -> {output}")


if __name__ == "__main__":
    main()
