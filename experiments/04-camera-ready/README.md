# 04 Camera-ready analyses (2026-12-04)

Analyses requested in review, added for the camera-ready report. Everything here runs on a Mac
(no GPU) except feature extraction, which needs the checkpoints.

| File | What it does | Output |
|---|---|---|
| `../../scripts/pin_labels.py` | labels at the pinned dataset revisions (171 rows: 34 official, 137 augmented) | `data/labels.jsonl` |
| `label_diagnostics.py` | truncation, never-solved share, split-half label reliability, fp8 check, augmented-vs-validation overlap | `label_diagnostics.txt` |
| `solve_rate_baselines.py` | four-sample agreement r = 0.56, leave-one-problem-out regression on other models' solve rates | `solve_rate_baselines.txt` |
| `extract_full_forward.py` | stock forward pass on MPS bf16 (used for Qwen3.5-4B) | `runs/features-mps/` |
| `extract_layerwise.py` (`extract_mps.py` is a shim to it) | same hidden states one decoder layer at a time; Skywork and DeepSeek on CPU float32 | `runs/features-mps/` |
| `layerwise_check.py` | layerwise vs stock forward on Qwen3-0.6B | `layerwise_check.txt` |
| `feature_check.py` | re-extracted features vs the training means stored in the submitted heads (original GPU features) | `feature_check.txt` |
| `extra_checks.txt` | model-mean-only solve-rate predictor (r = 0.19) and solve-rate split-half reliability, computed from `data/generations` | (text file) |
| `analyze_cr.py` | cross-model solve-rate matrix and residual test, problem-level bootstrap, tuned black-box baseline, paired white- vs black-box | `analyze_cr.txt` |
| `mps_rerun/` | `analyze.py`, `analyze_v2.py`, ablations rerun on the re-extracted features (also without never-solved rows) | text and csv files |

Run order (from the repo root; hidden-state features are not released, so steps 2-3 need the
three checkpoints, about 40 GB of downloads and roughly an hour on an M4 Pro):

```bash
uv run scripts/pin_labels.py                                   # 1. labels
uv run experiments/04-camera-ready/label_diagnostics.py         #    no features needed
uv run experiments/04-camera-ready/solve_rate_baselines.py      #    no features needed
uv run experiments/04-camera-ready/extract_full_forward.py Qwen/Qwen3.5-4B          # 2. features
uv run experiments/04-camera-ready/extract_layerwise.py Skywork/Skywork-OR1-Math-7B
uv run experiments/04-camera-ready/extract_layerwise.py deepseek-ai/DeepSeek-R1-0528-Qwen3-8B
uv run experiments/04-camera-ready/feature_check.py
# 3. link features only if runs/features-self and runs/features do not exist yet
ln -s features-mps runs/features-self; ln -s features-mps runs/features
uv run experiments/04-camera-ready/analyze_cr.py
```

Set `JOBLIB_MULTIPROCESSING=0` if the sandbox forbids process pools. The folds differ from the
October GPU runs (see the main README), so compare rows within these files only; the report keeps
the October numbers in Tables 1, 3 and 4.
