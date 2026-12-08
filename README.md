# AIMO Interpretability Challenge: Small Models track

Entry and technical report for the [NeurIPS 2026 AIMO Interpretability Challenge](https://aimo-interp.github.io/)
([Codabench](https://www.codabench.org/competitions/16180/)). The task is to predict, per
problem-model pair, whether the model solves the problem robustly or relies on a spurious pattern.

Report (camera-ready, NeurIPS 2026 AIMO Interpretability Challenge workshop):
[`report/report_camera_ready.pdf`](report/report_camera_ready.pdf), *Prompt Probes Read Solve Rate, Not
Robustness: Negative Results from the AIMO Interpretability Challenge*. Source: `report/main.tex`.
The git tag `neurips2026-camera-ready` marks the code and data version the camera-ready cites; the
OpenReview supplementary archive is an older anonymized snapshot (2026-10-31). Older PDFs in
`report/` (`report.pdf`, `report_neurips.pdf`, `report_v1_5page.pdf`) are superseded drafts.

## Results in one table

Cross-validated numbers use the 102 leakage-free problems: AIME 2024-2026 are excluded per the
organizers' leakage advice of 2026-10-09 (list in `data/excluded_problems.txt`). The blend's earlier
0.63 on mixed problems over the full 150-problem pool does not survive this exclusion.

| Method | Our labels, mixed problems (73 rows) | Official training rows | Codabench val (14) |
|---|---|---|---|
| per-model majority / always-true | 0.55 | 0.68 (17/25 rows of the three labeled models; 24/34 = 0.71 over all four) | 0.50 |
| shared prompt probe (`submissions/layer-probe`) | 0.58 | CV up to 0.78 (class-balanced) | 0.643 |
| self-probe blend v1 (`submissions/self-probe`, nominated; trained on all 150 problems) | 0.47-0.54 | trained on these rows | 0.643 |
| self-probe blend v2 (`submissions/self-probe-v2`, nominated; leakage-free) | 0.47-0.54 | trained on these rows | 0.571 |
| black-box ablation (`submissions/self-probe-blackbox`, text features instead of hidden state) | see report Table 3 | trained on these rows | 0.500 |
| test-time counterfactual (`submissions/counterfactual`) | 0.67-0.69 (held-out halves) | 0.38 (class-balanced 0.48) | 0.50 |

Prompt hidden states predict a model's solve rate (r = 0.70-0.74 pooled over models, 0.65-0.74 per
model), but the other two models' solve rates predict it at least as well (r = 0.72-0.85), so most of
that signal is shared problem difficulty. On our 8k-budget, rule-based labels they do not measurably
predict robustness (report Section 5).

Which script makes which part of the report (the report's Appendix A has the full source table):

| Report | Script | Output |
|---|---|---|
| Figure 1 | `experiments/01-layer-probe/analyze.py` | `experiments/01-layer-probe/cv.csv` |
| Table 1 | `experiments/02-self-labels/analyze.py`, `analyze_v2.py` | `experiments/02-self-labels/noleak/` |
| Tables 2 and 4, residual test | `experiments/04-camera-ready/analyze_cr.py` | `experiments/04-camera-ready/analyze_cr.txt` |
| Table 3 | `experiments/02-self-labels/ablation_whitebox_last.py`, `ablation_whitebox.py` | `experiments/02-self-labels/noleak/ablation_whitebox*.csv` |
| Table 5 | `experiments/02-self-labels/counterfactual_rule.py`, `experiments/03-counterfactual/score.py` | `counterfactual_rule_noleak.txt`, `03-counterfactual/RESULTS.md` |
| Figure 2 | `experiments/02-self-labels/calibration.py` | `experiments/02-self-labels/noleak/calibration.txt` |
| Section 4 label diagnostics, Appendix label reliability | `experiments/04-camera-ready/label_diagnostics.py` | `label_diagnostics.txt` |
| r = 0.56, leave-one-problem-out regression | `experiments/04-camera-ready/solve_rate_baselines.py` | `solve_rate_baselines.txt` |

The PDF is built from `report/main.tex` with `pdflatex` and the NeurIPS 2026 style file
(`report/neurips_2026.sty`, figures `report/fig1.pdf`, `report/fig2.pdf`).

Details and caveats: `experiments/01-layer-probe`, `02-self-labels`, `03-counterfactual` (each has a
`RESULTS.md`). Every upload is logged in `docs/submissions.md`.

## Layout

```
submissions/<name>/   one directory per submitted method (solution.py at root)
src/aimo_interp/      shared code: features, probes, blend heads, sampling, perturbations
experiments/<id>/     scripts, configs and RESULTS.md per experiment
data/                 problem pool, self-generated labels, raw sampled answers
report/               camera-ready report: main.tex (NeurIPS 2026 style) -> report_camera_ready.pdf; older HTML drafts kept for history
scripts/              build.py (deterministic ZIP), score_local.sh, label/problem fetchers
third_party/          getting-started kit, pinned as a git submodule
```

## Reproduce

```bash
git clone --recursive https://github.com/byeolki/aimo-interp && cd aimo-interp
uv sync                                    # pinned to the evaluation image versions

# Nominated submissions from the committed artifacts (v1 and the leakage-free v2)
uv run scripts/build.py self-probe         # -> dist/self-probe-small.zip (sha256 114d4b2a6539...)
uv run scripts/build.py self-probe-v2      # -> dist/self-probe-v2-small.zip

# Rebuild the artifacts (GPU): hidden states, then the blend heads
uv run scripts/pin_labels.py                # official labels at the pinned revision used in the report
                                           # data/labels.jsonl sha256 a2ff9775217de0302a9a45222a565441194dce92b5a51c836b0c5f088214ee6a
uv run experiments/01-layer-probe/extract.py
uv run experiments/01-layer-probe/extract.py --problems data/problems_small.jsonl --output-dir runs/features-self
uv run experiments/02-self-labels/export_blend.py

# Regenerate the self labels (GPU, vLLM in a separate venv)
bash experiments/02-self-labels/setup_vllm.sh
bash experiments/02-self-labels/run_models.sh Qwen/Qwen3.5-4B deepseek-ai/DeepSeek-R1-0528-Qwen3-8B Skywork/Skywork-OR1-Math-7B
uv run experiments/02-self-labels/build_labels.py

# Offline check with the official ingestion code
scripts/score_local.sh dist/self-probe-small.zip
```

Notes: reasoning is capped at 8k tokens with a forced answer on truncation; Skywork-OR1-Math-7B
needs a bf16 KV cache in vLLM (fp8 KV makes it loop on single tokens). Total rented compute for
all experiments was about USD 10.

## Environments

Tables 1, 3 and 4 and Figures 1-2 of the report were computed in October 2026 on rented x86 GPU hosts
(Python 3.11, torch 2.12.1+cu130, scikit-learn 1.8.0, numpy unpinned at the time). The
camera-ready analyses in `experiments/04-camera-ready/` were run on an Apple M4 Pro (arm64,
Python 3.12, numpy 2.5.5, versions in `uv.lock`) with re-extracted features. On that machine the
problem-grouped folds come out differently (the text-only arm, which uses no hidden states,
moves from 0.45 to 0.51 on mixed problems), so rerun numbers are reported separately and are not
meant to match the original tables cell by cell. Table 2 and the bootstrap paragraph come from the
camera-ready rerun. See `experiments/04-camera-ready/README.md`.

## Evaluation runtime

Offline, one RTX PRO 6000 (96 GB), 3600 s for the whole prediction run; from 2026-10-16 the
organizers scored submissions per problem (`docs/submissions.md`). Only the standard
library and the packages pinned in `pyproject.toml` exist at evaluation time.

## License

Code is released under the MIT License (`LICENSE`). Problem statements in `data/` come from public
competition datasets on Hugging Face (AI-MO, MathArena) and remain under their original terms;
the self-generated labels and sampled answers are released under the same MIT terms.
