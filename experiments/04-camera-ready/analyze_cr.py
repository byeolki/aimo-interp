#!/usr/bin/env python3
"""Camera-ready analyses requested in review, on re-extracted features (runs/features-mps).

1. Cross-model control for solve rate: predict model m's sampled solve rate from model s's
   prompt states for every (m, s) pair, and test whether m's own states predict the part of
   m's solve rate that the other two models' solve rates do not explain (residual).
2. Problem-level bootstrap intervals on the 28 mixed problems for the main Table 1 rows, and
   paired differences against the per-model majority.
3. A stronger black-box baseline: text features + model one-hot with the regularization tuned
   by inner problem-grouped CV, for both solve rate and robustness.

Expects runs/features-self and runs/features to point at runs/features-mps (the stores in
analyze.py read those directories). Writes experiments/04-camera-ready/analyze_cr.txt.
"""

import importlib.util
import io
import os
import sys
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SELF_LABELS = ROOT / "experiments" / "02-self-labels"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SELF_LABELS))

from analyze import MODELS, FeatureStore, folds, load_rows, majority_predictions, score  # noqa: E402
from analyze_v2 import band_features, run, solve_rate_rows, standardize  # noqa: E402

_spec = importlib.util.spec_from_file_location("layer_probe_analyze", ROOT / "experiments" / "01-layer-probe" / "analyze.py")
_layer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_layer)
text_features = _layer.text_features

OUTPUT = HERE / "analyze_cr.txt"
SEEDS = (0, 1, 2)
SOLVE_BAND, SOLVE_POOLING, SOLVE_ALPHA = (0.6, 0.8), "last", 10000.0
BLEND_BAND, BLEND_POOLING, BLEND_ALPHA = (0.5, 0.7), "mean", 10000.0
BOOTSTRAPS = 5000
TEXT_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
TEXT_CS = (0.001, 0.01, 0.1, 1.0, 10.0)


def problem_folds(problem_ids: np.ndarray, seed: int):
    frame = pd.DataFrame({"problem_id": problem_ids})
    return folds(frame, seed)


def oof_ridge(x: np.ndarray, y: np.ndarray, problem_ids: np.ndarray, alpha: float) -> np.ndarray:
    """Out-of-fold ridge predictions averaged over seeds."""
    predictions = np.zeros((len(SEEDS), len(y)))
    for k, seed in enumerate(SEEDS):
        for train, test in problem_folds(problem_ids, seed):
            z_tr, z_te = standardize(x[train], x[test])
            predictions[k, test] = Ridge(alpha=alpha).fit(z_tr, y[train]).predict(z_te)
    return predictions.mean(axis=0)


def oof_linear(x: np.ndarray, y: np.ndarray, problem_ids: np.ndarray) -> np.ndarray:
    predictions = np.zeros((len(SEEDS), len(y)))
    for k, seed in enumerate(SEEDS):
        for train, test in problem_folds(problem_ids, seed):
            predictions[k, test] = LinearRegression().fit(x[train], y[train]).predict(x[test])
    return predictions.mean(axis=0)


def cross_model(out: io.StringIO) -> None:
    solve = solve_rate_rows()
    wide = solve.pivot(index="problem_id", columns="model_id", values="base").dropna()
    problems = wide.index.to_numpy()
    stores = {m: FeatureStore(m, SOLVE_POOLING) for m in MODELS}
    states = {m: band_features(stores[m], problems, SOLVE_BAND) for m in MODELS}
    print(f"== 1. cross-model solve-rate control ({len(problems)} problems with all three solve rates; "
          f"ridge alpha {SOLVE_ALPHA:g}, {SOLVE_POOLING} token, depth {SOLVE_BAND})", file=out)
    print("rows: predicted model m; columns: whose prompt states; cell: out-of-fold Pearson r", file=out)
    matrix = pd.DataFrame(index=MODELS, columns=[*MODELS, "other two models' solve rates"], dtype=float)
    residual = pd.DataFrame(index=MODELS, columns=MODELS, dtype=float)
    for target in MODELS:
        y = wide[target].to_numpy()
        for source in MODELS:
            matrix.loc[target, source] = np.corrcoef(oof_ridge(states[source], y, problems, SOLVE_ALPHA), y)[0, 1]
        others = wide[[m for m in MODELS if m != target]].to_numpy()
        from_others = oof_linear(others, y, problems)
        matrix.loc[target, "other two models' solve rates"] = np.corrcoef(from_others, y)[0, 1]
        rest = y - from_others
        for source in MODELS:
            residual.loc[target, source] = np.corrcoef(oof_ridge(states[source], rest, problems, SOLVE_ALPHA), rest)[0, 1]
    print(matrix.round(3).to_string(), file=out)
    print("\nresidual test: r between predicted and actual (m's solve rate minus the out-of-fold prediction "
          "from the other two models' solve rates)", file=out)
    print(residual.round(3).to_string(), file=out)


def text_inputs(frame: pd.DataFrame) -> np.ndarray:
    onehot = np.stack([(frame["model_id"] == m).to_numpy(float) for m in MODELS], axis=1)
    return np.hstack([text_features(frame["problem"].reset_index(drop=True)), onehot])


def tuned_logistic_predictions(frame: pd.DataFrame, x: np.ndarray, seed: int) -> np.ndarray:
    """Logistic regression with C and class weighting chosen per outer fold by inner
    problem-grouped CV on class-balanced accuracy; unweighted small-C fits can fall back to
    the majority rule, so the baseline is at least as flexible as the per-model majority."""
    labels = frame["is_robust"].to_numpy()
    predictions = np.zeros(len(frame), dtype=bool)
    grid = [(c, w) for c in TEXT_CS for w in ("balanced", None)]
    for train, test in folds(frame, seed):
        inner = frame.iloc[train].reset_index(drop=True)
        best, best_score = grid[0], -1.0
        for c, weight in grid:
            hits = []
            for i_tr, i_te in folds(inner, seed + 100):
                z_tr, z_te = standardize(x[train][i_tr], x[train][i_te])
                clf = LogisticRegression(C=c, class_weight=weight, max_iter=5000).fit(z_tr, labels[train][i_tr])
                hits.append(balanced_accuracy_score(labels[train][i_te], clf.predict(z_te)))
            if np.mean(hits) > best_score:
                best, best_score = (c, weight), float(np.mean(hits))
        z_tr, z_te = standardize(x[train], x[test])
        clf = LogisticRegression(C=best[0], class_weight=best[1], max_iter=5000).fit(z_tr, labels[train])
        predictions[test] = clf.predict(z_te)
    return predictions


def nested_ridge(x: np.ndarray, y: np.ndarray, problem_ids: np.ndarray, alphas) -> np.ndarray:
    """Out-of-fold ridge predictions with alpha chosen inside each outer fold (no test-set selection)."""
    predictions = np.zeros((len(SEEDS), len(y)))
    for k, seed in enumerate(SEEDS):
        for train, test in problem_folds(problem_ids, seed):
            best_alpha, best_r = alphas[0], -np.inf
            for alpha in alphas:
                inner = oof_ridge(x[train], y[train], problem_ids[train], alpha)
                r = np.corrcoef(inner, y[train])[0, 1]
                if r > best_r:
                    best_alpha, best_r = alpha, r
            z_tr, z_te = standardize(x[train], x[test])
            predictions[k, test] = Ridge(alpha=best_alpha).fit(z_tr, y[train]).predict(z_te)
    return predictions.mean(axis=0)


def stronger_blackbox(out: io.StringIO, frame: pd.DataFrame) -> dict[str, list[np.ndarray]]:
    """Report tuned text-only baselines and return their robustness predictions per seed."""
    print("\n== 3. tuned black-box baseline (4 text features + model one-hot; regularization chosen by inner CV)", file=out)
    texts = pd.read_json(ROOT / "data" / "problems_small.jsonl", lines=True)[["problem_id", "problem"]]
    solve = solve_rate_rows().merge(texts, on="problem_id")
    x_solve = text_inputs(solve)
    y = solve["base"].to_numpy()
    ids = solve["problem_id"].to_numpy()
    for alpha in TEXT_ALPHAS:
        r = np.corrcoef(oof_ridge(x_solve, y, ids, alpha), y)[0, 1]
        print(f"solve rate, ridge alpha {alpha:g} (fixed, for reference): r = {r:.3f}", file=out)
    r_nested = np.corrcoef(nested_ridge(x_solve, y, ids, TEXT_ALPHAS), y)[0, 1]
    print(f"solve rate, alpha chosen by inner CV: r = {r_nested:.3f} (pooled over models, {len(y)} pairs)", file=out)
    x = text_inputs(frame)
    predictions = [tuned_logistic_predictions(frame, x, seed) for seed in SEEDS]
    scores = pd.DataFrame([score(frame, p) for p in predictions]).mean()
    print(f"robustness, tuned logistic: mixed {scores['acc_balanced']:.3f}, official {scores['acc_official']:.3f}", file=out)
    return {"text features, tuned (black-box)": predictions}


def ablation_blackbox_predictions(frame: pd.DataFrame, seed: int) -> np.ndarray:
    """Black-box arm of ablation_whitebox_last.py: per-model logistic (C 0.05, balanced) on the
    four text features, so it can be paired with the direct self probe row by row."""
    labels = frame["is_robust"].to_numpy()
    x = text_features(frame["problem"].reset_index(drop=True))
    predictions = np.zeros(len(frame), dtype=bool)
    for train, test in folds(frame, seed):
        for model in MODELS:
            tr = train[(frame.loc[train, "model_id"] == model).to_numpy()]
            te = test[(frame.loc[test, "model_id"] == model).to_numpy()]
            if len(te) == 0:
                continue
            if len(set(labels[tr])) < 2:
                predictions[te] = labels[tr][0]
                continue
            z_tr, z_te = standardize(x[tr], x[te])
            predictions[te] = LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000).fit(z_tr, labels[tr]).predict(z_te)
    return predictions


PAIRED = (("self probe, direct, last token, depth 0.6-0.8", "text features, ablation arm (black-box)"),
          ("self probe, direct, last token, depth 0.6-0.8", "text features, tuned (black-box)"))


def bootstrap(out: io.StringIO, frame: pd.DataFrame, methods: dict[str, list[np.ndarray]]) -> None:
    print(f"\n== 2. problem-level bootstrap on mixed problems ({BOOTSTRAPS} resamples of the 28 problems; "
          "accuracy averaged within problem, then across; predictions averaged over 3 fold seeds)", file=out)
    mixed = frame["mixed"].to_numpy()
    problems = frame.loc[mixed, "problem_id"].to_numpy()
    labels = frame.loc[mixed, "is_robust"].to_numpy()
    unique = np.unique(problems)
    per_problem = {}
    for name, predictions in methods.items():
        correct = np.mean([p[mixed] == labels for p in predictions], axis=0)
        per_problem[name] = pd.Series(correct).groupby(problems).mean().reindex(unique).to_numpy()
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(unique), size=(BOOTSTRAPS, len(unique)))
    reference = per_problem["per-model majority"]
    for name, values in per_problem.items():
        boot = values[draws].mean(axis=1)
        line = f"{name}: {values.mean():.3f} [{np.quantile(boot, 0.025):.3f}, {np.quantile(boot, 0.975):.3f}]"
        if name != "per-model majority":
            diff = (values - reference)[draws].mean(axis=1)
            line += (f"; minus majority {np.mean(values - reference):+.3f} "
                     f"[{np.quantile(diff, 0.025):+.3f}, {np.quantile(diff, 0.975):+.3f}]")
        print(line, file=out)
    for white, black in PAIRED:
        diff = per_problem[white] - per_problem[black]
        boot = diff[draws].mean(axis=1)
        print(f"paired: {white} minus {black}: {diff.mean():+.3f} "
              f"[{np.quantile(boot, 0.025):+.3f}, {np.quantile(boot, 0.975):+.3f}]", file=out)


def main() -> None:
    out = io.StringIO()
    frame = load_rows()
    solve = solve_rate_rows()
    print(f"models {MODELS}; labeled rows {len(frame)}, mixed rows {int(frame.mixed.sum())} over "
          f"{frame[frame.mixed].problem_id.nunique()} problems", file=out)
    cross_model(out)

    methods: dict[str, list[np.ndarray]] = {"per-model majority": [majority_predictions(frame, s) for s in SEEDS]}
    direct = [run(frame, solve, SOLVE_BAND, SOLVE_POOLING, SOLVE_ALPHA, s) for s in SEEDS]
    blend = [run(frame, solve, BLEND_BAND, BLEND_POOLING, BLEND_ALPHA, s) for s in SEEDS]
    methods["self probe, direct, last token, depth 0.6-0.8"] = [d["direct_band"] for d in direct]
    methods["self probe, two-step, last token, depth 0.6-0.8"] = [d["two_step"] for d in direct]
    methods["self probe, blend, submitted config (mean, 0.5-0.7)"] = [b["blend"] for b in blend]
    print("\n== rerun on these features (Table 1/3 configurations; mixed / official). Fold assignment differs from the original run (see README), so compare rows within this file only", file=out)
    for name, predictions in methods.items():
        scores = pd.DataFrame([score(frame, p) for p in predictions]).mean()
        print(f"{name}: {scores['acc_balanced']:.3f} / {scores['acc_official']:.3f}", file=out)
    print(f"solve-rate r, direct config: {np.mean([d['_base_corr'][0] for d in direct]):.3f}; "
          f"submitted config: {np.mean([b['_base_corr'][0] for b in blend]):.3f}", file=out)

    methods["text features, ablation arm (black-box)"] = [ablation_blackbox_predictions(frame, s) for s in SEEDS]
    methods.update(stronger_blackbox(out, frame))
    bootstrap(out, frame, methods)

    OUTPUT.write_text(out.getvalue(), encoding="utf-8")
    print(out.getvalue())


if __name__ == "__main__":
    main()
