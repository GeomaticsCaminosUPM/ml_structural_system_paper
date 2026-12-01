"""Prior (label) shift correction of the class probabilities. (Extra analysis, not in the paper.)

Starting point: the four probability-only models of probability_experiments.py with the out-of-fold
correction (their probabilities are calibrated for the class shares of the training and validation sets).
Then the class shares are changed with p(c|x) * target(c) / source(c), renormalized, for target shares from:

    none            no change
    match train     the weights are found so that the mean predicted probability over the test buildings
                    equals the training shares (forces the city's predicted distribution to the training one)
    EM              Saerens et al. 2002: the target shares are estimated from the unlabeled test predictions
                    by expectation-maximization, no labels of the target are used
    50 / 300 labeled  the shares of 50 or 300 random labeled test buildings (median of 30 draws)
    oracle          the true shares of the test set: the upper bound of any share correction

Scores are the Brier, the Brier skill and the macro F1 of the most probable class (not the paper's tuned decision rule). Brier skill is in % against the training class shares (probability_experiments.py), median over
the four models and for the average of the four. Output: results/label_shift_experiments.json plus a printout.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

import probability_experiments as pe
from probability_experiments import EXP, RESULTS, brier, correction, full, load, prob_models, shift


def match_marginal(p: np.ndarray, target: np.ndarray, iters: int = 200) -> np.ndarray:
    """Rescale the classes until the mean probability equals the target shares."""
    w = np.ones(p.shape[1])
    for _ in range(iters):
        q = p * w
        q /= q.sum(1, keepdims=True)
        w *= target / np.maximum(q.mean(0), 1e-9)
    q = p * w
    return q / q.sum(1, keepdims=True)


def em(p: np.ndarray, source: np.ndarray, iters: int = 200) -> np.ndarray:
    t = source.copy()
    for _ in range(iters):
        t = shift(p, source, t).mean(0)
        t = np.maximum(t, 1e-9)
    return shift(p, source, t)


def evaluate(exp: str) -> dict:
    base, k, (xtr, ytr, groups), (xv, yv), (xt, yt) = load(exp)
    share = lambda y: np.bincount(y, minlength=k) / len(y)
    prior = share(ytr)
    b0 = float(((prior - np.eye(k)[yt]) ** 2).sum(1).mean())
    skill = lambda p: 100 * (1 - brier(p, yt) / b0)
    src = share(np.concatenate([ytr, yv]))
    folds = list(GroupKFold(n_splits=5).split(xtr, ytr, groups))
    probs = []
    for name, make in prob_models().items():
        model = make().fit(xtr, ytr)
        pv, pt = full(model, xv, k), full(model, xt, k)
        oof = np.zeros((len(ytr), k))
        for a, b in folds:
            oof[b] = full(make().fit(xtr.iloc[a], ytr[a]), xtr.iloc[b], k)
        probs.append(correction(np.vstack([oof, pv]), np.concatenate([ytr, yv]), pt))
    sets = {f"model{i}": p for i, p in enumerate(probs)}
    sets["ensemble"] = np.mean(probs, axis=0)

    f1 = lambda q: float(f1_score(yt, q.argmax(1), average="macro", labels=np.unique(yt), zero_division=0))
    score = lambda q: (brier(q, yt), skill(q), f1(q))

    def variants(p: np.ndarray) -> dict:
        out = {"none": score(p), "match train": score(match_marginal(p, src)), "EM": score(em(p, src)),
               "oracle": score(shift(p, src, share(yt)))}
        for n in pe.SAMPLE_SIZES:
            vals = []
            for _ in range(pe.DRAWS):
                idx = pe.rng.choice(len(yt), size=min(n, len(yt)), replace=False)
                est = (np.bincount(yt[idx], minlength=k) + 1) / (len(idx) + k)
                vals.append(score(shift(p, src, est)))
            out[f"{n} labeled"] = tuple(float(np.median([v[i] for v in vals])) for i in range(3))
        return out

    per = {name: variants(p) for name, p in sets.items()}
    keys = list(per["ensemble"])
    models = {key: [float(np.median([per[f"model{i}"][key][j] for i in range(len(probs))])) for j in range(3)] for key in keys}
    majority = np.full(len(yt), int(np.argmax(np.bincount(ytr, minlength=k))))
    base_f1 = float(f1_score(yt, majority, average="macro", labels=np.unique(yt), zero_division=0))
    return {"train_shares": src.tolist(), "test_shares": share(yt).tolist(), "baseline_brier": b0,
            "baseline_macro_f1": base_f1, "metrics": "[Brier, Brier skill %, macro F1 of the argmax]",
            "four_models_median": models, "ensemble": per["ensemble"]}


def main() -> None:
    results = {}
    cols = ["none", "match train", "EM", "50 labeled", "300 labeled", "oracle"]
    for exp, _ in [(e, False) for e in pe.CITY] + [(e, True) for e in pe.TRANSFER]:
        results[exp] = evaluate(exp)
        r = results[exp]
        print(f"{exp}  train shares {np.round(r['train_shares'], 2)}  test shares {np.round(r['test_shares'], 2)}", flush=True)
        for family in ("four_models_median", "ensemble"):
            print(f"   {family:19s} " + "  ".join(f"{c}: {r[family][c][1]:+.0f}" for c in cols))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "label_shift_experiments.json").write_text(json.dumps(results, indent=2))
    print("written", RESULTS / "label_shift_experiments.json")


if __name__ == "__main__":
    main()
