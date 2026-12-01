"""Does recalibrating the paper's probabilities with a few labeled buildings of the target area help? (Extra analysis, not in the paper.)

The probabilities are the mean of the paper's five models (no new models). The recalibration is a multinomial
logistic regression on the log of those probabilities (as in probability_experiments.py), fitted on
    source val    the validation set of the training data (what the paper's pipeline would have)
    n local       n labeled buildings drawn from the target test set (n = 50, 100, 300, 30 random draws),
                  then scored on the remaining test buildings
Scores are the Brier skill in % against two baselines: the training class shares, and the class shares of the
same n local buildings (what one would use without any model). Median over the draws.

Output: results/local_calibration_experiments.json plus a printout.
"""
from __future__ import annotations

import json
import warnings

import joblib
import numpy as np

import probability_experiments as pe
from probability_experiments import RESULTS, brier, correction, load

warnings.filterwarnings("ignore")
SIZES = (50, 100, 300)
DRAWS = 30


def evaluate(exp: str) -> dict:
    base, k, (xtr, ytr, _), (xv, yv), (xt, yt) = load(exp)
    pv, pt = [], []
    for m in pe.PIPELINE_MODELS:
        mod = joblib.load(base / "trained_models" / m / f"model_final_{m}.pkl")
        a, b = mod.predict_proba(xv), mod.predict_proba(xt)
        pv.append(np.pad(a, ((0, 0), (0, k - a.shape[1]))) if a.shape[1] < k else a)
        pt.append(np.pad(b, ((0, 0), (0, k - b.shape[1]))) if b.shape[1] < k else b)
    pv, pt = np.mean(pv, 0), np.mean(pt, 0)
    prior = np.bincount(ytr, minlength=k) / len(ytr)
    b0 = lambda y: float(((prior - np.eye(k)[y]) ** 2).sum(1).mean())
    out = {"baseline_brier": b0(yt), "raw": 100 * (1 - brier(pt, yt) / b0(yt)),
           "source val": 100 * (1 - brier(correction(pv, yv, pt), yt) / b0(yt))}
    rng = np.random.default_rng(0)
    for size in SIZES:
        n = min(size, len(yt) // 2)  # small test sets: at most half of them
        vs_train, vs_local = [], []
        for _ in range(DRAWS):
            idx = rng.choice(len(yt), size=n, replace=False)
            rest = np.setdiff1d(np.arange(len(yt)), idx)
            q = correction(pt[idx], yt[idx], pt[rest]) if len(np.unique(yt[idx])) > 1 else pt[rest]  # one class only: no correction possible
            local_share = (np.bincount(yt[idx], minlength=k) + 1) / (n + k)
            b_loc = float(((local_share - np.eye(k)[yt[rest]]) ** 2).sum(1).mean())
            b_q = brier(q, yt[rest])
            vs_train.append(100 * (1 - b_q / b0(yt[rest])))
            vs_local.append(100 * (1 - b_q / b_loc))
        out[f"{size} local vs training shares"] = float(np.median(vs_train))
        out[f"{size} local vs local shares"] = float(np.median(vs_local))
    return out


def main() -> None:
    results = {}
    for exp in pe.CITY + pe.TRANSFER:
        results[exp] = r = evaluate(exp)
        print(f"{exp}  (baseline Brier {r['baseline_brier']:.3f})")
        print("   vs training shares: raw {raw:+.0f}  source val {sv:+.0f}  ".format(raw=r["raw"], sv=r["source val"])
              + "  ".join(f"{n} local {r[f'{n} local vs training shares']:+.0f}" for n in SIZES))
        print("   vs local shares   : " + " " * 27 + "  ".join(f"{n} local {r[f'{n} local vs local shares']:+.0f}" for n in SIZES), flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "local_calibration_experiments.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
