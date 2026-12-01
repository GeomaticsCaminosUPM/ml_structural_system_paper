"""Two more ways to flag likely errors from the probabilities of the five models. (Extra analysis, not in the paper.)

Same scoring as disagreement_check.py (section 5.3): a building is an error when the majority vote of the
paper's five models is wrong. For each rule, the share of buildings flagged, the error rate among the flagged
buildings and among the rest, the share of all errors found, and the lift (errors found per flagged building
relative to checking buildings at random). The probabilities are the five models' own (not corrected).

    uncertain      every model is uncertain between at least two classes: the second most probable class of
                   each of the five models has probability >= t. The score is the smallest of the five.
    spread         the probability distributions of the models differ too much: the mean over the ten model
                   pairs of the total variation distance (half the L1 distance) is >= t. Applied to every
                   building and to the buildings where all five models predict the same class.

    uncertain 2    at least two of the five models are uncertain in that sense (second class >= t)
    spread 2       at least two of the five models have a distribution that differs from the mean distribution
                   of the five by a total variation distance >= t
    one differs / two differ   at least one / at least two models predict another class than the majority vote
                   (the rules of disagreement_check.py, here for comparison)

The ROC AUC of each score as an error detector does not depend on t. Output: results/uncertainty_flags.json.
"""
from __future__ import annotations

import itertools
import json

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

import probability_experiments as pe
from probability_experiments import EXP, RESULTS, load
from results_analysis import MODELS, load_sample_df

SETTINGS = pe.CITY + pe.TRANSFER
THRESHOLDS = (0.1, 0.2, 0.3)


def probs(exp: str):
    base, k, _, _, (xt, yt) = load(exp)
    out = []
    for m in pe.PIPELINE_MODELS:
        p = joblib.load(base / "trained_models" / m / f"model_final_{m}.pkl").predict_proba(xt)
        out.append(np.pad(p, ((0, 0), (0, k - p.shape[1]))) if p.shape[1] < k else p)
    return np.stack(out), yt


def rule(flag: np.ndarray, err: np.ndarray) -> dict:
    found = float(err[flag].sum() / err.sum()) if err.any() else None
    return {"flagged": float(flag.mean()),
            "error_flagged": float(err[flag].mean()) if flag.any() else None,
            "error_rest": float(err[~flag].mean()) if (~flag).any() else None,
            "errors_found": found,
            "lift": found / flag.mean() if found is not None and flag.any() else None}


def evaluate(exp: str) -> dict:
    p, yt = probs(exp)                                        # p: models x buildings x classes
    df = load_sample_df(exp)
    assert len(df) == p.shape[1] and (df["y_true"].to_numpy() == yt).all()
    preds = np.stack([df[f"pred_{m}"].to_numpy() for m in MODELS], axis=1)
    vote = np.array([np.bincount(r).argmax() for r in preds])
    err = vote != yt
    unanimous = (preds == preds[:, :1]).all(1)
    second = np.sort(p, axis=2)[:, :, -2]                     # second highest probability of each model
    uncertain = second.min(0)
    spread = np.mean([0.5 * np.abs(p[i] - p[j]).sum(1) for i, j in itertools.combinations(range(len(p)), 2)], axis=0)
    auc = lambda s, m=slice(None): float(roc_auc_score(err[m], s[m])) if 0 < err[m].sum() < err[m].size else None
    n_differ = (preds != vote[:, None]).sum(1)
    n_uncertain = lambda tt: (second >= tt).sum(0)
    to_mean = 0.5 * np.abs(p - p.mean(0, keepdims=True)).sum(2)   # models x buildings
    out = {"n": int(len(yt)), "error_rate": float(err.mean()), "share_unanimous": float(unanimous.mean()),
           "error_rate_unanimous": float(err[unanimous].mean()) if unanimous.any() else None,
           "auc": {"uncertain": auc(uncertain), "spread": auc(spread), "spread_unanimous_only": auc(spread, unanimous)},
           "rules": {}}
    out["rules"]["one model differs"] = rule(n_differ >= 1, err)
    out["rules"]["two models differ"] = rule(n_differ >= 2, err)
    for t in THRESHOLDS:
        out["rules"][f"uncertain 2>={t}"] = rule(n_uncertain(t) >= 2, err)
        out["rules"][f"spread 2>={t}"] = rule((to_mean >= t).sum(0) >= 2, err)
        out["rules"][f"uncertain>={t}"] = rule(uncertain >= t, err)
        out["rules"][f"spread>={t}"] = rule(spread >= t, err)
        out["rules"][f"spread>={t}, unanimous"] = rule((spread >= t) & unanimous, err)
    return out


def main() -> None:
    results = {}
    for exp in SETTINGS:
        results[exp] = r = evaluate(exp)
        print(f"{exp}  n={r['n']}  error rate {r['error_rate']:.2f}  unanimous {r['share_unanimous']:.2f} "
              f"(error rate {r['error_rate_unanimous']:.2f})  AUC uncertain {r['auc']['uncertain']:.2f}  "
              f"spread {r['auc']['spread']:.2f}  spread on unanimous {r['auc']['spread_unanimous_only']}")
        for name, v in r["rules"].items():
            f = lambda x, fmt: "  -" if x is None else format(x, fmt)
            print(f"    {name:26s} flagged {100 * v['flagged']:5.1f}%  error flagged {f(v['error_flagged'], '.2f')}  "
                  f"rest {f(v['error_rest'], '.2f')}  errors found {f(v['errors_found'], '.2f')}  lift {f(v['lift'], '.1f')}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "uncertainty_flags.json").write_text(json.dumps(results, indent=2))
    print("written", RESULTS / "uncertainty_flags.json")


if __name__ == "__main__":
    main()
