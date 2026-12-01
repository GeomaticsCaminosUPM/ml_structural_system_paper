"""How good are the per-building class probabilities, and can they be improved? (Extra analysis, not in the paper.)

The paper's models are tuned for macro F1 (class weights, resampling, per-class decision divisors), which
distorts their probabilities. For every city experiment and every transfer experiment this script scores
the probabilities on the test buildings with the Brier skill score, 1 - Brier / Brier of the baseline, where
the baseline gives every building the class shares of the training set (positive: better than the shares).

Variants, each the median over the models of its family:

    pipeline raw          the paper's five models, probabilities as they come
    pipeline + val        the same after a logistic correction fitted on the validation set
    pipeline + val + n    and with the class shares of the target estimated from n labeled target buildings
    prob raw              four probability-only models trained without class weights or resampling
    prob + val            ... corrected on the validation set
    prob + OOF            ... corrected on out-of-fold predictions of the training set plus the validation set
                          (thousands of buildings instead of the few hundred of the validation set)
    prob + OOF + n        ... and with the target class shares estimated from n labeled target buildings
    ensemble              the average of the corrected probabilities of the four probability-only models

The correction is a multinomial logistic regression on the log of the model's probabilities. The share
correction multiplies each class by (target share / source share) and renormalizes. n labeled buildings are
drawn from the test set (30 random draws), so those scores are slightly optimistic.

Output: results/probability_experiments.json plus a printout.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
RESULTS = ROOT / "results"
PIPELINE_MODELS = ["CatBoost", "HistGradientBoosting", "LogisticRegression", "RandomForest", "XGBoost"]
CITY = ["guatemala", "san_jose", "santo_domingo"]
TRANSFER = ["loo_guatemala", "loo_san_jose", "loo_santo_domingo", "zona1_to_zona10",
            "mata_redonda_to_san_jose_sample", "ensanche_quisquella_to_santo_domingo_center"]
SAMPLE_SIZES = (50, 300)
DRAWS = 30
rng = np.random.default_rng(0)


def prob_models() -> dict:
    return {
        "logistic": lambda: LogisticRegression(C=1.0, max_iter=3000),
        "hist_gb": lambda: HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300, random_state=0),
        "xgboost": lambda: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                         colsample_bytree=0.8, tree_method="hist", n_jobs=2, random_state=0),
        "random_forest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=2, random_state=0),
    }


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(((p - np.eye(p.shape[1])[y]) ** 2).sum(1).mean())


def full(model, x: pd.DataFrame, k: int) -> np.ndarray:
    """Probabilities with one column per class, zero for classes the model never saw."""
    out = np.zeros((len(x), k))
    out[:, model.classes_.astype(int)] = model.predict_proba(x)
    return out


def correction(p_fit: np.ndarray, y_fit: np.ndarray, p_new: np.ndarray) -> np.ndarray:
    log = lambda p: np.log(np.clip(p, 1e-6, 1))
    lr = LogisticRegression(C=10, max_iter=3000).fit(log(p_fit), y_fit)
    out = np.zeros_like(p_new)
    out[:, lr.classes_] = lr.predict_proba(log(p_new))
    return out


def shift(p: np.ndarray, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    q = p * (target / np.maximum(source, 1e-9))
    return q / q.sum(1, keepdims=True)


def load(exp: str):
    base = EXP / exp
    le = joblib.load(base / "preprocessed_splits/label_encoder.pkl")
    meta = json.loads((base / "preprocessed_splits/preprocessing.json").read_text())
    k = len(le.classes_)

    def read(split):
        d = pd.read_csv(base / f"preprocessed_splits/{split}_preprocessed.csv")
        label = [c for c in d.columns if "survey" in c]
        label = label[0] if label else d.columns[-1]
        y = d[label].to_numpy()
        y = le.transform(y) if y.dtype == object else y.astype(int)
        return d[meta["feature_names"]], y

    (xtr, ytr), (xv, yv), (xt, yt) = read("train"), read("val"), read("test")
    groups = gpd.read_file(base / "splits/train_df.gpkg", ignore_geometry=True)["block_id"].to_numpy()
    assert len(groups) == len(ytr)
    return base, k, (xtr, ytr, groups), (xv, yv), (xt, yt)


def evaluate(exp: str, transfer: bool) -> dict:
    base, k, (xtr, ytr, groups), (xv, yv), (xt, yt) = load(exp)
    share = lambda y: np.bincount(y, minlength=k) / len(y)
    prior = share(ytr)
    b0 = float(((prior - np.eye(k)[yt]) ** 2).sum(1).mean())
    skill = lambda p: 100 * (1 - brier(p, yt) / b0)
    out: dict = {"baseline_brier": b0}

    def shares_variants(p: np.ndarray, source: np.ndarray, prefix: str, store: dict) -> None:
        for n in SAMPLE_SIZES:
            vals = []
            for _ in range(DRAWS):
                idx = rng.choice(len(yt), size=min(n, len(yt)), replace=False)
                est = (np.bincount(yt[idx], minlength=k) + 1) / (len(idx) + k)
                vals.append(skill(shift(p, source, est)))
            store[f"{prefix} + {n}"] = float(np.median(vals))

    # the paper's own models
    pipe = {"raw": [], "+ val": []}
    pipe_shift: dict[str, list] = {f"+ val + {n}": [] for n in SAMPLE_SIZES}
    for m in PIPELINE_MODELS:
        mod = joblib.load(base / "trained_models" / m / f"model_final_{m}.pkl")
        pv, pt = mod.predict_proba(xv), mod.predict_proba(xt)
        pv, pt = (np.pad(p, ((0, 0), (0, k - p.shape[1]))) if p.shape[1] < k else p for p in (pv, pt))
        pipe["raw"].append(skill(pt))
        q = correction(pv, yv, pt)
        pipe["+ val"].append(skill(q))
        if transfer:
            tmp: dict = {}
            shares_variants(q, share(yv), "+ val", tmp)
            for key, v in tmp.items():
                pipe_shift[key].append(v)
    out["pipeline"] = {key: float(np.median(v)) for key, v in {**pipe, **(pipe_shift if transfer else {})}.items()}

    # probability-only models
    names = list(prob_models())
    fits = {}
    folds = list(GroupKFold(n_splits=5).split(xtr, ytr, groups))
    cal_oof = []
    for name, make in prob_models().items():
        model = make().fit(xtr, ytr)
        pv, pt = full(model, xv, k), full(model, xt, k)
        oof = np.zeros((len(ytr), k))
        for a, b in folds:
            oof[b] = full(make().fit(xtr.iloc[a], ytr[a]), xtr.iloc[b], k)
        q_val = correction(pv, yv, pt)
        q_oof = correction(np.vstack([oof, pv]), np.concatenate([ytr, yv]), pt)
        fits[name] = {"raw": pt, "val": q_val, "oof": q_oof}
    pm: dict = {"raw": [], "+ val": [], "+ OOF": []}
    pm_shift: dict[str, list] = {f"+ OOF + {n}": [] for n in SAMPLE_SIZES}
    src_oof = share(np.concatenate([ytr, yv]))
    for name in names:
        pm["raw"].append(skill(fits[name]["raw"]))
        pm["+ val"].append(skill(fits[name]["val"]))
        pm["+ OOF"].append(skill(fits[name]["oof"]))
        if transfer:
            tmp = {}
            shares_variants(fits[name]["oof"], src_oof, "+ OOF", tmp)
            for key, v in tmp.items():
                pm_shift[key].append(v)
    out["prob_models"] = {key: float(np.median(v)) for key, v in {**pm, **(pm_shift if transfer else {})}.items()}
    ens = np.mean([fits[n]["oof"] for n in names], axis=0)
    out["ensemble"] = {"+ OOF": skill(ens)}
    if transfer:
        shares_variants(ens, src_oof, "+ OOF", out["ensemble"])
    return out


def main() -> None:
    marker = {}
    results = {}
    print("Brier skill score in %, median over the models of each family (higher is better, 0 = the training class shares)\n")
    for exp, transfer in [(e, False) for e in CITY] + [(e, True) for e in TRANSFER]:
        if not (EXP / exp / "report/per_sample_5models.csv").exists():
            print(f"{exp}: not finished, skipped")
            continue
        r = evaluate(exp, transfer)
        results[exp] = r
        print(f"{exp}  (baseline Brier {r['baseline_brier']:.3f})")
        for family in ("pipeline", "prob_models", "ensemble"):
            print(f"   {family:12s} " + "  ".join(f"{k}: {v:+.0f}" for k, v in r[family].items()))
        print(flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "probability_experiments.json").write_text(json.dumps(results, indent=2))
    print("written", RESULTS / "probability_experiments.json")


if __name__ == "__main__":
    main()
