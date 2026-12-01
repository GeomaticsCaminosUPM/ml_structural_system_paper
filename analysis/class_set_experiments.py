"""Compare the paper's experiments with their two-class and three-class variants (extra_experiments.py).

For every experiment with more than two classes the variants are

    <name>           the paper's classes (ADO, CR, M, S or the subset of the city)
    <name>_3class    M, CR and one class "O" (unreinforced masonry, all steel and wood, adobe)
    <name>_2class    only M and CR, every other building removed

In the two variants M is confined and reinforced masonry only and CR is reinforced concrete only.
The paper's classes put unreinforced masonry in M and steel frames in CR.

Macro F1 changes meaning when the classes change, so the comparison is on M and CR: the F1 of each
of the two classes and their mean, plus Cohen's kappa. For the 3-class and the paper's classes the
recall of the other buildings (everything that is not M or CR) is also reported. Scores are the
mean and the best of the five models. The test sets of the variants hold nearly the same buildings
but not exactly, because blocks of touching buildings are split into train and test again.

Output: results/class_set_experiments.json plus a printout.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score

from results_analysis import MODELS, RESULTS_DIR, load_class_names, load_sample_df

BASES = ["guatemala", "san_jose", "all_cities", "loo_guatemala", "loo_san_jose", "loo_santo_domingo"]
VARIANTS = [("", "paper classes"), ("_3class", "M, CR, other"), ("_2class", "M and CR only")]


def scores(exp: str) -> dict | None:
    try:
        df = load_sample_df(exp)
    except FileNotFoundError:
        return None
    names = load_class_names(exp)
    code = {v: k for k, v in names.items()}
    y = df["y_true"].to_numpy()
    per_model = {}
    for m in MODELS:
        p = df[f"pred_{m}"].to_numpy()
        f_cr = f1_score(y, p, labels=[code["CR"]], average="macro", zero_division=0)
        f_m = f1_score(y, p, labels=[code["M"]], average="macro", zero_division=0)
        other = ~np.isin(y, [code["CR"], code["M"]])
        per_model[m] = {
            "f1_cr": f_cr, "f1_m": f_m, "f1_mean": (f_cr + f_m) / 2, "kappa": cohen_kappa_score(y, p),
            "recall_other": float((p[other] == y[other]).mean()) if other.any() else None,
        }
    best = max(per_model, key=lambda m: per_model[m]["f1_mean"])
    mean = lambda key: float(np.mean([r[key] for r in per_model.values() if r[key] is not None])) if any(
        r[key] is not None for r in per_model.values()) else None
    return {"n_test": int(len(y)), "classes": sorted(names.values()), "best_model": best, "best": per_model[best],
            "mean": {k: mean(k) for k in ("f1_cr", "f1_m", "f1_mean", "kappa", "recall_other")}}


def main() -> None:
    out = {}
    print(f"{'experiment':30s} {'classes':18s} {'n':>5s} {'F1 CR':>6s} {'F1 M':>6s} {'mean':>6s} {'kappa':>6s} {'recall other':>12s}   (mean of the five models)")
    for base in BASES:
        for suffix, label in VARIANTS:
            s = scores(base + suffix)
            if s is None:
                continue
            out[base + suffix] = s
            m = s["mean"]
            f = lambda v: "   -  " if v is None else f"{v:6.2f}"
            print(f"{base + suffix:30s} {','.join(s['classes']):18s} {s['n_test']:5d} {f(m['f1_cr'])} {f(m['f1_m'])} "
                  f"{f(m['f1_mean'])} {f(m['kappa'])} {f(m['recall_other']):>12s}")
        print()
    path = RESULTS_DIR / "class_set_experiments.json"
    path.write_text(json.dumps(out, indent=2))
    print("written", path)


if __name__ == "__main__":
    main()
