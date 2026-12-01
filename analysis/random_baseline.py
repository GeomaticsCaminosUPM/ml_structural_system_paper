"""Random baseline: every test building gets a class drawn at random from the class shares of the test set (like the
majority baseline, which predicts the most common class of the test set).

Expected scores, in closed form (the draw is independent of the true class, so no simulation is needed):
with N test buildings and share pi_c of class c, the expected number of true positives is N pi_c^2 and of
predictions N pi_c, so the F1 of class c is pi_c. Macro F1 is the mean of the shares of the evaluated classes (1/K
for the K classes present in the test set), the accuracy is sum_c pi_c^2, and kappa and TSS are 0 in expectation.

Output: results/random_baseline.json plus a printout. The three-city rows of Table 3 are in pooled_city_rows.py.
"""
from __future__ import annotations

import json
import warnings

import numpy as np

import probability_experiments as pe
from results_analysis import RESULTS_DIR

warnings.filterwarnings("ignore")
EXPERIMENTS = ["guatemala", "san_jose", "santo_domingo",
               "loo_guatemala", "loo_san_jose", "loo_santo_domingo",
               "zona1_to_zona10", "mata_redonda_to_san_jose_sample", "ensanche_quisquella_to_santo_domingo_center"]


def expected_random(y_test: np.ndarray, labels: list[int], k: int) -> dict:
    pi = np.bincount(y_test, minlength=k) / len(y_test)
    return {"macro_f1": float(pi[labels].mean()), "accuracy": float((pi ** 2).sum())}


def main() -> None:
    out = {}
    for exp in EXPERIMENTS:
        _, k, _, _, (_, yt) = pe.load(exp)
        labels = sorted(int(c) for c in np.unique(yt))  # classes present in the test set, as in the paper's tables
        out[exp] = expected_random(yt, labels, k)
        print(f"{exp:46s} macro F1 {out[exp]['macro_f1']:.3f}  accuracy {out[exp]['accuracy']:.3f}")
    (RESULTS_DIR / "random_baseline.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
