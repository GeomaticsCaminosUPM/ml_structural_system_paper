"""Per-city rows of the pooled (three-city) model for Table 3 (tab:transfer).

For each city, the test buildings of the pooled split that belong to the city are scored on the classes the
city-specific model also has (as in present_class_metrics.py), for the best of the five pooled models:
macro F1, block-bootstrap 95% CI over the city's blocks, delta F1 against the best city-specific model, Cohen's
kappa, TSS and the majority baseline. Evaluation of stored predictions only, no training.

Output: results/pooled_city_rows.json plus a printout.
"""
from __future__ import annotations

import json
import warnings

import geopandas as gpd
import numpy as np

from block_bootstrap_ci import N_BOOT, SEED, block_ci
from present_class_metrics import POOLED_CITY, macro_f1
from random_baseline import expected_random
from results_analysis import GROUP_DIR, MODELS, RESULTS_DIR, load_class_names, load_sample_df, model_metrics

warnings.filterwarnings("ignore")


def main() -> None:
    pcm = json.loads((RESULTS_DIR / "present_class_metrics.json").read_text())
    df = load_sample_df("all_cities")
    test = gpd.read_file(GROUP_DIR / "all_cities" / "splits" / "test_df.gpkg")
    assert len(test) == len(df)
    names = load_class_names("all_cities")
    rng = np.random.default_rng(SEED)
    out = {}
    for raw, label in POOLED_CITY.items():
        mask = (test["city"] == raw).to_numpy()
        sub = df[mask].reset_index(drop=True)
        blocks = test["block_id"].to_numpy()[mask]
        shared = pcm["pooled_shared_with_city"][label]
        codes = [c for c, n in names.items() if n in shared["shared_classes"]]
        y = sub["y_true"].to_numpy()
        best = max(MODELS, key=lambda m: macro_f1(y, sub[f"pred_{m}"].to_numpy(), codes))
        met = model_metrics(sub, best, codes)
        ci = block_ci(y, sub[f"pred_{best}"].to_numpy(), blocks, codes, rng)
        maj = np.full_like(y, np.bincount(y).argmax())
        maj_met = model_metrics(sub.assign(pred_maj=maj), "maj", codes)
        out[label] = {"model": best, "macro_f1": met["macro_f1"], "ci95": ci,
                      "delta_f1": met["macro_f1"] - shared["city_best_f1"],
                      "cohen_kappa": met["cohen_kappa"], "tss_macro": met["tss_macro"],
                      "majority": {"macro_f1": maj_met["macro_f1"], "cohen_kappa": maj_met["cohen_kappa"],
                                   "tss_macro": maj_met["tss_macro"]},
                      "random": expected_random(y, codes, len(names)),
                      "shared_classes": shared["shared_classes"], "n_test": int(mask.sum())}
        print(label, best, f"F1={met['macro_f1']:.3f} CI=[{ci[0]:.3f},{ci[1]:.3f}] "
              f"dF1={out[label]['delta_f1']:+.3f} kappa={met['cohen_kappa']:.3f} tss={met['tss_macro']:.3f} "
              f"maj={maj_met['macro_f1']:.3f} random={out[label]['random']['macro_f1']:.3f}")
    (RESULTS_DIR / "pooled_city_rows.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
