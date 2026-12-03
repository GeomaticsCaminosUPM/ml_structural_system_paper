"""Counts behind Table 4: buildings on which at least two of the five models differ from the majority vote.

For each test set: buildings flagged, errors of the majority vote, errors among the flagged buildings, errors per 100
buildings checked (flagged versus random checks) and a 95% interval for the share of all errors that the flagged
buildings contain (percentile bootstrap over spatial blocks, 2000 resamples, as for the other intervals).

Output: results/flag_errors_table.json plus a printout. Evaluation of stored predictions only, no training.
"""
from __future__ import annotations

import json
import warnings

import geopandas as gpd
import numpy as np

from block_bootstrap_ci import N_BOOT, SEED
from results_analysis import GROUP_DIR, MODELS, RESULTS_DIR, load_sample_df

warnings.filterwarnings("ignore")
EXPERIMENTS = ["guatemala", "san_jose", "santo_domingo",
               "loo_guatemala", "loo_san_jose", "loo_santo_domingo",
               "zona1_to_zona10", "mata_redonda_to_san_jose_sample", "ensanche_quisquella_to_santo_domingo_center"]


def flags(df) -> tuple[np.ndarray, np.ndarray]:
    """Majority-vote error and the flag 'at least two models differ from the majority vote' of every building."""
    y = df["y_true"].to_numpy()
    preds = df[[f"pred_{m}" for m in MODELS]].to_numpy()
    majority = np.array([np.bincount(r).argmax() for r in preds])
    return majority != y, (preds != majority[:, None]).sum(1) >= 2


def main() -> None:
    rng = np.random.default_rng(SEED)
    out = {}
    for exp in EXPERIMENTS:
        df = load_sample_df(exp)
        error, flagged = flags(df)
        blocks = gpd.read_file(GROUP_DIR / exp / "splits" / "test_df.gpkg")["block_id"].to_numpy()
        assert len(blocks) == len(df), f"{exp}: test_df.gpkg and per-sample rows differ"
        _, inv = np.unique(blocks, return_inverse=True)
        members = [np.flatnonzero(inv == b) for b in range(inv.max() + 1)]
        shares = []
        for _ in range(N_BOOT):
            idx = np.concatenate([members[b] for b in rng.integers(0, len(members), len(members))])
            if error[idx].sum() > 0:
                shares.append((error[idx] & flagged[idx]).sum() / error[idx].sum())
        n, N, K, k = int(flagged.sum()), len(df), int(error.sum()), int((error & flagged).sum())
        low, high = np.percentile(shares, [2.5, 97.5])
        out[exp] = {"n_test": N, "n_flagged": n, "n_errors": K, "n_errors_flagged": k,
                    "errors_per_100_flagged": 100 * k / n, "errors_per_100_random": 100 * K / N,
                    "share_found": k / K, "share_found_ci95": [float(low), float(high)]}
        print(f"{exp:46s} flagged {n:5d}/{N:5d}  errors found {k:5d}/{K:5d} ({100 * k / K:3.0f}% [{100 * low:3.0f}, {100 * high:3.0f}])  "
              f"per 100: {100 * k / n:3.0f} vs {100 * K / N:3.0f}")
    (RESULTS_DIR / "flag_errors_table.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
