"""Extra experiments that change which classes a dataset has (not part of the paper's main results).

    python extra_experiments.py make                       # write the configs only
    python extra_experiments.py run NAME [NAME ...]        # train and test the named experiments
    python extra_experiments.py list                       # print every experiment name
    python extra_experiments.py clean NAME [NAME ...]      # delete the outputs of earlier runs (run once before "run")

For each experiment of the paper with more than two classes, two variants are made. In both,
M is confined and reinforced masonry only (the survey labels M, MCF and MR) and CR is reinforced
concrete only:

    <name>_2class  only M and CR. Every other building (unreinforced masonry, all steel and wood,
                   adobe) is removed from the dataset.
    <name>_3class  M, CR and one class "O" (other) with unreinforced masonry, steel frames, light
                   steel, wood and adobe.

Everything else (data files, splits, models, imbalance handling) is the paper's. Macro F1 changes
meaning when the classes change, so compare the variants on M and CR, see
analysis/class_set_experiments.py. XGBoost and CatBoost train on the GPU when one is available.
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"
BASES = ["guatemala", "san_jose", "all_cities", "loo_guatemala", "loo_san_jose", "loo_santo_domingo"]
REPLACEMENTS = {"MCF": "M", "MR": "M", "I": "None"}  # M stays M. Everything else is set per variant below.
OUTPUTS = ["splits", "preprocessed_splits", "trained_models", "report", "mlflow.db", "mlflow.db-journal", "mlruns", "catboost_info"]


def variant(base: str, kind: str) -> dict:
    cfg = yaml.safe_load((EXPERIMENTS / base / "config.yaml").read_text())
    pre = cfg.setdefault("preprocessing", {})
    if kind == "2class":
        pre["label_values"] = ["CR", "M"]
        pre["label_replacements"] = {**REPLACEMENTS, **{k: "None" for k in ("MUR", "S_frame", "S_light", "S", "ADO")}}
        cfg["cost_matrix"]["label_encoding"] = {"CR": 0, "M": 1}
    else:
        pre["label_values"] = ["CR", "M", "O"]
        pre["label_replacements"] = {**REPLACEMENTS, **{k: "O" for k in ("MUR", "S_frame", "S_light", "S", "ADO")}}
        cfg["cost_matrix"]["label_encoding"] = {"CR": 0, "M": 1, "O": 2}
        cfg["cost_matrix"].setdefault("fragility_rank", {})["O"] = 8  # same rank as adobe, arbitrary for a merged class
    return cfg


def names() -> list[str]:
    return [f"{b}_{k}" for b in BASES for k in ("2class", "3class")]


def make() -> None:
    for base in BASES:
        for kind in ("2class", "3class"):
            folder = EXPERIMENTS / f"{base}_{kind}"
            folder.mkdir(exist_ok=True)
            (folder / "config.yaml").write_text(yaml.safe_dump(variant(base, kind), sort_keys=False))
    print(f"wrote {len(names())} configs")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list":
        print("\n".join(names()))
    elif cmd == "make":
        make()
    elif cmd == "clean":
        import shutil
        for name in sys.argv[2:]:
            for out in OUTPUTS:
                path = EXPERIMENTS / name / out
                shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
    elif cmd == "run":
        make()
        import reproduce_paper  # reuses the paper's own training and assessment steps
        # resume=True keeps other experiments' folders untouched, so several runs can go in parallel
        reproduce_paper.experiments(sys.argv[2:], resume=True)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
