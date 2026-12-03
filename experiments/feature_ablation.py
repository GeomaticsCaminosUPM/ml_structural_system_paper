"""Attribute ablation of each city's best model (extra analysis, not in the paper).

For each city, the best city model of Table tab:basecities is retrained with the same cross-validated configuration search
and decision-rule adjustment, on the same split as the base city model (the split of <city>/splits/ is copied verbatim, so
the test buildings are identical), with a subset of the attributes:
    no_roof        without roof material
    no_era         without construction era (year) and the code-quality level derived from it
    no_code_quality  without the code-quality level only
    no_three       without roof material, code quality and year (recomputed with the single best model)
    no_geometry    height, construction era, code quality and roof material only (no footprint descriptors)
    height_only    height alone
    no_remote_sensing  footprint descriptors only (no height, era, code quality or roof material)
The three-attribute ablation of the paper is also read from <city>_no_roof_code_year, which trained the five models.

Output: results/feature_ablation.json (macro F1 and kappa on the test buildings of every variant).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml

from ml_structural_system import dataset_prep as prep_module
from ml_structural_system import experiment_report
from ml_structural_system.config import load_config

GROUP_DIR = Path(__file__).resolve().parent
RESULTS = GROUP_DIR.parent / "results"
CITIES = {"guatemala": "Guatemala", "san_jose": "San Jose", "santo_domingo": "Santo Domingo", "all_cities": None}  # None: three-city model
NON_GEOMETRIC = ["height", "year", "code_quality", "roof_material"]
VARIANTS = {  # name -> feature_columns (a list keeps those columns, a mapping excludes columns)
    "no_roof": {"exclude": ["roof_material"]},
    "no_era": {"exclude": ["year", "code_quality"]},
    "no_code_quality": {"exclude": ["code_quality"]},
    "no_three": {"exclude": ["roof_material", "code_quality", "year"]},
    "no_geometry": NON_GEOMETRIC,
    "height_only": ["height"],
    "no_remote_sensing": {"exclude": ["height", "year", "code_quality", "roof_material"]},
}


def preprocess(config_path: Path, exp_dir: Path) -> None:
    cfg = prep_module.load_preprocessing_config(config_path)
    splits = exp_dir / "splits"

    def load(name: str):
        df = prep_module.load_tabular_source(
            str(prep_module.find_tabular_file(splits, name)), cfg.feature_columns, cfg.code_type,
            compute_missing_features=cfg.compute_missing_features,
        )
        return prep_module.apply_label_replacements(df, cfg.label, cfg.label_replacements)

    train_df, ord_map = prep_module.validate_and_normalize(load("train_df"), cfg)
    test_df, _ = prep_module.validate_and_normalize(load("test_df"), cfg)
    val_df, _ = prep_module.validate_and_normalize(load("val_df"), cfg)
    result = prep_module.preprocess_split(train_df, test_df, cfg, ord_map, val_df=val_df)
    prep_module.save_preprocess_result(result, exp_dir / "preprocessed_splits")


def main(only: list[str] | None = None) -> None:
    best = json.loads((RESULTS / "results_analysis.json").read_text())["base_cities"]
    path = RESULTS / "feature_ablation.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for exp, city in CITIES.items():
        if only and exp not in only:
            continue
        if city is None:  # the three-city model: its best model on the combined test set
            model = pd.read_csv(GROUP_DIR / exp / "report" / "test_metrics.csv").set_index("model")["macro_f1"].idxmax()
        else:
            model = best[city]["ranking"][0]["model"]
        base = GROUP_DIR / exp
        row = lambda d: pd.read_csv(d / "report" / "test_metrics.csv").set_index("model").loc[model]
        metric = lambda r: {"macro_f1": float(r["macro_f1"]), "cohen_kappa": float(r["cohen_kappa"])}
        res = out.setdefault(exp, {"model": model})
        res["all_features"] = metric(row(base))
        paper_ablation = GROUP_DIR / f"{exp}_no_roof_code_year"
        if paper_ablation.exists():
            res["no_roof_code_year"] = metric(row(paper_ablation))
        for name, columns in VARIANTS.items():
            new = GROUP_DIR / f"{exp}_{name}"
            if not (new / "report" / "test_metrics.csv").exists():
                new.mkdir(exist_ok=True)
                if not (new / "splits").exists():
                    shutil.copytree(base / "splits", new / "splits")
                cfg = yaml.safe_load((base / "config.yaml").read_text())
                cfg["models"] = {"enabled": [model]}
                cfg["preprocessing"]["feature_columns"] = columns
                (new / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
                print(f"=== {exp}: {model}, {name}", flush=True)
                preprocess(new / "config.yaml", new)
                experiment_report.run(load_config(new / "config.yaml"), new / "report")
            res[name] = metric(row(new))
            print(f"   {city} {name:12s} F1 {res[name]['macro_f1']:.3f} kappa {res[name]['cohen_kappa']:.3f}", flush=True)
            path.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
