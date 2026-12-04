# Scaling sparse field surveys of building structural systems to whole cities using footprints and remote sensing

Data and code to reproduce every table and figure of the paper. The models predict the structural system of individual buildings (adobe, reinforced concrete, masonry or steel) from the building footprint, its neighbors and a few low-cost attributes (height, construction era, code level and roof material). They are trained on field surveys from Guatemala City, San José (Costa Rica) and Santo Domingo (Dominican Republic) and evaluated within each city, across cities, across districts of the same city and as a single model trained on the three cities combined.

> [!WARNING]
> Until the peer-reviewed version of the paper is published, the footprints without a survey label in `data/` are not the real ones, except those that touch a surveyed building. Their shapes (and positions), heights and other attributes have been altered, so they look similar to the buildings of the area but do not match them. The surveyed buildings, which make up the training, validation and test sets, are real, so every result of the paper can be reproduced.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GeomaticsCaminosUPM/ml_structural_system_paper/blob/main/paper_results.ipynb)

The method itself is the [`ml_structural_system`](https://github.com/GeomaticsCaminosUPM/ml_structural_system) package, installed here as a dependency at the exact version used for the paper. This repository holds only what is specific to the paper: the data, the experiment configurations, the analysis that turns the results into the paper's numbers, tables and figures, and the notebook. To apply the method to your own buildings, use the package directly.

![Workflow](docs/figures/workflow.jpg)

## Contents

```
reproduce_paper.py      runs everything (python reproduce_paper.py)
paper_results.ipynb     interactive walk-through with maps, ready for Google Colab
docs/map/               interactive 3D map of the buildings and predictions (GitHub Pages)
data/                   the six labeled surveys (GeoPackage), plus Overture Maps footprints for Figure 1 in data/context/
experiments/            one folder per experiment with its config.yaml (main.yaml holds the shared settings),
                        plus the learning curve and the attribute ablation
analysis/               scripts that compute the reported numbers, figures and tables
```

## Data

Each file holds every building footprint of one survey area. Surveyed buildings carry their structural system in `survey_structural_system` and every model feature. Surveyed buildings without a height or construction year are left unlabeled. The other footprints carry their geometry, `height`, `year`, `code_quality` and `roof_material`. These unlabeled footprints and their attributes are altered (see the warning above), while every labeled building is unchanged. Unlabeled buildings within 0.2 m of a surveyed building keep their real footprint (their attributes are still altered), and no altered footprint comes that close to a surveyed one, so the neighbor descriptors of the surveyed buildings can be recomputed from these files. The footprint indices of the labeled buildings were computed on the real data, where all their neighbors are in place, and are stored in the files, so the splits, models and scores are the same with either version. Those of the unlabeled buildings were computed on their altered footprints, so the map's predictions for them do not describe the real buildings. Figures 1 and 2 use the real footprints when a local `data_private/` folder holds them.

| City | File | Survey | Labeled buildings |
|---|---|---|---|
| Guatemala City | `guatemala/zona10.gpkg` | Zona 10 | 4,409 |
| Guatemala City | `guatemala/zona1.gpkg` | Zona 1 | 238 |
| San José | `san_jose/san_jose_sample.gpkg` | citywide sample | 6,425 |
| San José | `san_jose/mata_redonda.gpkg` | Mata Redonda | 571 |
| Santo Domingo | `santo_domingo/santo_domingo_center.gpkg` | citywide sample | 211 |
| Santo Domingo | `santo_domingo/ensanche_quisquella.gpkg` | Ensanche Quisqueya | 756 |

Columns: `id`, `dataset` (file name), `city`, `block_id` (group of touching buildings), `survey_structural_system`, the 27 model features and `geometry`. The features are `height` (m), `year` (construction era), `code_quality`, `roof_material`, 18 plan-shape indices and 5 neighbor descriptors, computed with [footprint_attributes](https://github.com/GeomaticsCaminosUPM/footprint_attributes) 1.0.0 by `analysis/footprint_features.py` (contact forces weighted by building height, walls closer than 10 cm count as shared). That script needs the real footprints, so it is not part of `reproduce_paper.py`.

The survey codes are grouped into the four classes of the paper by `label_replacements` in `experiments/main.yaml`: ADO (adobe), CR (reinforced concrete, including steel frames), M (masonry) and S/W (light steel and light wood, merged because they are structurally similar lightweight framed systems, code `S` in the data), while I is dropped.

![Study area](docs/figures/study_area.jpg)

![Model input](docs/figures/model_input.jpg)

## Installation

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/GeomaticsCaminosUPM/ml_structural_system_paper.git
cd ml_structural_system_paper
uv sync
source .venv/bin/activate
```

This installs the `ml_structural_system` package (with its `mlss` command) and every other dependency at the versions used for the paper. `requirements.txt` holds the same versions for `pip install -r requirements.txt`. Versions are pinned because even minor releases of scikit-learn, XGBoost or CatBoost can shift the scores slightly.

XGBoost and CatBoost train on the GPU when CUDA is available and on the CPU otherwise. Their standard wheels already include GPU support on Linux and Windows, so nothing else needs installing. Scores obtained on a CPU can differ slightly from the published ones, which were obtained on a GPU.

## Reproducing the paper

```bash
python reproduce_paper.py                                         # everything, several hours
python reproduce_paper.py figures tables                          # selected steps
python reproduce_paper.py experiments --experiments santo_domingo # selected experiments
python reproduce_paper.py extra                                   # extra analyses, not in the paper
```

| Step | What it does | Output |
|---|---|---|
| `experiments` | Splits, trains and tests the five models in each of the 13 experiments | `experiments/*/` |
| `learning_curve` | Learning curve of XGBoost in each city (Section 5.2) | `experiments/learning_curve_summary.csv` |
| `results` | Every number in the tables and text | `results/*.json` |
| `figures` | Figures 1 to 6 | `figures/*.jpg` |
| `tables` | Tables 1 to 7 (Tables 5 to 7 need `results/height_sources.json`, `results_gba_only/` and the `extra` step) | `results/tables/*.tex` |
| `map` | Data of the interactive map | `docs/map/data/` |
| `extra` | Analyses that are not in the paper (see below). Not part of the default run | `results/class_set_experiments.json`, `results/probability_experiments.json` |

Two inputs of Table 5 are stored and not recomputed: `results/height_sources.json` (the height source of each labeled building) and `results_gba_only/` (the `results/*.json` files of the same experiments run with the GlobalBuildingAtlas height alone for every building). Both come from the authors' unaltered data, since the public files keep the final heights of the surveyed buildings.

Every run trains the models from scratch. The `experiments` and `learning_curve` steps first delete the splits, models and reports of earlier runs. To continue an interrupted run instead, add `--resume`. Figures 1 to 3 and Table 1 only need the data, so `python reproduce_paper.py figures` draws them right after installation (Figures 4 to 6 need the earlier steps).

A run's outputs are meant to be committed, so the results can be reused without retraining. Git tracks, per experiment:

- the trained models (`trained_models/*/model_final_*.pkl`) and their tuned decision thresholds
- the encoders needed to apply the models
- the test split and its encoded version
- the `report/` folder with every building's test prediction

It also tracks the learning-curve tables, `results/` and `figures/`. Training by-products (the MLflow database, CatBoost logs, training and validation splits, per-repeat learning-curve models) are ignored. Any output over 30 MB is added to `.gitignore` at the end of each run.

### Extra analyses (not in the paper)

`python reproduce_paper.py extra` needs the `experiments` step first and adds:

- **Class sets** (`extra_experiments.py`, `analysis/class_set_experiments.py`): for the six experiments with more than two classes, a two-class variant (`<name>_2class`: confined and reinforced masonry against reinforced concrete, every other building removed) and a three-class variant (`<name>_3class`: those two plus one class of unreinforced masonry, steel, wood and adobe). Macro F1 changes meaning with the classes, so they are compared on the F1 of M and CR and on kappa.
- **Class probabilities** (`analysis/probability_experiments.py`): Brier skill of the per-building probabilities against the training class shares, for the paper's models, four probability-only models trained without class weights or resampling, logistic and out-of-fold corrections, a correction with the class shares of the target estimated from 50 or 300 labeled buildings, and the average of the four models.
- **Heights** (`analysis/set_heights.py`): the height of each building is the drone height if available, else the surveyed number of stories times 3 m, else the GlobalBuildingAtlas height. It needs the authors' unaltered data, so like `footprint_features.py` it is not part of `reproduce_paper.py`.

- **Label shift** (`analysis/label_shift_experiments.py`): the probabilities of the four models with the class shares adjusted (to the training shares, estimated by EM without labels, estimated from 50 or 300 labeled target buildings, or the true shares as an upper bound). It gives no consistent gain.
- **Local recalibration** (`analysis/local_calibration_experiments.py`): the mean probability of the paper's five models recalibrated (logistic regression on the log-probabilities) with the validation set of the training data or with 50, 100 or 300 labeled buildings of the target area, scored with the Brier skill on the remaining target buildings.

The model disagreement analysis (`analysis/disagreement_check.py`, Table 4) is part of the `results` step, which also runs `analysis/uncertainty_flags.py` for four more rules for flagging likely errors (one model differs, two models differ as in the paper, at least two models uncertain between two classes, at least two models whose probabilities differ from the mean of the five). The paper uses "two models differ".

The `extra` step also runs `experiments/feature_ablation.py` (Table 7: the best model of each city and the three-city model with subsets of the attributes). The `results` step also runs `analysis/flag_errors_table.py` (counts and intervals of Table 4), `analysis/random_baseline.py` and `analysis/pooled_city_rows.py` for the expected scores of a random baseline (every building gets a class drawn from the class shares of the test set, in closed form) and the three-city rows of Table 3. They feed the baseline columns and rows of Tables 2 and 3.

The experiments are:

- `guatemala`, `san_jose`, `santo_domingo`: one model per city (Section 5.1).
- `loo_guatemala`, `loo_san_jose`, `loo_santo_domingo`: trained on two cities, tested on the third (Section 5.3).
- `zona1_to_zona10`, `mata_redonda_to_san_jose_sample`, `ensanche_quisquella_to_santo_domingo_center`: trained on one district, tested on the larger survey of the same city (Section 5.3).
- `all_cities`: one model for the three cities (Section 5.3).
- `guatemala_no_roof_code_year`, `san_jose_no_roof_code_year`, `santo_domingo_no_roof_code_year`: city models without roof material, code level and construction era (Section 5.5).

## Interactive map

[The structural system map](https://geomaticscaminosupm.github.io/ml_structural_system_paper/map/) shows every building of the six survey areas in 3D, with the structural system predicted by each city's models for every footprint, surveyed or not. Surveyed buildings are outlined, and the map can also color them by their surveyed class, by any model attribute (height, footprint area, construction era, code level, roof, position in the block, shape) or by a model's test predictions, errors and agreement. The test scores and confusion matrix of the selected experiment and model appear in a side panel. It is a static page in [docs/map/](docs/map/) (published with GitHub Pages from the docs/ folder), and `python reproduce_paper.py map` rebuilds its data from the experiment results.

## Interactive notebook

[`paper_results.ipynb`](paper_results.ipynb) walks through the paper in a more interactive way:

- interactive folium maps of the six surveys, with each building's class and attributes
- feature distributions per class
- training of a chosen experiment from scratch, or of the full paper
- maps of the spatial split, the test predictions, the errors and the agreement between models
- confusion matrices and score tables
- the paper's Tables 2 and 3 and Figures 4 to 6 after a full run

Open it in [Google Colab](https://colab.research.google.com/github/GeomaticsCaminosUPM/ml_structural_system_paper/blob/main/paper_results.ipynb) with a GPU runtime: the first cell clones this repository and installs everything. To run it locally, start Jupyter from the repository root (for example `uv run --group notebook --with jupyterlab jupyter lab`). The first cell installs whatever the kernel lacks.

## Results

![Confusion matrices](docs/figures/confusion_matrices.jpg)

![Learning curve](docs/figures/learning_curve.jpg)


![Feature importance](docs/figures/feature_importance.jpg)

## License

Code and data are released under the [European Union Public Licence v1.2](LICENSE) (EUPL-1.2). Background footprints come in part from Microsoft Building Footprints and, in `data/context/`, from Overture Maps (OpenStreetMap contributors, Microsoft and Google Open Buildings), under the Open Database License (ODbL).

## Citation

If you use this code or the data, please cite the paper. The full reference will be added here once it is published.
