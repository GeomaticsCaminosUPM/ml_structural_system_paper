"""Tables 1-7 of the paper as LaTeX ``tabular`` environments.

Reads the JSON files written by the ``results`` step of reproduce_paper.py and
writes results/tables/table{1,...,7}_*.tex. Tables whose inputs are missing
are skipped with a message.
"""
from __future__ import annotations

import json
from pathlib import Path

from results_analysis import ENSEMBLES, load_class_names, load_sample_df, majority_baseline, model_metrics

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "tables"
OUT.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = {  # display order: alphabetical, as in the paper
    "CatBoost": "CatBoost",
    "HistGradientBoosting": r"Hist.\ GB",
    "LogisticRegression": "Logistic Regression",
    "RandomForest": "Random Forest",
    "XGBoost": "XGBoost",
}
ENSEMBLE_NAMES = {"EnsembleMean": "Ensemble, mean prob.", "EnsembleVote": "Ensemble, vote"}
CITY_NAMES = {"Guatemala": "Guatemala City", "San Jose": r"San Jos\'e", "Santo Domingo": "Santo Domingo"}
BASE_EXP = {"Guatemala": "guatemala", "San Jose": "san_jose", "Santo Domingo": "santo_domingo"}
LOO = {"Guatemala": "loo_guatemala", "San Jose": "loo_san_jose", "Santo Domingo": "loo_santo_domingo"}
DISTRICT = {"Guatemala": "zona1_to_zona10", "San Jose": "mata_redonda_to_san_jose_sample",
            "Santo Domingo": "ensanche_quisquella_to_santo_domingo_center"}


def load(name: str) -> dict | None:
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def f2(v: float) -> str:
    return f"{v:.2f}"


def ci(c: list[float]) -> str:
    return f"[{c[0]:.2f}, {c[1]:.2f}]"


def signed(v: float) -> str:
    return f"${'-' if v < 0 else '+'}{abs(v):.2f}$"


def thousands(n: int) -> str:
    return str(n)


def emph_row(cells: list[str]) -> str:
    """Italic table row (majority baseline). Empty cells stay empty."""
    return " & ".join(rf"\emph{{{c}}}" if c else "" for c in cells) + r" \\"


def write(name: str, lines: list[str]) -> None:
    path = OUT / f"{name}.tex"
    path.write_text("\n".join(lines) + "\n")
    print("written", path)


def table1() -> None:
    stats = load("data_stats")
    if stats is None:
        print("Table 1 skipped: run data_stats.py first")
        return
    classes = ["ADO", "CR", "M", "S"]
    header = [c if c != "S" else "S/W" for c in classes]  # code S is light steel and wood
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule", "City & $N$ & " + " & ".join(header) + r" \\", r"\midrule"]
    for key, label in [*CITY_NAMES.items(), ("All", "All three cities")]:
        if key == "All":
            lines.append(r"\midrule")
        counts = stats["class_counts"][key]
        n = sum(counts.values())
        cells = [f"{thousands(counts[c])} ({round(100 * counts[c] / n)}\\%)" for c in classes]
        lines.append(f"{label} & {thousands(n)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("table1_class_imbalance", lines)


def table2() -> None:
    res, boot, rnd = load("results_analysis"), load("block_bootstrap_ci"), load("random_baseline")
    if res is None or boot is None:
        print("Table 2 skipped: run the results step first")
        return
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r" & & \multicolumn{2}{c}{Macro F1} & & & \\", r"\cmidrule(lr){3-4}",
             r"City & Model & Value & 95\% CI & Acc. & $\kappa$ & TSS \\"]
    for city, exp in BASE_EXP.items():
        lines.append(r"\midrule")
        entry = res["base_cities"][city]
        by_model = {r["model"]: r for r in entry["ranking"]}
        best = entry["ranking"][0]["model"]
        for i, (m, label) in enumerate(MODEL_NAMES.items()):
            r = by_model[m]
            f1 = rf"\textbf{{{f2(r['macro_f1'])}}}" if m == best else f2(r["macro_f1"])
            first = CITY_NAMES[city] if i == 0 else ""
            lines.append(f"{first} & {label} & {f1} & {ci(boot[exp]['models'][m]['ci95'])} & "
                         f"{f2(r['accuracy'])} & {f2(r['cohen_kappa'])} & {f2(r['tss_macro'])} \\\\")
        df, labels = load_sample_df(exp), sorted(load_class_names(exp))
        for m, label in ENSEMBLE_NAMES.items():  # ensembles of the five models, not counted for the bold best
            r = model_metrics(df, m, labels)
            lines.append(f" & {label} & {f2(r['macro_f1'])} & {ci(boot[exp]['models'][m]['ci95'])} & "
                         f"{f2(r['accuracy'])} & {f2(r['cohen_kappa'])} & {f2(r['tss_macro'])} \\\\")
        maj = entry["majority_baseline"]
        if rnd is not None:  # both baselines in one row: majority / random
            lines.append(emph_row(["", "Majority / random",
                                   f"{f2(maj['macro_f1'])} / {f2(rnd[exp]['macro_f1'])}", "--",
                                   f"{f2(maj['accuracy'])} / {f2(rnd[exp]['accuracy'])}", "--", "--"]))
        else:
            lines.append(emph_row(["", "Majority baseline", f2(maj["macro_f1"]), "--", f2(maj["accuracy"]), "--", "--"]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("table2_base_cities", lines)


def table3() -> None:
    pcm, boot = load("present_class_metrics"), load("block_bootstrap_ci")
    if pcm is None or boot is None:
        print("Table 3 skipped: run the results step first")
        return
    pooled = load("pooled_city_rows")
    rnd = load("random_baseline")
    lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r" & & \multicolumn{2}{c}{Macro F1} & \multicolumn{2}{c}{Baseline F1} & & & \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Transfer & Best model & Value & 95\% CI & Majority & Random & $\Delta$F1 & $\kappa$ & TSS \\", r"\midrule"]
    blocks = [(r"Leave-one-city-out (trained on the other two cities)", LOO),
              (r"Single-district survey $\to$ larger-area survey, same city", DISTRICT)]
    if pooled is not None:
        blocks.append((r"Trained on the combined data of the three cities", None))
    for k, (title, experiments) in enumerate(blocks):
        if k:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{9}}{{l}}{{\textit{{{title}}}}} \\")
        for city, label in CITY_NAMES.items():
            if experiments is None:
                r = pooled[city]
                row = (r["model"], r["macro_f1"], r["ci95"], r["majority"]["macro_f1"], r["random"]["macro_f1"],
                       r["delta_f1"], r["cohen_kappa"], r["tss_macro"])
            else:
                t = pcm["transfer"][experiments[city]]
                best = t["ranking"][0]
                row = (best["model"], best["macro_f1"], boot[experiments[city]]["models"][best["model"]]["ci95"],
                       t["majority_baseline"]["macro_f1"], rnd[experiments[city]]["macro_f1"], t["delta_f1"]["delta"],
                       best["cohen_kappa"], best["tss_macro"])
            m, f1, interval, maj, rand, delta, kappa, tss = row
            lines.append(f"{label} & {MODEL_NAMES[m].replace('Logistic Regression', 'Logistic Reg.')} & {f2(f1)} & {ci(interval)} & {f2(maj)} & {f2(rand)} & {signed(delta)} & "
                         f"{f2(kappa)} & {f2(tss)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("table3_transfer", lines)


def table4() -> None:
    """Buildings on which at least two of the five models differ from the majority vote, and the errors they contain."""
    fl = load("flag_errors_table")
    if fl is None:
        print("Table 4 skipped: run the results step first")
        return
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r" & & \multicolumn{2}{c}{Errors per 100 checked} & & \\", r"\cmidrule(lr){3-4}",
             r"Setting & Flagged & Flagged & Random & Errors found & Share (95\% CI) \\", r"\midrule"]
    for k, (title, experiments) in enumerate([("Within-city (trained and tested in the same city)", BASE_EXP),
                                              ("Leave-one-city-out (trained on the other two cities)", LOO),
                                              (r"Single-district survey $\to$ larger-area survey, same city", DISTRICT)]):
        if k:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{title}}}}} \\")
        for city, exp in experiments.items():
            r = fl[exp]; lo, hi = r["share_found_ci95"]
            lines.append(f"{CITY_NAMES[city]} & {r['n_flagged']} of {r['n_test']} & {r['errors_per_100_flagged']:.0f} & "
                         f"{r['errors_per_100_random']:.0f} & {r['n_errors_flagged']} of {r['n_errors']} & "
                         rf"{100 * r['share_found']:.0f}\% [{100 * lo:.0f}, {100 * hi:.0f}] \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("table4_disagreement", lines)


def table5() -> None:
    """Height source of the labeled buildings and the scores with the GBA height alone and with the best source."""
    src, final = load("height_sources"), load("results_analysis")
    atlas_path = ROOT / "results_gba_only" / "results_analysis.json"
    if src is None or final is None or not atlas_path.exists():
        print("Table 5 skipped: needs results/height_sources.json, the results step and results_gba_only/")
        return
    atlas = json.loads(atlas_path.read_text())
    best = lambda res, city: res["base_cities"][city]["ranking"][0]
    lines = [r"\begin{tabular}{lrrrcc}", r"\toprule",
             r" & \multicolumn{3}{c}{Buildings by height source} & \multicolumn{2}{c}{Best macro F1 ($\kappa$)} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}", r"City & Drone & Stories & GBA & GBA only & Best source \\", r"\midrule"]
    for city, label in CITY_NAMES.items():
        c = src["counts"][city]
        a, f = best(atlas, city), best(final, city)
        lines.append(f"{label} & {thousands(c['drone'])} & {thousands(c['stories'])} & {thousands(c['atlas'])} & "
                     f"{f2(a['macro_f1'])} ({f2(a['cohen_kappa'])}) & {f2(f['macro_f1'])} ({f2(f['cohen_kappa'])}) \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("table5_heights", lines)


def table6() -> None:
    """Brier score of the mean probability of the five models and its skill, raw and recalibrated."""
    cal = load("local_calibration_experiments")
    if cal is None:
        print("Table 6 skipped: run analysis/local_calibration_experiments.py (extra step) first")
        return
    sk = lambda v: signed(v / 100).replace(".00", "").replace(f"{abs(v) / 100:.2f}", f"{abs(v):.0f}")
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{Brier score} & \multicolumn{4}{c}{Brier skill (\%)} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-7}", r"Setting & Baseline & Models & Raw & Validation & 50 labels & 300 labels \\", r"\midrule"]
    for k, (title, experiments) in enumerate([("Within-city (trained and tested in the same city)", BASE_EXP),
                                              ("Leave-one-city-out (trained on the other two cities)", LOO),
                                              (r"Single-district survey $\to$ larger-area survey, same city", DISTRICT)]):
        if k:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{title}}}}} \\")
        for city, exp in experiments.items():
            r = cal[exp]
            b0, b = r["baseline_brier"], r["baseline_brier"] * (1 - r["raw"] / 100)
            lines.append(f"{CITY_NAMES[city]} & {b0:.3f} & {b:.3f} & {sk(r['raw'])} & {sk(r['source val'])} & "
                         f"{sk(r['50 local vs training shares'])} & {sk(r['300 local vs training shares'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("table6_brier", lines)


def table7() -> None:
    """Macro F1 (kappa) of the best model of each city with subsets of the attributes."""
    ab = load("feature_ablation")
    if ab is None:
        print("Table 7 skipped: run experiments/feature_ablation.py (extra step) first")
        return
    rows = [("All 27 variables", "all_features"), ("No roof material", "no_roof"),
            ("No era, code quality", "no_era"),
            ("No roof, era, code quality", "no_three"),
            ("No footprint descriptors", "no_geometry"), ("Height only", "height_only")]
    cities = [*BASE_EXP.values(), "all_cities"]
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Attributes & \shortstack[r]{Guatemala\\City} & San Jos\'e & \shortstack[r]{Santo\\Domingo} & \shortstack[r]{Three\\cities} \\", r"\midrule"]
    for label, key in rows:
        cells = [f"{ab[exp][key]['macro_f1']:.2f} ({ab[exp][key]['cohen_kappa']:.2f})" for exp in cities]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("table7_ablation", lines)


if __name__ == "__main__":
    table1()
    table2()
    table3()
    table4()
    table5()
    table6()
    table7()
