"""Appendix long table: nine methods x three cohorts x four tasks, five metrics (mean +- std).

Baselines are aggregated from their results.json files, GUIDE from
final_flow/results/v2/full_modality.csv (family v7joint). Refuses to write anything while a
method/cohort/task has fewer than five folds, so an unfinished grid never reaches the paper.
Writes two LaTeX blocks into the figures dir:
  appendix_longtable.tex         journal version (cas-dc, \onecolumn; method named GUIDE): Dataset and Task columns
                                 spanned with \multirow
  appendix_longtable_thesis.tex  thesis version (master.tex; double-spaced report class): single
                                 spaced, one bold header row per dataset and task instead of
                                 \multirow, which misplaces its label when a group crosses a page
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LOG = P.RUNS
OUT = (P.FIGURES / "appendix_longtable.tex")
OUT_THESIS = P.THESIS_TABLE_TEX
MODELS = ["mlp", "resnet", "snn", "tabnet", "three_mt", "mmformer", "qiu_fusion",
          "edl_referral", "udd_joint"]
NAMES = {"mlp": "MLP", "resnet": "ResNet-MLP~\\cite{gorishniy2021revisiting}",
         "snn": "SNN~\\cite{klambauer2017snn}", "tabnet": "TabNet~\\cite{arik2021tabnet}",
         "three_mt": "3MT~\\cite{liu2023cascaded}", "mmformer": "mmFormer~\\cite{zhang2022mmformer}",
         "qiu_fusion": "FCN+MLP~\\cite{qiu2020development}",
         "edl_referral": "EDL Referral~\\cite{hagos2025reducing}", "udd_joint": "GUIDE (ours)"}
DATASETS = [("adni", "ADNI"), ("aibl", "AIBL"), ("oasis", "OASIS")]
TASKS = [("Binary_AD", "AD/CN"), ("Binary_MCI", "MCI/CN"), ("Binary_MCI_AD", "AD/MCI"),
         ("Multiclass", "3-class")]
METRICS = [("accuracy", True), ("weighted_f1", True), ("auc", True), ("ece", False), ("brier", False)]
HEADER = "Dataset & Task & Method & Accuracy & Weighted F1 & AUC & ECE & Brier \\\\"
HEADER_THESIS = "Method & Accuracy $\\uparrow$ & Weighted F1 $\\uparrow$ & AUC $\\uparrow$ & ECE $\\downarrow$ & Brier $\\downarrow$ \\\\"
CAPTION = ("Full test results with all three modalities available: accuracy, weighted "
           "F1 score, AUC, ECE and Brier score (mean $\\pm$ standard deviation over five folds). "
           "Within each task, the best value of each metric is shown in bold (lowest for ECE and "
           "Brier).")


def load():
    rows = []
    for m in MODELS[:-1]:
        for f in glob.glob(str(LOG / m / "*" / "results.json")):
            hit = re.search(r"_(adni|oasis|aibl)_label(\w+?)_clinical_mri_pet_.*_fold(\d)$",
                            Path(f).parent.name)
            if hit:
                t = json.loads(Path(f).read_text())["test"]
                rows.append({"model": m, "dataset": hit.group(1), "task": hit.group(2),
                             "fold": int(hit.group(3)), **{k: t.get(k) for k, _ in METRICS}})
    f = pd.read_csv(str(P.THESIS_FLOW / "results" / "v2" / "full_modality.csv"))
    f = f[f.family == "v7joint"]
    ev = pd.DataFrame({"model": "udd_joint", "dataset": f.dataset, "task": f.label_mode,
                       "fold": f.fold, "accuracy": f.test_accuracy,
                       "weighted_f1": f.test_weighted_f1, "auc": f.test_auc,
                       "ece": f.test_ece, "brier": f.test_brier})
    return pd.concat([pd.DataFrame(rows), ev], ignore_index=True)


def main():
    df = load()
    keys = [k for k, _ in METRICS]
    need = pd.MultiIndex.from_product([MODELS, [d for d, _ in DATASETS], [t for t, _ in TASKS]])
    n = df.groupby(["model", "dataset", "task"]).fold.nunique().reindex(need, fill_value=0)
    if (n < 5).any():
        print("not complete yet:\n", n[n < 5].to_string())
        sys.exit(1)
    mean = df.groupby(["model", "dataset", "task"])[keys].mean()
    std = df.groupby(["model", "dataset", "task"])[keys].std()

    body = []
    for di, (d, D) in enumerate(DATASETS):
        for ti, (t, T) in enumerate(TASKS):
            best = {k: (mean.xs((d, t), level=[1, 2])[k].max() if hi
                        else mean.xs((d, t), level=[1, 2])[k].min()) for k, hi in METRICS}
            for mi, m in enumerate(MODELS):
                cells = []
                for k, _ in METRICS:
                    v, s = mean.loc[(m, d, t), k], std.loc[(m, d, t), k]
                    txt = f"{v:.3f} \\pm {s:.3f}"
                    cells.append(f"$\\mathbf{{{txt}}}$" if np.isclose(v, best[k]) else f"${txt}$")
                ds_cell = f"\\multirow{{{9 * len(TASKS)}}}{{*}}{{{D}}}" if ti == 0 and mi == 0 else ""
                tk_cell = f"\\multirow{{9}}{{*}}{{{T}}}" if mi == 0 else ""
                name = NAMES[m] if m != "udd_joint" else "\\textbf{GUIDE (ours)}"
                body.append(f"    {ds_cell} & {tk_cell} & {name} & " + " & ".join(cells) + " \\\\")
            if ti < len(TASKS) - 1:
                body.append("    \\cmidrule(l){2-8}")
        if di < len(DATASETS) - 1:
            body.append("    \\midrule")

    tex = "\n".join([
        "\\begin{center}",
        "\\footnotesize",
        "\\begin{xltabular}{\\linewidth}{@{}l l L CCCCC@{}}",
        f"    \\caption{{{CAPTION}}}\\label{{tab:app_full}} \\\\",
        "    \\toprule", "    " + HEADER, "    \\midrule", "    \\endfirsthead", "",
        "    \\multicolumn{8}{l}{Table \\thetable\\ (Continued)} \\\\",
        "    \\toprule", "    " + HEADER, "    \\midrule", "    \\endhead",
        "    \\bottomrule", "    \\endlastfoot",
        *body,
        "\\end{xltabular}",
        "\\end{center}"])
    OUT.write_text(tex + "\n")
    print("wrote", OUT, f"({len(body)} rows)")

    # Thesis version: no \multirow, numbers in non-wrapping c columns, single spaced.
    body = []
    for di, (d, D) in enumerate(DATASETS):
        for ti, (t, T) in enumerate(TASKS):
            best = {k: (mean.xs((d, t), level=[1, 2])[k].max() if hi
                        else mean.xs((d, t), level=[1, 2])[k].min()) for k, hi in METRICS}
            if di or ti:
                body.append("    \\midrule")
            # \\* keeps each group on one page
            body.append(f"    \\multicolumn{{6}}{{@{{}}l}}{{\\textbf{{{D}, {T}}}}} \\\\*")
            for m in MODELS:
                cells = []
                for k, _ in METRICS:
                    v, s = mean.loc[(m, d, t), k], std.loc[(m, d, t), k]
                    txt = f"{v:.3f}\\,$\\pm$\\,{s:.3f}"  # text font, so bold and regular digits match
                    cells.append(f"\\textbf{{{txt}}}" if np.isclose(v, best[k]) else txt)
                name = NAMES[m] if m != "udd_joint" else "\\textbf{GUIDE (ours)}"
                body.append(f"    \\quad {name} & " + " & ".join(cells) + (" \\\\" if m == "udd_joint" else " \\\\*"))

    tex = "\n".join([
        "\\begin{singlespace}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{xltabular}{\\linewidth}{@{}L ccccc@{}}",
        f"    \\caption[Full test results with all modalities available]{{{CAPTION} $\\uparrow$: higher is better; $\\downarrow$: lower is better.}}\\label{{tab:app_full}} \\\\",
        "    \\toprule", "    " + HEADER_THESIS, "    \\midrule", "    \\endfirsthead", "",
        "    \\multicolumn{6}{@{}l}{Table \\thetable\\ (Continued)} \\\\",
        "    \\toprule", "    " + HEADER_THESIS, "    \\midrule", "    \\endhead",
        "    \\bottomrule", "    \\endlastfoot",
        *body,
        "\\end{xltabular}",
        "\\end{singlespace}"])
    OUT_THESIS.write_text(tex + "\n")
    print("wrote", OUT_THESIS, f"({len(body)} rows)")


if __name__ == "__main__":
    main()
