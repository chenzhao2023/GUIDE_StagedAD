"""Rank of GUIDE among the nine methods: thesis data vs the MRI-free PET data.

Thesis numbers are parsed from the appendix table (article_source/figures/
appendix_longtable_thesis.tex). MRI-free numbers come from results/all_runs_per_fold.csv
written by summarize_mrifree_pet_pipeline.py. Only AIBL and OASIS exist in both; NACC is
listed for the new data alone. Rank 1 = best mean over five folds (ties share the better rank).
Writes runs/mrifree_pet/results/rank_vs_thesis.csv.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
import re
from pathlib import Path

import pandas as pd

OLD_TEX = P.THESIS_TABLE_TEX
NEW = (P.RUNS / "mrifree_pet/results/all_runs_per_fold.csv")
OUT = (P.RUNS / "mrifree_pet/results/rank_vs_thesis.csv")
COLS = ["accuracy", "weighted_f1", "auc", "ece", "brier"]
TASK = {"AD/CN": "Binary_AD", "MCI/CN": "Binary_MCI", "3-class": "Multiclass",
        "AD/MCI": "Binary_MCI_AD"}
LOWER_BETTER = {"ece", "brier"}


def parse_old():
    rows, block = [], None
    for line in OLD_TEX.read_text().splitlines():
        m = re.search(r"\\textbf\{(ADNI|AIBL|OASIS), ([^}]+)\}\}", line)
        if m:
            block = (m.group(1).lower(), TASK[m.group(2)])
            continue
        if block and line.strip().startswith(r"\quad"):
            name = re.sub(r"~\\cite\{[^}]*\}|\\textbf\{|\}|\\quad", "", line.split("&")[0]).strip()
            vals = re.findall(r"(\d\.\d+)\\,\$\\pm\$", line)
            if len(vals) == 5:
                rows.append({"cohort": block[0], "task": block[1], "method": name,
                             **{c: float(v) for c, v in zip(COLS, vals)}})
    return pd.DataFrame(rows)


def ranks(df, source):
    out = []
    for (c, t), g in df.groupby(["cohort", "task"]):
        g = g.set_index("method")
        if "GUIDE (ours)" not in g.index:
            continue
        row = {"source": source, "cohort": c, "task": t, "n_methods": len(g)}
        for m in ["accuracy", "auc", "ece"]:
            r = g[m].rank(ascending=m in LOWER_BETTER, method="min")
            row[f"{m}_rank"] = int(r["GUIDE (ours)"])
            best = g[m].min() if m in LOWER_BETTER else g[m].max()
            row[f"{m}_guide"] = round(g.loc["GUIDE (ours)", m], 3)
            row[f"{m}_gap_to_best"] = round(abs(g.loc["GUIDE (ours)", m] - best), 3)
        out.append(row)
    return pd.DataFrame(out)


def main():
    old = parse_old()
    new = pd.read_csv(NEW).groupby(["cohort", "task", "method"])[COLS].mean().reset_index()
    r = pd.concat([ranks(old, "thesis"), ranks(new, "mrifree")], ignore_index=True)
    order = {t: i for i, t in enumerate(TASK.values())}
    r["_o"] = r.task.map(order)
    r = r.sort_values(["cohort", "_o", "source"], ascending=[True, True, False]).drop(columns="_o")
    r.to_csv(OUT, index=False)
    print(r.to_string(index=False))
    print("\nMean rank (accuracy / AUC), cohorts in both (ADNI, AIBL, OASIS):")
    for s in ["thesis", "mrifree"]:
        x = r[(r.source == s) & r.cohort.isin(["adni", "aibl", "oasis"])]
        print(f"  {s}: {x.accuracy_rank.mean():.2f} / {x.auc_rank.mean():.2f}  (n={len(x)})")
    print("saved", OUT)


if __name__ == "__main__":
    main()
