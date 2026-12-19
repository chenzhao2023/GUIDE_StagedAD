"""MRI-free PET version (four cohorts) of make_appendix_longtable.py, journal format only.

Reads runs/mrifree_pet/results/all_runs_per_fold.csv (one row per method, cohort,
task and fold, written by summarize_mrifree_pet_pipeline.py) and writes
figures/appendix_longtable_mrifree.tex in the same layout as appendix_longtable.tex. Refuses to
write while any method/cohort/task has fewer than five folds.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import make_appendix_longtable as base

SRC = (P.RUNS / "mrifree_pet/results/all_runs_per_fold.csv")
OUT = (P.FIGURES / "appendix_longtable_mrifree.tex")
DATASETS = [("adni", "ADNI"), ("aibl", "AIBL"), ("nacc", "NACC"), ("oasis", "OASIS")]
METHOD_KEY = {"MLP": "mlp", "ResNet-MLP": "resnet", "SNN": "snn", "TabNet": "tabnet", "3MT": "three_mt",
              "mmFormer": "mmformer", "FCN+MLP": "qiu_fusion", "EDL Referral": "edl_referral",
              "GUIDE (ours)": "udd_joint"}


def main():
    df = pd.read_csv(SRC).rename(columns={"cohort": "dataset"})
    df["model"] = df.method.map(METHOD_KEY)
    assert df.model.notna().all(), df.method.unique()
    keys = [k for k, _ in base.METRICS]
    need = pd.MultiIndex.from_product([base.MODELS, [d for d, _ in DATASETS], [t for t, _ in base.TASKS]])
    n = df.groupby(["model", "dataset", "task"]).fold.nunique().reindex(need, fill_value=0)
    if (n < 5).any():
        print("not complete yet:\n", n[n < 5].to_string())
        sys.exit(1)
    mean = df.groupby(["model", "dataset", "task"])[keys].mean()
    std = df.groupby(["model", "dataset", "task"])[keys].std()
    nm = len(base.MODELS)
    body = []
    for di, (d, D) in enumerate(DATASETS):
        for ti, (t, T) in enumerate(base.TASKS):
            sub = mean.xs((d, t), level=[1, 2])
            best = {k: (sub[k].max() if hi else sub[k].min()) for k, hi in base.METRICS}
            for mi, m in enumerate(base.MODELS):
                cells = []
                for k, _ in base.METRICS:
                    v, s = mean.loc[(m, d, t), k], std.loc[(m, d, t), k]
                    txt = f"{v:.3f} \\pm {s:.3f}"
                    cells.append(f"$\\mathbf{{{txt}}}$" if np.isclose(v, best[k]) else f"${txt}$")
                # labels on the first row of each task group instead of \\multirow, whose label is
                # misplaced when the group crosses a page; \\\\* keeps each group of nm rows on one page
                ds_cell = D if mi == 0 else ""
                tk_cell = T if mi == 0 else ""
                name = base.NAMES[m] if m != "udd_joint" else "\\textbf{GUIDE (ours)}"
                end = " \\\\" if mi == nm - 1 else " \\\\*"
                body.append(f"    {ds_cell} & {tk_cell} & {name} & " + " & ".join(cells) + end)
            if ti < len(base.TASKS) - 1:
                body.append("    \\cmidrule(l){2-8}")
        if di < len(DATASETS) - 1:
            body.append("    \\midrule")
    tex = "\n".join([
        "\\begin{center}", "\\footnotesize",
        "\\begin{xltabular}{\\linewidth}{@{}l l L CCCCC@{}}",
        f"    \\caption{{{base.CAPTION}}}\\label{{tab:app_full}} \\\\",
        "    \\toprule", "    " + base.HEADER, "    \\midrule", "    \\endfirsthead", "",
        "    \\multicolumn{8}{l}{Table \\thetable\\ (Continued)} \\\\",
        "    \\toprule", "    " + base.HEADER, "    \\midrule", "    \\endhead",
        "    \\bottomrule", "    \\endlastfoot",
        *body, "\\end{xltabular}", "\\end{center}"])
    OUT.write_text(tex + "\n")
    print("wrote", OUT, f"({len(body)} rows)")


if __name__ == "__main__":
    main()
