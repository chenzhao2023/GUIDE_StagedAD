"""Compare GUIDE with and without the class-weighted loss on OASIS (MRI-free PET, no tracer).

unweighted : runs/mrifree_pet/tracer_onehot_test/notracer
weighted   : runs/mrifree_pet/classweight_test/classweighted
Writes classweight_test/summary_per_fold.csv and summary.csv.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = (P.RUNS / "mrifree_pet")
ARMS = {"unweighted": ROOT / "tracer_onehot_test" / "notracer",
        "weighted": ROOT / "classweight_test" / "classweighted"}
TASKS = ["Binary_MCI", "Multiclass"]
OUT = ROOT / "classweight_test"


def per_class_recall(run_dir):
    cm = pd.read_csv(run_dir / "test_confusion_matrix.csv", index_col=0)
    return {f"recall_{c}": cm.loc[c, c] / cm.loc[c].sum() for c in cm.index}


rows = []
for arm, base in ARMS.items():
    for task in TASKS:
        for run in sorted(base.glob(f"v7joint_mrifree_oasis_label{task}_*_fold*")):
            if not (run / "results.json").exists():
                continue
            r = json.loads((run / "results.json").read_text())
            t = r["test"]
            rows.append({"arm": arm, "task": task, "fold": r["fold"],
                         "accuracy": t["accuracy"], "macro_f1": t["macro_f1"],
                         "auc": t["auc"], **per_class_recall(run)})
df = pd.DataFrame(rows)
df.to_csv(OUT / "summary_per_fold.csv", index=False)

metrics = [c for c in df.columns if c not in ("arm", "task", "fold")]
summary = []
for task in TASKS:
    for arm in ARMS:
        d = df[(df.task == task) & (df.arm == arm)]
        row = {"task": task, "arm": arm, "folds": len(d)}
        for m in metrics:
            if d[m].notna().any():
                row[m] = f"{d[m].mean():.3f} ± {d[m].std():.3f}"
        summary.append(row)
s = pd.DataFrame(summary)
s.to_csv(OUT / "summary.csv", index=False)
print(s.to_string(index=False))

# Majority-class reference for each task (the test-set rate of always predicting CN).
for task in TASKS:
    d = df[(df.task == task) & (df.arm == "unweighted")]
    print(f"{task}: folds unweighted={len(d)}, "
          f"weighted={len(df[(df.task == task) & (df.arm == 'weighted')])}")
