"""Compare GUIDE with and without the tracer one-hot (run_trainjoint_mrifree_tracer_test.sh).

Reads the "Test metrics" block of every train.log and writes
    runs/mrifree_pet/tracer_onehot_test/summary_per_fold.csv
    runs/mrifree_pet/tracer_onehot_test/summary.csv
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

BASE = (P.RUNS / "mrifree_pet/tracer_onehot_test")
METRICS = ["accuracy", "weighted_f1", "auc", "ece", "brier"]
pat = re.compile(r"v7joint_mrifree_(\w+?)_label(\w+?)_clinical.*_fold(\d)")

rows = []
for log in sorted(BASE.glob("*/*/train.log")):
    m = pat.search(log.parent.name)
    text = log.read_text()
    if "Test metrics:" not in text:
        continue
    block = text.split("Test metrics:")[1]
    vals = {k: float(v) for k, v in re.findall(r"^\s+(\w+): ([-\d.eE]+)", block, re.M)}
    rows.append({"variant": log.parent.parent.name, "cohort": m.group(1), "task": m.group(2),
                 "fold": int(m.group(3)), **{k: vals.get(k, np.nan) for k in METRICS}})
df = pd.DataFrame(rows)
df.to_csv(BASE / "summary_per_fold.csv", index=False)

wide = df.pivot_table(index=["cohort", "task", "fold"], columns="variant", values=METRICS)
out = []
for (cohort, task), g in wide.groupby(level=[0, 1]):
    r = {"cohort": cohort, "task": task, "folds": len(g)}
    for k in ("accuracy", "auc"):
        a, b = g[(k, "onehot")], g[(k, "notracer")]
        r[f"{k}_onehot"] = f"{a.mean():.3f} ± {a.std():.3f}"
        r[f"{k}_notracer"] = f"{b.mean():.3f} ± {b.std():.3f}"
        r[f"{k}_diff"] = round(float((a - b).mean()), 3)
    out.append(r)
pair = wide.dropna()
for k in ("accuracy", "auc"):
    d = pair[(k, "onehot")] - pair[(k, "notracer")]
    p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
    out.append({"cohort": "ALL", "task": "ALL", "folds": len(d),
                f"{k}_onehot": f"{pair[(k, 'onehot')].mean():.3f}",
                f"{k}_notracer": f"{pair[(k, 'notracer')].mean():.3f}",
                f"{k}_diff": round(float(d.mean()), 3), f"{k}_wilcoxon_p": round(float(p), 3),
                f"{k}_onehot_better_folds": int((d > 0).sum()), f"{k}_notracer_better_folds": int((d < 0).sum())})
summary = pd.DataFrame(out)
summary.to_csv(BASE / "summary.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(summary.to_string(index=False))
