"""Hyperparameter sensitivity on the MRI-free PET data: the numbers of the thesis section
"Hyperparameter selection", computed the same way, from mrifree_pet/grid_search_udd.

Usage: summarize_gridsearch_udd_mrifree.py [--cohorts aibl nacc oasis]
Only configurations finished on all selected cohorts and folds are used.
Writes results/gridsearch_per_config_<cohorts>.csv and results/gridsearch_spearman_<cohorts>.csv.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
import argparse, json, re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = (P.RUNS / "mrifree_pet")
DESIGN = P.LHS_DESIGN

ap = argparse.ArgumentParser()
ap.add_argument("--cohorts", nargs="+", default=["adni", "aibl", "nacc", "oasis"])
cohorts = ap.parse_args().cohorts
design = pd.read_csv(DESIGN)
rows = []
for d in (ROOT / "grid_search_udd").glob("cfg*_fold*"):
    m = re.match(r"^cfg(\d+|preset)_(\w+)_fold(\d)$", d.name)
    f = d / "results.json"
    if m and m.group(2) in cohorts and f.exists():
        r = json.loads(f.read_text())
        rows.append({"cfg": m.group(1), "ds": m.group(2), "fold": int(m.group(3)),
                     "acc": r["test"]["accuracy"], "val": r["val"]["accuracy"], "ece": r["test"]["ece"]})
runs = pd.DataFrame(rows)
need = 5 * len(cohorts)
n = runs.groupby("cfg").size()
runs = runs[runs.cfg.isin(n[n == need].index)]
pre = runs[runs.cfg == "preset"]
runs = runs[runs.cfg != "preset"].assign(config_id=lambda x: x.cfg.astype(int))
pc = runs.groupby("config_id")[["acc", "val", "ece"]].mean().reset_index().merge(design, on="config_id")
print(f"cohorts {cohorts}: {len(pc)} complete configurations, preset runs {len(pre)}/{need}")
print(f"test acc over configs: min {pc.acc.min():.3f} max {pc.acc.max():.3f} mean {pc.acc.mean():.3f} sd {pc.acc.std():.4f}")
print(f"median fold-to-fold sd of one config in one cohort: {runs.groupby(['config_id', 'ds']).acc.std().median():.3f}")
axes = [c for c in design.columns if c != "config_id"]
sp = pd.DataFrame([{"axis": a, **{f"rho_{k}": stats.spearmanr(pc[a], pc[k])[0] for k in ("acc", "ece")},
                    **{f"p_bonf_{k}": min(1, stats.spearmanr(pc[a], pc[k])[1] * len(axes)) for k in ("acc", "ece")}}
                   for a in axes]).sort_values("p_bonf_acc")
print(sp.round(4).to_string(index=False))
for a in ("dim", "num_tokens", "depth", "batch_size"):
    print("mean acc by", a, pc.groupby(a).acc.mean().round(3).to_dict())
print("mean acc by lr quartile", pc.groupby(pd.qcut(pc.lr, 4, labels=[1, 2, 3, 4]), observed=True).acc.mean().round(3).to_dict())
a, b = (runs[runs.fold.isin(f)].groupby("config_id").acc.mean() for f in ([0, 1, 2], [3, 4]))
print(f"split-half r (folds 0-2 vs 3-4): {np.corrcoef(a, b)[0, 1]:.3f}")
best = pc.loc[pc.val.idxmax()]
print(f"preset: val {pre.val.mean():.3f} test {pre.acc.mean():.3f} ece {pre.ece.mean():.3f} | rank by val {(pc.val > pre.val.mean()).sum() + 1}, by test {(pc.acc > pre.acc.mean()).sum() + 1} of {len(pc) + 1}")
print(f"best by validation: cfg{int(best.config_id):03d} val {best.val:.3f} test {best.acc:.3f} ece {best.ece:.3f} | " + ", ".join(f"{x}={best[x]:g}" for x in axes))
k = ["ds", "fold"]
q = runs[runs.config_id == best.config_id].set_index(k).sort_index()
p0 = pre.set_index(k).sort_index()
for c in cohorts + [None]:
    x, y = (q, p0) if c is None else (q.loc[c], p0.loc[c])
    dv, dt = x.val - y.val, x.acc - y.acc
    print(f"  best-by-val minus preset, {c or 'all'}: val {dv.mean():+.3f} (SE {dv.std(ddof=1)/np.sqrt(len(dv)):.3f}) test {dt.mean():+.3f} (SE {dt.std(ddof=1)/np.sqrt(len(dt)):.3f})" + (f" Wilcoxon p test {stats.wilcoxon(dt).pvalue:.3f}" if c is None else ""))
for c in cohorts:
    g = runs[runs.ds == c].groupby("config_id")[["val", "acc"]].mean()
    w = g.val.idxmax()
    z = pre[pre.ds == c]
    print(f"  {c}: own best by val cfg{w:03d} val {g.val[w]:.3f} test {g.acc[w]:.3f} | preset val {z.val.mean():.3f} test {z.acc.mean():.3f}")
tag = "_".join(cohorts)
pc.to_csv(ROOT / "results" / f"gridsearch_per_config_{tag}.csv", index=False)
sp.to_csv(ROOT / "results" / f"gridsearch_spearman_{tag}.csv", index=False)
