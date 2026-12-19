"""Per cohort: does any searched configuration beat the preset one on VALIDATION accuracy?

Selection uses validation accuracy only (mean over the five folds of the three-class task).
Test accuracy is printed for information but never used to choose. All runs compared here were
trained under the same search protocol (early stopping, patience 100), including the preset
configuration (cfgpreset_*), so the comparison is like for like.

A searched configuration is only reported as better when its mean validation accuracy exceeds the
preset's by more than the fold-to-fold standard error of the difference (paired over folds);
otherwise the difference is within noise and the preset is kept.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = (P.RUNS / "grid_search_udd")


def load():
    rows = []
    for f in glob.glob(str(ROOT / "cfg*_*_fold*" / "results.json")):
        m = re.search(r"/(cfg\w+?)_(adni|oasis|aibl)_fold(\d)/", f)
        r = json.loads(Path(f).read_text())
        rows.append({"cfg": m.group(1), "ds": m.group(2), "fold": int(m.group(3)),
                     "val": r["val"]["accuracy"], "test": r["test"]["accuracy"]})
    return pd.DataFrame(rows)


def main():
    d = load()
    for ds, g in d.groupby("ds"):
        n = g.groupby("cfg").fold.nunique()
        g = g[g.cfg.isin(n[n == 5].index)]
        piv = g.pivot_table(index="cfg", columns="fold", values="val")
        tpiv = g.pivot_table(index="cfg", columns="fold", values="test")
        if "cfgpreset" not in piv.index:
            print(f"{ds}: preset not finished yet ({len(piv)} configs complete)")
            continue
        mean = piv.mean(1)
        best = mean.drop("cfgpreset").idxmax()
        diff = piv.loc[best] - piv.loc["cfgpreset"]
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        better = diff.mean() > se
        rank = int((mean > mean["cfgpreset"]).sum()) + 1
        print(f"\n== {ds}: {len(piv) - 1} searched configs complete")
        print(f"  preset      val {mean['cfgpreset']:.4f}  (rank {rank} of {len(piv)})"
              f"   test {tpiv.loc['cfgpreset'].mean():.4f}")
        print(f"  best search {best}  val {mean[best]:.4f}   test {tpiv.loc[best].mean():.4f}")
        print(f"  val difference {diff.mean():+.4f} +- {se:.4f} (SE over folds) -> "
              + ("BETTER on validation: consider re-running with it" if better
                 else "within noise: keep the preset"))


if __name__ == "__main__":
    main()
