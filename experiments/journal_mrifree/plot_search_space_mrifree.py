"""MRI-free PET version of article_source/figures/tools/make_search_space.py.

Same panels and styling; each dot is one of the 250 Latin-hypercube configurations, y is its
three-class test accuracy averaged over the four cohorts (ADNI, AIBL, NACC, OASIS) and five folds.
Writes results/search_space_mrifree.{png,pdf}; the thesis figure is not touched.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
import importlib.util
import json
import re
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location("mss", str(P.PAPER_FIGURES / "make_search_space.py"))
mss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mss)

ROOT = (P.RUNS / "mrifree_pet")
COHORTS = ("adni", "aibl", "nacc", "oasis")


def load():
    rows = []
    for f in (ROOT / "grid_search_udd").glob("cfg*_*_fold*/results.json"):
        m = re.match(r"cfg(\d+)_(\w+)_fold(\d)$", f.parent.name)
        if m and m.group(2) in COHORTS:
            rows.append({"config_id": int(m.group(1)), "test": json.loads(f.read_text())["test"]["accuracy"]})
    acc = pd.DataFrame(rows).groupby("config_id").agg(test=("test", "mean"), n=("test", "size"))
    acc = acc[acc.n == 5 * len(COHORTS)]
    design = pd.read_csv(mss.ROOT / "lhs_design.csv").set_index("config_id")
    return design.join(acc, how="inner")


mss.load = load
mss.OUT = ROOT / "results" / "search_space_mrifree"
_savefig = mss.plt.Figure.savefig


def savefig(self, path, **kw):  # keep png and pdf side by side in results/
    _savefig(self, mss.OUT.with_suffix(Path(path).suffix), **kw)


mss.plt.Figure.savefig = savefig
mss.main()
