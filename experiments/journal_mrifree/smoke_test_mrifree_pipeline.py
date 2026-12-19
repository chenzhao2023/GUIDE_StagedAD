"""Smoke test of every step of the MRI-free PET experiments, without touching real results.

Runs each step for all cohorts with 1-2 epochs into a temporary directory:
  splits    all 4 cohorts x 4 tasks x 5 folds: classes in every split, no subject overlap, finite data
  guide     train_v7.py, 4 cohorts x 4 tasks, fold 0        gates    train_gate_v2.py on those
  eval      gate sweep and CVAE/zero/mask ablation           baselines  8 models x 4 cohorts x 4 tasks
  search    extreme configurations of the random search      summary  both summary scripts
Usage: smoke_test_mrifree_pipeline.py --out <tmp dir> [--steps ...] [--workers 2]
Prints PASS/FAIL per item and "SMOKE DONE" at the end.
Data: the packages of paths.PACKAGES (set GUIDE_PACKAGES=<guide_code>/data/synthetic to test on the
synthetic data instead of the real cohorts).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
import argparse, csv, subprocess, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PY = P.PYTHON
COHORTS = ["adni", "aibl", "nacc", "oasis"]
TASKS = ["Multiclass", "Binary_AD", "Binary_MCI", "Binary_MCI_AD"]
TAG = "clinical_mri_pet_dim64_depth2_heads4_tok1_lr0.00005_bs32_drop0.2_seed42"
FLOW = str(P.TRAINING)
MAIN = str(P.TRAINING)
# header of the code snippets run in sub-processes: make paths.py and the code folders importable
HDR = f"import sys; sys.path.insert(0, {str(P.ROOT)!r}); import paths as P; P.add_code_paths()\n"
BASE = dict(mlp="MLP/train_mlp.py", resnet="ResNet/train_resnet.py", snn="SNN/train_snn.py",
            tabnet="TabNet/train_tabnet.py", edl_referral="EDLReferral/train_edl_referral.py",
            three_mt="ThreeMT/train_three_mt.py", mmformer="MMFormer/train_mmformer.py",
            qiu_fusion="QiuFusion/train_qiu_fusion.py")
pkg = lambda c: str(P.package(c))
run_name = lambda c, t: f"v7joint_mrifree_{c}_label{t}_{TAG}_fold0"
results = []


def sh(name, cmd, log):
    t = time.time()
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as fh:
        rc = subprocess.call([str(x) for x in cmd], stdout=fh, stderr=subprocess.STDOUT, cwd=str(P.ROOT))
    results.append((name, rc == 0))
    print(f"{'PASS' if rc == 0 else 'FAIL'} {name} ({time.time()-t:.0f}s)" + ("" if rc == 0 else f"  log: {log}"), flush=True)


def pool(items, workers):
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda a: sh(*a), items))


SPLITS = HDR + """
import numpy as np
from pathlib import Path
from dataloader import build_datasets_kfold
from train import get_label_config
c=sys.argv[1]; bad=0
for t in %r:
    lc=get_label_config(t); K=len(lc["class_names"])
    for f in range(5):
        ds,sub,info=build_datasets_kfold(dataset="table",data_dir=Path(sys.argv[2]),label_map=lc["label_map"],n_splits=5,fold=f,seed=42,normalize=True)
        s={k:set(v) for k,v in info["subject_sets"].items()}
        if s["train"]&s["test"] or s["train"]&s["val"] or s["val"]&s["test"]: print("OVERLAP",c,t,f); bad=1
        for m in ("pet_matrix","mri_matrix","clinical_matrix"):
            if not np.isfinite(getattr(ds,m)).all(): print("NONFINITE",c,t,f,m); bad=1
        for k,x in sub.items():
            y=np.array([int(ds[i]["label_code"]) for i in x.indices]); n=np.bincount(y,minlength=K)
            if n.min()<2: print("FEW SAMPLES",c,t,f,k,n.tolist()); bad=1
sys.exit(bad)
""" % (TASKS,)

EVAL = HDR + """
from pathlib import Path
import full_pipeline as fp
R=Path(sys.argv[1]); cfg=fp.FAMILY_CONFIG["v7joint_mrifree"]
cfg["ckpt_root"]=R/"checkpoints_v7_cvae_joint"; cfg["components_root"]=R/"components"
import importlib; m=importlib.import_module(sys.argv[2]); (R/"results").mkdir(exist_ok=True)
sys.argv=["x","--family","v7joint_mrifree","--datasets",*%r,"--folds","0","--tag","mrifree","--out_dir",str(R/"results")]
m.main()
""" % (COHORTS,)

SUMMARY = HDR + """
from pathlib import Path
import full_pipeline as fp
R=Path(sys.argv[1]); cfg=fp.FAMILY_CONFIG["v7joint_mrifree"]
cfg["ckpt_root"]=R/"checkpoints_v7_cvae_joint"; cfg["components_root"]=R/"components"
orig=fp.load_components
fp.load_components=lambda fam,d,t,f,dev,**k: orig(fam,d,t,0,dev,**k)   # only fold 0 exists here
import summarize_mrifree_pet_pipeline as s, compare_mrifree_ranks_vs_thesis as c
s.ROOT=R; s.RES=R/"results"; s.main()
df=s.collect_results(); assert df.method.nunique()==9 and df.cohort.nunique()==4 and len(df)==9*4*4, (len(df),df.groupby("method").size().to_dict())
c.NEW=R/"results"/"all_runs_per_fold.csv"; c.OUT=R/"results"/"rank_vs_thesis.csv"; c.main()
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--steps", nargs="+", default=["splits", "guide", "gates", "eval", "search", "baselines", "summary"])
    a = ap.parse_args()
    R, L = a.out, a.out / "logs"
    ck = R / "checkpoints_v7_cvae_joint"
    for step in a.steps:
        print(f"-- {step} {time.strftime('%H:%M:%S')}", flush=True)
        if step == "splits":
            pool([(f"splits {c}", [PY, "-c", SPLITS, c, pkg(c)], L / f"splits_{c}.log") for c in COHORTS], a.workers)
        elif step == "guide":
            pool([(f"guide {c} {t}", [PY, f"{MAIN}/train_v7.py", "--dataset", "table", "--data_dir", pkg(c),
                   "--modalities", "clinical,mri,pet", "--label_mode", t, "--epochs", 2, "--batch_size", 32,
                   "--lr", 0.00005, "--weight_decay", 0.00001, "--seed", 42, "--dim", 64, "--depth", 2, "--heads", 4,
                   "--num_tokens", 1, "--dropout_rate", 0.2, "--attention_dropout", 0.2, "--lambda_epochs", 50,
                   "--normalize", "--n_splits", 5, "--fold", 0, "--use_cvae", "--cvae_joint_training",
                   "--cvae_weight", 0.1, "--cvae_beta", 1.0, "--cvae_gamma", 0.1, "--cvae_latent_dim", 64,
                   "--cvae_hidden_dim", 256, "--cvae_joint_drop_pet_prob", 0.3, "--cvae_joint_drop_mri_prob", 0.3,
                   "--output_dir", ck / run_name(c, t)], L / f"guide_{c}_{t}.log") for c in COHORTS for t in TASKS], a.workers)
        elif step == "gates":
            pool([(f"gates {c} {t}", [PY, f"{FLOW}/train_gate_v2.py", "--ckpt_dir", ck / run_name(c, t),
                   "--output_dir", R / "components" / "gates_v2_v7joint_mrifree"], L / f"gates_{c}_{t}.log")
                  for c in COHORTS for t in TASKS], a.workers)
        elif step == "eval":
            for m in ("run_gate_sweep_cave_fill", "run_missing_modality_cave_fill"):
                sh(f"eval {m}", [PY, "-c", EVAL, R, m], L / f"{m}.log")
        elif step == "search":
            P.add_code_paths()
            import run_gridsearch_udd_mrifree as g
            rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(g.DESIGN))]
            size = lambda r: r["dim"] * r["depth"] * r["num_tokens"]
            pick = {"largest": max(rows, key=size), "smallest": min(rows, key=size),
                    "bs16_big": max((r for r in rows if r["batch_size"] == 16), key=size),
                    "bs64": max((r for r in rows if r["batch_size"] == 64), key=size),
                    "lr_max": max(rows, key=lambda r: r["lr"])}
            pool([(f"search {c} {n} cfg{int(r['config_id'])}", g.command(r, c, 0, R / "search" / f"{n}_{c}", 2),
                   L / f"search_{n}_{c}.log") for c in COHORTS for n, r in pick.items()], a.workers)
        elif step == "baselines":
            pool([(f"baseline {m} {c} {t}", [PY, f"{P.BASELINES}/{f}", "--dataset", "table", "--data_dir", pkg(c),
                   "--label_mode", t, "--fold", 0, "--epochs", 1, "--output_dir", R / "baselines" / m / c],
                   L / f"base_{m}_{c}_{t}.log") for m, f in BASE.items() for c in COHORTS for t in TASKS], a.workers)
        elif step == "summary":
            sh("summary scripts", [PY, "-c", SUMMARY, R], L / "summary.log")
    bad = [n for n, ok in results if not ok]
    print(f"SMOKE DONE: {len(results) - len(bad)} passed, {len(bad)} failed" + (": " + "; ".join(bad) if bad else ""), flush=True)


if __name__ == "__main__":
    main()
