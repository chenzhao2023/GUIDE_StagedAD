"""Random search (hyperparameter sensitivity) on the MRI-free PET packages: ADNI, AIBL, NACC, OASIS.

Same design and protocol as the thesis search (run_gridsearch_udd.sh / run_gridsearch_udd_aibl_aseg.py):
the 250 Latin-hypercube configurations of runs/grid_search_udd/lhs_design.csv (read
only), three-class task, 5 folds, up to 500 epochs with early stopping after 100 epochs without
validation improvement, checkpoint discarded. The preset configuration (thesis Table 3) is trained
under the same protocol (cfgpreset_<cohort>_fold#).
Data: data/mrifree_pet_packages/<cohort>_notracer (no tracer one-hot), as in the main experiments.
Runs go to runs/mrifree_pet/grid_search_udd/cfg###_<cohort>_fold#.
Jobs are ordered preset first, then configuration by configuration, so any finished prefix is a
valid random sample covering all selected cohorts (--cohorts). Finished runs (results.json present) are skipped.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PY = P.PYTHON
TRAIN = str(P.TRAINING / "train_v7.py")
OUT = (P.RUNS / "mrifree_pet/grid_search_udd")
DESIGN = P.LHS_DESIGN
COHORTS = ("aibl", "nacc", "oasis")
PRESET = dict(dim=64, depth=2, num_tokens=1, batch_size=32, lambda_epochs=50, cvae_latent_dim=64,
              lr=5e-5, weight_decay=1e-5, dropout=0.2, cvae_weight=0.1, cvae_beta=1.0,
              cvae_gamma=0.1, cvae_joint_drop_prob=0.3)


def command(cfg, cohort, fold, out_dir, epochs):
    return [PY, TRAIN, "--dataset", "table", "--data_dir", str(P.package(cohort)),
            "--modalities", "clinical,mri,pet", "--label_mode", "Multiclass",
            "--epochs", str(epochs), "--early_stop_patience", "100",
            "--batch_size", str(int(cfg["batch_size"])), "--lr", str(cfg["lr"]),
            "--weight_decay", str(cfg["weight_decay"]), "--seed", "42",
            "--dim", str(int(cfg["dim"])), "--depth", str(int(cfg["depth"])), "--heads", "4",
            "--num_tokens", str(int(cfg["num_tokens"])), "--dropout_rate", str(cfg["dropout"]),
            "--attention_dropout", str(cfg["dropout"]),
            "--lambda_epochs", str(int(cfg["lambda_epochs"])), "--normalize",
            "--n_splits", "5", "--fold", str(fold), "--use_cvae", "--cvae_joint_training",
            "--cvae_weight", str(cfg["cvae_weight"]), "--cvae_beta", str(cfg["cvae_beta"]),
            "--cvae_gamma", str(cfg["cvae_gamma"]), "--cvae_latent_dim", str(int(cfg["cvae_latent_dim"])),
            "--cvae_hidden_dim", "256",
            "--cvae_joint_drop_pet_prob", str(cfg["cvae_joint_drop_prob"]),
            "--cvae_joint_drop_mri_prob", str(cfg["cvae_joint_drop_prob"]),
            "--discard_checkpoint", "--output_dir", str(out_dir)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cohorts", nargs="+", default=list(COHORTS),
                    choices=["adni", "aibl", "nacc", "oasis"])
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--limit", type=int, default=None, help="only the first N jobs (smoke test)")
    args = ap.parse_args()

    jobs = []
    for ds in args.cohorts:
        for f in range(5):
            jobs.append((PRESET, ds, f, args.out / f"cfgpreset_{ds}_fold{f}"))
    with open(DESIGN) as fh:
        for row in csv.DictReader(fh):
            cfg = {k: float(v) for k, v in row.items()}
            for ds in args.cohorts:
                for f in range(5):
                    jobs.append((cfg, ds, f, args.out / f"cfg{int(cfg['config_id']):03d}_{ds}_fold{f}"))
    jobs = [j for j in jobs if not (j[3] / "results.json").exists()][: args.limit]
    print(f"{len(jobs)} runs to do, {args.workers} at a time", flush=True)

    def run(job):
        cfg, ds, f, out = job
        log = Path(str(out) + ".log")
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w") as fh:
            rc = subprocess.call(command(cfg, ds, f, out, args.epochs), stdout=fh, stderr=subprocess.STDOUT)
        if rc == 0:
            log.unlink()
        print(("OK   " if rc == 0 else "FAIL ") + out.name, flush=True)
        return rc

    with ThreadPoolExecutor(args.workers) as ex:
        rcs = list(ex.map(run, jobs))
    print(f"done: {rcs.count(0)} ok, {len(rcs) - rcs.count(0)} failed", flush=True)


if __name__ == "__main__":
    main()
