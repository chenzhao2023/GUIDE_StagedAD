"""Thesis-style tables and figure for the MRI-free PET pipeline (run_mrifree_pet_pipeline.sh).

Inputs, all under runs/mrifree_pet/:
  checkpoints_v7_cvae_joint/   GUIDE runs           baselines/<model>/<cohort>/   eight baselines
  results/gate_sweep_cave_fill_noauditor_mrifree.csv  results/missing_modality_cave_fill_mrifree.csv
Outputs in results/:
  baselines_accuracy.csv   (Section "Comparison with baselines", plus AD/MCI as in the appendix)
  baselines_full_metrics.csv  (accuracy, weighted F1, AUC, ECE, Brier: appendix metrics)
  gate_eta05.csv           (Table "Operating point eta = 0.5")
  ablation_cave.csv        (Table "missing imaging modalities", Wilcoxon CVAE vs zero fill)
  gate_curves.png          (Figure "accuracy against measured modalities")
Same computations as the thesis: Clinical = always_clinical_gen, GUIDE = gate accuracy at
eta = 0.5, All = always_full; Wilcoxon is scipy's default two-sided signed-rank test.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = (P.RUNS / "mrifree_pet")
RES = ROOT / "results"
COHORTS = [("adni", "ADNI"), ("aibl", "AIBL"), ("nacc", "NACC"), ("oasis", "OASIS")]
TASKS = [("Binary_AD", "AD/CN"), ("Binary_MCI", "MCI/CN"), ("Multiclass", "3-class"),
         ("Binary_MCI_AD", "AD/MCI")]
MAIN_TASKS = TASKS[:3]
METHODS = [("mlp", "MLP"), ("resnet", "ResNet-MLP"), ("snn", "SNN"), ("tabnet", "TabNet"),
           ("three_mt", "3MT"), ("mmformer", "mmFormer"), ("qiu_fusion", "FCN+MLP"),
           ("edl_referral", "EDL Referral")]
METRICS = ["accuracy", "weighted_f1", "auc", "ece", "brier"]


def collect_results():
    rows = []
    for d, _ in COHORTS:
        for p in (ROOT / "checkpoints_v7_cvae_joint").glob(f"v7joint_mrifree_{d}_label*/results.json"):
            r = json.loads(p.read_text())
            rows.append({"method": "GUIDE (ours)", "cohort": d, "task": r["label_mode"],
                         "fold": r["fold"], **{m: r["test"].get(m) for m in METRICS}})
        for key, name in METHODS:
            for p in (ROOT / "baselines" / key / d).glob("*/results.json"):
                r = json.loads(p.read_text())
                rows.append({"method": name, "cohort": d, "task": r["label_mode"],
                             "fold": r["fold"], **{m: r["test"].get(m) for m in METRICS}})
    return pd.DataFrame(rows, columns=["method", "cohort", "task", "fold"] + METRICS)


def pm(x):
    return f"{x.mean():.3f} ± {x.std():.3f}" if len(x) else ""


def baselines_tables(df):
    order = [n for _, n in METHODS] + ["GUIDE (ours)"]
    acc, full = [], []
    for d, D in COHORTS:
        for meth in order:
            sub = df[(df.cohort == d) & (df.method == meth)]
            row = {"cohort": D, "method": meth}
            for t, T in TASKS:
                x = sub[sub.task == t]
                row[T] = pm(x.accuracy)
                row[f"{T} folds"] = len(x)
                frow = {"cohort": D, "method": meth, "task": T, "folds": len(x)}
                frow.update({m: pm(x[m].dropna()) for m in METRICS})
                full.append(frow)
            acc.append(row)
    acc = pd.DataFrame(acc)
    acc.to_csv(RES / "baselines_accuracy.csv", index=False)
    pd.DataFrame(full).to_csv(RES / "baselines_full_metrics.csv", index=False)
    print("\n=== Test accuracy, all modalities (mean ± std over 5 folds) ===")
    print(acc[["cohort", "method"] + [T for _, T in TASKS]].to_string(index=False))
    # Rank of GUIDE per cohort/task by mean accuracy
    print("\nGUIDE rank by mean accuracy (1 = best of 9):")
    for d, D in COHORTS:
        ranks = []
        for t, T in TASKS:
            means = df[(df.cohort == d) & (df.task == t)].groupby("method").accuracy.mean()
            if "GUIDE (ours)" in means:
                ranks.append(f"{T} {int(means.rank(ascending=False)['GUIDE (ours)'])}")
        print(f"  {D}: " + ", ".join(ranks))


def gate_tables():
    g = pd.read_csv(RES / "gate_sweep_cave_fill_noauditor_mrifree.csv")
    m = g.groupby(["dataset", "label_mode", "gate_quantile"]).mean(numeric_only=True).reset_index()
    rows = []
    for d, D in COHORTS:
        for t, T in MAIN_TASKS:
            x = m[(m.dataset == d) & (m.label_mode == t) & ((m.gate_quantile - 0.5).abs() < 1e-9)]
            if x.empty:
                continue
            x = x.iloc[0]
            clin, gate, full = x.always_clinical_gen, x.accuracy, x.always_full
            rows.append({"cohort": D, "task": T, "mod": round(x.mean_modalities, 2),
                         "mri": round(x.mri_usage, 2), "pet": round(x.pet_usage, 2),
                         "clinical": round(clin, 3), "guide": round(gate, 3), "all": round(full, 3),
                         "gain_recovered": round((gate - clin) / (full - clin), 2)
                         if abs(full - clin) > 1e-9 else np.nan})
    t = pd.DataFrame(rows)
    t.to_csv(RES / "gate_eta05.csv", index=False)
    print("\n=== Operating point eta = 0.5 (mean over 5 folds) ===")
    print(t.to_string(index=False))
    print(f"mean modalities over all settings: {t['mod'].mean():.2f}, "
          f"MRI {t['mri'].mean():.2f}, PET {t['pet'].mean():.2f}")
    return m


def majority_rate(cohort):
    s = pd.read_csv(str(P.package(cohort) / "samples.csv"),
                    usecols=["DIAGNOSIS"])
    v = s.DIAGNOSIS.value_counts()
    return v.get("CN", 0) / (v.get("CN", 0) + v.get("MCI", 0))


def gate_figure(m):
    BLUE, MUTED, INK = "#2a78d6", "#6b6b68", "#1f2a30"
    plt.rcParams.update({"font.family": "serif", "font.size": 5.5})
    fig, axes = plt.subplots(len(COHORTS), 3, figsize=(3.5, 1.3 * len(COHORTS)), sharex=True)
    for r, (d, D) in enumerate(COHORTS):
        for c, (t, T) in enumerate(MAIN_TASKS):
            ax = axes[r, c]
            x = m[(m.dataset == d) & (m.label_mode == t)].sort_values("mean_modalities")
            ax.plot(x.mean_modalities, x.accuracy, color=BLUE, lw=1.2)
            ends = x[x.gate_quantile.isin([0.0, 1.0])]
            ax.plot(ends.mean_modalities, ends.accuracy, "o", ms=2.8, color=BLUE,
                    mec="white", mew=0.6, zorder=5)
            if t == "Binary_MCI":
                v = majority_rate(d)
                ax.axhline(v, color=MUTED, lw=0.7, ls=":")
            ax.set_xlim(0.95, 3.05)
            ax.set_xticks([1, 2, 3])
            ax.grid(axis="y", color="#e6e5e1", lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=INK, length=1.5, pad=1.5, labelsize=5)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            if r == 0:
                ax.set_title(T, fontsize=6.5, fontweight="bold", pad=3)
            if c == 0:
                ax.set_ylabel(D, fontsize=6.5, fontweight="bold", labelpad=2)
    fig.subplots_adjust(left=0.16, right=0.99, bottom=0.075, top=0.95, hspace=0.2, wspace=0.42)
    fig.text(0.575, 0.012, "Measured modalities per subject", ha="center", fontsize=6)
    fig.text(0.012, 0.49, "Test accuracy", va="center", rotation=90, fontsize=6)
    fig.savefig(RES / "gate_curves.png", dpi=300)
    print("saved", RES / "gate_curves.png", "(dotted line: always predicting CN on MCI/CN)")


def ablation_table():
    a = pd.read_csv(RES / "missing_modality_cave_fill_mrifree.csv")
    a = a[a.label_mode.isin([t for t, _ in MAIN_TASKS])]
    names = {"clinical": "Clinical", "clinical+mri": "Clinical + MRI", "clinical+pet": "Clinical + PET"}
    rows = []
    for d, D in COHORTS + [(None, "All four cohorts")]:
        sub = a if d is None else a[a.dataset == d]
        for s, S in names.items():
            x = sub[sub.scenario == s]
            try:
                p = wilcoxon(x.accuracy_generated, x.accuracy_zero).pvalue
            except ValueError:
                p = np.nan
            rows.append({"cohort": D, "available": S, "folds": len(x),
                         "cvae": round(x.accuracy_generated.mean(), 3),
                         "zero_fill": round(x.accuracy_zero.mean(), 3),
                         "masked": round(x.accuracy_masked.mean(), 3),
                         "p_cvae_vs_zero": round(p, 3),
                         "cvae_better_folds": int((x.accuracy_generated > x.accuracy_zero).sum())})
    t = pd.DataFrame(rows)
    t.to_csv(RES / "ablation_cave.csv", index=False)
    print("\n=== Missing imaging modalities: CVAE vs zero fill vs masked ===")
    print(t.to_string(index=False))


def cohort_table():
    """Thesis Table "Cohort composition after alignment"."""
    rows = []
    for d, D in COHORTS:
        s = json.loads(Path(str(P.package(d) / "stats.json")).read_text())
        dx = s["diagnosis"]
        rows.append({"cohort": D, "subjects": s["subjects"], "samples": s["samples"],
                     "CN": dx.get("CN", 0), "MCI": dx.get("MCI", 0), "AD": dx.get("AD", 0),
                     "majority_rate_MCI_CN": round(majority_rate(d), 3)})
    t = pd.DataFrame(rows)
    t.to_csv(RES / "cohorts.csv", index=False)
    print("\n=== Cohort composition ===")
    print(t.to_string(index=False))


def gate_text_numbers(m):
    """Numbers quoted in the text of the stepwise-acquisition section: measured modalities
    needed to reach 90% of the gain from clinical-only to all modalities, and the first operating
    point that reaches the full-modality accuracy (on the fold-averaged curve)."""
    rows = []
    for d, D in COHORTS:
        for t, T in MAIN_TASKS:
            x = m[(m.dataset == d) & (m.label_mode == t)].sort_values("mean_modalities")
            clin, full = x.always_clinical_gen.iloc[0], x.always_full.iloc[0]
            target = clin + 0.9 * (full - clin)
            hit90 = x[x.accuracy >= target]
            hitfull = x[x.accuracy >= full - 1e-9]
            rows.append({
                "cohort": D, "task": T, "clinical": round(clin, 3), "all": round(full, 3),
                "mods_for_90pct_gain": round(hit90.mean_modalities.iloc[0], 2) if len(hit90) else np.nan,
                "mods_reaching_full": round(hitfull.mean_modalities.iloc[0], 2) if len(hitfull) else np.nan,
                "acc_at_that_point": round(hitfull.accuracy.iloc[0], 3) if len(hitfull) else np.nan,
                "pet_at_that_point": round(hitfull.pet_usage.iloc[0], 2) if len(hitfull) else np.nan})
    t = pd.DataFrame(rows)
    t.to_csv(RES / "gate_text_numbers.csv", index=False)
    print("\n=== Gate curve: modalities needed for 90% of the gain / to reach full accuracy ===")
    print(t.to_string(index=False))


def train_val_gap():
    """Discussion: the gates are fitted on the classifier's own training subjects, where its
    accuracy is higher than on validation subjects. Full-modality accuracy, eval mode."""
    import sys
    import torch
    sys.path.insert(0, str(P.TRAINING))
    import full_pipeline as fp
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for d, D in COHORTS:
        for t, T in MAIN_TASKS:
            for fold in range(5):
                C = fp.load_components("v7joint_mrifree", d, t, fold, device, gate_version="v2")
                acc = {}
                for split in ("train", "val"):
                    y, p = [], []
                    with torch.no_grad():
                        for b in C["loaders"][split]:
                            pr, _, _ = fp._forward(
                                C["udd"], b["pet_features"].to(device),
                                b["clinical_features"].to(device),
                                b["clinical_missing_mask"].to(device),
                                b["mri_aseg_features"].to(device), [True, True, True])
                            p.append(pr.argmax(1).cpu().numpy())
                            y.append(b["label_code"].numpy())
                    acc[split] = float((np.concatenate(p) == np.concatenate(y)).mean())
                rows.append({"cohort": D, "task": T, "fold": fold, **acc})
    t = pd.DataFrame(rows)
    s = t.groupby(["cohort", "task"])[["train", "val"]].mean()
    s["gap"] = s.train - s.val
    s = s.round(3).reset_index()
    s.to_csv(RES / "train_val_gap.csv", index=False)
    print("\n=== Full-modality accuracy on training vs validation subjects (eval mode) ===")
    print(s.to_string(index=False))
    print(f"gap range {s.gap.min():.3f} to {s.gap.max():.3f}")


def main():
    df = collect_results()
    df.to_csv(RES / "all_runs_per_fold.csv", index=False)
    cohort_table()
    baselines_tables(df)
    if (RES / "gate_sweep_cave_fill_noauditor_mrifree.csv").exists():
        m = gate_tables()
        gate_figure(m)
        gate_text_numbers(m)
    if (RES / "missing_modality_cave_fill_mrifree.csv").exists():
        ablation_table()
    train_val_gap()


if __name__ == "__main__":
    main()
