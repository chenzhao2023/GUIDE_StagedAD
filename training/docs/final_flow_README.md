# Final Flow — the complete UDD decision loop

End-to-end implementation and evaluation of the stepwise pipeline from proposal Figure 1:
start from the cheap clinical anchor, and only order an expensive scan when the model's own
uncertainty says the current evidence is not enough.

```
Stage 0   clinical only                    -> ŷ⁰, u₀
          gate_clin2mri says stop?          -> answer ŷ⁰        cost: clinical
Stage 1   acquire MRI
          SVM auditor: homogeneous -> use the real MRI
                       conflicting -> CAVE reconstructs it instead
          fuse (Dempster-Shafer)            -> ŷ¹, u₁
          gate_mri2pet says stop?           -> answer ŷ¹        cost: clinical + MRI
Stage 2   acquire PET, same audit / reconstruct
          fuse                              -> ŷ²               cost: all three
```

Nothing is trained during evaluation — every component is frozen and this is pure inference.

## Coverage

**2 model families x 3 datasets x 4 tasks x 5 folds = 120 combinations**, each with its own
UDD checkpoint, CVAE, SVM auditor and two gates.

| | |
|---|---|
| Families | `tk1` (UDD trained without a CVAE, paired with the separately trained one), `v7joint` (UDD and CVAE trained jointly, CVAE embedded in the checkpoint) |
| Datasets | ADNI, OASIS, AIBL |
| Tasks | `Multiclass` (CN/MCI/AD), `Binary_AD` (NC vs AD), `Binary_MCI` (NC vs MCI), `Binary_MCI_AD` (AD vs MCI) |
| Folds | 5, subject-level splits |

Both families are run deliberately: the missing-modality ablation found the *separate*
pairing significantly better (+0.0102, p=0.013), while proposal 4.7 specifies joint training.
The full loop arbitrates.

## Two gate versions

The acquisition gate exists in two versions. **Both are kept** — v1 is what the earlier
results were produced with, and the notebook compares them directly.

| | v1 (`model/UDD/v7/stepwise_gate.py`, fitted by `training_framework/svm/train_stepwise_gate.py`) | v2 (`gate_v2.py`, `train_gate_v2.py`) |
|---|---|---|
| Input | fused `u` only (1 feature) | `u_fused`, `margin`, `entropy`, `max_prob`, `u_clinical`, `u_mri`, `u_pet` (7) |
| Parameters | 2 (`w`, `b`) | 8, with a fitted standardiser |
| Training label | continue if the current stage is **wrong** | continue only if the current stage is wrong **and the next modality makes it right** |
| Output spread | 0.30 (`[0.369, 0.673]`) | 0.82 median across all 240 gates |

**The label is the substantive fix.** v1 asked the gate to order a scan for every subject it
was currently getting wrong, including those the extra modality would not have rescued
either. Averaged over all 240 gates, that is 137 "continue" labels per fold of which only 93
are actually rescuable — **32% of the ordered scans could not have changed the answer.**
v2 labels only the 93.

The spread matters for a different reason: v1's output was compressed into a narrow band, so
a uniform threshold sweep was blind — 8 of 11 thresholds changed nothing, and PET usage fell
off a cliff between two adjacent ones (91.3% at 0.4 → 15.0% at 0.5 → 4.7% at 0.6). Thresholds
are therefore set from **quantiles of the gate's own score distribution on the validation
split**, applied to test. Cutting at quantile *q* lets through 1−*q* of subjects by
construction, so the cost axis is controlled rather than merely observed.

Each gate is cut at **its own** quantile. `gate_clin2mri` and `gate_mri2pet` see different
inputs and land on different score distributions, so one shared number sits at a different
quantile in each; `run_pipeline` accepts a `{"c2m": ..., "m2p": ...}` mapping for this.

## Files

| Path | What it is |
|---|---|
| `full_pipeline.py` | The loop itself: component loading, stage logic, per-sample records, summaries, control baselines, and the two quantile→threshold helpers. Imported by the runners and the notebook. |
| `gate_v2.py` | The v2 gate module and its feature builder. |
| `train_gate_v2.py` | Fits one v2 gate pair for one combination. |
| `run_train_gates_v2.sh` | Fits all 240 v2 gates. |
| `run_full_pipeline_eval.py` | The v1 evaluation: 120 combinations, uniform threshold sweep, ablations. Produces `results/v1/`. |
| `run_sweep_2d.py` | The v2 evaluation: the 2-D quantile sweep and the four ablation arms. Produces `results/v2/`. |
| `evaluate_full_pipeline.ipynb` | Reads `results/` and produces the tables and figures. |

## `components/`

Each artefact is bound to one specific UDD checkpoint and is **not** interchangeable between
model families, tasks or folds:

- `svm_auditors_{tk1,v7joint}/` — 60 `.pkl` each. RBF-SVM over
  `I = [Δ(x), S_var, self_conf, neighbor_conf]`; every term is computed by running that UDD,
  so the decision boundary lives in that model's output space.
- `gates_{tk1,v7joint}/` — 120 `.pt` each, the v1 gates.
- `gates_v2_{tk1,v7joint}/` — 120 `.pt` each, the v2 gates. Same naming, so the two versions
  sit side by side and `component_paths(..., gate_version=)` picks between them.

This binding is why the 6 auditors and 14 gates that existed before could not be reused: they
were fitted against the retired v2/tok4 family, the old merged `Binary` label, and fold0 only.
Measured uncertainty differs by 35% between the old family and `v7joint`, so the old gates
would fire at systematically wrong points.

## `results/`

`results/v1/` holds the first pass (v1 gates, uniform thresholds); `results/v2/` the second
(v2 gates, quantile thresholds, 2-D sweep). `results/logs/` holds the training logs.

| File | Contents |
|---|---|
| `pipeline_records.csv` | One row per test sample: stage it stopped at, prediction, true label, correctness, `u` at each stage, audit verdicts, whether CAVE was substituted. |
| `pipeline_summary.csv` | One row per combination: stage distribution, MRI/PET usage, accuracy / F1 / ECE / Brier, audit conflict rates, and that task's **majority-class baseline**. |
| `threshold_sweep.csv` (v1) / `sweep_2d.csv` (v2) | v1 sweeps the gate alone over 11 uniform thresholds. v2 sweeps **both knobs**: 9 gate quantiles × 5 auditor quantiles = 45 operating points per combination, which also shows whether the two interact. |
| `modality_usage.csv` | The headline cost table: what fraction of subjects needed no scan, MRI, or PET. |
| `ablation.csv` | The four arms below. |
| `control_baselines.csv` | `always_full`, `always_clinical`, and **`random_matched`**. |

**Cost is reported as modality usage, not currency.** No price assumption is baked in, so the
statement holds regardless of what scans cost at any particular site.

### The ablation arms

An earlier version of this table listed `full` / `no_auditor` / `no_cave` / `gates_only` and
three of them printed the *same number* (0.6769). CAVE only fires when the auditor objects, so
switching off either flag removes all substitution and all three collapse to "use the real
measurement". The two booleans are now one `audit_mode`, giving four arms that genuinely differ:

| arm | what happens to an acquired modality | isolates |
|---|---|---|
| `auditor` | audited; conflicting → CAVE reconstructs it | the complete mechanism |
| `none` | always the real measurement | the upper reference |
| `always` | always CAVE's reconstruction | whether reconstructions beat measurements at all |
| `random` | flagged conflicting at random, at the auditor's own rate | **whether the auditor picks the right subjects** |

`random` is the auditor's counterpart to `random_matched`: it substitutes just as often but
chooses blindly, so if it matches or beats `auditor`, the auditor is not selecting meaningfully.

**`random_matched` is the decisive control for the gates.** It spends exactly as much as the
learned policy, so any accuracy difference is attributable to whether uncertainty selected the
right subjects. If the loop cannot beat it, the mechanism is not doing its job.

## Reproducing

Components (each script skips work whose output already exists):

```bash
# 1. Backbones. Three tasks reuse their existing 135 checkpoints; only Binary_MCI_AD
#    needed training — 15 tk1 + 15 v7joint + 15 CVAE, per dataset x fold:
#      training_framework/main_model/train.py     --label_mode Binary_MCI_AD --epochs 1000
#      training_framework/main_model/train_v7.py  --label_mode Binary_MCI_AD --epochs 500 \
#                                                 --cvae_joint_training
#      training_framework/cave/train_cvae.py      --label_mode Binary_MCI_AD --epochs 1000
# 2. Auditors and v1 gates, per family x dataset x task x fold:
#      training_framework/svm/train_svm_auditor.py     -> components/svm_auditors_*/
#      training_framework/svm/train_stepwise_gate.py   -> components/gates_*/
# 3. v2 gates:
bash run_train_gates_v2.sh                      # 240 gates -> components/gates_v2_*/
```

Evaluation:

```bash
python run_full_pipeline_eval.py                # v1  -> results/v1/
python run_sweep_2d.py --gate_version v2        # v2  -> results/v2/
python run_sweep_2d.py --gate_version v2 --ablation_only   # ablations only, ~15 min
jupyter nbconvert --to notebook --execute --inplace evaluate_full_pipeline.ipynb
```

## Correctness checks

Part 1 of the notebook runs these before any result is read, and the loop was verified
against known values during development:

- With the auditor disabled (`audit_mode="none"`) and the threshold at 0, the pipeline
  reproduces the checkpoint's stored full-modality test accuracy **to the bit**
  (202/348 = 0.5804597701149425 on tk1/adni/Multiclass/fold0). This value was re-checked
  after the `audit_mode` rewrite and after the per-gate threshold change; both left it
  unchanged, which is the evidence that neither introduced a regression.
- The four ablation arms produce four distinct accuracies — the specific defect that
  motivated the rewrite, so it is asserted rather than assumed.
- Threshold 0 sends every subject to all three modalities; threshold 1 stops every subject at
  clinical. Both verified per-sample.
- Stage fractions sum to 1, usage follows from the stages, nobody receives PET without MRI,
  and usage falls monotonically as the threshold rises.
- Splits are rebuilt from each checkpoint's own `args` and asserted against the `subject_sets`
  stored inside it, so a silent split mismatch raises instead of inflating every number.
- Auditors that flag everything (or nothing) as conflicting are reported as inert rather than
  passed over.
