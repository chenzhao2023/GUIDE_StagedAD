# UDD — Uncertainty-Driven Decision for Multi-modal Alzheimer's Diagnosis

Reference summary of every algorithm and component in this project: what each one does, why
it is there, and what the experiments have shown so far.

A Chinese walkthrough of the core model internals (with code excerpts) is kept alongside
this file in [`ARCHITECTURE_zh.md`](ARCHITECTURE_zh.md).

---

## 1. The problem

Diagnose Alzheimer's Disease (CN / MCI / AD) from three modalities of tabular features,
under two constraints that standard fusion models handle badly:

- **Missing modalities.** PET and MRI are expensive and often unavailable. Zero-filling them
  puts the model out of distribution, because it never saw an all-zero modality in training.
- **Cost.** A model that always demands PET is clinically unusable. The system should ask for
  an expensive scan only when the cheap evidence is genuinely inconclusive.

Clinical data is treated as the **anchor modality** — always available, lowest cost — with
MRI and PET as **neighbour modalities** acquired on demand.

### Data

| Dataset | Samples | Subjects | PET dim | Clinical dim | MRI dim |
|---|---|---|---|---|---|
| ADNI | 1824 | 675 | 708 | 37 | 335 |
| OASIS | 505 | 505 | 612 | 22 | 196 |
| AIBL | 489 | 352 | 708 | 37 | 12320 |

MRI features come from FreeSurfer `aseg` statistics (ADNI/OASIS) or from a region graph with
110 features per node across 109 nodes (AIBL). Splits are **subject-level**: every visit from
one patient lands in exactly one of train/val/test, so a subject in the test set never
appears in training. Three diagnostic tasks are run separately: `Multiclass` (CN/MCI/AD),
`Binary_AD` (CN vs AD), `Binary_MCI` (CN vs MCI); the binary tasks *drop* the third class
rather than merging it.

---

## 2. Core algorithms

### 2.1 Tabular tokenizer

Each modality is a fixed-length vector of a different size (708 / 37 / 335). A tokenizer
projects each into the same token-sequence shape so one transformer can consume all three:

```
LayerNorm(input_dim) → Linear(input_dim, num_tokens × dim) → reshape(B, num_tokens, dim)
→ LayerNorm(dim) → Dropout
```

It is a **single linear projection**, not a deep MLP. The clinical stream additionally
receives a binary missing-value mask concatenated to its features, so its input width is
`clinical_dim × 2` — this lets the model distinguish "value is zero" from "value is absent".

Each token sequence then gets sinusoidal position encoding plus a learned per-modality
embedding (`modal_embed`, shape `3 × 1 × dim`) so the transformer knows which stream a token
came from.

### 2.2 Global Joint Cross-Attention (GJCA)

Implemented as `Global_Attention` inside `MultiStreamTransformer`. Each stream forms queries
from itself but attends over the **concatenation of all three streams**, so self-attention
and cross-attention happen in one operation:

```python
query   = to_q(x1)
context = cat([x1, x2, x3], dim=1)
key, value = to_k(context), to_v(context)
```

All three streams update **simultaneously** from the same previous-layer snapshot, not
sequentially:

```python
prev_x1, prev_x2, prev_x3 = x1, x2, x3
x1 = cross_1(prev_x1, prev_x2, prev_x3) + prev_x1
x2 = cross_2(prev_x2, prev_x3, prev_x1) + prev_x2
x3 = cross_3(prev_x3, prev_x1, prev_x2) + prev_x3
x1, x2, x3 = ff1(x1) + x1, ff2(x2) + x2, ff3(x3) + x3
```

Each stream has its **own** FeedForward module (the v1 → v2 change, see §5), so PET, clinical
and MRI gradients do not collide in shared weights. Pre-norm residual structure throughout.

### 2.3 Evidential Deep Learning (EDL)

Instead of a softmax point estimate, each stream's pooled representation goes through
`Linear(dim, classes) → Softplus`, producing **non-negative evidence** `e_k ≥ 0`. Evidence
maps to a Dirichlet distribution:

```
α_k = e_k + 1                     Dirichlet concentration
S   = Σ_k α_k                     Dirichlet strength (total evidence)
b_k = e_k / S                     belief mass for class k
u   = K / S                       uncertainty mass ("ignorance")

with the constraint    u + Σ_k b_k = 1
```

A model with no evidence for anything gets `α = 1` everywhere, `u = 1` — "I don't know". This
is what makes a missing or out-of-distribution modality degrade gracefully instead of
producing a confident wrong answer, and it is what the decision gate in §3.1 thresholds on.

EDL was chosen over MC Dropout or Bayesian neural networks because it estimates uncertainty
in a **single forward pass** rather than K stochastic ones.

### 2.4 Dempster-Shafer fusion

Per-modality opinions are combined with Dempster's rule, applied pairwise and iteratively
(`DS_Combin` / `DS_Combin_two`). For two views:

```
conflict = Σ_{i≠j} b¹_i · b²_j                     how much the two views disagree
b_k = (b¹_k·b²_k + b¹_k·u² + b²_k·u¹) / (1 − conflict)
u   = (u¹ · u²) / (1 − conflict)
```

A view whose evidence is masked out contributes `α = 1` — a vacuous opinion that changes
nothing. This is how missing modalities are excluded from the fusion without special-casing.

### 2.5 EDL loss

```
loss = expected_cross_entropy + annealing_coef · KL(non-target evidence)
annealing_coef = min(1, epoch / lambda_epochs)
```

The expected cross-entropy is taken under the Dirichlet. The KL term pushes evidence for
**non-target** classes toward zero (target-class evidence is removed before the KL), which is
the mechanism that produces calibrated uncertainty rather than blanket confidence. It is
annealed in over `lambda_epochs` so early training is not dominated by the regulariser.

The loss is applied to **each active view separately and to the fused opinion**, so every
stream is trained to be individually informative as well as jointly.

### 2.6 CAVE — Causal Autoencoder for missing-modality reconstruction

`CausalFeatureReconstructor` holds one `ModalityCVAE` per reconstructable modality (PET, MRI).
Each is a conditional VAE:

| Component | Role |
|---|---|
| `cond_enc` | condition vector → `h_c` |
| `post_enc` | `[true target, h_c]` → `μ_q, logvar_q` — **training only** |
| `prior_enc` | `h_c` → `μ_p, logvar_p` — **used at inference** |
| `decoder` | `[z, h_c]` → reconstructed features |
| `decouple_proj` | penalises correlation between `z` and `h_c` |

The condition is `[clinical, clinical_missing_mask, other_modality_or_zeros, availability_flag]`.
The availability flag matters: without it the model cannot tell "MRI is all zeros because it
is absent" from "MRI genuinely measured zero".

**Loss** = `recon + β·KL + γ·decouple`, where

```
decouple = mean( (normalize(z) · normalize(W·h_c.detach()))² )
```

The decoupling term forces the latent `z` to carry only what the observed modalities *cannot*
already explain — the missing modality's unique incremental contribution. This is the
implementation of the front-door-inspired mediator idea: the generated features `G*_s` act as
a causal mediator rather than a redundant re-encoding of the anchor.

At training time `z` is sampled from the posterior (which sees the true target); at inference
the posterior is unavailable, so `z` comes from the prior conditioned only on what is
observed. The KL term is what makes the prior usable on its own.

### 2.7 Gradient-linked joint training (v7)

`train.py --use_cvae` merely *sums* the CVAE's reconstruction loss with the classifier loss —
the classifier still always sees real features, so no classification gradient ever reaches
the CVAE. `train_v7.py --cvae_joint_training` fixes this. Each batch:

1. The CVAE trains normally on reconstruction (it sees the true target).
2. Independently, one modality is simulated as missing and replaced by
   `reconstruct_differentiable()` — the **prior-only** path (no ground-truth peek) but with
   the autograd graph intact. The classifier is fed *that reconstruction*.

Both models sit in one optimiser; total loss is `cls_loss + cvae_weight · cvae_loss`. The
classification gradient therefore flows into the CVAE's prior encoder and decoder, which is
what makes the generated features discriminative rather than merely accurate reconstructions.

### 2.8 SVM causal auditor

A gate that decides whether a newly acquired modality should be trusted or reconstructed.
For each candidate modality it builds

```
I = [ Δ(x), S_var, self_conf, neighbor_conf ]
```

- `Δ(x) = ŷ − ŷ⁰` — how much the prediction moved when the modality was added
- `S_var` — class-wise variance of that shift over K Monte-Carlo dropout passes
- `self_conf = 1 − u_clinical`, `neighbor_conf = 1 − u_fused`

Trained self-supervised: label `p = 1` if adding the modality keeps the prediction correct,
`p = 0` otherwise. An RBF-kernel SVM then separates "homogeneous" from "conflicting"
evidence. A conflicting modality is routed to CAVE for reconstruction instead of being used
raw. One auditor is fitted per fold, against a frozen UDD checkpoint.

### 2.9 Stepwise acquisition gate

Replaces a hand-set uncertainty threshold `t` with a learned gate:

```
P(continue) = sigmoid(w · u + b)
```

Two gates per fold — clinical→+MRI and clinical+MRI→+PET. Self-supervised labels: continue
if the current prediction is wrong (more evidence needed), stop if it is already right.

### 2.10 Cross-dataset variants

`v3_crossdataset` — `CrossDatasetTabularTokenUDD` replaces each single tokenizer with an
`nn.ModuleDict` keyed by dataset name, while the transformer backbone, modality embeddings
and evidence heads stay **shared**. `forward(..., dataset_name=...)` routes through the right
tokenizer, so datasets with different feature widths train jointly into one backbone.

`v3_crossdataset_v2` — adds a transfer-learning API on top of the same parameter structure
(so v1 checkpoints load into it with zero key mismatches):

| Method | Purpose |
|---|---|
| `add_dataset_adapter(name, dims)` | attach freshly initialised tokenizers for an unseen dataset |
| `freeze_backbone()` | freeze transformer, modal embeddings, evidence heads |
| `freeze_all_adapters_except(name)` | leave only the target dataset's tokenizers trainable |
| `trainable_parameters()` | convenience for the optimiser |

Two-phase protocol: train the backbone on source dataset(s), then freeze everything and
fine-tune only a new adapter on a target dataset the backbone has never seen.

---

## 3. Inference pipeline

```
clinical (anchor)
   ↓  UDD forward, clinical only
   ŷ⁰ and uncertainty u
   ↓
u < t ?  ── yes ──→  output ŷ⁰, stop        (cheap case, no scan ordered)
   │ no
   ↓
acquire next neighbour modality N(x)
   ↓
SVM auditor on I = [Δ(x), S_var, self_conf, neighbor_conf]
   ├─ homogeneous → use N(x) as measured
   └─ conflicting → CAVE reconstructs G*_s from what is observed
   ↓
GJCA fusion → per-view evidence → Dempster-Shafer → ŷ, u
   ↓
repeat until u < t or modalities exhausted
```

---

## 4. Evaluation

**Metrics** (all in `compute_metrics`, shared by every trainer):

| Metric | Meaning |
|---|---|
| accuracy, weighted-F1, macro-F1 | correctness |
| AUC | ranking quality (one-vs-rest, weighted, for multiclass) |
| **ECE** | Expected Calibration Error, 15 equal-width confidence bins: `Σ_m (\|B_m\|/n)·\|acc(B_m) − conf(B_m)\|`. 0 = stated confidence matches observed accuracy |
| **Brier** | `(1/n)·Σ_i Σ_k (p_ik − y_ik)²`, multiclass; 0 = perfect |

**Baselines** — all trained on the identical early-fusion concatenation
`[PET | clinical | missing-mask | MRI]` with the same splits:
XGBoost, SVM (RBF), Random Forest, Logistic Regression, KNN.

**Protocol** — 5-fold subject-level cross-validation on 3 datasets × 3 tasks. Model selection
on validation accuracy; test set touched only once per run.

---

## 5. Version history

| Version | Change |
|---|---|
| v1 | Baseline: one shared FeedForward across all three streams |
| v2 | **Three independent FeedForwards**, one per stream — removes gradient interference between modalities with very different distributions |
| v3 | v2 + CAVE integration, SVM auditor, stepwise gate |
| v4–v6 | Kept in `fail_v4tov6/` — architectural variants that did not improve on v3 |
| **v7** | **Gradient-linked joint CVAE+classifier training** (§2.7). Current main line |
| v3_crossdataset | Shared backbone + per-dataset tokenizers, joint multi-dataset training |
| v3_crossdataset_v2 | Adds freeze/adapter API for genuine transfer to unseen datasets |

---

## 6. What the experiments have shown

Roughly 4,400 training runs to date. The main findings:

**Accuracy — UDD leads, but narrowly** (validation accuracy, 5-fold mean):

| Task | UDD | UDD-joint | XGBoost | SVM | RF |
|---|---|---|---|---|---|
| ADNI Multiclass | **0.6473** | 0.6417 | 0.6129 | 0.5887 | 0.6184 |
| ADNI Binary_AD | **0.9152** | 0.9118 | 0.8970 | 0.8847 | 0.8878 |
| AIBL Multiclass | **0.7094** | 0.7060 | 0.6833 | 0.6608 | 0.6677 |
| OASIS Multiclass | 0.7954 | **0.7979** | 0.7703 | 0.7753 | 0.7627 |

UDD or UDD-joint wins all nine dataset × task combinations, but the margin over XGBoost is
around 2–4 points.

**Calibration — UDD currently loses** (mean over 9 tasks):

| Model | Accuracy | ECE | Brier |
|---|---|---|---|
| SVM | 0.7700 | **0.0932** | 0.3212 |
| Random Forest | 0.7632 | 0.0952 | 0.3238 |
| XGBoost | **0.7820** | 0.1251 | 0.3271 |
| UDD-joint | 0.7612 | 0.1522 | 0.3785 |
| UDD | 0.7600 | 0.1579 | 0.3895 |

This **contradicts the proposal's claim** (Section 4.4) that EDL delivers superior
calibration under clinical data sparsity — a plain SVM is currently better calibrated by
about 40%. Reliability diagrams show UDD is systematically **overconfident**: on ADNI a large
majority of test samples land in the highest-confidence bin while only ~64% of them are
correct. This has to be reported honestly, and is the most important open issue.

**Hyperparameters — accuracy is not tunable, calibration is.** A 250-configuration Latin
hypercube over 13 hyperparameters (3,750 runs) found:

- Hyperparameters explain roughly **10% of accuracy variance** but **~42% of ECE variance**.
- Accuracy spread across configurations (0.045) is **smaller than the run-to-run noise of a
  single configuration** (0.094) — the accuracy ceiling is set by effective sample size, not
  by settings. ADNI's 1195 training rows come from only 433 subjects.
- **Learning rate dominates calibration**: dropping it from ~2e-4 to ~2e-5 improves ECE by
  about 26% with no accuracy cost. Accuracy and ECE are uncorrelated across configurations
  (ρ = +0.013), so this is free rather than a trade-off.
- `lambda_epochs = 50` and `cvae_joint_drop_prob ≈ 0.3` are significant on **both** metrics
  and point at the same setting — and both are already the defaults in use.

**Missing modality — CAVE helps, but only on ADNI.** Reconstructing a missing modality beats
masking it out by +1.3% accuracy overall (p = 0.0025, 135 paired comparisons), but the effect
is carried entirely by ADNI (p = 0.0004); AIBL (p = 0.58) and OASIS (p = 0.54) show nothing.
Gradient-linked joint training slightly *underperforms* a separately trained CVAE
(−0.010, p = 0.013), with the deficit concentrated in the both-modalities-missing case that
joint training never simulates.

**Cross-dataset transfer.** Freezing a source-trained backbone and fine-tuning only a new
adapter does not beat training the target from scratch (ADNI −3.2%, AIBL +1.3%,
OASIS −1.8%). The value is parameter efficiency, not accuracy.

**Capacity.** A separate 180-run grid found `depth` has no detectable effect (p = 0.84) and
`dim < 32` is significantly worse; training accuracy reaches 0.99 even at `dim = 16`, again
pointing at data quantity rather than model size as the binding constraint.

---

## 7. File map

```
model/UDD/
  README.md                  this file
  ARCHITECTURE_zh.md         Chinese walkthrough of the core model, with code excerpts
  v1/ … v3/                  earlier versions (v2 = independent FeedForwards)
  fail_v4tov6/               variants that did not improve on v3
  v7/                        current main line
    UDD.py                   MultiStreamTransformer, Global_Attention, FeedForward,
                             ce_loss (EDL), KL, positional encoding
    UDD_tabular_token.py     TabularTokenizer, TabularTokenUDD, DS_Combin
    CAVE.py                  CausalFeatureReconstructor, ModalityCVAE,
                             reconstruct_differentiable / sample_from_prior
    svm_auditor.py           SVMAuditor
    stepwise_gate.py         StepwiseGate
  v3_crossdataset/           shared backbone + per-dataset tokenizers
  v3_crossdataset_v2/        + freeze / adapter transfer API

model/XGBoost/               XGBoost baseline
model/ClassicalML/           SVM / Random Forest / Logistic Regression / KNN baselines

training_framework/
  main_model/                train.py, train_v7.py, train_crossdataset*.py,
                             train_transfer_adapt.py, make_lhs_design.py, run_*.sh
  cave/                      standalone CVAE training
  svm/                       SVM auditor and stepwise gate training
  evaluation/                summary notebooks (baselines, calibration,
                             hyperparameter study, CVAE ablation, cross-dataset)

data_loader/dataloader.py    subject-level splitting, K-fold, normalisation
training_log/                all checkpoints, metrics and summary CSVs
```
