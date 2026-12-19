# Algorithms behind the stepwise pipeline

Five mechanisms, in the order a sample actually passes through them. The first three are the
frozen classifier (`model/UDD/v7`); the last two are what `full_pipeline.py` wraps around it to
decide what to acquire and what to do when it's missing. Formulas match the code
(`UDD_tabular_token.py`, `UDD.py`, `CAVE.py`, `gate_v2.py`) — this file explains the mechanism;
`v7joint_summary_report.ipynb` has the numbers.

An SVM auditor (`svm_auditor.py`) used to sit between acquisition and fusion, deciding whether
to trust an acquired reading or swap in CAVE's reconstruction. It's dropped from the final
pipeline: trusting every acquired reading outright beat the full auditor+CAVE mechanism in
every fold tested on ADNI/Multiclass, and CAVE-on-a-random-subset came within a point of the
auditor's actual choices — see `ablation.csv` / `ablation_zero_arm.csv` for the numbers that
retired it. §4 of the summary notebook is the pipeline without it.

## 1. GJCA — cross-modal fusion within one sample

`Global_Attention` inside `MultiStreamTransformer`. Each modality forms a query from itself but
attends over the **concatenation of all three streams**, so self- and cross-attention happen in
one operation, and all three streams update simultaneously from the same previous-layer
snapshot (not sequentially):

```python
query   = to_q(x1)
context = cat([x1, x2, x3], dim=1)
key, value = to_k(context), to_v(context)
```

```
x1 = cross_1(prev_x1, prev_x2, prev_x3) + prev_x1
x2 = cross_2(prev_x2, prev_x3, prev_x1) + prev_x2
x3 = cross_3(prev_x3, prev_x1, prev_x2) + prev_x3
```

Each stream has its **own** feed-forward (not shared), so PET/clinical/MRI gradients don't
collide in shared weights. An inactive (not-yet-acquired) modality is zeroed *before* this step,
so it contributes nothing to any stream's context.

## 2. EDL — per-view evidence

Instead of a softmax point estimate, each stream's pooled representation goes through
`Linear(dim, classes) → Softplus`, producing non-negative **evidence** `e_k ≥ 0`, which maps to
a Dirichlet distribution:

```
α_k = e_k + 1                Dirichlet concentration
S   = Σ_k α_k                Dirichlet strength (total evidence)
b_k = e_k / S                belief mass for class k
u   = K / S                  uncertainty mass ("ignorance")

with the constraint  u + Σ_k b_k = 1
```

No evidence for anything → `α = 1` everywhere → `u = 1` ("I don't know"). This is what makes a
missing or out-of-distribution modality degrade gracefully instead of producing a confident
wrong answer — a masked view has `α = 1` by construction, so it is a **vacuous** opinion into
whatever combines it next.

**Loss** (`ce_loss` in `UDD.py`):

```
loss = expected_cross_entropy(y, α) + annealing_coef · KL(adjusted_α ‖ uniform)
annealing_coef = min(1, epoch / lambda_epochs)
adjusted_α = evidence · (1 − one_hot(y)) + 1     # target-class evidence removed before KL
```

The KL term pushes evidence for **non-target** classes toward zero, which is the mechanism that
produces calibrated (rather than blanket-confident) uncertainty. Applied per active view *and*
to the fused opinion, so every stream is trained to be individually informative as well as
jointly.

## 3. Dempster–Shafer fusion — combining views

`DS_Combin` / `DS_Combin_two`, applied pairwise and iteratively over however many views are
active (2, 3, or 4 once retrieval is in play elsewhere in the codebase — this function was
never hardcoded to three). For two views:

```
conflict = Σ_{i≠j} b¹_i · b²_j                     how much the two views disagree
b_k = (b¹_k·b²_k + b¹_k·u² + b²_k·u¹) / (1 − conflict)
u   = (u¹ · u²) / (1 − conflict)
```

A vacuous view (`u = 1`) leaves the other view's belief almost unchanged — this is how a masked
or low-evidence modality gets excluded from fusion without any special-casing in the fusion math
itself. High mutual `conflict` shrinks `normalization = 1 − conflict`, which is what makes two
confidently-disagreeing views produce a *less* certain fused answer rather than an arbitrary
tie-break.

## 4. CAVE — reconstruction and generation

`CausalFeatureReconstructor` holds one `ModalityCVAE` per reconstructable modality (PET, MRI),
trained **jointly** with the classifier (`--cvae_joint_training`): each batch, one modality is
simulated missing and replaced by the CVAE's own prior-only reconstruction — gradients intact,
no ground-truth peek — so the classification loss backpropagates into the CVAE's prior encoder
and decoder. This is what makes CAVE's output *discriminative*, not just a plausible-looking
reconstruction.

| Component | Role |
|---|---|
| `cond_enc` | condition vector → `h_c` |
| `post_enc` | `[true target, h_c] → μ_q, logvar_q` — training only |
| `prior_enc` | `h_c → μ_p, logvar_p` — used at inference |
| `decoder` | `[z, h_c] → reconstructed features` |
| `decouple_proj` | penalises correlation between `z` and `h_c` |

Condition = `[clinical, clinical_missing_mask, other_modality_or_zeros, availability_flag]`. The
availability flag is what lets the model distinguish "MRI is zero because it's absent" from
"MRI genuinely measured zero."

```
loss = recon + β·KL + γ·decouple
decouple = mean( (normalize(z) · normalize(W·h_c.detach()))² )
```

`reconstruct(clinical, mask, pet_features=None, mri_features=None)` is the inference entry point
used throughout `full_pipeline.py`: passing `None` for a modality asks CAVE to *generate* it
from whatever else is given. §3 of the summary notebook measures generation quality directly:
it beats masking in every missing-modality scenario tested, more reliably the more context
CAVE has to condition on.

## 5. Acquisition gate — is the next modality worth it

After clinical, and again after clinical+MRI, decides whether to acquire the next (more
expensive) modality. `gate_v2.py`:

```
input:  u_fused, margin, entropy, max_prob, u_clinical, u_mri, u_pet    (7 features)
model:  small MLP + fitted standardiser  →  P(continue)
loss:   BCEWithLogitsLoss(pos_weight=...)
label:  continue only if the current stage is wrong AND the next modality would fix it
```

The label is deliberately narrow: naively labelling "continue whenever the current stage is
wrong" also orders a scan for subjects the extra modality would never have rescued anyway.
Requiring the next modality to actually flip the prediction to correct is what keeps the gate
from asking for scans that can't help.

**Thresholding is a separate, inference-time step**, not part of training: the gate's raw score
is cut at a **quantile of its own distribution on validation**, applied to test — the `q`-th
quantile lets exactly `1−q` of subjects through by construction, which is what makes the cost
axis evenly spaced rather than merely observed (`gate_thresholds_from_quantiles` in
`full_pipeline.py`). `c2m` and `m2p` see different inputs and land on different score
distributions, so the same `q` is cut at a different absolute threshold in each.

**What happens at each stage, end to end (§4 of the summary notebook, the version actually in
use):**

```
Stage 0   clinical only                          → ŷ⁰, u₀
          gate_c2m stops here?  → yes: answer = CAVE-generate(PET, MRI | clinical), fuse all three
                                → no:  proceed
Stage 1   acquire MRI (real, no auditor)          → ŷ¹, u₁
          gate_m2p stops here?  → yes: answer = CAVE-generate(PET | clinical, MRI), fuse all three
                                → no:  proceed
Stage 2   acquire PET (real, no auditor)          → ŷ², final answer
```

The gate's stop/continue decision at each stage still runs on the plain masked-evidence
`u`/`margin`/`entropy` signals it was trained on — only what stands in for a modality the gate
declined to acquire changed, from a masked (vacuous) view to a CAVE-generated one. This moves
the two ends of the accuracy/cost curve — full escalation and clinical-only — up by several
points each, but leaves the middle of the curve, the range that actually trades cost for
accuracy, essentially where it was.
