# Update Log

## v3 — Independent FeedForward per modality stream + CAVE missing-modality reconstruction

### 1. Independent FeedForward per modality stream

`MultiStreamTransformer` in `UDD.py` uses **three separate `FeedForward` modules** per transformer layer (one for PET, one for clinical, one for MRI), replacing the single shared `FeedForward` used in v1.

**v1 (shared):**

```python
FeedForward(dim, dim * 4, attention_dropout),  # one module, applied to all three streams
```

**v2/v3 (independent):**

```python
FeedForward(dim, dim * 4, attention_dropout),  # stream 1 — PET
FeedForward(dim, dim * 4, attention_dropout),  # stream 2 — clinical
FeedForward(dim, dim * 4, attention_dropout),  # stream 3 — MRI
```

**Why:** In v1, gradients from PET, clinical, and MRI all accumulate into the same FF weights, causing gradient interference and forcing a shared representation subspace. PET (metabolic), clinical (cognitive/demographic), and MRI (structural volumes) have fundamentally different distributions — shared weights are a poor inductive bias.

**Effect on parameter count** (depth=2, dim=64):

|    | FF modules per layer | FF params per module                             | Total FF params |
| -- | -------------------- | ------------------------------------------------ | --------------- |
| v1 | 1                    | 2 × (64 × 256 + 256 + 256 × 64 + 64) = 33,024 | 66,048          |
| v2/v3 | 3               | same                                             | 198,144         |

Total additional parameters: **+132,096** (for depth=2, dim=64).

---

### 2. `CAVE.py` — CausalFeatureReconstructor

Front-door-inspired conditional VAE that reconstructs PET or MRI features from available modalities, with the clinical anchor always present.

**Architecture per target modality:**

```
Condition encoder:  condition_vector → h_cond
Posterior encoder:  (target, h_cond) → (mu_q, logvar_q)   [training only]
Prior encoder:      h_cond → (mu_p, logvar_p)              [inference]
Decoder:            (z, h_cond) → target_recon
Decoupler:          cross-correlation penalty between z and h_cond
```

**Condition vectors:**

| Target | Condition |
| ------ | --------- |
| PET    | `[clinical_input, mri_or_zeros, has_mri_flag]` |
| MRI    | `[clinical_input, pet_or_zeros, has_pet_flag]` |

**Loss:** `recon_loss + β × KL_loss + γ × decouple_loss`

The decoupler minimizes cosine similarity between the latent `z` and the projected condition `h_cond`, so the CVAE latent captures only the unique contribution of the target modality rather than redundant information already in the condition.

**Key API:**

```python
# Training
recons, losses = model(pet, clinical, cmask, mri,
                       pet_in_condition=True, mri_in_condition=False)
total_loss = model.compute_loss(losses, beta=1.0, gamma=0.1)

# Inference — reconstructs whichever modality is None
out = model.reconstruct(clinical, cmask, pet_features=None, mri_features=mri)
recon_pet = out["pet"]  # denormalized to original scale
```
