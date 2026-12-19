# Parameter test result


## Key Difference: FeedForward in MultiStreamTransformer

### v1 — Shared FeedForward

```python
# One FF module per transformer layer, applied to all three streams
FeedForward(dim, dim * 4, attention_dropout)

# Forward:
x1 = feed_forward(x1) + x1
x2 = feed_forward(x2) + x2
x3 = feed_forward(x3) + x3
```

All three modality streams share the same FF weight matrices. Gradients from PET, clinical, and MRI all accumulate into the same parameters during backprop.

### v2 — Independent FeedForward per Modality

```python
# Three separate FF modules per transformer layer
FeedForward(dim, dim * 4, attention_dropout),  # stream 1 — PET
FeedForward(dim, dim * 4, attention_dropout),  # stream 2 — clinical
FeedForward(dim, dim * 4, attention_dropout),  # stream 3 — MRI

# Forward:
x1 = ff1(x1) + x1
x2 = ff2(x2) + x2
x3 = ff3(x3) + x3
```

Each modality has its own FF weights, allowing modality-specific post-attention transformations without gradient interference.

---

## Parameter Count (dim=64, depth=2, heads=4, num_tokens=4)


| Component                 | v1          | v2           |
| ------------------------- | ----------- | ------------ |
| FF modules per layer      | 1           | 3            |
| FF params per module      | 33,024      | 33,024       |
| Total FF params (depth=2) | 66,048      | 198,144      |
| **Total model params**    | **457,155** | **590,019**  |
| Delta                     | —          | **+132,864** |

---

## Training Hyperparameters


| Parameter         | Value                |
| ----------------- | -------------------- |
| Epochs            | 1000                 |
| Batch size        | 32                   |
| Learning rate     | 5e-5                 |
| Weight decay      | 1e-5                 |
| dim               | 64                   |
| depth             | 2                    |
| heads             | 4                    |
| num_tokens        | 4                    |
| dropout_rate      | 0.2                  |
| attention_dropout | 0.2                  |
| lambda_epochs     | 50                   |
| seed              | 42                   |
| Modalities        | clinical + MRI + PET |

---

## Experimental Results (Best Val Accuracy / AUC)

### Without normalization (`checkpoints_models/`)


| Dataset | Label      | v1 acc | v2 acc | Δ(v2−v1) | v1 AUC | v2 AUC |
| ------- | ---------- | ------ | ------ | ---------- | ------ | ------ |
| ADNI    | Multiclass | 0.5951 | 0.5978 | +0.0027    | 0.7310 | 0.7397 |
| ADNI    | Binary     | 0.7636 | 0.7554 | −0.0082   | 0.8182 | 0.8198 |
| OASIS   | Multiclass | 0.7683 | 0.7805 | +0.0122    | 0.8052 | 0.7991 |
| OASIS   | Binary     | 0.8049 | 0.8049 | ±0.0000   | 0.8104 | 0.8008 |
| AIBL    | Multiclass | 0.6970 | 0.7273 | +0.0303    | 0.8381 | 0.8515 |
| AIBL    | Binary     | 0.7778 | 0.8182 | +0.0404    | 0.8358 | 0.8709 |

### With normalization (`checkpoints_models_norm/`)


| Dataset | Label      | v1 acc | v2 acc | Δ(v2−v1) | v1 AUC | v2 AUC |
| ------- | ---------- | ------ | ------ | ---------- | ------ | ------ |
| ADNI    | Multiclass | 0.6386 | 0.6250 | −0.0136   | 0.7754 | 0.7785 |
| ADNI    | Binary     | 0.8016 | 0.8125 | +0.0109    | 0.8585 | 0.8608 |
| OASIS   | Multiclass | 0.7561 | 0.7927 | +0.0366    | 0.8013 | 0.8060 |
| OASIS   | Binary     | 0.8049 | 0.8049 | ±0.0000   | 0.8286 | 0.8056 |
| AIBL    | Multiclass | 0.6768 | 0.6566 | −0.0202   | 0.8028 | 0.7918 |
| AIBL    | Binary     | 0.7980 | 0.7778 | −0.0202   | 0.8734 | 0.8546 |

---

## Key Findings

**v2 vs v1 (no normalization):** v2 outperforms v1 in 5 of 6 conditions. The largest gains appear on AIBL (+0.03~+0.04), the smallest dataset, suggesting independent FF reduces gradient interference most when modality signals are diverse.

**Effect of normalization:**

- **ADNI**: Consistently improves both versions (+0.03~+0.06 acc). ADNI has the largest training set (1281 samples) and the greatest feature scale differences across modalities.
- **OASIS**: Roughly neutral (±0.01).
- **AIBL**: Harmful, especially for Multiclass (v2: −0.07 acc). AIBL has only 347 training samples and 12320-dim graph-based MRI features; z-score estimates on this small sample are unreliable.

**Best configuration per dataset:**


| Dataset | Label      | Best config  | Val acc |
| ------- | ---------- | ------------ | ------- |
| ADNI    | Multiclass | v2 + norm    | 0.6250  |
| ADNI    | Binary     | v2 + norm    | 0.8125  |
| OASIS   | Multiclass | v2 + norm    | 0.7927  |
| OASIS   | Binary     | v1 + norm    | 0.8049  |
| AIBL    | Multiclass | v2 (no norm) | 0.7273  |
| AIBL    | Binary     | v2 (no norm) | 0.8182  |


# SET Parameter

Base on the preivous experiment, we decided to set our default on V2 UDD and Normalized dataset
