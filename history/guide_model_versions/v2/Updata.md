# Update Log

## v2 — Independent FeedForward per modality stream

### Change

`MultiStreamTransformer` in `UDD.py` now uses **three separate `FeedForward` modules** per transformer layer (one for PET, one for clinical, one for MRI), replacing the single shared `FeedForward` used in v1.

**v1 (shared):**
```python
FeedForward(dim, dim * 4, attention_dropout),  # one module, applied to all three streams
```

**v2 (independent):**
```python
FeedForward(dim, dim * 4, attention_dropout),  # stream 1 — PET
FeedForward(dim, dim * 4, attention_dropout),  # stream 2 — clinical
FeedForward(dim, dim * 4, attention_dropout),  # stream 3 — MRI
```

### Why

In v1, a single `FeedForward` module is called three times in sequence on `x1`, `x2`, `x3` within the same forward pass:

```python
x1 = feed_forward(x1) + x1
x2 = feed_forward(x2) + x2
x3 = feed_forward(x3) + x3
```

This causes two problems:

1. **Gradient interference** — during backprop, gradients from PET, clinical, and MRI all accumulate into the same weight matrices. If the three modalities require different transformations, their gradients partially cancel each other, reducing the effective learning signal for each modality.

2. **Forced shared representation** — the shared FF weights define a single transformation subspace. All three modalities are forced to produce representations that are "compatible" with this one transformation, rather than learning modality-specific mappings. PET (metabolic signal), clinical (cognitive/demographic scores), and MRI (structural volumes) have fundamentally different statistical distributions and semantics, so sharing weights is a poor inductive bias.

### Effect on parameter count

With `depth=2` and `dim=64`:

| | FF modules per layer | FF params per module | Total FF params |
|---|---|---|---|
| v1 | 1 | 2 × (64 × 256 + 256 + 256 × 64 + 64) = 33,024 | 66,048 |
| v2 | 3 | same | 198,144 |

Total additional parameters: **+132,096** (for depth=2, dim=64).
