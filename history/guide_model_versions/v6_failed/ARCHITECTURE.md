# UDD v3 architecture, explained in full

> This document explains **every function** and **every formula** in the three files of `v3/`. It is written for readers who know the basics of deep learning but are not familiar with evidential learning, Dempster-Shafer fusion or CVAEs. After reading it you should understand what the architecture does and why it is designed this way.

---

## Contents

1. [Overview: what the three files do](#1-overview)
2. [Mathematical foundation: evidential deep learning (EDL)](#2-mathematical-foundation-evidential-deep-learning-edl)
3. [`UDD.py` function by function](#3-uddpy-function-by-function)
4. [`UDD_tabular_token.py` function by function](#4-udd_tabular_tokenpy-function-by-function)
5. [`CAVE.py` function by function](#5-cavepy-function-by-function)
6. [End to end: how the components fit together](#6-end-to-end)
7. [Symbol reference](#7-symbol-reference)

---

## 1. Overview

The problem this system solves: **predict the Alzheimer's diagnosis (three classes, CN / MCI / AD) from three modalities (PET metabolic imaging, clinical assessment, MRI structural imaging), while the model also knows how uncertain it is and can cope with a missing modality.**

Division of work between the three files:

| File | Role | In one sentence |
|---|---|---|
| `UDD.py` | Backbone + math library | Three-stream cross-attention Transformer + evidential loss + DS fusion. The original version was written for 1-D signals (EEG/EOG/EMG). |
| `UDD_tabular_token.py` | Tabular adapter | Reuses the backbone of `UDD.py` but takes three **fixed-length feature vectors** (PET/clinical/MRI) as input. This is the model actually trained. |
| `CAVE.py` | Missing-modality completion | A causal CVAE that, when a modality is missing, **generates** its features from the available modalities (clinical is always present). Independent of the main classifier. |

**Data flow (nothing missing):**

```
PET vector (708)      ┐
clinical vector (37)  ┼─→ TabularTokenizer ─→ three-stream Transformer ─→ per-modality evidence heads ─→ DS fusion ─→ prediction + uncertainty
MRI vector (335)      ┘   (one token sequence each)  (cross-modal attention)      (Softplus)          (Dempster-Shafer)
```

**Data flow (PET missing):**

```
clinical + MRI ─→ CAVE generates a synthetic PET ─→ then the main flow above
```

---

## 2. Mathematical foundation: evidential deep learning (EDL)

> This section is needed to understand `KL`, `ce_loss` and `DS_Combin` in `UDD.py`. Without it the code below is hard to follow.

### 2.1 From softmax probabilities to evidence

A normal classifier ends in a softmax that outputs a probability vector such as `[0.7, 0.2, 0.1]`. The problem: **softmax always gives a confident answer; even for pure noise it produces some probability.** It cannot express "I don't know".

Evidential deep learning takes another route: the network does not output probabilities directly but **evidence** $e_k \ge 0$, meaning "how much evidence I see for class $k$". The evidence is made non-negative with a `Softplus` activation (see each `_head` below).

### 2.2 The Dirichlet distribution: a probability of probabilities

From the evidence, define the **Dirichlet parameters**:

$$
\alpha_k = e_k + 1
$$

$\alpha = (\alpha_1, \dots, \alpha_K)$ defines a Dirichlet distribution $\text{Dir}(\mathbf{p} \mid \alpha)$, a distribution over class probability vectors $\mathbf{p}$, that is, **a probability distribution over probabilities**.

Key quantities ($K$ is the number of classes):

| Quantity | Formula | Meaning |
|---|---|---|
| Dirichlet strength | $S = \sum_{k=1}^{K} \alpha_k$ | total evidence + K; larger means more confident |
| Belief in class $k$ | $b_k = \dfrac{e_k}{S} = \dfrac{\alpha_k - 1}{S}$ | the "certain belief" assigned to class k |
| Total uncertainty | $u = \dfrac{K}{S}$ | the mass of "I don't know" |
| Expected probability | $\hat{p}_k = \dfrac{\alpha_k}{S}$ | the replacement for softmax |

**Key identity (belief + uncertainty = 1):**

$$
\underbrace{\sum_{k=1}^{K} b_k}_{\text{assigned belief}} + \underbrace{u}_{\text{unassigned uncertainty}} = 1
$$

Intuition: little evidence (all $e_k$ close to 0) → $S \to K$ → $u = K/S \to 1$ → the model says "I am almost guessing". Much evidence → $S$ large → $u \to 0$ → the model is confident. **This is what softmax cannot provide.**

### 2.3 Why this is needed

In medical diagnosis, "the model is unsure about this patient" is a signal that must be expressible and must be able to trigger "do another test". The acquire-another-modality logic in `train_stepwise_gate.py` relies on this uncertainty $u$.

---

## 3. `UDD.py` function by function

The file has three parts: **evidential loss functions** → **Transformer components** → **the `UDD` main class**.

### 3.1 `KL(alpha, c)`: KL divergence between two Dirichlets

```python
def KL(alpha, c):
```

**Purpose**: computes $\text{KL}\big[\text{Dir}(\alpha) \;\|\; \text{Dir}(\mathbf{1})\big]$, the distance between the current Dirichlet and the **uniform Dirichlet prior** (all parameters 1, meaning "complete ignorance"). Used as a regularizer that penalizes "superfluous evidence".

**Formula** ($\beta = \mathbf{1}$ is the uniform prior, $\psi$ is the digamma function $\psi(x) = \frac{d}{dx}\ln\Gamma(x)$):

$$
\text{KL}[\text{Dir}(\alpha)\,\|\,\text{Dir}(\beta)] =
\ln\frac{\Gamma(S_\alpha)}{\prod_k \Gamma(\alpha_k)}
- \ln\frac{\Gamma(S_\beta)}{\prod_k \Gamma(\beta_k)}
+ \sum_{k=1}^{K}(\alpha_k - \beta_k)\big[\psi(\alpha_k) - \psi(S_\alpha)\big]
$$

where $S_\alpha = \sum_k \alpha_k$ and $S_\beta = \sum_k \beta_k = K$.

**Code, line by line:**

```python
beta = torch.ones((1, c), ...)                          # β = (1,...,1), uniform prior
sum_alpha = torch.sum(alpha, dim=1, keepdim=True)       # S_α
sum_beta  = torch.sum(beta, dim=1, keepdim=True)        # S_β = K

log_b_alpha = lgamma(sum_alpha) - sum(lgamma(alpha))    # ln Γ(S_α) − Σ ln Γ(α_k)
log_b_beta  = sum(lgamma(beta)) - lgamma(sum_beta)      # 0 − ln Γ(K)

kl = sum((alpha - beta) * (digamma(alpha) - digamma(sum_alpha)))  # third term Σ(α−1)(ψ(α)−ψ(S))
     + log_b_alpha + log_b_beta                                    # first two terms
```

`lgamma` = $\ln\Gamma$, `digamma` = $\psi$. The three lines add up to exactly the formula above.

**Which parts of the formula are `log_b_alpha` / `log_b_beta`?** They are the first two terms (the log-Gamma fractions):

```
                        Γ(S_α)              Γ(S_β)
KL = ...  +  ln ────────  −  ln ────────
                       Π_k Γ(α_k)        Π_k Γ(β_k)
                └─── term 1 = log_b_alpha ───┘  └─── term 2 = log_b_beta ───┘

term 1   ln[ Γ(S_α) / Π Γ(α_k) ]  =  lnΓ(S_α) − Σ lnΓ(α_k)      → log_b_alpha
                                     = lgamma(sum_alpha) - sum(lgamma(alpha))   ✓

term 2   − ln[ Γ(S_β) / Π Γ(β_k) ]  =  Σ lnΓ(β_k) − lnΓ(S_β)     → log_b_beta
        (the minus sign flips numerator and denominator) = sum(lgamma(beta)) - lgamma(sum_beta)   ✓
        since β=1 → lnΓ(1)=0 and S_β=K → this term = 0 − lnΓ(K)
```

The `kl = sum(...)` line is the **third term** `Σ(α_k−β_k)·[ψ(α_k)−ψ(S_α)]`; adding all three gives the full KL.

> **What is `b`?** The Dirichlet normalizing constant (the multivariate Beta function) `B(α) = Π Γ(α_k) / Γ(S_α)`. When the KL is expanded, `ln B` of each distribution appears as a constant term; these are terms one and two, hence the name `log_b`. (The code actually computes −ln B, with numerator and denominator swapped, so the signs come out right.)

### 3.2 `ce_loss(p, alpha, c, global_step, annealing_step)`: evidential classification loss

```python
def ce_loss(p, alpha, c, global_step, annealing_step):
```

**Purpose**: the classification loss of the whole model, made of two parts:

$$
\mathcal{L} = \underbrace{\mathbb{E}_{\mathbf{p}\sim\text{Dir}(\alpha)}\big[-\log p_y\big]}_{\text{expected cross-entropy}}
\;+\; \underbrace{\lambda_t \cdot \text{KL}\big[\text{Dir}(\tilde\alpha)\,\|\,\text{Dir}(\mathbf{1})\big]}_{\text{annealed KL regularizer}}
$$

**Part 1, expected cross-entropy**: ordinary cross-entropy is $-\log p_y$ ($y$ is the true class). Here $\mathbf{p}$ is itself a random variable (Dirichlet distributed), so we take the expectation, which has a closed form:

$$
\mathbb{E}_{\mathbf{p}\sim\text{Dir}(\alpha)}\big[-\log p_y\big] = \sum_{k=1}^{K} y_k\big(\psi(S) - \psi(\alpha_k)\big)
$$

where $y_k$ is the one-hot label. Code:

```python
dirichlet_sum = torch.sum(alpha, dim=1, keepdim=True)   # S
label = F.one_hot(p, num_classes=c)                     # y (one-hot)
ce_term = torch.sum(label * (digamma(dirichlet_sum) - digamma(alpha)), dim=1)
```

**Part 2, annealed KL regularizer**:

```python
annealing_coef = min(1, global_step / annealing_step)   # λ_t: rises linearly from 0 to 1
adjusted_alpha = evidence * (1 - label) + 1              # key step: erase the evidence of the true class
kl_term = annealing_coef * KL(adjusted_alpha, c)
```

- `adjusted_alpha` is the essence: `(1 - label)` masks the non-target classes, so $\tilde\alpha$ **sets the true class back to 1 and keeps only the evidence on wrong classes**. The KL then pulls this wrong-class evidence towards the uniform prior.
- **Meaning**: the model is not penalized for being confident about the right answer, only for piling up evidence on wrong answers. It learns to say "I don't know" where it is wrong.
- `annealing_coef` (annealing coefficient $\lambda_t = \min(1, t/T)$): early in training ($t$ small) the regularizer weight is close to 0, so the model first learns to classify; later it rises to 1 and tightens the uncertainty. This prevents the evidence from being crushed at the start.

> In the tabular version `annealing_step` is passed as `lambda_epochs` (default 50).

### 3.3 `posemb_sincos_1d(patches, ...)`: sinusoidal position encoding

```python
def posemb_sincos_1d(patches, temperature=10000, dtype=torch.float32):
```

**Purpose**: give the token sequence a sense of position. A Transformer is order-agnostic, so each token's position must be injected explicitly. This uses the classic sin/cos encoding from "Attention is All You Need".

**Formula**: for position $pos$ and dimension index $i$:

$$
PE_{pos,\,2i} = \sin\!\Big(\frac{pos}{10000^{\,2i/d}}\Big), \qquad
PE_{pos,\,2i+1} = \cos\!\Big(\frac{pos}{10000^{\,2i/d}}\Big)
$$

**Code:**

```python
positions = torch.arange(n_tokens)          # pos = 0,1,...,n-1
omega = arange(dim//2) / (dim//2 - 1)        # exponent of the frequency
omega = 1.0 / (temperature ** omega)         # 1 / 10000^(...)  →  a different wavelength per dimension
embeddings = positions[:, None] * omega[None, :]     # pos × frequency
embeddings = cat((sin(embeddings), cos(embeddings))) # first half sin, second half cos
```

Different dimensions use different wavelengths (from high to low frequency), so the model can tell neighbouring positions apart and also sense long distances. **Note that this encoding is fixed and has no parameters.**

### 3.4 `FeedForward`: per-token feed-forward network

```python
class FeedForward(nn.Module):
```

A standard Transformer FFN: `LayerNorm → Linear(dim→4dim) → GELU → Dropout → Linear(4dim→dim) → Dropout`. Expanding the hidden size by 4 is the convention. It applies a non-linear transform to each token. Nothing special.

**Key point in v3**: each modality stream has its **own** FeedForward (not shared); see 3.6.

### 3.5 `Global_Attention`: cross-modal attention

```python
class Global_Attention(nn.Module):
    def forward(self, x1, x2, x3, mask=None):
```

**Purpose**: the core of cross-modal fusion. The main modality `x1` "looks at" the global context `[x1, x2, x3]` of all three modalities. This is **cross-attention**: the query comes from x1, the key/value from the concatenation of the three modalities.

**Attention formula** (standard scaled dot-product):

$$
\text{Attention}(Q,K,V) = \text{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_h}} + M\Big)V
$$

- $Q = x_1 W_q$ (only the main modality produces queries)
- $K = [x_1;x_2;x_3]\,W_k$, $V = [x_1;x_2;x_3]\,W_v$ (keys/values from the concatenated modalities)
- $d_h$ = dimension of each attention head; $\frac{1}{\sqrt{d_h}}$ is the scaling factor (it keeps large dot products from saturating the softmax)
- $M$ is the **mask**: $-10^9$ is added at the key positions of a missing modality, so after the softmax their weight is about 0 and the main modality cannot "see" the missing one.

**Code, line by line:**

```python
x1, x2, x3 = norm1(x1), norm2(x2), norm3(x3)   # separate LayerNorms
query   = to_q(x1)                              # Q only from x1
context = cat([x1, x2, x3], dim=1)              # concatenate the three modalities
key     = to_k(context); value = to_v(context)  # K,V from the global context
# split into heads (b h n d)
logits  = Q @ K^T * scale                       # QK^T / √d_h
if mask:                                         # add -1e9 to the keys of missing modalities
    logits += (tensor of -1e9 / 0 built from the mask)
attention = softmax(logits)
out = attention @ V
return to_out(out)                              # merge heads → output projection
```

**Multi-head**: `rearrange(... "b n (h d) -> b h n d")` splits the feature dimension into `heads` heads that attend in parallel, so the model can learn different association patterns in different subspaces before concatenating them again.

### 3.6 `MultiStreamTransformer`: the three-stream cross-attention backbone

```python
class MultiStreamTransformer(nn.Module):
    def forward(self, x1, x2, x3, mask=None):
```

**Purpose**: stacks `depth` layers; in each layer the three modalities look at each other **simultaneously** and then pass through their own FFN. This is the main change of v3 compared with v1 (separate FFNs).

**Update of each layer** (modalities 1/2/3 are PET/clinical/MRI; values are those entering the layer):

$$
\begin{aligned}
x_1 &\leftarrow x_1 + \text{CrossAttn}_1(x_1;\, x_2,\, x_3) \\
x_2 &\leftarrow x_2 + \text{CrossAttn}_2(x_2;\, x_3,\, x_1) \\
x_3 &\leftarrow x_3 + \text{CrossAttn}_3(x_3;\, x_1,\, x_2) \\[4pt]
x_1 &\leftarrow x_1 + \text{FFN}_1(x_1) \\
x_2 &\leftarrow x_2 + \text{FFN}_2(x_2) \\
x_3 &\leftarrow x_3 + \text{FFN}_3(x_3)
\end{aligned}
$$

**Code:**

```python
for cross_1, cross_2, cross_3, ff1, ff2, ff3 in self.layers:
    prev_x1, prev_x2, prev_x3 = x1, x2, x3          # ★ take a snapshot first
    x1 = cross_1(prev_x1, prev_x2, prev_x3, ...) + prev_x1
    x2 = cross_2(prev_x2, prev_x3, prev_x1, ...) + prev_x2   # note the rotated modality order
    x3 = cross_3(prev_x3, prev_x1, prev_x2, ...) + prev_x3
    x1 = ff1(x1) + x1                                # separate FFN + residual
    x2 = ff2(x2) + x2
    x3 = ff3(x3) + x3
```

**Design points:**

1. **Snapshot `prev_x`**: all three modalities are updated from **the values entering the layer**, a simultaneous update rather than a chained one. Without the snapshot, x2 would use the already updated x1 and break the symmetry.
2. **Separate FFNs (`ff1/ff2/ff3`)**: in v1 the three streams shared one FFN, so the gradients of PET (metabolism), clinical (cognition/demographics) and MRI (structural volumes), three very different distributions, interfered with each other. v3 gives each modality its own FFN so each learns its own post-processing. The cost is more parameters (+132K at depth=2, dim=64; see `Updata.md`).
3. **The mask order of each `CrossAttn` rotates with the modality order**: the main modality of `cross_2` is x2, so its mask is `[m2, m3, m1]`, matching its input order `(prev_x2, prev_x3, prev_x1)`.

### 3.7 `MultiHead_CrossAttention`: the full front end of the signal version (original UDD)

```python
class MultiHead_CrossAttention(nn.Module):
```

**This is the input front end of the original (signal) version of `UDD.py`; the tabular version does not use it** (it uses `TabularTokenizer` instead). It is described here to explain the original design.

**Flow**:
1. `_make_patch_embed`: a 1-D signal `(b, 1, seq_len)` is cut by `Rearrange("b c (n p) -> b n (p c)")` into `n = seq_len/patch_size` patches, each linearly projected to a `dim`-dimensional token. This "cut into blocks + embed" step is the same idea as ViT cutting an image into patches.
2. Add the position encoding and the modality embedding `modal_embed[i]` (a learnable vector that marks "this is modality i").
3. A missing modality is set to zero (`torch.zeros_like`).
4. Pass through `MultiStreamTransformer`.
5. Mean-pool each modality's token sequence (`mean(dim=1)`) → its own evidence head `Linear + Softplus` → non-negative evidence.

**Role of `Softplus`**: $\text{softplus}(x) = \ln(1+e^x) \ge 0$ guarantees non-negative evidence and is smooth (easier to optimize than ReLU). It directly implements the requirement "evidence $e_k \ge 0$" of Section 2.1.

### 3.8 The `UDD` class

```python
class UDD(nn.Module):
```

The top-level wrapper of the original signal version. Its core is three methods: `infer`, `forward`, and the DS fusion `DS_Combin` / `DS_Combin_two`. The two DS fusion versions have identical code and are explained together in [3.9](#39-ds_combin--ds_combin_two-dempster-shafer-evidence-fusion).

**`infer(inputs, mask)`**: calls `MultiStreamTransformer` to get the evidence of the three modalities and packs it into a dict `{0: e_pet, 1: e_clin, 2: e_mri}`.

**`forward(X, y, global_step, mask)`**:

```python
evidence = self.infer(X, mask)
loss = 0
active_alpha = {}
for view_idx in range(len(X)):
    alpha = evidence[view_idx] + 1                  # e → α
    if mask is None or mask[view_idx]:              # only modalities that are not missing
        loss += ce_loss(y, alpha, ...)              # ① evidential loss for each modality
        active_alpha[len(active_alpha)] = alpha
fused_alpha, fused_uncertainty = self.DS_Combin(active_alpha)  # ② DS fusion
loss += ce_loss(y, fused_alpha, ...)                # ③ one more loss on the fused result
loss = torch.mean(loss)
return evidence, fused_evidence, loss, fused_uncertainty
```

**The loss has several parts**: one per modality (forcing each modality to predict on its own) plus one for the fused result (forcing the fusion to be accurate). This is the standard practice of multi-view evidential learning.

### 3.9 `DS_Combin` / `DS_Combin_two`: Dempster-Shafer evidence fusion

This is the core of **how the evidence of several modalities is merged into one**, and the most mathematical part of the method.

**Background**: each modality gives its own Dirichlet ($\alpha^{(1)}, \alpha^{(2)}, \dots$). They cannot simply be averaged, because their **uncertainties** must be taken into account: a confident modality should weigh more than an uncertain one. The Dempster-Shafer combination rule does exactly this.

#### `DS_Combin_two(alpha1, alpha2)`: combine two

First convert each Dirichlet into the belief + uncertainty representation (see 2.2):

$$
b_k^{(v)} = \frac{\alpha_k^{(v)} - 1}{S^{(v)}}, \qquad u^{(v)} = \frac{K}{S^{(v)}}, \qquad v \in \{1,2\}
$$

**Dempster's rule**, giving the combined belief and uncertainty:

$$
b_k = \frac{1}{1 - C}\Big(b_k^{(1)} b_k^{(2)} + b_k^{(1)} u^{(2)} + b_k^{(2)} u^{(1)}\Big)
$$

$$
u = \frac{1}{1 - C}\, u^{(1)} u^{(2)}
$$

with the **conflict** term:

$$
C = \sum_{i \ne j} b_i^{(1)} b_j^{(2)}
$$

the sum of products of beliefs of the two modalities that point to different classes. The more they disagree, the larger $C$ and the larger the normalizing factor $\frac{1}{1-C}$.

**Code, line by line:**

```python
# ① convert each modality to belief / uncertainty
for v in range(2):
    dirichlet_sum = sum(alpha[v])                       # S^(v)
    belief[v]      = (alpha[v] - 1) / dirichlet_sum      # b^(v)
    uncertainty[v] = classes / dirichlet_sum            # u^(v)

# ② conflict C = Σ_{i≠j} b_i^(1) b_j^(2)
belief_outer = bmm(b0.view(-1,K,1), b1.view(-1,1,K))    # outer product b_i^(1) b_j^(2)
conflict = belief_outer.sum() - diagonal(belief_outer).sum()  # all − diagonal (i=j) = only i≠j
normalization = (1 - conflict)                          # 1 − C

# ③ combine belief and uncertainty
combined_belief = (b0*b1 + b0*u1 + b1*u0) / normalization
combined_uncertainty = (u0 * u1) / normalization

# ④ back to a Dirichlet: solve S from u = K/S, then α = b·S + 1
combined_sum = classes / combined_uncertainty           # S = K / u
combined_evidence = combined_belief * combined_sum       # e = b · S
combined_alpha = combined_evidence + 1                   # α = e + 1
```

Step ④ is the inverse transform: it recovers the Dirichlet parameters $\alpha$ from the fused $(b, u)$, so the result can enter the next fusion or the loss.

#### `DS_Combin(alpha)`: combine any number

```python
def DS_Combin(self, alpha):
    if len(alpha) == 1:                                 # only one active modality, nothing to fuse
        uncertainty = classes / sum(alpha[0])
        return alpha[0], uncertainty
    combined = DS_Combin_two(alpha[0], alpha[1])         # fuse the first two
    for i in range(2, len(alpha)):
        combined = DS_Combin_two(combined, alpha[i])     # then fold in the rest one by one
    return combined
```

**Pairwise accumulation**: fuse modalities 0 and 1, then fuse the result with modality 2, and so on. The DS rule is associative, so the order does not change the result. The `len(alpha)==1` branch handles the case where only one modality is present.

---

## 4. `UDD_tabular_token.py` function by function

This file reuses the backbone of `UDD.py` (`MultiStreamTransformer` / `ce_loss` / `posemb_sincos_1d`) and only replaces the input front end and the top-level wrapper. **This is the model actually trained.**

### 4.1 `TabularTokenizer`: turn a feature vector into a token sequence

```python
class TabularTokenizer(nn.Module):
    def forward(self, x):
```

**Purpose**: a Transformer consumes token sequences, but our input is a **fixed-length feature vector** (e.g. 708 dimensions for PET). This module projects a `(B, input_dim)` vector into a `(B, num_tokens, dim)` token sequence. It **replaces the patch embedding of the original version** (tabular features have no sequential or spatial structure to cut into patches).

**Flow:**

```python
self.net = Sequential(
    LayerNorm(input_dim),                      # normalize the input first
    Linear(input_dim, num_tokens * dim),       # project to num_tokens×dim in one step
)
# forward:
x = self.net(x)                                # (B, num_tokens*dim)
x = x.view(B, num_tokens, dim)                 # reshape into a token sequence
x = self.token_norm(x)                         # LayerNorm each token again
return self.dropout(x)
```

In essence: **one large Linear "spreads" the whole feature vector into `num_tokens` tokens of dimension `dim`** (16 by default), which can then be fed to a standard Transformer. Dressing non-sequential data up as a sequence to reuse a Transformer is a common trick.

### 4.2 `TabularTokenUDD`: the three-modality tabular top-level model

```python
class TabularTokenUDD(nn.Module):
```

Each of the three modalities has its own `TabularTokenizer` and evidence head, with a shared `MultiStreamTransformer` in between. `DS_Combin` / `DS_Combin_two` are **identical line by line** to `UDD.py` (see [3.9](#39-ds_combin--ds_combin_two-dempster-shafer-evidence-fusion); not repeated here); this is currently the only code duplication.

**Constructor highlights:**

```python
if dim % heads != 0:                            # dim must be divisible by heads (multi-head split)
    raise ValueError(...)
clinical_input_dim = clinical_dim * 2 if use_clinical_missing_mask else clinical_dim
```

**`use_clinical_missing_mask`**: clinical data often have missing fields. When enabled, the missing-value indicator vector is **concatenated** with the clinical features (hence ×2), so the model knows which clinical values are truly missing and which are real zeros. PET/MRI do not have this (imaging features are generally complete).

#### `tokenize_modalities(...)`: tokenize the three modalities + add position/modality embeddings

```python
def tokenize_modalities(self, pet, clinical, clinical_missing_mask, mri, mask=None):
    if self.use_clinical_missing_mask:
        clinical_input = cat([clinical, clinical_missing_mask], dim=1)   # clinical + mask
    pet_tokens      = self.pet_tokenizer(pet)
    clinical_tokens = self.clinical_tokenizer(clinical_input)
    mri_tokens      = self.mri_tokenizer(mri)

    if not mask[0]: pet_tokens = zeros_like(pet_tokens)                  # zero out missing modalities
    if not mask[1]: clinical_tokens = zeros_like(clinical_tokens)
    if not mask[2]: mri_tokens = zeros_like(mri_tokens)

    pet_tokens      = pet_tokens + posemb_sincos_1d(pet_tokens) + self.modal_embed[0]
    clinical_tokens = clinical_tokens + posemb_sincos_1d(clinical_tokens) + self.modal_embed[1]
    mri_tokens      = mri_tokens + posemb_sincos_1d(mri_tokens) + self.modal_embed[2]
    return pet_tokens, clinical_tokens, mri_tokens
```

Each modality's token sequence = **token content + sinusoidal position encoding + learnable modality embedding**.
- `posemb_sincos_1d`: tells the model where a token is in the sequence (3.3).
- `modal_embed[i]`: a learnable vector telling the model "these tokens belong to modality $i$", which helps cross-modal attention distinguish the sources.
- When `mask[i]=False` the whole modality is zeroed; together with the $-10^9$ mask in attention this implements "this modality does not exist".

#### `infer(...)`: forward pass to evidence

```python
def infer(self, pet, clinical, clinical_missing_mask, mri, mask=None):
    pet_t, clin_t, mri_t = self.tokenize_modalities(...)             # tokens of three modalities
    pet_t, clin_t, mri_t = self.MultiStreamTransformer(pet_t, clin_t, mri_t, mask=mask)
    evidence_0 = self.pet_head(pet_t.mean(dim=1))                    # mean-pool the sequence → evidence head
    evidence_1 = self.clinical_head(clin_t.mean(dim=1))
    evidence_2 = self.mri_head(mri_t.mean(dim=1))
    # evidence of missing modalities is set to zero
    return {0: evidence_0, 1: evidence_1, 2: evidence_2}
```

- `mean(dim=1)`: averages each modality's token sequence over the sequence dimension, giving one summary vector per modality.
- Each `_head` is `Linear(dim, classes) + Softplus` and outputs non-negative evidence (back to 2.1).

#### `forward(...)`: one full training step

**Same logic** as `UDD.forward` (3.8): per-modality evidence → `+1` gives α → one `ce_loss` per active modality → `DS_Combin` fusion → one more `ce_loss` on the fused result. The only differences are that **the return value is a dict** and that `fused_alpha` and `fused_probabilities` are returned as well:

```python
return {
    "evidence": evidence,                                       # raw evidence per modality
    "fused_evidence": fused_evidence,                           # fused evidence (α−1)
    "fused_alpha": fused_alpha,                                 # fused Dirichlet parameters
    "fused_uncertainty": fused_uncertainty,                     # fused uncertainty u = K/S
    "fused_probabilities": fused_alpha / fused_alpha.sum(...),  # fused expected probabilities α/S
    "loss": loss,
}
```

`fused_probabilities` $= \alpha / S$ is the expected probability $\hat p_k$ of 2.2 and is the prediction used to compute accuracy.

---

## 5. `CAVE.py` function by function

> CAVE = **Ca**usal C**V**A**E**. This module is **independent of the main classifier** and addresses missing modalities: it generates the features of a missing modality from the available ones. It is trained and used separately from `TabularTokenUDD`.

### 5.1 Why it is needed + CVAE basics

In practice a patient may have had an MRI but no PET. The main classifier can cope with the mask, but it usually works better if the missing PET is **first "imagined"** and then fed to the classifier. CAVE is that imagination module.

It is a **conditional variational autoencoder (CVAE)**:
- The **encoder** compresses the target features into a distribution $q(z\mid \text{target}, \text{condition})$ over a low-dimensional latent $z$;
- The **decoder** reconstructs the target features from $z$ and the condition;
- Training maximizes the ELBO (evidence lower bound), making $z$ follow a prior $p(z\mid \text{condition})$ determined by the condition;
- At inference the target is missing, so $z$ is sampled from the **prior** and decoded to generate the target features from scratch.

The "causal / front-door" motivation: the clinical modality is an **always-present anchor** ($X$ in the causal graph). The CVAE learns the **additional** information the target modality provides beyond the clinical data and the other modality, and the decouple loss removes redundancy (see 5.3).

### 5.2 `FeatureStandardizer`: per-feature standardization

```python
class FeatureStandardizer(nn.Module):
```

**Purpose**: PET, clinical and MRI features have very different scales, and a VAE is sensitive to scale, so they are z-scored first.

```python
self.register_buffer("mean", zeros(dim))    # stores the mean; a buffer, not trainable (saved with the model)
self.register_buffer("std",  ones(dim))
def fit(self, data):                         # compute mean/std from the training data
    self.mean.copy_(data.mean(0))
    self.std.copy_(data.std(0).clamp(min=1e-8))   # clamp to avoid division by 0
def normalize(self, x):   return (x - mean) / std          # standardize
def denormalize(self, x): return x * std + mean            # undo (restore the scale after generation)
```

`register_buffer` rather than `nn.Parameter`: these statistics take no gradient but must be saved and loaded with the checkpoint.

### 5.3 `ModalityCVAE`: a conditional VAE for one modality

```python
class ModalityCVAE(nn.Module):
```

One CVAE reconstructs **one** target modality. It has five sub-networks:

| Sub-network | Input → output | Purpose |
|---|---|---|
| `cond_enc` | condition → $h_c$ | encode the condition (other modalities) into a latent representation |
| `post_enc` + `post_mu/logvar` | (target, $h_c$) → $(\mu_q, \log\sigma_q^2)$ | **posterior**: encodes z while seeing the answer (training only) |
| `prior_enc` + `prior_mu/logvar` | $h_c$ → $(\mu_p, \log\sigma_p^2)$ | **prior**: encodes z from the condition only (used at inference) |
| `decoder` | $(z, h_c)$ → recon | reconstruct the target from z and the condition |
| `decouple_proj` | $h_c$ → projection | used by the decouple loss |

#### `forward(target, condition)`: training forward pass

```python
h_c = self.cond_enc(condition)                              # encode the condition
h_q = self.post_enc(cat([target, h_c]))                     # posterior: sees the target
mu_q, logvar_q = self.post_mu(h_q), self.post_logvar(h_q)
if self.training:
    z = mu_q + randn_like(mu_q) * exp(0.5 * logvar_q)       # ★ reparameterized sample
else:
    z = mu_q                                                 # use the mean at inference (deterministic)
h_p = self.prior_enc(h_c)                                    # prior: condition only
mu_p, logvar_p = self.prior_mu(h_p), self.prior_logvar(h_p)
recon = self.decoder(cat([z, h_c]))                          # decode the reconstruction
```

**★ Reparameterization trick**: we want to sample $z$ from $\mathcal N(\mu_q, \sigma_q^2)$ and still backpropagate, so we write

$$
z = \mu_q + \sigma_q \odot \epsilon, \qquad \epsilon \sim \mathcal N(0, I)
$$

The randomness moves to $\epsilon$, which does not depend on the parameters, so gradients flow back through $\mu_q, \sigma_q$. In the code `exp(0.5*logvar) = σ` (the network outputs $\log\sigma^2$, which is numerically more stable).

**Three losses:**

**① Reconstruction loss** (the target features should be reconstructed well):

$$
\mathcal L_{\text{recon}} = \frac{1}{d}\sum \big(\text{recon} - \text{target}\big)^2 \quad\text{(MSE)}
$$

**② KL loss** (the posterior should stay close to the prior; the regularizer of the CVAE ELBO), the KL between two Gaussians:

$$
\mathcal L_{\text{KL}} = \frac{1}{2}\sum\left[\ln\frac{\sigma_p^2}{\sigma_q^2} + \frac{\sigma_q^2 + (\mu_q - \mu_p)^2}{\sigma_p^2} - 1\right]
$$

Code:
```python
kl_loss = -0.5 * mean(1 + logvar_q - logvar_p
                      - (logvar_q.exp() + (mu_q - mu_p)**2) / logvar_p.exp())
```
Expanding the minus sign gives the formula above. Note that the prior $p$ is not the standard normal $\mathcal N(0,I)$ but a **learned, condition-dependent** $\mathcal N(\mu_p, \sigma_p^2)$, so at inference the sample comes from a condition-specific prior and the generated features fit the current patient better.

**③ Decouple loss**: makes the latent $z$ orthogonal to the condition $h_c$:

$$
\mathcal L_{\text{decouple}} = \mathbb E\Big[\big(\hat z \cdot \hat c\big)^2\Big]
$$

where $\hat z, \hat c$ are L2-normalized vectors, so $\hat z \cdot \hat c$ is the cosine similarity.

```python
c_proj = F.normalize(self.decouple_proj(h_c.detach()), dim=-1)   # normalized projection of the condition
z_norm = F.normalize(z, dim=-1)                                   # normalized z
decouple_loss = (z_norm * c_proj).sum(-1).pow(2).mean()          # squared cosine similarity
```

- **Goal**: $z$ should encode only the information specific to the target modality and absent from the condition. If $z$ is strongly correlated with the condition, it repeats information the condition already has (redundancy). Penalizing the squared cosine similarity pushes $z$ to be **orthogonal** to the condition, so $z$ carries only the additional information. This matches the "front-door captures only the unique contribution of the missing modality" motivation.
- **`h_c.detach()`**: the decouple gradient updates only the $z$ side and leaves the condition encoder alone (otherwise the two would pull against each other).

#### `generate(condition, n_samples)`: generation at inference

```python
@torch.no_grad()
def generate(self, condition, n_samples=1):
    h_c = self.cond_enc(condition)
    h_p = self.prior_enc(h_c); mu_p, logvar_p = ...              # prior only
    if n_samples <= 1:
        result = self.decoder(cat([mu_p, h_c]))                  # deterministic: use the prior mean
    else:
        std = exp(0.5 * logvar_p)
        samples = [decoder(cat([mu_p + randn*std, h_c])) for _ in range(n_samples)]
        result = stack(samples).mean(0)                          # average several samples for stability
    return result
```

At inference **there is no target**, so only the prior $p(z\mid\text{condition})$ can be used. `n_samples=1` is deterministic (uses the prior mean $\mu_p$); `n_samples>1` averages several samples to reduce the randomness of a single draw.

### 5.4 `CausalFeatureReconstructor`: manages the two CVAEs

```python
class CausalFeatureReconstructor(nn.Module):
```

**Purpose**: clinical data are an always-present anchor and only PET and MRI can be missing, so **two** CVAEs suffice: one reconstructs PET and one reconstructs MRI. This class manages them, handles standardization, and assembles the condition vectors.

**Construction of the condition vector** (the condition of each CVAE = clinical + the other modality or placeholder zeros + an availability flag):

| Target | Condition vector |
|---|---|
| PET | `[clinical (optionally with mask), MRI or zeros, has_mri flag]` |
| MRI | `[clinical (optionally with mask), PET or zeros, has_pet flag]` |

```python
self.pet_cvae = ModalityCVAE(target_dim=pet_dim, condition_dim=clin_dim + mri_dim + 1, ...)
self.mri_cvae = ModalityCVAE(target_dim=mri_dim, condition_dim=clin_dim + pet_dim + 1, ...)
```

The **`+1` is the availability flag**: it tells the CVAE whether the other modality in the condition is real or a placeholder of zeros.

#### Three helper functions that assemble the condition

```python
def _clin(self, clinical, mask):                    # standardized clinical, optionally with the missing mask
    c = self._norm_clin(clinical)
    return cat([c, mask]) if self.use_clinical_mask else c

def _pet_cond(self, clin, mri, has_mri):            # assemble the condition of the PET CVAE
    if mri is None or not has_mri:
        mri_part = zeros(B, mri_dim); flag = zeros(B, 1)     # MRI missing → placeholder zeros + flag=0
    else:
        mri_part = self._norm_mri(mri); flag = ones(B, 1)    # MRI present → standardized + flag=1
    return cat([clin, mri_part, flag])

def _mri_cond(self, clin, pet, has_pet):            # symmetric: condition of the MRI CVAE
    ...
```

`_norm_*` / `_denorm_*` are wrappers that apply the standardizer if it has been fitted and otherwise return the input unchanged.

#### `fit_standardizer(pet, clinical, mri)`

Must be called before training: computes the mean/std of the three modalities on the training data and stores them in `FeatureStandardizer`. Afterwards forward/reconstruct standardize and de-standardize automatically.

#### `forward(...)`: training

```python
def forward(self, pet, clinical, cmask, mri,
            reconstruct_pet=True, reconstruct_mri=True,
            pet_in_condition=True, mri_in_condition=True):
    clin = self._clin(clinical, cmask)
    pet_norm, mri_norm = self._norm_pet(pet), self._norm_mri(mri)
    if reconstruct_pet:
        cond = self._pet_cond(clin, mri, mri_in_condition)   # assemble the condition
        out  = self.pet_cvae(pet_norm, cond)                 # run the CVAE
        losses["pet_recon_loss"/"pet_kl_loss"/"pet_decouple_loss"] = ...
    if reconstruct_mri:
        cond = self._mri_cond(clin, pet, pet_in_condition)
        out  = self.mri_cvae(mri_norm, cond)
        ...
    return recons, losses
```

**During training the ground truth of every modality is available** (needed for the reconstruction loss). `pet_in_condition` / `mri_in_condition` **simulate missingness**: with `mri_in_condition=False` the MRI is treated as absent from the condition (placeholder zeros), forcing the CVAE to learn to generate PET from clinical data alone. `drop_mri = rand() < 0.3` in `__main__` randomly drops modalities for this purpose, making the CVAE robust to all missingness combinations.

#### `compute_loss(losses, beta, gamma)`

```python
total = Σ recon_loss + β · Σ kl_loss + γ · Σ decouple_loss   # defaults β=1.0, γ=0.1
```

Weighted sum of the three losses. $\beta$ controls the strength of the KL regularizer (the usual β-VAE weight) and $\gamma$ the strength of the decoupling.

#### `reconstruct(...)`: inference

```python
@torch.no_grad()
def reconstruct(self, clinical, cmask, pet=None, mri=None, n_samples=1):
    clin = self._clin(clinical, cmask)
    if pet is None:                                          # PET missing → generate PET
        cond = self._pet_cond(clin, mri, mri is not None)
        results["pet"] = self._denorm_pet(self.pet_cvae.generate(cond, n_samples))
    if mri is None:                                          # MRI missing → generate MRI
        cond = self._mri_cond(clin, pet, pet is not None)
        results["mri"] = self._denorm_mri(self.mri_cvae.generate(cond, n_samples))
    return results
```

**Only the modalities passed as `None` are reconstructed**, and the results are **de-standardized back to the original scale** (`_denorm_*`), so the generated features can be fed directly to `TabularTokenUDD`.

---

## 6. End to end

Putting the three files together, the full inference flow:

```
                        ┌─────────────── is a modality missing? ───────────────┐
                        │ yes                                                  │ no
                        ▼                                                      ▼
   ┌──────────────────────────────────────────┐          (use the three real modalities)
   │ CAVE.reconstruct(clinical, ...)           │
   │  generate the missing modality from       │
   │  clinical (+ the other modality)          │
   └──────────────┬───────────────────────────┘
                  │  completed features of the three modalities
                  ▼
   ┌───────────────────────────────────────────────────────────────────┐
   │ TabularTokenUDD                                                    │
   │  1. TabularTokenizer ×3   feature vector → token sequence          │
   │  2. + position encoding + modality embedding                       │
   │  3. MultiStreamTransformer   cross-modal attention (depth layers)  │
   │  4. mean pooling + evidence head (Softplus) → evidence e per modality │
   │  5. α = e + 1   → one Dirichlet per modality                       │
   │  6. DS_Combin   Dempster-Shafer fusion of the three modalities     │
   └──────────────┬────────────────────────────────────────────────────┘
                  ▼
     fused_probabilities (prediction)  +  fused_uncertainty (uncertainty u=K/S)
```

**Training**: CAVE and TabularTokenUDD are **trained separately**. CAVE first learns completion on complete data (`train_cvae.py`), and TabularTokenUDD learns classification with the evidential loss (`train.py`). The uncertainty $u$ then drives the "acquire another modality or not" decision in `train_stepwise_gate.py`.

---

## 7. Symbol reference

| Symbol | Code | Meaning |
|---|---|---|
| $e_k$ | `evidence` | evidence for class k (Softplus output, ≥0) |
| $\alpha_k = e_k + 1$ | `alpha` | Dirichlet parameter |
| $S = \sum_k \alpha_k$ | `dirichlet_sum` | Dirichlet strength (total evidence + K) |
| $b_k = e_k / S$ | `belief` | belief in class k |
| $u = K / S$ | `uncertainty` | total uncertainty, $\sum_k b_k + u = 1$ |
| $\hat p_k = \alpha_k / S$ | `fused_probabilities` | expected probability (final prediction) |
| $C$ | `conflict` | conflict between the beliefs of two modalities |
| $\psi$ | `digamma` | digamma function $\frac{d}{dx}\ln\Gamma(x)$ |
| $\lambda_t = \min(1, t/T)$ | `annealing_coef` | KL annealing coefficient |
| $K$ | `classes` | number of classes (here 3: CN/MCI/AD) |
| $z, \mu_q, \sigma_q$ | `z, mu_q, logvar_q` | CVAE latent and posterior parameters |
| $\mu_p, \sigma_p$ | `mu_p, logvar_p` | CVAE conditional prior parameters |

---

*This document describes `UDD.py` / `UDD_tabular_token.py` / `CAVE.py` (v3). If the fusion logic changes, remember to keep `DS_Combin` in both `UDD.py` and `UDD_tabular_token.py` in sync.*
