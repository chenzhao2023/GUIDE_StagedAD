"""UDD model adapted for tabular PET, clinical, and MRI aseg features.

v8 differs from v1-v7 in one place: how a modality's feature vector becomes tokens.

Every earlier version used `TabularTokenizer`, a single Linear(input_dim, num_tokens*dim)
reshaped into `num_tokens` slices. With the deployed `num_tokens=1` that gives ONE token per
modality, so `Global_Attention` — which attends over the concatenation of all three streams —
has only three keys to work with and no way to relate one feature to another inside a
modality. Sweeping num_tokens 1..16 over 250 configurations changed nothing, because widening
one dense projection and slicing it differently still never gives a feature its own token.

`FeatureTokenizer` below is the FT-Transformer construction (Gorishniy et al., 2021): every
feature j gets its own embedding vector, `t_j = x_j * W_j + b_j`. The transformer then sees
one token per feature, so attention within a modality becomes attention between features —
the mechanism gradient-boosted trees get from their splits and this model previously lacked.

v10 adds one thing on top of v8/v9's FT tokenizer: `AttentionPool`. FT gives PET/MRI (a few
hundred features each) far more tokens than clinical (37) -- the anchor modality README calls
"always available, lowest cost". Global_Attention pools all three streams' tokens into one
shared key/value context, so clinical's 37 keys compete against ~500+ PET+MRI keys for
attention weight every layer: token-count imbalance, not information content, decides how much
of the context clinical's signal can occupy. AttentionPool (Set Transformer's PMA / Perceiver's
cross-attention pooling) sits between the tokenizer and Global_Attention, per modality: a small
fixed number of learnable queries attend over that modality's own (possibly hundreds of) FT
tokens and pool them down to `pool_tokens` summary tokens -- same count for every modality
regardless of its feature width, so Global_Attention's key/value context is no longer
lopsided. Everything else -- Global_Attention itself, the three-stream cross-attention loop,
mean pooling, the evidential heads, Dempster-Shafer fusion, and the loss -- is untouched.
`pool_tokens=0` (the default) skips pooling entirely and reproduces v9 bit for bit, so it is
the control arm for this change.

v11 adds `RetrievalView`, inspired by TabR (Gorishniy et al., ICLR 2024: "Tabular Deep
Learning Meets Nearest Neighbors"). Every view so far (PET, clinical, MRI, even v10's pooled
ones) only looks WITHIN one sample. GBDTs get a different, non-parametric kind of signal for
free from their splits: "what were similar labeled training examples diagnosed as." v11 adds
that as a fourth evidential view: a sample's embedding attends over a pool of OTHER labeled
samples' embeddings, retrieving a context vector that is [candidate embedding + a learned
embedding of the candidate's true label]. That context gets its own EDL head, producing a
fourth Dirichlet alpha that joins PET/clinical/MRI's in the exact same DS_Combin fusion --
DS_Combin already loops over however many views are in `active_alpha`, so this needed no
change to the fusion mechanism, only a fourth input to it. `use_retrieval=False` (the default)
skips it entirely and reproduces v10 bit for bit.
"""

import math

import torch
import torch.nn as nn
from einops import rearrange

from UDD import FeedForward, MultiStreamTransformer, ce_loss, posemb_sincos_1d


class RetrievalView(nn.Module):
    """TabR-style retrieval: attend over a pool of labeled sample embeddings, returning
    a context vector = weighted sum of (candidate embedding + candidate's label embedding).

    Two candidate-pool regimes, both handled by the same forward():
      - Training (in-batch): candidates ARE the current batch's own sample embeddings.
        `exclude_self` must be the (B, B) identity mask so a sample never retrieves its
        own true label as evidence for its own prediction -- that would be pure leakage,
        not learning "what similar patients looked like."
      - Eval (val/test): candidates are the full TRAINING set's embeddings, encoded once
        per evaluate() call under no_grad with the current model weights. No self-exclusion
        needed since val/test rows are never in that pool.
    """

    def __init__(self, dim, classes, dropout_rate):
        super().__init__()
        self.scale = dim ** -0.5
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.label_embed = nn.Embedding(classes, dim)
        self.dropout = nn.Dropout(dropout_rate)
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, query_embed, candidate_embed, candidate_labels, exclude_self=None):
        """
        query_embed:      (B, dim)   anchor samples needing a prediction
        candidate_embed:  (N, dim)   labeled pool to retrieve from
        candidate_labels: (N,) long  true class id per candidate
        exclude_self:     optional (B, N) bool, True where a candidate IS that anchor
                           (in-batch training only)
        Returns: (B, dim) retrieval context vector.
        """
        query = self.to_q(query_embed)
        key = self.to_k(candidate_embed)
        value = self.to_v(candidate_embed) + self.label_embed(candidate_labels)

        logits = query @ key.t() * self.scale
        if exclude_self is not None:
            logits = logits.masked_fill(exclude_self, float("-inf"))
        attention = self.dropout(logits.softmax(dim=-1))
        context = attention @ value
        return self.out_norm(context)


class AttentionPool(nn.Module):
    """Pool a variable-length token sequence to a small fixed number of summary tokens.

    A fixed bank of `num_summary_tokens` learnable query vectors cross-attends over the
    input sequence (queries from the bank, keys/values from the sequence) -- output shape
    is (B, num_summary_tokens, dim) regardless of input length. See module docstring above
    for why this sits between FeatureTokenizer and Global_Attention in v10.
    """

    def __init__(self, dim, num_summary_tokens, heads, dropout_rate):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim must be divisible by heads, got dim={dim}, heads={heads}")
        self.heads = heads
        self.dim_head = dim // heads
        self.scale = self.dim_head ** -0.5

        self.queries = nn.Parameter(torch.randn(num_summary_tokens, dim))
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout_rate)
        self.ff = FeedForward(dim, dim * 4, dropout_rate)

    def forward(self, tokens):
        batch_size = tokens.shape[0]
        query = self.to_q(self.norm_q(self.queries)).unsqueeze(0).expand(batch_size, -1, -1)
        context = self.norm_kv(tokens)
        key = self.to_k(context)
        value = self.to_v(context)

        query, key, value = (
            rearrange(t, "b n (h d) -> b h n d", h=self.heads) for t in (query, key, value)
        )
        logits = torch.matmul(query, key.transpose(-1, -2)) * self.scale
        attention = self.dropout(logits.softmax(dim=-1))
        out = torch.matmul(attention, value)
        out = rearrange(out, "b h n d -> b n (h d)")

        pooled = self.to_out(out)
        return pooled + self.ff(pooled)


class TabularTokenizer(nn.Module):
    """Project one fixed-length feature vector into a token sequence.

    Kept verbatim from v7 so `tokenizer="dense"` reproduces the earlier model exactly and can
    serve as the control arm.
    """

    def __init__(self, input_dim, num_tokens, dim, dropout_rate):
        super().__init__()
        self.num_tokens = num_tokens
        self.dim = dim
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, num_tokens * dim),
        )
        self.token_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        x = self.net(x)
        x = x.view(x.shape[0], self.num_tokens, self.dim)
        x = self.token_norm(x)
        return self.dropout(x)


class FeatureTokenizer(nn.Module):
    """One learned embedding per feature: t_j = x_j * W_j + b_j.

    Output is (B, n_features, dim) — the token count is the feature count, not a
    hyperparameter, which is why `Global_Attention`'s mask had to stop assuming all three
    modalities are the same length (see v8/UDD.py).

    `missing_mask` handles the clinical block. v7 concatenated the mask onto the features,
    doubling the input width and making each clinical variable occupy two positions of one
    dense projection. Here a missing value keeps its own single token and is marked by adding
    a learned per-feature "this was missing" vector, so token index still means "clinical
    variable j". The information available to the model is the same; the layout is not.

    Initialisation follows the paper: uniform(-1/sqrt(dim), 1/sqrt(dim)) for both tensors.
    """

    def __init__(self, n_features, dim, dropout_rate, use_missing_embedding=False):
        super().__init__()
        self.n_features = n_features
        self.dim = dim
        self.weight = nn.Parameter(torch.empty(n_features, dim))
        self.bias = nn.Parameter(torch.empty(n_features, dim))
        self.missing_embedding = (
            nn.Parameter(torch.empty(n_features, dim)) if use_missing_embedding else None
        )

        bound = 1.0 / math.sqrt(dim)
        for tensor in (self.weight, self.bias, self.missing_embedding):
            if tensor is not None:
                nn.init.uniform_(tensor, -bound, bound)

        self.token_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x, missing_mask=None):
        # (B, n_features, 1) * (n_features, dim) broadcasts to (B, n_features, dim).
        tokens = x.unsqueeze(-1) * self.weight + self.bias
        if self.missing_embedding is not None and missing_mask is not None:
            tokens = tokens + missing_mask.unsqueeze(-1) * self.missing_embedding
        tokens = self.token_norm(tokens)
        return self.dropout(tokens)


class TabularTokenUDD(nn.Module):
    """Three-modality UDD for PET features, clinical features, and aseg.stats."""

    def __init__(
        self,
        *,
        classes,
        pet_dim,
        clinical_dim,
        mri_dim,
        dim,
        depth,
        heads,
        num_tokens=16,
        lambda_epochs=50,
        dropout_rate=0.1,
        attention_dropout=0.1,
        use_clinical_missing_mask=True,
        tokenizer="ft",
        pool_tokens=0,
        use_retrieval=False,
    ):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim must be divisible by heads, got dim={dim}, heads={heads}")
        if tokenizer not in ("ft", "dense"):
            raise ValueError(f"tokenizer must be 'ft' or 'dense', got {tokenizer!r}")
        if pool_tokens > 0 and tokenizer != "ft":
            raise ValueError("pool_tokens > 0 only makes sense with tokenizer='ft' -- "
                              "'dense' already emits a small fixed token count per modality.")

        self.classes = classes
        self.lambda_epochs = lambda_epochs
        self.use_clinical_missing_mask = use_clinical_missing_mask
        self.tokenizer_kind = tokenizer
        self.pool_tokens = pool_tokens
        self.use_retrieval = use_retrieval

        clinical_input_dim = clinical_dim * 2 if use_clinical_missing_mask else clinical_dim

        if tokenizer == "ft":
            # One token per feature. The clinical stream keeps one token per variable and
            # receives the missing flag as an added embedding rather than as extra columns,
            # so its token count is clinical_dim, not clinical_dim * 2.
            self.pet_tokenizer = FeatureTokenizer(pet_dim, dim, dropout_rate)
            self.clinical_tokenizer = FeatureTokenizer(
                clinical_dim, dim, dropout_rate,
                use_missing_embedding=use_clinical_missing_mask,
            )
            self.mri_tokenizer = FeatureTokenizer(mri_dim, dim, dropout_rate)
        else:
            self.pet_tokenizer = TabularTokenizer(pet_dim, num_tokens, dim, dropout_rate)
            self.clinical_tokenizer = TabularTokenizer(
                clinical_input_dim,
                num_tokens,
                dim,
                dropout_rate,
            )
            self.mri_tokenizer = TabularTokenizer(mri_dim, num_tokens, dim, dropout_rate)

        if pool_tokens > 0:
            self.pet_pool = AttentionPool(dim, pool_tokens, heads, dropout_rate)
            self.clinical_pool = AttentionPool(dim, pool_tokens, heads, dropout_rate)
            self.mri_pool = AttentionPool(dim, pool_tokens, heads, dropout_rate)

        self.MultiStreamTransformer = MultiStreamTransformer(
            dim,
            depth,
            heads,
            attention_dropout=attention_dropout,
        )
        self.modal_embed = nn.Parameter(torch.randn(3, 1, dim))

        self.pet_head = nn.Sequential(nn.Linear(dim, classes), nn.Softplus())
        self.clinical_head = nn.Sequential(nn.Linear(dim, classes), nn.Softplus())
        self.mri_head = nn.Sequential(nn.Linear(dim, classes), nn.Softplus())

        if use_retrieval:
            self.retrieval = RetrievalView(dim, classes, dropout_rate)
            self.retrieval_head = nn.Sequential(nn.Linear(dim, classes), nn.Softplus())

    def DS_Combin(self, alpha):
        """Combine active views' Dirichlet parameters using Dempster-Shafer theory."""
        if len(alpha) == 0:
            raise ValueError(
                "DS_Combin got no active views (empty mask) -- at least one modality "
                "must be active. TabularTokenUDD.forward()'s mask=[False, False, False] "
                "is the caller-side bug to fix, not this function."
            )
        if len(alpha) == 1:
            uncertainty = self.classes / torch.sum(alpha[0], dim=1, keepdim=True)
            return alpha[0], uncertainty

        combined_alpha, combined_uncertainty = self.DS_Combin_two(alpha[0], alpha[1])
        for view_idx in range(2, len(alpha)):
            combined_alpha, combined_uncertainty = self.DS_Combin_two(
                combined_alpha,
                alpha[view_idx],
            )
        return combined_alpha, combined_uncertainty

    def DS_Combin_two(self, alpha1, alpha2):
        """Dempster-Shafer combination for two Dirichlet distributions."""
        alpha = {0: alpha1, 1: alpha2}
        belief, uncertainty = {}, {}

        for view_idx in range(2):
            dirichlet_sum = torch.sum(alpha[view_idx], dim=1, keepdim=True)
            evidence = alpha[view_idx] - 1
            belief[view_idx] = evidence / dirichlet_sum.expand(evidence.shape)
            uncertainty[view_idx] = self.classes / dirichlet_sum

        belief_outer = torch.bmm(
            belief[0].view(-1, self.classes, 1),
            belief[1].view(-1, 1, self.classes),
        )
        conflict = torch.sum(belief_outer, dim=(1, 2)) - torch.diagonal(
            belief_outer,
            dim1=-2,
            dim2=-1,
        ).sum(-1)
        normalization = (1 - conflict).view(-1, 1)

        belief_uncertainty = belief[0] * uncertainty[1].expand(belief[0].shape)
        uncertainty_belief = belief[1] * uncertainty[0].expand(belief[1].shape)

        combined_belief = (
            belief[0] * belief[1] + belief_uncertainty + uncertainty_belief
        ) / normalization.expand(belief[0].shape)
        combined_uncertainty = (
            uncertainty[0] * uncertainty[1]
        ) / normalization.expand(uncertainty[0].shape)

        combined_sum = self.classes / combined_uncertainty
        combined_evidence = combined_belief * combined_sum.expand(combined_belief.shape)
        combined_alpha = combined_evidence + 1

        return combined_alpha, combined_uncertainty

    def tokenize_modalities(
        self,
        pet_features,
        clinical_features,
        clinical_missing_mask,
        mri_aseg_features,
        mask=None,
    ):
        """Convert three feature vectors into three token sequences.

        With tokenizer="ft" the three sequences have DIFFERENT lengths (one token per feature
        of that modality); with "dense" they are all num_tokens long, as in v7.
        """
        if mask is None:
            mask = [True, True, True]

        if self.tokenizer_kind == "ft":
            pet_tokens = self.pet_tokenizer(pet_features)
            clinical_tokens = self.clinical_tokenizer(
                clinical_features,
                clinical_missing_mask if self.use_clinical_missing_mask else None,
            )
            mri_tokens = self.mri_tokenizer(mri_aseg_features)
        else:
            if self.use_clinical_missing_mask:
                clinical_input = torch.cat([clinical_features, clinical_missing_mask], dim=1)
            else:
                clinical_input = clinical_features
            pet_tokens = self.pet_tokenizer(pet_features)
            clinical_tokens = self.clinical_tokenizer(clinical_input)
            mri_tokens = self.mri_tokenizer(mri_aseg_features)

        if self.pool_tokens > 0:
            # Each stream goes from its own feature count (e.g. 256/37/256) down to the
            # same pool_tokens count, restoring parity before Global_Attention's shared
            # [x1|x2|x3] key/value context -- see module docstring.
            pet_tokens = self.pet_pool(pet_tokens)
            clinical_tokens = self.clinical_pool(clinical_tokens)
            mri_tokens = self.mri_pool(mri_tokens)

        if not mask[0]:
            pet_tokens = torch.zeros_like(pet_tokens)
        if not mask[1]:
            clinical_tokens = torch.zeros_like(clinical_tokens)
        if not mask[2]:
            mri_tokens = torch.zeros_like(mri_tokens)

        if self.tokenizer_kind == "ft":
            # No sinusoidal position. Token index is now the feature index, and each feature
            # already carries its own learned embedding, so a positional code would only
            # impose an ordering the columns do not have. modal_embed stays: Global_Attention
            # concatenates the three streams into one key axis and would otherwise have no
            # way to tell which stream a key came from.
            pet_tokens = pet_tokens + self.modal_embed[0]
            clinical_tokens = clinical_tokens + self.modal_embed[1]
            mri_tokens = mri_tokens + self.modal_embed[2]
        else:
            pet_tokens = pet_tokens + posemb_sincos_1d(pet_tokens) + self.modal_embed[0]
            clinical_tokens = (
                clinical_tokens + posemb_sincos_1d(clinical_tokens) + self.modal_embed[1]
            )
            mri_tokens = mri_tokens + posemb_sincos_1d(mri_tokens) + self.modal_embed[2]

        return pet_tokens, clinical_tokens, mri_tokens

    def infer(
        self,
        pet_features,
        clinical_features,
        clinical_missing_mask,
        mri_aseg_features,
        mask=None,
    ):
        """Infer non-negative evidence for PET, clinical, and MRI views."""
        if mask is None:
            mask = [True, True, True]

        pet_tokens, clinical_tokens, mri_tokens = self.tokenize_modalities(
            pet_features,
            clinical_features,
            clinical_missing_mask,
            mri_aseg_features,
            mask=mask,
        )

        pet_tokens, clinical_tokens, mri_tokens = self.MultiStreamTransformer(
            pet_tokens,
            clinical_tokens,
            mri_tokens,
            mask=mask,
        )

        pet_pooled = pet_tokens.mean(dim=1)
        clinical_pooled = clinical_tokens.mean(dim=1)
        mri_pooled = mri_tokens.mean(dim=1)

        evidence_0 = self.pet_head(pet_pooled)
        evidence_1 = self.clinical_head(clinical_pooled)
        evidence_2 = self.mri_head(mri_pooled)

        if not mask[0]:
            evidence_0 = torch.zeros_like(evidence_0)
        if not mask[1]:
            evidence_1 = torch.zeros_like(evidence_1)
        if not mask[2]:
            evidence_2 = torch.zeros_like(evidence_2)

        # sample_embed: mean of ACTIVE modalities' pooled embeddings. Used only as the
        # retrieval view's query/candidate representation (see RetrievalView) -- it is the
        # one thing in this model that looks the same regardless of which modalities are
        # available, which is what lets retrieval work even in the clinical-only case.
        active_pooled = [
            pooled for pooled, is_active in
            zip((pet_pooled, clinical_pooled, mri_pooled), mask) if is_active
        ]
        sample_embed = torch.stack(active_pooled, dim=0).mean(dim=0) if active_pooled else None

        return {0: evidence_0, 1: evidence_1, 2: evidence_2, "sample_embed": sample_embed}

    def forward(
        self,
        pet_features,
        clinical_features,
        clinical_missing_mask,
        mri_aseg_features,
        y,
        global_step,
        mask=None,
        retrieval_candidates=None,
        use_in_batch_retrieval=False,
    ):
        """Return per-view evidence, fused evidence, evidential loss, and uncertainty.

        retrieval_candidates: (candidate_embed, candidate_labels) from an EXTERNAL labeled
            pool (e.g. the full training set, encoded once per evaluate() call). Ignored if
            use_in_batch_retrieval=True.
        use_in_batch_retrieval: if True, this batch's own sample_embed/y serve as BOTH
            anchors and candidates, with the diagonal excluded so nobody retrieves their
            own label. This is how training uses RetrievalView -- see module docstring.
        """
        if mask is None:
            mask = [True, True, True]

        evidence = self.infer(
            pet_features,
            clinical_features,
            clinical_missing_mask,
            mri_aseg_features,
            mask=mask,
        )
        sample_embed = evidence.pop("sample_embed")

        loss = 0
        active_alpha = {}
        for view_idx in range(3):
            alpha = evidence[view_idx] + 1
            if mask[view_idx]:
                loss += ce_loss(y, alpha, self.classes, global_step, self.lambda_epochs)
                active_alpha[len(active_alpha)] = alpha

        if self.use_retrieval:
            if use_in_batch_retrieval:
                batch_size = sample_embed.shape[0]
                exclude_self = torch.eye(
                    batch_size, dtype=torch.bool, device=sample_embed.device
                )
                context = self.retrieval(sample_embed, sample_embed, y, exclude_self)
            elif retrieval_candidates is not None:
                candidate_embed, candidate_labels = retrieval_candidates
                context = self.retrieval(sample_embed, candidate_embed, candidate_labels)
            else:
                context = None

            if context is not None:
                retrieval_alpha = self.retrieval_head(context) + 1
                loss += ce_loss(
                    y, retrieval_alpha, self.classes, global_step, self.lambda_epochs
                )
                active_alpha[len(active_alpha)] = retrieval_alpha
                evidence["retrieval"] = retrieval_alpha - 1

        fused_alpha, fused_uncertainty = self.DS_Combin(active_alpha)
        fused_evidence = fused_alpha - 1

        loss += ce_loss(y, fused_alpha, self.classes, global_step, self.lambda_epochs)
        loss = torch.mean(loss)

        return {
            "evidence": evidence,
            "sample_embed": sample_embed,
            "fused_evidence": fused_evidence,
            "fused_alpha": fused_alpha,
            "fused_uncertainty": fused_uncertainty,
            "fused_probabilities": fused_alpha / fused_alpha.sum(dim=1, keepdim=True),
            "loss": loss,
        }


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 4
    model = TabularTokenUDD(
        classes=3,
        pet_dim=708,
        clinical_dim=37,
        mri_dim=335,
        dim=128,
        depth=2,
        heads=4,
        num_tokens=16,
    ).to(device)

    output = model(
        pet_features=torch.randn(batch_size, 708, device=device),
        clinical_features=torch.randn(batch_size, 37, device=device),
        clinical_missing_mask=torch.zeros(batch_size, 37, device=device),
        mri_aseg_features=torch.randn(batch_size, 335, device=device),
        y=torch.randint(0, 3, (batch_size,), device=device),
        global_step=1,
    )

    print("fused_evidence:", output["fused_evidence"].shape)
    print("loss:", float(output["loss"]))
