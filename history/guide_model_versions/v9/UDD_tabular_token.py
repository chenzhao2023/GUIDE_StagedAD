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

Everything downstream is untouched: modality embeddings, the three-stream cross-attention,
mean pooling, the evidential heads, Dempster-Shafer fusion, and the loss.
"""

import math

import torch
import torch.nn as nn

from UDD import MultiStreamTransformer, ce_loss, posemb_sincos_1d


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
    ):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim must be divisible by heads, got dim={dim}, heads={heads}")
        if tokenizer not in ("ft", "dense"):
            raise ValueError(f"tokenizer must be 'ft' or 'dense', got {tokenizer!r}")

        self.classes = classes
        self.lambda_epochs = lambda_epochs
        self.use_clinical_missing_mask = use_clinical_missing_mask
        self.tokenizer_kind = tokenizer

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

        evidence_0 = self.pet_head(pet_tokens.mean(dim=1))
        evidence_1 = self.clinical_head(clinical_tokens.mean(dim=1))
        evidence_2 = self.mri_head(mri_tokens.mean(dim=1))

        if not mask[0]:
            evidence_0 = torch.zeros_like(evidence_0)
        if not mask[1]:
            evidence_1 = torch.zeros_like(evidence_1)
        if not mask[2]:
            evidence_2 = torch.zeros_like(evidence_2)

        return {0: evidence_0, 1: evidence_1, 2: evidence_2}

    def forward(
        self,
        pet_features,
        clinical_features,
        clinical_missing_mask,
        mri_aseg_features,
        y,
        global_step,
        mask=None,
    ):
        """Return per-view evidence, fused evidence, evidential loss, and uncertainty."""
        if mask is None:
            mask = [True, True, True]

        evidence = self.infer(
            pet_features,
            clinical_features,
            clinical_missing_mask,
            mri_aseg_features,
            mask=mask,
        )

        loss = 0
        active_alpha = {}
        for view_idx in range(3):
            alpha = evidence[view_idx] + 1
            if mask[view_idx]:
                loss += ce_loss(y, alpha, self.classes, global_step, self.lambda_epochs)
                active_alpha[len(active_alpha)] = alpha

        fused_alpha, fused_uncertainty = self.DS_Combin(active_alpha)
        fused_evidence = fused_alpha - 1

        loss += ce_loss(y, fused_alpha, self.classes, global_step, self.lambda_epochs)
        loss = torch.mean(loss)

        return {
            "evidence": evidence,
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
