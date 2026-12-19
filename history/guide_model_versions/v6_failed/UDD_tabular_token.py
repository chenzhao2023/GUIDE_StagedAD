"""UDD model adapted for tabular PET, clinical, and MRI aseg features.

This is the conservative multimodal version:
1. Each modality is projected into the same token sequence shape.
2. The original UDD MultiStreamTransformer is reused unchanged.
3. The original evidential loss and Dempster-Shafer fusion logic are kept.
"""

import torch
import torch.nn as nn

from UDD import MultiStreamTransformer, ce_loss, posemb_sincos_1d


class TabularTokenizer(nn.Module):
    """Project one fixed-length feature vector into a token sequence."""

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
    ):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim must be divisible by heads, got dim={dim}, heads={heads}")

        self.classes = classes
        self.lambda_epochs = lambda_epochs
        self.use_clinical_missing_mask = use_clinical_missing_mask

        clinical_input_dim = clinical_dim * 2 if use_clinical_missing_mask else clinical_dim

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

    def encode_pet(self, pet_features):
        """Raw PET token, before positional/modal embedding and before any
        cross-modal attention. This is the representation a front-door
        mediator (e.g. CAVE) should target/condition on instead of raw
        features — it already reflects what UDD's own tokenizer considers
        relevant, at 1/10th the raw feature dimensionality.
        """
        return self.pet_tokenizer(pet_features)

    def encode_clinical(self, clinical_features, clinical_missing_mask):
        """Raw clinical token (see encode_pet)."""
        if self.use_clinical_missing_mask:
            clinical_input = torch.cat([clinical_features, clinical_missing_mask], dim=1)
        else:
            clinical_input = clinical_features
        return self.clinical_tokenizer(clinical_input)

    def encode_mri(self, mri_aseg_features):
        """Raw MRI token (see encode_pet)."""
        return self.mri_tokenizer(mri_aseg_features)

    def tokenize_modalities(
        self,
        pet_features,
        clinical_features,
        clinical_missing_mask,
        mri_aseg_features,
        mask=None,
        pet_token_override=None,
        mri_token_override=None,
    ):
        """Convert three feature vectors into three same-shaped token sequences.

        pet_token_override / mri_token_override: if given, use this tensor
        (shape (batch, num_tokens, dim), e.g. from a CAVE reconstruction)
        directly instead of computing it from pet_features/mri_aseg_features
        via that modality's own tokenizer. The corresponding raw features
        argument may then be None. Positional/modal embedding and masking
        still apply normally on top of the override, exactly as they would
        for a real tokenizer output.
        """
        if mask is None:
            mask = [True, True, True]

        pet_tokens = (
            pet_token_override if pet_token_override is not None else self.pet_tokenizer(pet_features)
        )
        clinical_tokens = self.encode_clinical(clinical_features, clinical_missing_mask)
        mri_tokens = (
            mri_token_override if mri_token_override is not None else self.mri_tokenizer(mri_aseg_features)
        )

        if not mask[0]:
            pet_tokens = torch.zeros_like(pet_tokens)
        if not mask[1]:
            clinical_tokens = torch.zeros_like(clinical_tokens)
        if not mask[2]:
            mri_tokens = torch.zeros_like(mri_tokens)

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
        pet_token_override=None,
        mri_token_override=None,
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
            pet_token_override=pet_token_override,
            mri_token_override=mri_token_override,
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
        pet_token_override=None,
        mri_token_override=None,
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
            pet_token_override=pet_token_override,
            mri_token_override=mri_token_override,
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
