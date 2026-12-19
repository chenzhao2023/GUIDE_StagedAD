"""UDD model adapted for tabular PET, clinical, and MRI aseg features.

v13 = v7 (dense tokenizer, GJCA, Dempster-Shafer fusion) plus two additions borrowed from
published multi-modal AD baselines that were found to consistently outrank v7-Joint's own
average rank across the 9 dataset x task combinations in this project's baseline comparison
(see /app/model/PUBLISHED_BASELINES.md, DSIP-SPDN section):

1. **CME-style cross-modal gate** (`use_cme_gate`), after DSIP-SPDN (Xu et al., Medical Image
   Analysis 2025)'s cross-modality enhancement module. After GJCA, each modality's tokens are
   mean-pooled to one vector; a small MLP over the concatenation of all three pooled vectors
   produces one shared sigmoid gate, injected back multiplicatively into each modality's own
   pooled representation (`z_m * gate + z_m`) before that modality's evidence head runs. This
   is a second, much cheaper cross-modal mixing step layered on top of GJCA's full
   cross-attention, not a replacement for it.
2. **Auxiliary consistency loss** (`use_aux_consistency`), after DSIP-SPDN's dual-head design.
   Each active view's own Dirichlet-mean probability is pulled, via KL divergence, toward the
   *fused* (DS_Combin) probability -- detached, so gradient flows only through the view being
   pulled, never back through the fused target -- weighted by `aux_consistency_weight` and
   added to the existing per-view + fused evidential loss. Unlike DSIP-SPDN's original
   pairwise cross-modality auxiliary heads (predict one modality's label from another
   modality's features), this project already fuses all views into one consensus via
   Dempster-Shafer, so the fused result plays the role DSIP-SPDN's "other modality's main
   head" would; the mechanism kept is the *soft, KL-based, non-architecturally-tied*
   consistency pull, not a hard shared classifier.

Both are on by default but toggleable per-run for ablation (v13 with both off reproduces v7
bit for bit, aside from the extra `tokenizer` kwarg required by train_v7.py's dynamic model
loading for any --model_version != "v7"; only "dense" -- v7's own tokenizer -- is implemented
here, so passing --tokenizer dense keeps that comparison isolated to these two additions).

v7 itself (/app/model/UDD/v7/) is untouched -- this is a new, separate version directory, not
an edit to the deployed v7-Joint model this notebook's other sections are built around.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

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
        tokenizer="dense",
        use_cme_gate=True,
        use_aux_consistency=True,
        aux_consistency_weight=0.1,
    ):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim must be divisible by heads, got dim={dim}, heads={heads}")
        if tokenizer != "dense":
            raise NotImplementedError(
                "v13 only implements v7's 'dense' tokenizer -- it isolates the comparison to "
                "the CME gate / auxiliary consistency additions, not a different tokenizer. "
                "See v8+ for the 'ft' per-feature tokenizer.")

        self.classes = classes
        self.lambda_epochs = lambda_epochs
        self.use_clinical_missing_mask = use_clinical_missing_mask
        self.use_cme_gate = use_cme_gate
        self.use_aux_consistency = use_aux_consistency
        self.aux_consistency_weight = aux_consistency_weight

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

        # CME-style cross-modal gate (DSIP-SPDN, Xu et al. 2025): one shared gate from all
        # three modalities' pooled post-GJCA representations, injected back into each.
        if use_cme_gate:
            self.cme_gate = nn.Sequential(
                nn.Linear(dim * 3, dim), nn.ReLU(), nn.Linear(dim, dim), nn.Sigmoid())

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
        """Convert three feature vectors into three same-shaped token sequences."""
        if mask is None:
            mask = [True, True, True]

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

        pooled_pet = pet_tokens.mean(dim=1)
        pooled_clinical = clinical_tokens.mean(dim=1)
        pooled_mri = mri_tokens.mean(dim=1)

        if self.use_cme_gate:
            gate = self.cme_gate(torch.cat([pooled_pet, pooled_clinical, pooled_mri], dim=1))
            pooled_pet = pooled_pet * gate + pooled_pet
            pooled_clinical = pooled_clinical * gate + pooled_clinical
            pooled_mri = pooled_mri * gate + pooled_mri

        evidence_0 = self.pet_head(pooled_pet)
        evidence_1 = self.clinical_head(pooled_clinical)
        evidence_2 = self.mri_head(pooled_mri)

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

        if self.use_aux_consistency:
            # Each active view's own Dirichlet-mean probability is pulled toward the fused
            # (DS_Combin) probability via KL divergence. fused_prob is detached so gradient
            # flows only through the view being pulled, never back through the fused target --
            # otherwise the fused consensus could be dragged toward a single noisy view instead
            # of the other way around.
            fused_prob = (fused_alpha / fused_alpha.sum(dim=1, keepdim=True)).detach()
            aux_loss = 0.0
            for alpha in active_alpha.values():
                view_log_prob = torch.log(alpha / alpha.sum(dim=1, keepdim=True) + 1e-12)
                aux_loss = aux_loss + F.kl_div(view_log_prob, fused_prob, reduction="batchmean")
            loss = loss + self.aux_consistency_weight * aux_loss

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
