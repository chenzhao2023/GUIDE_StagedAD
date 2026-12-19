"""UDD model adapted for cross-dataset tabular PET, clinical, and MRI aseg features.

Same three-modality architecture as v3's UDD_tabular_token.py, but each dataset
(ADNI/AIBL/OASIS/...) gets its OWN per-modality TabularTokenizer, since raw
feature dimensions differ across datasets (e.g. ADNI PET=708 vs OASIS PET=612)
and a single Linear-based tokenizer can't accept two different input widths.

Everything downstream of tokenization — MultiStreamTransformer, modal_embed,
the per-modality evidence heads, and Dempster-Shafer fusion — is SHARED across
all datasets and trained on samples from all of them. That shared part is what
should capture cross-dataset diagnostic knowledge; the per-dataset tokenizers
are just format adapters translating each dataset's raw feature layout into the
same `dim`-wide token space the shared backbone operates in.

Batches must be single-dataset (a batch can't mix ADNI-shaped and OASIS-shaped
raw vectors), so forward()/infer() take a `dataset_name` argument selecting
which tokenizer set to route through.

v2 adds transfer-learning support: a model trained on a set of SOURCE datasets
can later be extended with add_dataset_adapter() to accept a new TARGET dataset
it never saw during source training. Combined with freeze_backbone() /
freeze_all_adapters_except(), this lets you fine-tune ONLY the new target
adapter (a handful of Linear layers) while the shared backbone — trained on the
source datasets — stays frozen, testing whether the source datasets' "diagnostic
experience" transfers to a new dataset without training the whole model from
scratch. See train_transfer_adapt.py for the training loop that drives this.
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


class CrossDatasetTabularTokenUDD(nn.Module):
    """Three-modality UDD with per-dataset input tokenizers and a shared backbone.

    dataset_dims: dict mapping dataset name -> {"pet_dim":.., "clinical_dim":..,
    "mri_dim":..}, one entry per dataset this model should be able to accept.
    Example:
        {
            "adni":  {"pet_dim": 708, "clinical_dim": 37, "mri_dim": 335},
            "aibl":  {"pet_dim": 708, "clinical_dim": 37, "mri_dim": 12320},
            "oasis": {"pet_dim": 612, "clinical_dim": 22, "mri_dim": 196},
        }
    """

    def __init__(
        self,
        *,
        classes,
        dataset_dims,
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
        if not dataset_dims:
            raise ValueError("dataset_dims must contain at least one dataset entry.")

        self.classes = classes
        self.lambda_epochs = lambda_epochs
        self.use_clinical_missing_mask = use_clinical_missing_mask
        self.dataset_names = list(dataset_dims.keys())

        # Stored so add_dataset_adapter() can build new tokenizers with matching shapes.
        self.dim = dim
        self.num_tokens = num_tokens
        self.dropout_rate = dropout_rate

        # Per-dataset input adapters — the only dataset-specific parameters.
        self.pet_tokenizers = nn.ModuleDict()
        self.clinical_tokenizers = nn.ModuleDict()
        self.mri_tokenizers = nn.ModuleDict()
        for name, dims in dataset_dims.items():
            clinical_input_dim = (
                dims["clinical_dim"] * 2 if use_clinical_missing_mask else dims["clinical_dim"]
            )
            self.pet_tokenizers[name] = TabularTokenizer(dims["pet_dim"], num_tokens, dim, dropout_rate)
            self.clinical_tokenizers[name] = TabularTokenizer(
                clinical_input_dim, num_tokens, dim, dropout_rate,
            )
            self.mri_tokenizers[name] = TabularTokenizer(dims["mri_dim"], num_tokens, dim, dropout_rate)

        # Shared backbone — trained jointly on every dataset's tokens.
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

    def _check_dataset(self, dataset_name):
        if dataset_name not in self.pet_tokenizers:
            raise ValueError(
                f"Unknown dataset_name={dataset_name!r}. "
                f"This model was built for: {self.dataset_names}"
            )

    # ── transfer-learning support ───────────────────────────────────────────

    def add_dataset_adapter(self, dataset_name, pet_dim, clinical_dim, mri_dim):
        """Attach a new set of per-modality tokenizers for a dataset this model
        was NOT built with — e.g. a target dataset held out of source training.

        New tokenizers are randomly initialized and use the same dim/num_tokens/
        dropout_rate as every other dataset's tokenizers, so they slot into the
        same shared backbone. They start on the same device/dtype as the rest
        of the model's parameters.
        """
        if dataset_name in self.pet_tokenizers:
            raise ValueError(f"Adapter for dataset_name={dataset_name!r} already exists.")

        device = next(self.parameters()).device
        clinical_input_dim = (
            clinical_dim * 2 if self.use_clinical_missing_mask else clinical_dim
        )
        self.pet_tokenizers[dataset_name] = TabularTokenizer(
            pet_dim, self.num_tokens, self.dim, self.dropout_rate,
        ).to(device)
        self.clinical_tokenizers[dataset_name] = TabularTokenizer(
            clinical_input_dim, self.num_tokens, self.dim, self.dropout_rate,
        ).to(device)
        self.mri_tokenizers[dataset_name] = TabularTokenizer(
            mri_dim, self.num_tokens, self.dim, self.dropout_rate,
        ).to(device)
        self.dataset_names.append(dataset_name)

    def freeze_backbone(self):
        """Freeze everything EXCEPT the per-dataset input tokenizers: the shared
        MultiStreamTransformer, modal_embed, and the three evidence heads.
        Call after loading source-trained weights, before adapter-only fine-tuning.
        """
        for module in (self.MultiStreamTransformer, self.pet_head, self.clinical_head, self.mri_head):
            for p in module.parameters():
                p.requires_grad = False
        self.modal_embed.requires_grad = False

    def unfreeze_backbone(self):
        """Undo freeze_backbone() — resume normal joint training of the shared backbone."""
        for module in (self.MultiStreamTransformer, self.pet_head, self.clinical_head, self.mri_head):
            for p in module.parameters():
                p.requires_grad = True
        self.modal_embed.requires_grad = True

    def freeze_all_adapters_except(self, dataset_name):
        """Freeze every dataset's tokenizers except `dataset_name`'s.

        Combined with freeze_backbone(), the only trainable parameters left are
        the target dataset's three tokenizers — pure adapter-only fine-tuning.
        """
        self._check_dataset(dataset_name)
        for name in self.dataset_names:
            trainable = name == dataset_name
            for tokenizer_dict in (self.pet_tokenizers, self.clinical_tokenizers, self.mri_tokenizers):
                for p in tokenizer_dict[name].parameters():
                    p.requires_grad = trainable

    def trainable_parameters(self):
        """Convenience for building an optimizer that only touches unfrozen parameters."""
        return [p for p in self.parameters() if p.requires_grad]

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

    def tokenize_modalities(
        self,
        dataset_name,
        pet_features,
        clinical_features,
        clinical_missing_mask,
        mri_aseg_features,
        mask=None,
    ):
        """Convert three feature vectors into three same-shaped token sequences,
        routed through the tokenizers belonging to `dataset_name`.
        """
        self._check_dataset(dataset_name)
        if mask is None:
            mask = [True, True, True]

        if self.use_clinical_missing_mask:
            clinical_input = torch.cat([clinical_features, clinical_missing_mask], dim=1)
        else:
            clinical_input = clinical_features

        pet_tokens = self.pet_tokenizers[dataset_name](pet_features)
        clinical_tokens = self.clinical_tokenizers[dataset_name](clinical_input)
        mri_tokens = self.mri_tokenizers[dataset_name](mri_aseg_features)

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
        dataset_name,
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
            dataset_name,
            pet_features,
            clinical_features,
            clinical_missing_mask,
            mri_aseg_features,
            mask=mask,
        )

        # Shared backbone from here on — dataset_name no longer matters.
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
        dataset_name,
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
            dataset_name,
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

    # Three fake datasets with different raw feature widths, mirroring
    # ADNI/AIBL/OASIS's real dimension mismatch.
    dataset_dims = {
        "adni": {"pet_dim": 708, "clinical_dim": 37, "mri_dim": 335},
        "aibl": {"pet_dim": 708, "clinical_dim": 37, "mri_dim": 12320},
        "oasis": {"pet_dim": 612, "clinical_dim": 22, "mri_dim": 196},
    }

    model = CrossDatasetTabularTokenUDD(
        classes=3,
        dataset_dims=dataset_dims,
        dim=64,
        depth=2,
        heads=4,
        num_tokens=16,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    for name, dims in dataset_dims.items():
        output = model(
            dataset_name=name,
            pet_features=torch.randn(batch_size, dims["pet_dim"], device=device),
            clinical_features=torch.randn(batch_size, dims["clinical_dim"], device=device),
            clinical_missing_mask=torch.zeros(batch_size, dims["clinical_dim"], device=device),
            mri_aseg_features=torch.randn(batch_size, dims["mri_dim"], device=device),
            y=torch.randint(0, 3, (batch_size,), device=device),
            global_step=1,
        )
        print(f"[{name}] fused_evidence: {tuple(output['fused_evidence'].shape)}  loss: {float(output['loss']):.4f}")

    try:
        model(
            dataset_name="not_a_real_dataset",
            pet_features=torch.randn(batch_size, 708, device=device),
            clinical_features=torch.randn(batch_size, 37, device=device),
            clinical_missing_mask=torch.zeros(batch_size, 37, device=device),
            mri_aseg_features=torch.randn(batch_size, 335, device=device),
            y=torch.randint(0, 3, (batch_size,), device=device),
            global_step=1,
        )
    except ValueError as exc:
        print(f"Unknown-dataset guard OK: {exc}")

    # ── transfer-learning support smoke test ────────────────────────────────
    print("\n--- transfer-learning API ---")
    NEW_DATASET = "held_out"
    new_dims = {"pet_dim": 500, "clinical_dim": 30, "mri_dim": 250}
    model.add_dataset_adapter(NEW_DATASET, **new_dims)
    print(f"Added adapter for {NEW_DATASET!r}. dataset_names now: {model.dataset_names}")

    model.freeze_backbone()
    model.freeze_all_adapters_except(NEW_DATASET)

    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    frozen_names = {n for n, p in model.named_parameters() if not p.requires_grad}
    only_new_adapter_trainable = all(n.split(".")[1] == NEW_DATASET for n in trainable_names if "tokenizers" in n)
    print(f"Trainable params: {len(trainable_names)} | Frozen params: {len(frozen_names)}")
    print(f"All trainable params belong to '{NEW_DATASET}' tokenizers: {only_new_adapter_trainable}")

    output = model(
        dataset_name=NEW_DATASET,
        pet_features=torch.randn(batch_size, new_dims["pet_dim"], device=device),
        clinical_features=torch.randn(batch_size, new_dims["clinical_dim"], device=device),
        clinical_missing_mask=torch.zeros(batch_size, new_dims["clinical_dim"], device=device),
        mri_aseg_features=torch.randn(batch_size, new_dims["mri_dim"], device=device),
        y=torch.randint(0, 3, (batch_size,), device=device),
        global_step=1,
    )
    output["loss"].backward()
    grad_only_on_new_adapter = all(
        (p.grad is None or p.grad.abs().sum() == 0)
        for n, p in model.named_parameters()
        if "tokenizers" in n and n.split(".")[1] != NEW_DATASET
    )
    print(f"Forward+backward OK, loss={float(output['loss']):.4f}")
    print(f"No gradient leaked into other datasets' adapters: {grad_only_on_new_adapter}")
