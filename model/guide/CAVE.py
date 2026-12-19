"""Causal CVAE (CAVE) for missing modality feature reconstruction.

Front-door-inspired conditional VAE that generates causal mediator features G*_s.
Conditioned on observed modalities (with clinical anchor always present), with
latent space decoupling to capture only the unique incremental contribution of
the missing modality.

Architecture per target modality:
    Condition encoder:  condition_vector -> h_cond
    Posterior encoder:  (target, h_cond) -> (mu_q, logvar_q)   [training only]
    Prior encoder:      h_cond -> (mu_p, logvar_p)              [inference]
    Decoder:            (z, h_cond) -> target_recon
    Decoupler:          cross-correlation penalty between z and h_cond

Feature standardization is built into CausalFeatureReconstructor via
FeatureStandardizer — call fit_standardizer() before training.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureStandardizer(nn.Module):
    """Per-feature z-score standardization with stored mean/std (non-trainable)."""

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        self.fitted = False

    def fit(self, data):
        """Compute mean/std from a tensor of shape (N, dim)."""
        self.mean.copy_(data.mean(dim=0))
        self.std.copy_(data.std(dim=0).clamp(min=1e-8))
        self.fitted = True

    def normalize(self, x):
        return (x - self.mean) / self.std

    def denormalize(self, x):
        return x * self.std + self.mean


class ModalityCVAE(nn.Module):
    """Conditional VAE that reconstructs one target modality from observed conditions."""

    def __init__(self, target_dim, condition_dim, latent_dim=64, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.latent_dim = latent_dim
        self.target_dim = target_dim

        self.cond_enc = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.post_enc = nn.Sequential(
            nn.Linear(target_dim + hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.post_mu = nn.Linear(hidden_dim, latent_dim)
        self.post_logvar = nn.Linear(hidden_dim, latent_dim)

        self.prior_enc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.prior_mu = nn.Linear(hidden_dim, latent_dim)
        self.prior_logvar = nn.Linear(hidden_dim, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, target_dim),
        )

        self.decouple_proj = nn.Linear(hidden_dim, latent_dim, bias=False)

    def forward(self, target, condition):
        """Training forward: encode target with condition, decode, compute losses."""
        h_c = self.cond_enc(condition)

        h_q = self.post_enc(torch.cat([target, h_c], dim=-1))
        mu_q = self.post_mu(h_q)
        logvar_q = self.post_logvar(h_q)

        if self.training:
            z = mu_q + torch.randn_like(mu_q) * torch.exp(0.5 * logvar_q)
        else:
            z = mu_q

        h_p = self.prior_enc(h_c)
        mu_p = self.prior_mu(h_p)
        logvar_p = self.prior_logvar(h_p)

        recon = self.decoder(torch.cat([z, h_c], dim=-1))

        recon_loss = F.mse_loss(recon, target)

        kl_loss = -0.5 * torch.mean(
            1 + logvar_q - logvar_p
            - (logvar_q.exp() + (mu_q - mu_p).pow(2)) / logvar_p.exp()
        )

        c_proj = F.normalize(self.decouple_proj(h_c.detach()), dim=-1)
        z_norm = F.normalize(z, dim=-1)
        decouple_loss = (z_norm * c_proj).sum(dim=-1).pow(2).mean()

        return {
            "recon": recon,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss,
            "decouple_loss": decouple_loss,
        }

    @torch.no_grad()
    def generate(self, condition, n_samples=1):
        """Inference: sample from prior and decode to generate target features."""
        was_training = self.training
        self.eval()

        h_c = self.cond_enc(condition)
        h_p = self.prior_enc(h_c)
        mu_p = self.prior_mu(h_p)
        logvar_p = self.prior_logvar(h_p)

        if n_samples <= 1:
            result = self.decoder(torch.cat([mu_p, h_c], dim=-1))
        else:
            std = torch.exp(0.5 * logvar_p)
            samples = torch.stack([
                self.decoder(torch.cat([mu_p + torch.randn_like(std) * std, h_c], dim=-1))
                for _ in range(n_samples)
            ])
            result = samples.mean(dim=0)

        if was_training:
            self.train()
        return result

    def sample_from_prior(self, condition):
        """Gradient-carrying twin of generate() for joint training.

        Same prior-only path as generate() (never looks at the true target, so
        it doesn't leak ground truth), but WITHOUT @torch.no_grad() and WITHOUT
        forcing eval() — this lets a downstream classification loss backprop
        through prior_enc/prior_mu/prior_logvar/decoder, which is what actually
        makes the generated features "directly discriminative for the
        classification task" rather than merely reconstruction-accurate.
        """
        h_c = self.cond_enc(condition)
        h_p = self.prior_enc(h_c)
        mu_p = self.prior_mu(h_p)
        logvar_p = self.prior_logvar(h_p)

        if self.training:
            std = torch.exp(0.5 * logvar_p)
            z = mu_p + torch.randn_like(std) * std
        else:
            z = mu_p

        return self.decoder(torch.cat([z, h_c], dim=-1))


class CausalFeatureReconstructor(nn.Module):
    """Manages PET and MRI CVAEs conditioned on the clinical anchor.

    Clinical is the always-available anchor modality (X in the proposal).
    Each CVAE condition = [clinical_input, other_modality_or_zeros, availability_flag].

    Built-in per-feature z-score standardization ensures the CVAE operates on
    normalized data regardless of raw feature scales. Call fit_standardizer()
    with training data before training. The forward() and reconstruct() methods
    handle normalize/denormalize transparently.
    """

    def __init__(
        self,
        pet_dim,
        clinical_dim,
        mri_dim,
        use_clinical_mask=True,
        latent_dim=64,
        hidden_dim=256,
        dropout=0.1,
    ):
        super().__init__()
        self.pet_dim = pet_dim
        self.mri_dim = mri_dim
        self.clinical_dim = clinical_dim
        self.use_clinical_mask = use_clinical_mask

        clin_dim = clinical_dim * 2 if use_clinical_mask else clinical_dim
        self.clin_dim = clin_dim

        self.pet_std = FeatureStandardizer(pet_dim)
        self.clinical_std = FeatureStandardizer(clinical_dim)
        self.mri_std = FeatureStandardizer(mri_dim)

        self.pet_cvae = ModalityCVAE(
            target_dim=pet_dim,
            condition_dim=clin_dim + mri_dim + 1,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        self.mri_cvae = ModalityCVAE(
            target_dim=mri_dim,
            condition_dim=clin_dim + pet_dim + 1,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def fit_standardizer(self, pet_data, clinical_data, mri_data):
        """Compute and store per-feature mean/std from training data tensors.

        Args:
            pet_data: (N, pet_dim)
            clinical_data: (N, clinical_dim)
            mri_data: (N, mri_dim)
        """
        device = next(self.parameters()).device
        self.pet_std.fit(pet_data.to(device))
        self.clinical_std.fit(clinical_data.to(device))
        self.mri_std.fit(mri_data.to(device))

    def _norm_pet(self, x):
        return self.pet_std.normalize(x) if self.pet_std.fitted else x

    def _norm_clin(self, x):
        return self.clinical_std.normalize(x) if self.clinical_std.fitted else x

    def _norm_mri(self, x):
        return self.mri_std.normalize(x) if self.mri_std.fitted else x

    def _denorm_pet(self, x):
        return self.pet_std.denormalize(x) if self.pet_std.fitted else x

    def _denorm_mri(self, x):
        return self.mri_std.denormalize(x) if self.mri_std.fitted else x

    def _clin(self, clinical, mask):
        c = self._norm_clin(clinical)
        return torch.cat([c, mask], dim=-1) if self.use_clinical_mask else c

    def _pet_cond(self, clin, mri, has_mri):
        B, device = clin.shape[0], clin.device
        if mri is None or not has_mri:
            mri_part = torch.zeros(B, self.mri_dim, device=device)
            flag = torch.zeros(B, 1, device=device)
        else:
            mri_part = self._norm_mri(mri)
            flag = torch.ones(B, 1, device=device)
        return torch.cat([clin, mri_part, flag], dim=-1)

    def _mri_cond(self, clin, pet, has_pet):
        B, device = clin.shape[0], clin.device
        if pet is None or not has_pet:
            pet_part = torch.zeros(B, self.pet_dim, device=device)
            flag = torch.zeros(B, 1, device=device)
        else:
            pet_part = self._norm_pet(pet)
            flag = torch.ones(B, 1, device=device)
        return torch.cat([clin, pet_part, flag], dim=-1)

    def forward(
        self,
        pet_features,
        clinical_features,
        clinical_missing_mask,
        mri_features,
        reconstruct_pet=True,
        reconstruct_mri=True,
        pet_in_condition=True,
        mri_in_condition=True,
    ):
        """Training forward pass. Ground truth features required for all modalities.

        All inputs are RAW (unnormalized) features — standardization is handled
        internally. Returned recons are also in normalized space (for MSE loss);
        use denormalize to get back to original scale.

        Args:
            pet_features: (B, pet_dim) real PET features.
            clinical_features: (B, clinical_dim) real clinical features.
            clinical_missing_mask: (B, clinical_dim) binary mask for missing clinical values.
            mri_features: (B, mri_dim) real MRI features.
            reconstruct_pet: whether to reconstruct PET as a target.
            reconstruct_mri: whether to reconstruct MRI as a target.
            pet_in_condition: include PET in MRI-CVAE condition (False = simulate PET missing).
            mri_in_condition: include MRI in PET-CVAE condition (False = simulate MRI missing).

        Returns:
            recons: dict of reconstructed features in NORMALIZED space.
            losses: dict of per-component losses.
        """
        clin = self._clin(clinical_features, clinical_missing_mask)
        pet_norm = self._norm_pet(pet_features)
        mri_norm = self._norm_mri(mri_features)
        losses = {}
        recons = {}

        if reconstruct_pet:
            cond = self._pet_cond(clin, mri_features, mri_in_condition)
            out = self.pet_cvae(pet_norm, cond)
            losses["pet_recon_loss"] = out["recon_loss"]
            losses["pet_kl_loss"] = out["kl_loss"]
            losses["pet_decouple_loss"] = out["decouple_loss"]
            recons["pet"] = out["recon"]

        if reconstruct_mri:
            cond = self._mri_cond(clin, pet_features, pet_in_condition)
            out = self.mri_cvae(mri_norm, cond)
            losses["mri_recon_loss"] = out["recon_loss"]
            losses["mri_kl_loss"] = out["kl_loss"]
            losses["mri_decouple_loss"] = out["decouple_loss"]
            recons["mri"] = out["recon"]

        return recons, losses

    def compute_loss(self, losses, beta=1.0, gamma=0.1):
        """Weighted sum: recon + beta * kl + gamma * decouple."""
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        for key, val in losses.items():
            if "recon" in key:
                total = total + val
            elif "kl" in key:
                total = total + beta * val
            elif "decouple" in key:
                total = total + gamma * val
        return total

    @torch.no_grad()
    def reconstruct(
        self,
        clinical_features,
        clinical_missing_mask,
        pet_features=None,
        mri_features=None,
        n_samples=1,
    ):
        """Inference: generate missing modality features from available ones.

        Inputs are RAW features. Returns are DENORMALIZED back to original scale.

        Args:
            clinical_features: (B, clinical_dim) always available.
            clinical_missing_mask: (B, clinical_dim) binary mask.
            pet_features: (B, pet_dim) or None if missing.
            mri_features: (B, mri_dim) or None if missing.
            n_samples: number of prior samples to average (1 = deterministic).

        Returns:
            dict with keys for each reconstructed modality in original scale.
        """
        clin = self._clin(clinical_features, clinical_missing_mask)
        results = {}

        if pet_features is None:
            cond = self._pet_cond(clin, mri_features, mri_features is not None)
            recon_norm = self.pet_cvae.generate(cond, n_samples)
            results["pet"] = self._denorm_pet(recon_norm)

        if mri_features is None:
            cond = self._mri_cond(clin, pet_features, pet_features is not None)
            recon_norm = self.mri_cvae.generate(cond, n_samples)
            results["mri"] = self._denorm_mri(recon_norm)

        return results

    def reconstruct_differentiable(
        self,
        clinical_features,
        clinical_missing_mask,
        pet_features=None,
        mri_features=None,
    ):
        """Gradient-carrying twin of reconstruct(), for joint training.

        Same call signature and prior-only logic as reconstruct() (pass None for
        the modality to generate), but keeps the autograd graph intact so a
        classifier loss computed on the returned features can backprop into this
        CVAE. Use reconstruct() (no_grad) for actual inference; use this only
        inside a training loop where the output feeds into another model's
        forward pass under a loss you intend to backward().

        Inputs are RAW features; outputs are DENORMALIZED back to original scale.
        """
        clin = self._clin(clinical_features, clinical_missing_mask)
        results = {}

        if pet_features is None:
            cond = self._pet_cond(clin, mri_features, mri_features is not None)
            recon_norm = self.pet_cvae.sample_from_prior(cond)
            results["pet"] = self._denorm_pet(recon_norm)

        if mri_features is None:
            cond = self._mri_cond(clin, pet_features, pet_features is not None)
            recon_norm = self.mri_cvae.sample_from_prior(cond)
            results["mri"] = self._denorm_mri(recon_norm)

        return results


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.append(str(P.DATA_LOADER))
    from dataloader import build_dataloaders

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_dir = P.THESIS_ADNI_TABLES
    label_map = {"CN": 0, "MCI": 1, "AD": 2}

    dataset, subsets, loaders, split_info = build_dataloaders(
        pet_csv=data_dir / "pet_features_clean.csv",
        clinical_csv=data_dir / "clinical_features_clean.csv",
        mapping_csv=data_dir / "image_data_id_subject_visit_mapping_clean.csv",
        label_map=label_map,
        batch_size=32,
        seed=42,
    )

    sample = next(iter(loaders["train"]))
    pet_dim = sample["pet_features"].shape[1]
    clin_dim = sample["clinical_features"].shape[1]
    mri_dim = sample["mri_aseg_features"].shape[1]
    print(f"Dims: PET={pet_dim}, Clinical={clin_dim}, MRI={mri_dim}")
    print(f"Train/Val/Test: {len(subsets['train'])}/{len(subsets['val'])}/{len(subsets['test'])}")

    # Collect training set statistics for standardization.
    all_pet, all_clin, all_mri = [], [], []
    for batch in loaders["train"]:
        all_pet.append(batch["pet_features"])
        all_clin.append(batch["clinical_features"])
        all_mri.append(batch["mri_aseg_features"])
    all_pet = torch.cat(all_pet, dim=0)
    all_clin = torch.cat(all_clin, dim=0)
    all_mri = torch.cat(all_mri, dim=0)

    model = CausalFeatureReconstructor(
        pet_dim=pet_dim,
        clinical_dim=clin_dim,
        mri_dim=mri_dim,
        latent_dim=64,
        hidden_dim=256,
        dropout=0.1,
    ).to(device)
    model.fit_standardizer(all_pet, all_clin, all_mri)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {param_count:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    EPOCHS = 30
    print(f"\n--- Training {EPOCHS} epochs on real data ---")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for batch in loaders["train"]:
            pet = batch["pet_features"].to(device)
            clin = batch["clinical_features"].to(device)
            cmask = batch["clinical_missing_mask"].to(device)
            mri = batch["mri_aseg_features"].to(device)

            drop_mri = torch.rand(1).item() < 0.3
            drop_pet = torch.rand(1).item() < 0.3

            recons, losses = model(
                pet, clin, cmask, mri,
                pet_in_condition=not drop_pet,
                mri_in_condition=not drop_mri,
            )
            total = model.compute_loss(losses, beta=1.0, gamma=0.1)
            optimizer.zero_grad()
            total.backward()
            optimizer.step()
            epoch_loss += total.item()
            n_batches += 1

        avg = epoch_loss / n_batches
        if epoch <= 3 or epoch % 5 == 0:
            print(f"  epoch {epoch:3d} | avg_loss={avg:.4f}")

    # --- Validation: reconstruct PET from clinical + MRI ---
    print("\n--- Validation: reconstruct PET (conditioned on clinical + MRI) ---")
    model.eval()
    cos_sims, mses = [], []
    for batch in loaders["val"]:
        pet = batch["pet_features"].to(device)
        clin = batch["clinical_features"].to(device)
        cmask = batch["clinical_missing_mask"].to(device)
        mri = batch["mri_aseg_features"].to(device)

        out = model.reconstruct(clin, cmask, pet_features=None, mri_features=mri)
        cos_sims.append(F.cosine_similarity(out["pet"], pet, dim=-1).mean().item())
        mses.append(F.mse_loss(out["pet"], pet).item())

    print(f"  PET cosine similarity: {sum(cos_sims)/len(cos_sims):.4f}")
    print(f"  PET MSE:               {sum(mses)/len(mses):.4f}")

    # --- Validation: reconstruct MRI from clinical + PET ---
    print("\n--- Validation: reconstruct MRI (conditioned on clinical + PET) ---")
    cos_sims, mses = [], []
    for batch in loaders["val"]:
        pet = batch["pet_features"].to(device)
        clin = batch["clinical_features"].to(device)
        cmask = batch["clinical_missing_mask"].to(device)
        mri = batch["mri_aseg_features"].to(device)

        out = model.reconstruct(clin, cmask, pet_features=pet, mri_features=None)
        cos_sims.append(F.cosine_similarity(out["mri"], mri, dim=-1).mean().item())
        mses.append(F.mse_loss(out["mri"], mri).item())

    print(f"  MRI cosine similarity: {sum(cos_sims)/len(cos_sims):.4f}")
    print(f"  MRI MSE:               {sum(mses)/len(mses):.4f}")

    # --- Validation: reconstruct both from clinical only ---
    print("\n--- Validation: reconstruct PET+MRI (clinical only, no other modality) ---")
    pet_cos, mri_cos = [], []
    for batch in loaders["val"]:
        pet = batch["pet_features"].to(device)
        clin = batch["clinical_features"].to(device)
        cmask = batch["clinical_missing_mask"].to(device)
        mri = batch["mri_aseg_features"].to(device)

        out = model.reconstruct(clin, cmask, pet_features=None, mri_features=None)
        pet_cos.append(F.cosine_similarity(out["pet"], pet, dim=-1).mean().item())
        mri_cos.append(F.cosine_similarity(out["mri"], mri, dim=-1).mean().item())

    print(f"  PET cosine similarity (clinical only): {sum(pet_cos)/len(pet_cos):.4f}")
    print(f"  MRI cosine similarity (clinical only): {sum(mri_cos)/len(mri_cos):.4f}")

    print("\nDone.")
