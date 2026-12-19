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

Normalization is handled externally by the dataloader (z-score per modality
using train-set statistics). The CVAE operates entirely in normalized feature
space and returns reconstructions in the same space.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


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
        """Inference: sample from prior and decode."""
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


class CausalFeatureReconstructor(nn.Module):
    """Manages PET and MRI CVAEs conditioned on the clinical anchor.

    Clinical is the always-available anchor modality. Each CVAE condition is
    [clinical_input, other_modality_or_zeros, availability_flag].

    All inputs and outputs are expected to be in normalized feature space
    (z-scored by the dataloader). No internal standardization is performed.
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

    def _clin(self, clinical, mask):
        return torch.cat([clinical, mask], dim=-1) if self.use_clinical_mask else clinical

    def _pet_cond(self, clin, mri, has_mri):
        B, device = clin.shape[0], clin.device
        if mri is None or not has_mri:
            mri_part = torch.zeros(B, self.mri_dim, device=device)
            flag = torch.zeros(B, 1, device=device)
        else:
            mri_part = mri
            flag = torch.ones(B, 1, device=device)
        return torch.cat([clin, mri_part, flag], dim=-1)

    def _mri_cond(self, clin, pet, has_pet):
        B, device = clin.shape[0], clin.device
        if pet is None or not has_pet:
            pet_part = torch.zeros(B, self.pet_dim, device=device)
            flag = torch.zeros(B, 1, device=device)
        else:
            pet_part = pet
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
        """Training forward pass. All inputs are expected to be in normalized space.

        Args:
            pet_features: (B, pet_dim)
            clinical_features: (B, clinical_dim)
            clinical_missing_mask: (B, clinical_dim) binary mask for missing values.
            mri_features: (B, mri_dim)
            reconstruct_pet: whether to reconstruct PET.
            reconstruct_mri: whether to reconstruct MRI.
            pet_in_condition: include PET in MRI-CVAE condition (False = simulate PET missing).
            mri_in_condition: include MRI in PET-CVAE condition (False = simulate MRI missing).

        Returns:
            recons: dict of reconstructed features.
            losses: dict of per-component losses.
        """
        clin = self._clin(clinical_features, clinical_missing_mask)
        losses = {}
        recons = {}

        if reconstruct_pet:
            cond = self._pet_cond(clin, mri_features, mri_in_condition)
            out = self.pet_cvae(pet_features, cond)
            losses["pet_recon_loss"] = out["recon_loss"]
            losses["pet_kl_loss"] = out["kl_loss"]
            losses["pet_decouple_loss"] = out["decouple_loss"]
            recons["pet"] = out["recon"]

        if reconstruct_mri:
            cond = self._mri_cond(clin, pet_features, pet_in_condition)
            out = self.mri_cvae(mri_features, cond)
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

        All inputs and outputs are in normalized feature space. Returns a dict
        with keys for each reconstructed modality.

        Args:
            clinical_features: (B, clinical_dim) always available.
            clinical_missing_mask: (B, clinical_dim) binary mask.
            pet_features: (B, pet_dim) or None if missing.
            mri_features: (B, mri_dim) or None if missing.
            n_samples: number of prior samples to average (1 = deterministic).
        """
        clin = self._clin(clinical_features, clinical_missing_mask)
        results = {}

        if pet_features is None:
            cond = self._pet_cond(clin, mri_features, mri_features is not None)
            results["pet"] = self.pet_cvae.generate(cond, n_samples)

        if mri_features is None:
            cond = self._mri_cond(clin, pet_features, pet_features is not None)
            results["mri"] = self.mri_cvae.generate(cond, n_samples)

        return results
