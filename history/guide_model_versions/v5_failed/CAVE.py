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


class CausalFeatureReconstructor(nn.Module):
    """Manages PET and MRI CVAEs operating entirely in UDD's own token-embedding
    space, conditioned on the clinical anchor's embedding — front-door mediator
    G*_s targets/conditions on UDD's learned dim-sized representation rather
    than raw PET/clinical/MRI feature vectors.

    Every argument to forward()/reconstruct() below (pet_emb, clin_emb, mri_emb)
    is expected to already be a UDD token embedding of shape (batch, embed_dim)
    — obtained via a paired, frozen UDD's encode_pet()/encode_clinical()/
    encode_mri() (see UDD_tabular_token.py). This class has no notion of raw
    feature dimensions or clinical_missing_mask at all — that handling lives
    inside UDD's own encode_clinical(), which the caller invokes before
    passing clin_emb in. There is therefore no separate normalization step
    either: TabularTokenizer already ends in a LayerNorm, so its output is
    already well-scaled — no FeatureStandardizer needed here.

    Each CVAE condition = [clinical_embedding, other_modality_embedding_or_zeros,
    availability_flag].
    """

    def __init__(
        self,
        embed_dim,
        latent_dim=64,
        hidden_dim=256,
        dropout=0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        condition_dim = embed_dim + embed_dim + 1

        self.pet_cvae = ModalityCVAE(
            target_dim=embed_dim,
            condition_dim=condition_dim,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        self.mri_cvae = ModalityCVAE(
            target_dim=embed_dim,
            condition_dim=condition_dim,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def _pet_cond(self, clin_emb, mri_emb, has_mri):
        B, device = clin_emb.shape[0], clin_emb.device
        if mri_emb is None or not has_mri:
            mri_part = torch.zeros(B, self.embed_dim, device=device)
            flag = torch.zeros(B, 1, device=device)
        else:
            mri_part = mri_emb
            flag = torch.ones(B, 1, device=device)
        return torch.cat([clin_emb, mri_part, flag], dim=-1)

    def _mri_cond(self, clin_emb, pet_emb, has_pet):
        B, device = clin_emb.shape[0], clin_emb.device
        if pet_emb is None or not has_pet:
            pet_part = torch.zeros(B, self.embed_dim, device=device)
            flag = torch.zeros(B, 1, device=device)
        else:
            pet_part = pet_emb
            flag = torch.ones(B, 1, device=device)
        return torch.cat([clin_emb, pet_part, flag], dim=-1)

    def forward(
        self,
        pet_emb,
        clin_emb,
        mri_emb,
        reconstruct_pet=True,
        reconstruct_mri=True,
        pet_in_condition=True,
        mri_in_condition=True,
    ):
        """Training forward pass. Ground-truth embeddings required for all modalities.

        Args:
            pet_emb: (B, embed_dim) real PET token embedding.
            clin_emb: (B, embed_dim) real clinical token embedding.
            mri_emb: (B, embed_dim) real MRI token embedding.
            reconstruct_pet: whether to reconstruct PET as a target.
            reconstruct_mri: whether to reconstruct MRI as a target.
            pet_in_condition: include PET in MRI-CVAE condition (False = simulate PET missing).
            mri_in_condition: include MRI in PET-CVAE condition (False = simulate MRI missing).

        Returns:
            recons: dict of reconstructed token embeddings, shape (B, embed_dim).
            losses: dict of per-component losses.
        """
        losses = {}
        recons = {}

        if reconstruct_pet:
            cond = self._pet_cond(clin_emb, mri_emb, mri_in_condition)
            out = self.pet_cvae(pet_emb, cond)
            losses["pet_recon_loss"] = out["recon_loss"]
            losses["pet_kl_loss"] = out["kl_loss"]
            losses["pet_decouple_loss"] = out["decouple_loss"]
            recons["pet"] = out["recon"]

        if reconstruct_mri:
            cond = self._mri_cond(clin_emb, pet_emb, pet_in_condition)
            out = self.mri_cvae(mri_emb, cond)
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
        clin_emb,
        pet_emb=None,
        mri_emb=None,
        n_samples=1,
    ):
        """Inference: generate the missing modality's TOKEN EMBEDDING from
        available ones (not raw features). Feed the result into UDD via
        pet_token_override / mri_token_override, bypassing that modality's
        own tokenizer.

        Args:
            clin_emb: (B, embed_dim) always available.
            pet_emb: (B, embed_dim) or None if missing.
            mri_emb: (B, embed_dim) or None if missing.
            n_samples: number of prior samples to average (1 = deterministic).

        Returns:
            dict with keys for each reconstructed modality's embedding.
        """
        results = {}

        if pet_emb is None:
            cond = self._pet_cond(clin_emb, mri_emb, mri_emb is not None)
            results["pet"] = self.pet_cvae.generate(cond, n_samples)

        if mri_emb is None:
            cond = self._mri_cond(clin_emb, pet_emb, pet_emb is not None)
            results["mri"] = self.mri_cvae.generate(cond, n_samples)

        return results


if __name__ == "__main__":
    # Minimal shape/gradient-flow check with fabricated embeddings — this
    # class now always requires a paired frozen UDD to produce real
    # embeddings, so the meaningful end-to-end test (real data, real UDD)
    # lives in training_framework/train_cvae_joint_embed.py instead.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    batch_size = 16
    embed_dim = 64

    model = CausalFeatureReconstructor(
        embed_dim=embed_dim,
        latent_dim=64,
        hidden_dim=256,
        dropout=0.1,
    ).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    pet_emb = torch.randn(batch_size, embed_dim, device=device)
    clin_emb = torch.randn(batch_size, embed_dim, device=device)
    mri_emb = torch.randn(batch_size, embed_dim, device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(1, 6):
        recons, losses = model(
            pet_emb, clin_emb, mri_emb,
            pet_in_condition=step % 2 == 0,
            mri_in_condition=step % 3 != 0,
        )
        total = model.compute_loss(losses, beta=1.0, gamma=0.1)
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        print(f"  step {step} | loss={total.item():.4f} | "
              f"pet_recon shape={tuple(recons['pet'].shape)} mri_recon shape={tuple(recons['mri'].shape)}")

    model.eval()
    out = model.reconstruct(clin_emb, pet_emb=None, mri_emb=mri_emb)
    assert out["pet"].shape == (batch_size, embed_dim)
    out = model.reconstruct(clin_emb, pet_emb=pet_emb, mri_emb=None)
    assert out["mri"].shape == (batch_size, embed_dim)

    print("\nShapes and gradient flow check out. Done.")
