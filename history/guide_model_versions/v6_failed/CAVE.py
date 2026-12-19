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
    """Hierarchical, cost-ordered variant: clinical (cheapest, always
    available) -> MRI (mid-cost) -> PET (most expensive). Unlike v5's
    symmetric CausalFeatureReconstructor (PET and MRI condition on each
    other interchangeably with random dropout), this is a FIXED
    one-directional hierarchy:

        MRI is generated from clinical ALONE — it never conditions on PET.
        PET is generated from clinical + MRI, where the MRI half of the
        condition is *always* present: the real MRI embedding when MRI is
        observed, or the MRI-CVAE's own reconstruction when MRI itself is
        missing (chained generation, clinical-only scenario). A
        real-vs-generated flag tells PET-CVAE which case it's in.

    Every embedding argument (pet_emb, clin_emb, mri_emb) is expected to
    already be a UDD token embedding of shape (batch, embed_dim), obtained
    via a paired frozen UDD's encode_pet()/encode_clinical()/encode_mri()
    (see UDD_tabular_token.py). No raw-feature normalization is needed here
    — TabularTokenizer's output already ends in a LayerNorm.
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

        # MRI's condition is clinical only.
        self.mri_cvae = ModalityCVAE(
            target_dim=embed_dim,
            condition_dim=embed_dim,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        # PET's condition is [clinical, MRI(real-or-generated), is_mri_real flag].
        self.pet_cvae = ModalityCVAE(
            target_dim=embed_dim,
            condition_dim=embed_dim + embed_dim + 1,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def _pet_cond(self, clin_emb, mri_part, is_mri_real):
        B, device = clin_emb.shape[0], clin_emb.device
        flag_val = 1.0 if is_mri_real else 0.0
        flag = torch.full((B, 1), flag_val, device=device)
        return torch.cat([clin_emb, mri_part, flag], dim=-1)

    def reconstruct_mri(self, clin_emb, mri_emb):
        """Training-mode MRI reconstruction (differentiable, uses the real
        mri_emb as the posterior's target). Returns (recon, losses)."""
        out = self.mri_cvae(mri_emb, clin_emb)
        losses = {
            "mri_recon_loss": out["recon_loss"],
            "mri_kl_loss": out["kl_loss"],
            "mri_decouple_loss": out["decouple_loss"],
        }
        return out["recon"], losses

    def reconstruct_pet(self, clin_emb, mri_part, is_mri_real, pet_emb):
        """Training-mode PET reconstruction, conditioned on a caller-chosen
        MRI part (real mri_emb, or another call's reconstructed MRI, for
        train/inference consistency — see module docstring). Returns
        (recon, losses)."""
        cond = self._pet_cond(clin_emb, mri_part, is_mri_real)
        out = self.pet_cvae(pet_emb, cond)
        losses = {
            "pet_recon_loss": out["recon_loss"],
            "pet_kl_loss": out["kl_loss"],
            "pet_decouple_loss": out["decouple_loss"],
        }
        return out["recon"], losses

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
    def generate_mri(self, clin_emb, n_samples=1):
        """Inference: sample a synthetic MRI embedding from clinical alone."""
        return self.mri_cvae.generate(clin_emb, n_samples)

    @torch.no_grad()
    def generate_pet(self, clin_emb, mri_part, is_mri_real, n_samples=1):
        """Inference: sample a synthetic PET embedding from clinical + MRI
        (mri_part may itself be a generate_mri() output — chain the calls
        for the clinical-only scenario)."""
        cond = self._pet_cond(clin_emb, mri_part, is_mri_real)
        return self.pet_cvae.generate(cond, n_samples)

    @torch.no_grad()
    def reconstruct(self, clin_emb, pet_emb=None, mri_emb=None, n_samples=1):
        """Inference convenience wrapper. Chains MRI -> PET automatically
        when both are missing (clinical-only scenario): generates MRI from
        clinical first, then feeds that generated MRI into PET's condition.

        Args:
            clin_emb: (B, embed_dim) always available.
            pet_emb: (B, embed_dim) or None if missing.
            mri_emb: (B, embed_dim) or None if missing.
            n_samples: number of prior samples to average (1 = deterministic).

        Returns:
            dict with keys for each reconstructed modality's embedding
            (only entries for what was actually missing/generated).
        """
        results = {}

        mri_is_real = mri_emb is not None
        mri_for_pet = mri_emb if mri_is_real else self.generate_mri(clin_emb, n_samples)
        if not mri_is_real:
            results["mri"] = mri_for_pet

        if pet_emb is None:
            results["pet"] = self.generate_pet(clin_emb, mri_for_pet, mri_is_real, n_samples)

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
        mri_recon, mri_losses = model.reconstruct_mri(clin_emb, mri_emb)

        use_generated = step % 2 == 0  # alternate real-MRI vs chained-generated-MRI condition
        mri_part = mri_recon if use_generated else mri_emb
        pet_recon, pet_losses = model.reconstruct_pet(clin_emb, mri_part, not use_generated, pet_emb)

        losses = {**mri_losses, **pet_losses}
        total = model.compute_loss(losses, beta=1.0, gamma=0.1)
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        print(f"  step {step} | loss={total.item():.4f} | use_generated_mri={use_generated} | "
              f"pet_recon shape={tuple(pet_recon.shape)} mri_recon shape={tuple(mri_recon.shape)}")

    model.eval()
    # clinical + real MRI -> PET missing
    out = model.reconstruct(clin_emb, pet_emb=None, mri_emb=mri_emb)
    assert out["pet"].shape == (batch_size, embed_dim)
    # clinical + real PET -> MRI missing (MRI ignores PET regardless)
    out = model.reconstruct(clin_emb, pet_emb=pet_emb, mri_emb=None)
    assert out["mri"].shape == (batch_size, embed_dim)
    # clinical only -> chained MRI then PET
    out = model.reconstruct(clin_emb, pet_emb=None, mri_emb=None)
    assert out["mri"].shape == (batch_size, embed_dim)
    assert out["pet"].shape == (batch_size, embed_dim)

    print("\nShapes and gradient flow check out. Done.")
