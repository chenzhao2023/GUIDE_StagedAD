import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange


# =============================================================================
# Evidential learning losses
# =============================================================================


def KL(alpha, c):
    """KL divergence between Dirichlet(alpha) and a uniform Dirichlet prior."""
    beta = torch.ones((1, c), device=alpha.device, dtype=alpha.dtype)

    sum_alpha = torch.sum(alpha, dim=1, keepdim=True)
    sum_beta = torch.sum(beta, dim=1, keepdim=True)

    log_b_alpha = torch.lgamma(sum_alpha) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True)
    log_b_beta = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(sum_beta)

    digamma_sum_alpha = torch.digamma(sum_alpha)
    digamma_alpha = torch.digamma(alpha)

    kl = (
        torch.sum((alpha - beta) * (digamma_alpha - digamma_sum_alpha), dim=1, keepdim=True)
        + log_b_alpha
        + log_b_beta
    )
    return kl


def ce_loss(p, alpha, c, global_step, annealing_step):
    """Evidential classification loss: expected CE plus annealed KL regularizer."""
    dirichlet_sum = torch.sum(alpha, dim=1, keepdim=True)
    evidence = alpha - 1
    label = F.one_hot(p, num_classes=c)

    # Expected cross entropy under Dirichlet(alpha).
    ce_term = torch.sum(
        label * (torch.digamma(dirichlet_sum) - torch.digamma(alpha)),
        dim=1,
        keepdim=True,
    )

    annealing_coef = min(1, global_step / annealing_step)

    # Remove target-class evidence before KL, keeping non-target evidence only.
    adjusted_alpha = evidence * (1 - label) + 1
    kl_term = annealing_coef * KL(adjusted_alpha, c)

    return ce_term + kl_term


# =============================================================================
# Main UDD model
# =============================================================================


class UDD(nn.Module):
    """Uncertainty-aware three-view model with evidential DS fusion."""

    def __init__(
        self,
        classes,
        dim,
        depth,
        heads,
        lambda_epochs=1,
        seq_len=128,
        patch_size=16,
        dropout_rate=0,
        attention_dropout=0,
    ):
        super().__init__()
        self.classes = classes
        self.lambda_epochs = lambda_epochs
        self.MultiStreamTransformer = MultiHead_CrossAttention(
            seq_len=seq_len,
            patch_size=patch_size,
            dim=dim,
            depth=depth,
            heads=heads,
            num_classes=classes,
            dropout_rate=dropout_rate,
            attention_dropout=attention_dropout,
        )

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

    def forward(self, X, y, global_step, mask=None):
        """Return per-view evidence, fused evidence, evidential loss, and uncertainty."""
        evidence = self.infer(X, mask)

        loss = 0
        active_alpha = {}
        for view_idx in range(len(X)):
            alpha = evidence[view_idx] + 1
            if mask is None or mask[view_idx]:
                loss += ce_loss(y, alpha, self.classes, global_step, self.lambda_epochs)
                active_alpha[len(active_alpha)] = alpha

        fused_alpha, fused_uncertainty = self.DS_Combin(active_alpha)
        fused_evidence = fused_alpha - 1

        loss += ce_loss(y, fused_alpha, self.classes, global_step, self.lambda_epochs)
        loss = torch.mean(loss)

        return evidence, fused_evidence, loss, fused_uncertainty

    def infer(self, inputs, mask=None):
        """Infer non-negative evidence for the three views."""
        evidence_1, evidence_2, evidence_3 = self.MultiStreamTransformer(*inputs, mask=mask)
        return {0: evidence_1, 1: evidence_2, 2: evidence_3}


# =============================================================================
# Transformer helpers
# =============================================================================


def posemb_sincos_1d(patches, temperature=10000, dtype=torch.float32):
    """Create 1D sinusoidal positional embeddings for patch tokens."""
    _, n_tokens, dim = patches.shape
    device = patches.device
    dtype = patches.dtype

    assert dim % 2 == 0, "feature dimension must be multiple of 2 for sincos emb"

    positions = torch.arange(n_tokens, device=device)
    omega = torch.arange(dim // 2, device=device) / (dim // 2 - 1)
    omega = 1.0 / (temperature ** omega)

    embeddings = positions.flatten()[:, None] * omega[None, :]
    embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=1)
    return embeddings.type(dtype)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Global_Attention(nn.Module):
    """Cross-attention where x1 queries the concatenated context [x1, x2, x3]."""

    def __init__(self, dim, heads=8, dim_head=64, attention_dropout=0):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)
        self.attention_dropout = nn.Dropout(attention_dropout)

    def forward(self, x1, x2, x3, mask=None):
        x1 = self.norm1(x1)
        x2 = self.norm2(x2)
        x3 = self.norm3(x3)

        query = self.to_q(x1)
        context = torch.cat([x1, x2, x3], dim=1)
        key = self.to_k(context)
        value = self.to_v(context)

        query, key, value = map(
            lambda tensor: rearrange(tensor, "b n (h d) -> b h n d", h=self.heads),
            (query, key, value),
        )
        logits = torch.matmul(query, key.transpose(-1, -2)) * self.scale

        if mask is not None:
            # The key axis is the concatenation [x1 | x2 | x3], so each modality's block is
            # as wide as that modality's own token count. v7 took x1.shape[1] and repeated
            # it three times, which was correct only because every modality was tokenised to
            # the same fixed num_tokens. A per-feature tokenizer gives the three streams
            # different lengths (e.g. 708 / 37 / 335), so the widths are read individually.
            modality_masks = []
            for stream, is_active in zip((x1, x2, x3), mask):
                mask_value = 0.0 if is_active else -1e9
                modality_masks.append(
                    torch.full(
                        (1, 1, 1, stream.shape[1]), mask_value, device=logits.device
                    )
                )
            logits = logits + torch.cat(modality_masks, dim=-1)

        attention = logits.softmax(dim=-1)
        attention = self.attention_dropout(attention)
        out = torch.matmul(attention, value)
        out = rearrange(out, "b h n d -> b n (h d)")

        return self.to_out(out)


class MultiStreamTransformer(nn.Module):
    """Three-stream transformer with simultaneous cross-modal attention updates.

    Each stream has its own independent FeedForward module so that PET, clinical,
    and MRI can learn modality-specific post-attention transformations without
    gradient interference from the other streams.
    """

    def __init__(self, dim, depth, heads, attention_dropout):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        Global_Attention(
                            dim,
                            heads=heads,
                            dim_head=dim // heads,
                            attention_dropout=attention_dropout,
                        ),
                        Global_Attention(
                            dim,
                            heads=heads,
                            dim_head=dim // heads,
                            attention_dropout=attention_dropout,
                        ),
                        Global_Attention(
                            dim,
                            heads=heads,
                            dim_head=dim // heads,
                            attention_dropout=attention_dropout,
                        ),
                        FeedForward(dim, dim * 4, attention_dropout),  # stream 1 (PET)
                        FeedForward(dim, dim * 4, attention_dropout),  # stream 2 (clinical)
                        FeedForward(dim, dim * 4, attention_dropout),  # stream 3 (MRI)
                    ]
                )
            )

    def forward(self, x1, x2, x3, mask=None):
        if mask is None:
            mask = [True, True, True]
        m1, m2, m3 = mask

        for cross_1, cross_2, cross_3, ff1, ff2, ff3 in self.layers:
            prev_x1, prev_x2, prev_x3 = x1, x2, x3

            x1 = cross_1(prev_x1, prev_x2, prev_x3, mask=[m1, m2, m3]) + prev_x1
            x2 = cross_2(prev_x2, prev_x3, prev_x1, mask=[m2, m3, m1]) + prev_x2
            x3 = cross_3(prev_x3, prev_x1, prev_x2, mask=[m3, m1, m2]) + prev_x3

            x1 = ff1(x1) + x1
            x2 = ff2(x2) + x2
            x3 = ff3(x3) + x3

        return x1, x2, x3


class MultiHead_CrossAttention(nn.Module):
    """Patch embedding + three-stream transformer + per-view evidence heads."""

    def __init__(
        self,
        *,
        seq_len,
        patch_size,
        num_classes,
        dim,
        depth,
        heads,
        dropout_rate,
        attention_dropout,
    ):
        super().__init__()

        assert seq_len % patch_size == 0, "Sequence length must be divisible by patch size."
        patch_dim = patch_size

        self.eeg_embed = self._make_patch_embed(patch_size, patch_dim, dim)
        self.eog_embed = self._make_patch_embed(patch_size, patch_dim, dim)
        self.emg_embed = self._make_patch_embed(patch_size, patch_dim, dim)

        self.MultiStreamTransformer = MultiStreamTransformer(
            dim,
            depth,
            heads,
            attention_dropout=attention_dropout,
        )
        self.modal_embed = nn.Parameter(torch.randn(3, 1, dim))

        self.eeg_head = nn.Sequential(nn.Linear(dim, num_classes), nn.Softplus())
        self.eog_head = nn.Sequential(nn.Linear(dim, num_classes), nn.Softplus())
        self.emg_head = nn.Sequential(nn.Linear(dim, num_classes), nn.Softplus())
        self.dropout = nn.Dropout(p=dropout_rate)

    @staticmethod
    def _make_patch_embed(patch_size, patch_dim, dim):
        return nn.Sequential(
            Rearrange("b c (n p) -> b n (p c)", p=patch_size, c=1),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, X1, X2, X3, mask=None):
        assert X1.shape == X2.shape == X3.shape, "Input sequences must have the same shape"
        if mask is None:
            mask = [True, True, True]

        x1 = self.dropout(self.eeg_embed(X1))
        x2 = self.dropout(self.eog_embed(X2))
        x3 = self.dropout(self.emg_embed(X3))

        if not mask[0]:
            x1 = torch.zeros_like(x1)
        if not mask[1]:
            x2 = torch.zeros_like(x2)
        if not mask[2]:
            x3 = torch.zeros_like(x3)

        x1 = rearrange(x1, "b ... d -> b (...) d") + posemb_sincos_1d(x1) + self.modal_embed[0]
        x2 = rearrange(x2, "b ... d -> b (...) d") + posemb_sincos_1d(x2) + self.modal_embed[1]
        x3 = rearrange(x3, "b ... d -> b (...) d") + posemb_sincos_1d(x3) + self.modal_embed[2]

        x1, x2, x3 = self.MultiStreamTransformer(x1, x2, x3, mask=mask)

        evidence_1 = self.eeg_head(x1.mean(dim=1))
        evidence_2 = self.eog_head(x2.mean(dim=1))
        evidence_3 = self.emg_head(x3.mean(dim=1))

        if not mask[0]:
            evidence_1 = torch.zeros_like(evidence_1)
        if not mask[1]:
            evidence_2 = torch.zeros_like(evidence_2)
        if not mask[2]:
            evidence_3 = torch.zeros_like(evidence_3)

        return evidence_1, evidence_2, evidence_3


# =============================================================================
# Minimal smoke test
# =============================================================================


if __name__ == "__main__":
    batch_size = 4
    n_classes = 2
    seq_len = 1000
    patch_size = 20
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    inputs = [torch.randn(batch_size, 1, seq_len, device=device) for _ in range(3)]
    labels = torch.randint(0, n_classes, (batch_size,), device=device)

    model = UDD(
        classes=n_classes,
        dim=256,
        depth=6,
        heads=8,
        seq_len=seq_len,
        patch_size=patch_size,
        attention_dropout=0.1,
        dropout_rate=0.1,
    ).to(device)

    evidence, fused_evidence, loss, uncertainty = model(inputs, labels, global_step=10)

    print("=" * 30)
    print("Model output check:")
    print(f"1. Number of evidence per view: {len(evidence)}")
    for view_idx, view_evidence in evidence.items():
        print(f"   - View {view_idx} evidence shape: {view_evidence.shape}")
    print(f"2. Fused evidence shape: {fused_evidence.shape}")
    print(f"3. Scalar loss: {loss.item():.4f}")
    print(f"4. Fused uncertainty average: {uncertainty.mean().item():.4f}")
    print("=" * 30)

    assert fused_evidence.shape == (batch_size, n_classes), "Output dimension error!"
    assert not torch.isnan(loss), "NaN loss occurred!"
    print("Test passed! Model logic closed loop normal.")
