"""Second-generation acquisition gate.

The v1 gate (model/UDD/v7/stepwise_gate.py) has two limitations that cap how well the
stepwise loop can trade modalities for accuracy:

1. **Its training label asks the wrong question.** v1 labels a sample "continue" whenever the
   current prediction is wrong:

       wrong0 = (p0.argmax(1) != labels);  y = wrong0

   But being wrong now does not mean a scan will help. A subject misclassified on clinical
   data *and still misclassified with all three modalities* is a hopeless case — sending it
   for a PET buys nothing. v2 labels "continue" only when the extra modality actually flips
   the prediction from wrong to right, which is precisely the set of subjects a scan pays off
   for. This is the change that serves "fewer modalities, same accuracy" most directly.

2. **It sees a single number.** v1 consumes only the fused uncertainty u, so it has two
   parameters and its output is squeezed into a narrow band — measured at [0.369, 0.673] on
   ADNI, which leaves a uniform threshold sweep with almost no usable operating points. v2
   adds the features that were already available at the same point in the loop: the top-1/top-2
   margin, the predictive entropy, and each modality's own uncertainty rather than only the
   fused one. (v1's forward() even accepts a `probs` argument it never uses.)

v1 checkpoints keep loading through the original class; nothing here modifies it.
"""

import numpy as np
import torch
import torch.nn as nn

# Feature order is fixed — it is baked into every saved checkpoint.
FEATURE_NAMES = [
    "u_fused",        # fused Dempster-Shafer uncertainty, the only thing v1 saw
    "margin",         # p(top-1) - p(top-2); small margin = genuinely undecided
    "entropy",        # normalised predictive entropy, over the whole distribution
    "max_prob",       # confidence in the current answer
    "u_clinical",     # per-view uncertainties: which stream is the uncertain one
    "u_mri",
    "u_pet",
]
N_FEATURES = len(FEATURE_NAMES)


def build_gate_features(probs, u_fused, per_view_u):
    """Assemble the gate's input from one forward pass.

    Args:
        probs:      (B, C) fused class probabilities
        u_fused:    (B,) or (B, 1) fused uncertainty mass
        per_view_u: dict with keys 'clinical', 'mri', 'pet' -> (B,) uncertainty per view.
                    A view that has not been acquired yet contributes 1.0, the vacuous value
                    an all-ones Dirichlet produces, so "not yet seen" and "seen but
                    uninformative" are represented consistently.
    Returns:
        (B, N_FEATURES) float tensor
    """
    probs = probs.detach()
    n_classes = probs.shape[1]

    top2 = probs.topk(min(2, n_classes), dim=1).values
    margin = top2[:, 0] - top2[:, 1] if n_classes >= 2 else torch.ones_like(top2[:, 0])

    entropy = -(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(dim=1)
    entropy = entropy / np.log(n_classes)          # normalised to [0, 1]

    return torch.stack([
        u_fused.detach().view(-1),
        margin,
        entropy,
        probs.max(dim=1).values,
        per_view_u["clinical"].view(-1),
        per_view_u["mri"].view(-1),
        per_view_u["pet"].view(-1),
    ], dim=1).float()


class GateV2(nn.Module):
    """Logistic gate over the richer feature set: P(acquire the next modality)."""

    def __init__(self, n_classes: int, n_features: int = N_FEATURES):
        super().__init__()
        self.n_classes = n_classes
        self.n_features = n_features
        self.linear = nn.Linear(n_features, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.constant_(self.linear.bias, 0.0)
        # Standardisation statistics, fitted on the training fold and stored with the model
        # so inference reproduces training exactly.
        self.register_buffer("feat_mean", torch.zeros(n_features))
        self.register_buffer("feat_std", torch.ones(n_features))

    def fit_scaler(self, X):
        self.feat_mean.copy_(X.mean(dim=0))
        self.feat_std.copy_(X.std(dim=0).clamp_min(1e-6))

    def _scale(self, X):
        return (X - self.feat_mean) / self.feat_std

    def forward(self, X):
        """P(continue), shape (B,)."""
        return torch.sigmoid(self.linear(self._scale(X))).squeeze(1)

    def decide(self, X, threshold: float = 0.5):
        """BoolTensor (B,): True = acquire the next modality."""
        return self.forward(X) > threshold

    def save(self, path, extra=None):
        payload = {
            "state_dict": self.state_dict(),
            "n_classes": self.n_classes,
            "n_features": self.n_features,
            "feature_names": FEATURE_NAMES,
            "version": "v2",
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    @classmethod
    def load(cls, path, device="cpu"):
        state = torch.load(path, map_location=device, weights_only=False)
        gate = cls(state["n_classes"], state.get("n_features", N_FEATURES))
        gate.load_state_dict(state["state_dict"])
        return gate.to(device).eval()
