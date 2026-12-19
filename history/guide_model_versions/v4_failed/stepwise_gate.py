"""Learnable linear gate for stepwise modality acquisition.

Replaces a fixed uncertainty threshold t with a trained logistic gate:

    P(continue) = sigmoid(w · u + b)

Two independent gates are trained per fold:
    gate_clin2mri : clinical-only → decide to add MRI
    gate_mri2pet  : clinical+MRI  → decide to add PET

Training label (self-supervised):
    1 (continue) — current prediction is wrong → more modalities needed
    0 (stop)     — current prediction is already correct
"""

import torch
import torch.nn as nn


class StepwiseGate(nn.Module):
    """Single-step linear gate: u → P(continue).

    Args:
        n_classes: stored for checkpoint compatibility
    """

    def __init__(self, n_classes: int):
        super().__init__()
        self.n_classes = n_classes
        self.linear = nn.Linear(1, 1)
        nn.init.ones_(self.linear.weight)    # higher u → more likely to continue
        nn.init.constant_(self.linear.bias, -1.0)

    def forward(self, u: torch.Tensor, probs: torch.Tensor = None) -> torch.Tensor:
        """Return P(continue), shape (B,).  probs is unused, kept for API compatibility."""
        return torch.sigmoid(self.linear(u)).squeeze(1)

    def decide(self, u: torch.Tensor, probs: torch.Tensor = None,
               threshold: float = 0.5) -> torch.Tensor:
        """BoolTensor (B,): True = continue acquiring, False = stop."""
        return self.forward(u, probs) > threshold

    def decide(self, u: torch.Tensor, probs: torch.Tensor,
               threshold: float = 0.5) -> torch.Tensor:
        """BoolTensor (B,): True = continue acquiring, False = stop."""
        return self.forward(u, probs) > threshold

    def save(self, path):
        torch.save({
            "state_dict": self.state_dict(),
            "n_classes":  self.n_classes,
        }, path)
        print(f"StepwiseGate saved → {path}")

    @classmethod
    def load(cls, path, device="cpu"):
        state = torch.load(path, map_location=device)
        gate  = cls(state["n_classes"])
        gate.load_state_dict(state["state_dict"])
        return gate
