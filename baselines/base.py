import torch.nn as nn

from htf.model import window_denorm, window_norm


class BaselineBase(nn.Module):
    """Shared wrapper: per-window normalization around core(x_normalized)."""

    def __init__(self, L, H, normalize=True):
        super().__init__()
        self.L, self.H = L, H
        self.normalize = normalize

    def core(self, xn):
        raise NotImplementedError

    def forward(self, x):
        if not self.normalize:
            return self.core(x)
        xn, mu, sd = window_norm(x)
        return window_denorm(self.core(xn), mu, sd)

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def n_weights(self):
        """Trainable parameters excluding biases."""
        n = 0
        for name, p in self.named_parameters():
            leaf = name.split(".")[-1]
            if p.requires_grad and leaf not in ("bias", "b") and not leaf.endswith("_bias"):
                n += p.numel()
        return n
