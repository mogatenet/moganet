"""Loss combination used by MoGaNet training (no GAN or boundary loss)."""
import torch.nn as nn


class CombinedLoss(nn.Module):
    def __init__(self, loss_fns, weights=None):
        super().__init__()
        self.loss_fns = nn.ModuleList(loss_fns)
        self.weights = [0.4] * len(loss_fns) if weights is None else list(weights)
        if len(self.weights) != len(loss_fns):
            raise ValueError('weights must have one entry per loss function')

    def forward(self, outputs, targets):
        # main.py calls this once for each scale; 0.4 auxiliary scaling is in trainer.py.
        if isinstance(outputs, (tuple, list)):
            return sum(
                sum(w * fn(out, targets) for fn, w in zip(self.loss_fns, self.weights))
                for out in outputs
            )
        return sum(w * fn(outputs, targets) for fn, w in zip(self.loss_fns, self.weights))
