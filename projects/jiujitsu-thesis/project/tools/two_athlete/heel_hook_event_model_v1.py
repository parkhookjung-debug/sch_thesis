"""Common offline sequence baseline; GRU core is PyTorch, not a reproduced paper."""
import torch
from torch import nn


class EventHead(nn.Module):
    def __init__(self, input_size, hidden=32):
        super().__init__()
        self.adapter = nn.Linear(input_size, hidden)
        self.temporal = nn.GRU(hidden, hidden, batch_first=True)
        self.classifier = nn.Linear(hidden, 4)

    def forward(self, inputs):
        if inputs.ndim != 3 or not torch.isfinite(inputs).all():
            raise ValueError('Finite batch/time/features required')
        sequence, _ = self.temporal(torch.tanh(self.adapter(inputs)))
        return self.classifier(sequence)


def masked_loss(logits, targets, mask):
    if logits.shape != targets.shape or targets.shape != mask.shape or mask.dtype != torch.bool:
        raise ValueError('Masked event channel shapes differ')
    if not torch.isfinite(logits).all() or not torch.isfinite(targets).all() or not torch.all((targets == 0) | (targets == 1)):
        raise ValueError('Finite binary target placeholders required')
    if not mask.any():
        raise ValueError('No observed event supervision; do not optimize unknown targets')
    terms = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    return terms[mask].mean()
