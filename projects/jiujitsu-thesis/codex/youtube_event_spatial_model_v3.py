"""Gated MIL region pooling adapted to weak BJJ RGB windows; not a part detector."""
import torch
from torch import nn
from heel_hook_event_model_v1 import EventHead
from youtube_event_spatial_v3 import ARMS, SETTINGS


class SpatialHead(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError('Known spatial arm required')
        self.arm = arm
        self.head = EventHead(512, SETTINGS['hidden'])
        if arm != 'fine_uniform':
            self.gate_v = nn.Linear(512, SETTINGS['attention_hidden'])
            self.gate_u = nn.Linear(512, SETTINGS['attention_hidden'])
            self.gate_score = nn.Linear(SETTINGS['attention_hidden'], 1)

    def forward(self, global_features, region_features):
        expected = 6 if self.arm == 'coarse_attention' else 20
        if (global_features.ndim != 2 or region_features.shape != (len(global_features), expected, 512)
                or global_features.shape[1] != 512 or not torch.isfinite(global_features).all()
                or not torch.isfinite(region_features).all()
                or torch.any(torch.linalg.vector_norm(region_features, dim=2) < 1e-8)
                or torch.any(torch.linalg.vector_norm(global_features, dim=1) < 1e-8)):
            raise ValueError('Finite nonzero window/global/region features required')
        regions = torch.nn.functional.normalize(region_features, dim=2)
        if self.arm == 'fine_uniform':
            attention = torch.full(region_features.shape[:2], 1 / expected, dtype=regions.dtype, device=regions.device)
        else:
            gates = torch.tanh(self.gate_v(regions)) * torch.sigmoid(self.gate_u(regions))
            attention = torch.softmax(self.gate_score(gates).squeeze(-1) / SETTINGS['attention_temperature'], dim=1)
        pooled = torch.nn.functional.normalize((regions * attention[..., None]).sum(1), dim=1)
        context = torch.nn.functional.normalize(global_features, dim=1)
        mixed = torch.nn.functional.normalize(SETTINGS['global_context_weight'] * context +
                                              (1 - SETTINGS['global_context_weight']) * pooled, dim=1)
        # RGB features encode 1.28s; the GRU resets between windows to avoid clip-position cues.
        return self.head(mixed[:, None])[:, 0], attention
