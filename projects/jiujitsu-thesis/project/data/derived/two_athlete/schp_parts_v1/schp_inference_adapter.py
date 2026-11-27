"""Inference-only port of official SCHP InPlaceABN eval arithmetic (MIT source)."""
import importlib.util
import sys
import types

import torch
from torch import nn
from torch.nn import functional as F


class EvalABN(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=.1, affine=True, activation='leaky_relu', slope=.01):
        super().__init__()
        if activation not in ('none', 'relu', 'leaky_relu', 'elu'):
            raise ValueError('Unsupported activation')
        self.eps, self.activation, self.slope = eps, activation, slope
        self.weight = nn.Parameter(torch.ones(num_features)) if affine else None
        self.bias = nn.Parameter(torch.zeros(num_features)) if affine else None
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))

    def forward(self, x):
        if self.training:
            raise RuntimeError('SCHP compatibility adapter is inference-only')
        # Official CPU/CUDA kernel uses abs(weight)+eps, not ordinary signed BN.
        gamma = self.weight.abs()+self.eps if self.weight is not None else torch.ones_like(self.running_var)
        y = (x-self.running_mean[None, :, None, None])*(torch.rsqrt(self.running_var+self.eps)*gamma)[None, :, None, None]
        if self.bias is not None:
            y = y+self.bias[None, :, None, None]
        if self.activation == 'relu': return F.relu(y)
        if self.activation == 'leaky_relu': return F.leaky_relu(y, self.slope)
        if self.activation == 'elu': return F.elu(y)
        return y


def source_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_architecture(path):
    shim = types.ModuleType('modules'); shim.InPlaceABNSync = EvalABN
    original = sys.modules.get('modules')
    sys.modules['modules'] = shim
    try:
        return source_module(path, 'frozen_schp_architecture')
    finally:
        if original is None: sys.modules.pop('modules', None)
        else: sys.modules['modules'] = original
