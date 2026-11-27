import unittest
from types import SimpleNamespace

import torch
from torch import nn

from early_upper_conditioning import (as_map,as_tokens,suffix_features,
                                     EarlyUpperBridge,capture_prefix)


class DummyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleList([nn.Identity() for _ in range(12)])
        self.layers[11]=nn.Linear(384,384)
        self.ln1=nn.LayerNorm(384)
        self.num_extra_tokens=0;self.out_type='featmap';self.out_indices=(11,);self.final_norm=True
        for p in self.parameters():p.requires_grad_(False)
        self.eval()

    def forward(self,x):
        for layer in self.layers:x=layer(x)
        return (as_map(self.ln1(x)),)


class EarlyUpperTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4);torch.manual_seed(7)
        self.backbone=DummyBackbone()
        self.tokens=torch.randn(1,192,384)
        self.features=suffix_features(self.backbone,self.tokens)
        self.prompts=torch.rand(2,2,16,12)

    def test_map_token_roundtrip(self):
        self.assertTrue(torch.equal(self.tokens,as_tokens(as_map(self.tokens))))

    def test_zero_initialized_bridge_preserves_official_feature(self):
        bridge=EarlyUpperBridge()
        for mode in ('early_prompt','early_zero','late_prompt'):
            out=bridge(self.backbone,self.tokens,self.features,self.prompts,mode)
            torch.testing.assert_close(out,self.features.expand(2,-1,-1,-1),rtol=1e-5,atol=1e-6)

    def test_prompt_swap_exchanges_outputs(self):
        bridge=EarlyUpperBridge()
        with torch.no_grad():bridge.adapter.restore.weight.normal_(0,.02)
        a=bridge(self.backbone,self.tokens,self.features,self.prompts,'early_prompt')
        b=bridge(self.backbone,self.tokens,self.features,self.prompts.flip(0),'early_prompt')
        self.assertTrue(torch.equal(a.flip(0),b))

    def test_zero_control_cannot_separate_identical_rgb(self):
        bridge=EarlyUpperBridge()
        with torch.no_grad():bridge.adapter.restore.weight.normal_(0,.02)
        out=bridge(self.backbone,self.tokens,self.features,self.prompts,'early_zero')
        self.assertTrue(torch.equal(out[0],out[1]))

    def test_gradient_flows_through_frozen_suffix(self):
        bridge=EarlyUpperBridge()
        out=bridge(self.backbone,self.tokens,self.features,self.prompts,'early_prompt')
        out[:,0,0,0].sum().backward()
        self.assertGreater(float(bridge.adapter.restore.weight.grad.abs().sum()),0.)
        self.assertTrue(all(p.grad is None for p in self.backbone.parameters()))

    def test_capture_and_replay_match_and_hook_removed(self):
        model=SimpleNamespace(backbone=self.backbone,extract_feat=self.backbone)
        tokens,features=capture_prefix(model,self.tokens)
        self.assertTrue(torch.equal(tokens,self.tokens))
        self.assertTrue(torch.equal(features,self.features))
        self.assertEqual(len(self.backbone.layers[9]._forward_pre_hooks),0)

    def test_invalid_shapes_and_training_mode_rejected(self):
        with self.assertRaises(ValueError):as_map(torch.zeros(1,193,384))
        self.backbone.train()
        with self.assertRaises(ValueError):suffix_features(self.backbone,self.tokens)

    def test_does_not_mutate_source_or_prompts(self):
        t=self.tokens.clone();p=self.prompts.clone()
        EarlyUpperBridge()(self.backbone,self.tokens,self.features,self.prompts,'early_prompt')
        self.assertTrue(torch.equal(t,self.tokens));self.assertTrue(torch.equal(p,self.prompts))


if __name__=='__main__':unittest.main()
