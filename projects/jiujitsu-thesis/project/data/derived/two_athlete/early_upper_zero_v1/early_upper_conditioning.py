"""Inject only current upper prompts before the final frozen ViT blocks."""
import torch
from torch import nn

from prompt_feature_adapter import PromptFeatureAdapter

SPLIT = 9
SHAPE = (16,12)
MODES = ('early_prompt','early_zero','late_prompt')


def check_backbone(backbone):
    if (len(backbone.layers)!=12 or backbone.num_extra_tokens!=0
            or backbone.out_type!='featmap' or tuple(backbone.out_indices)!=(11,)
            or not backbone.final_norm or backbone.training):
        raise ValueError('Pinned eval-mode twelve-block no-CLS ViT required')


def as_map(tokens):
    if tokens.ndim!=3 or tokens.shape[1:]!=(192,384) or not torch.isfinite(tokens).all():
        raise ValueError('Expected finite 192x384 current image tokens')
    return tokens.reshape(tokens.shape[0],16,12,384).permute(0,3,1,2)


def as_tokens(features):
    if features.ndim!=4 or features.shape[1:]!=(384,16,12):
        raise ValueError('Expected 384x16x12 features')
    return features.permute(0,2,3,1).reshape(features.shape[0],192,384)


def suffix_features(backbone,tokens):
    check_backbone(backbone)
    as_map(tokens)
    x=tokens
    for layer in backbone.layers[SPLIT:]:
        x=layer(x)
    return as_map(backbone.ln1(x))


def capture_prefix(model,inputs):
    """Capture the actual official layer input, not a guessed positional embedding."""
    check_backbone(model.backbone)
    captured=[]
    hook=model.backbone.layers[SPLIT].register_forward_pre_hook(
        lambda m,args:captured.append(args[0].detach().clone()))
    try:
        with torch.no_grad():features=model.extract_feat(inputs)[0].detach()
    finally:
        hook.remove()
    if len(captured)!=1:raise ValueError('Expected one official backbone input')
    with torch.no_grad():replayed=suffix_features(model.backbone,captured[0])
    if not torch.equal(replayed,features):raise ValueError('Suffix does not reproduce official features exactly')
    return captured[0],features


class EarlyUpperBridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter=PromptFeatureAdapter()

    def forward(self,backbone,tokens,final_features,prompts,mode):
        if mode not in MODES:raise ValueError('Unknown upper-conditioning mode')
        if tokens.shape!=(1,192,384) or final_features.shape!=(1,384,16,12) or prompts.shape!=(2,2,16,12):
            raise ValueError('One shared image and two upper prompt pairs required')
        if mode=='late_prompt':
            return self.adapter(final_features.expand(2,-1,-1,-1),prompts)
        maps=as_map(tokens).expand(2,-1,-1,-1)
        conditioning=prompts if mode=='early_prompt' else torch.zeros_like(prompts)
        modified=self.adapter(maps,conditioning)
        return suffix_features(backbone,as_tokens(modified))
