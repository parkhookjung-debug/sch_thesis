"""Selected weak Gaussian distributions, not inferred visibility or clinical GT."""
import torch


def spatial_weak_loss(output, targets, weights, temperature=.05):
    if (output.shape!=targets.shape or output.ndim!=4 or weights.shape!=output.shape[:2]
            or temperature<=0 or not torch.isfinite(output).all()
            or not torch.isfinite(targets).all() or (targets<0).any()
            or not torch.isin(weights,torch.tensor([0.,1.],device=weights.device)).all()):
        raise ValueError('Finite paired maps and binary weak selection required')
    active=weights>0
    if not active.any(): return output.sum()*0.
    maps=targets.flatten(2)
    mass=maps.sum(-1)
    if (mass[active]<=0).any(): raise ValueError('Selected target has no density')
    density=maps/mass.clamp_min(1e-12).unsqueeze(-1)
    logprob=torch.log_softmax(output.flatten(2)/temperature,dim=-1)
    return -(density*logprob).sum(-1)[active].mean()
