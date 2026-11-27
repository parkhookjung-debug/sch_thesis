"""Matched head objectives. Consistency is only observed train-group grip MSE."""
import torch
from youtube_event_coarse_control_v3 import CoarseUniformHead
from youtube_event_weak_v1 import weak_loss
from heel_event_consistency_v6 import ARMS,coefficient


def logits(model,features):
    global_features = torch.nn.functional.normalize(features[:,0],dim=1)
    return model(global_features,features[:,1:])[0]


def objective(model,original,mirror,targets,weights,windows,labels,groups,arm,step):
    if arm not in ARMS:
        raise ValueError('Known fixed arm required')
    group_terms = []
    for group in groups:
        clip_terms = []
        for clip in labels['clips']:
            if clip['role']!='weak_train' or clip['group']!=group:
                continue
            positions = [i for i,w in enumerate(windows) if w['clip']==clip['key'] and weights[i,1]>0]
            if not positions:
                continue
            left = logits(model,original[positions])
            loss = weak_loss(left,targets[positions],weights[positions])
            if arm!='original_only':
                right = logits(model,mirror[positions])
                loss = .5*(loss+weak_loss(right,targets[positions],weights[positions]))
                if arm=='flip_consistency':
                    loss = loss+coefficient(step)*torch.mean((torch.sigmoid(left[:,1])-torch.sigmoid(right[:,1]))**2)
            clip_terms.append(loss)
        if not clip_terms:
            raise ValueError('Train group lacks observed support')
        group_terms.append(torch.stack(clip_terms).mean())
    if not group_terms:
        raise ValueError('Empty train groups')
    return torch.stack(group_terms).mean()


def scores(model,features):
    model.eval()
    with torch.inference_mode():
        return torch.sigmoid(logits(model,features))[:,1].numpy()
