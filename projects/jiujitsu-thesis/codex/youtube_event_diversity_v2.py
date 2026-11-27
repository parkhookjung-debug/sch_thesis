"""Fixed weak-learning ablations; same head capacity, source grouping, no GT claims."""
import numpy as np

ARMS = ('sequence', 'window_reset', 'window_cross_source')
SETTINGS = dict(steps=60, checkpoint_every=15, seed=721, hidden=32,
                learning_rate=.003, weight_decay=.001, grad_clip=1.,
                contrast_coefficient=.02, negative_cosine_margin=.2,
                encoder_frozen=True, calibrated=False, selection_on_scores=False)


def training_groups(clips):
    owners, videos = {}, {}
    for clip in clips:
        if clip['role'] not in ('weak_train', 'unlabeled_development_probe'):
            raise ValueError('Weak development roles only')
        group, video = clip['group'], clip['video_id']
        if group in owners and owners[group] != clip['role']:
            raise ValueError('Group role leakage')
        if video in videos and videos[video] != group:
            raise ValueError('Same original video split across groups')
        owners[group], videos[video] = clip['role'], group
    groups = sorted(g for g, role in owners.items() if role == 'weak_train')
    if len(groups) < 2:
        raise ValueError('Diversity comparison needs at least two training source groups')
    return groups


def folds(clips):
    groups = training_groups(clips)
    return [dict(name='leave_' + g, held_group=g, train_groups=[v for v in groups if v != g])
            for g in groups] + [dict(name='all_sources', held_group=None, train_groups=groups)]


def head_logits(model, tensor, arm):
    if arm not in ARMS or tensor.ndim != 2:
        raise ValueError('Known arm and windows/features matrix required')
    # Each feature already describes 1.28s of RGB. Resetting only removes across-window history.
    return model(tensor[None])[0] if arm == 'sequence' else model(tensor[:, None])[:, 0]


def prototype_contrast(model, features, labels, groups):
    import torch
    if len(features) != len(labels) or len(labels) != len(groups):
        raise ValueError('Observed contrast rows differ')
    embedded = torch.nn.functional.normalize(torch.tanh(model.adapter(features)), dim=1)
    prototypes = {}
    for group in sorted(set(groups)):
        for state in (0, 1):
            indices = [i for i, g in enumerate(groups) if g == group and int(labels[i]) == state]
            if indices:
                prototypes[group, state] = torch.nn.functional.normalize(embedded[indices].mean(dim=0), dim=0)
    terms = []
    keys = sorted(prototypes)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if a[0] == b[0]:
                continue
            similarity = (prototypes[a] * prototypes[b]).sum()
            terms.append(1 - similarity if a[1] == b[1] else torch.relu(similarity - SETTINGS['negative_cosine_margin']))
    return torch.stack(terms).mean() if terms else embedded.sum() * 0


def weak_diagnostic(scores, targets, weights):
    scores, targets, weights = (np.asarray(v) for v in (scores, targets, weights))
    selected = weights > 0
    if not selected.any():
        return dict(observed_weak_windows=0, weak_label_BCE=None,
                    weak_positive_mean=None, weak_negative_mean=None, independent_accuracy=None)
    p, y = np.clip(scores[selected], 1e-7, 1 - 1e-7), targets[selected]
    positive, negative = p[y == 1], p[y == 0]
    return dict(observed_weak_windows=int(selected.sum()),
                weak_label_BCE=float(np.mean(-y * np.log(p) - (1-y) * np.log(1-p))),
                weak_positive_mean=float(positive.mean()) if len(positive) else None,
                weak_negative_mean=float(negative.mean()) if len(negative) else None,
                independent_accuracy=None, metrics_role='agreement_with_AI_estimates_not_event_accuracy')
