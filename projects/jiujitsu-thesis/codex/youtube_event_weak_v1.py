"""Explicit AI-weak event route, never accepted as reviewed event ground truth."""
import numpy as np
from heel_hook_event_learning_v1 import EVENTS


def weak_targets(times, clip, labels):
    if (labels.get('label_origin') != 'AI_temporal_visual_estimate_not_expert_GT'
            or labels.get('independent_ground_truth') is not False
            or labels.get('clinical_risk_labels') is not False
            or labels.get('label_selection_before_model_scores') is not True):
        raise ValueError('Explicit weak-only label contract required')
    weight = labels['weak_weight']
    if not np.isfinite(weight) or not 0 < weight <= .5:
        raise ValueError('Bounded weak supervision weight required')
    times = np.asarray(times, float)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Finite increasing source-center times required')
    values = np.zeros((len(times), 4), np.float32)
    weights = np.zeros_like(values)
    if clip['role'] != 'weak_train':
        if clip['intervals']:
            raise ValueError('Unlabeled probe must not contain weak train targets')
        return values, weights
    seen = []
    for interval in clip['intervals']:
        if interval['event'] not in labels['enabled_events'] or interval['event'] not in EVENTS or interval['state'] not in ('positive', 'negative'):
            raise ValueError('Unsupported weak event/state')
        start, end = interval['start_s'], interval['end_s']
        if not np.isfinite([start, end]).all() or not clip['start_s'] <= start < end <= clip['end_s']:
            raise ValueError('Weak interval outside source clip')
        if not interval.get('evidence'):
            raise ValueError('Direct visual observation explanation required')
        if any(old['event'] == interval['event'] and min(end, old['end_s']) > max(start, old['start_s']) for old in seen):
            raise ValueError('Overlapping weak targets')
        seen.append(interval)
        channel = EVENTS.index(interval['event'])
        selected = (times >= start) & (times < end)
        values[selected, channel] = interval['state'] == 'positive'
        weights[selected, channel] = weight
    return values, weights


def verify_groups(clips):
    owners = {}
    for clip in clips:
        if clip['role'] not in ('weak_train', 'unlabeled_development_probe'):
            raise ValueError('No independent test or reviewed-role promotion in weak pilot')
        group = clip['group']
        if group in owners and owners[group] != clip['role']:
            raise ValueError('Source/athlete group leakage')
        owners[group] = clip['role']
    return owners


def weak_loss(logits, targets, weights):
    import torch
    if logits.shape != targets.shape or targets.shape != weights.shape:
        raise ValueError('Weak event shapes differ')
    if not torch.isfinite(logits).all() or not torch.isfinite(targets).all() or not torch.isfinite(weights).all():
        raise ValueError('Nonfinite weak event inputs')
    if (weights < 0).any() or (weights > .5).any() or not (weights > 0).any():
        raise ValueError('Unknown-only or unbounded weak targets')
    if not torch.all((targets == 0) | (targets == 1)):
        raise ValueError('Binary weak placeholders required')
    terms = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    # Keep the bounded weak mass; other objectives can share the same loss later.
    return (terms * weights).sum() / (weights > 0).sum()
