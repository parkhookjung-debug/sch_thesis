"""Feature-only anatomy validation; neither identity proof nor calibrated confidence."""
import math
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ('linear', 'mlp')
CLASSES = ('knee', 'ankle', 'nonjoint')
SETTINGS = dict(seed=10031, steps=100, checkpoint_every=20, lr=.01,
    weight_decay=0., patch_offsets=[-1, 0, 1], margins=[0., .5, 1., 2.],
    display_margin=.5, fit_normalization='licensed training samples only',
    inputs='48 conditional feature channels; no xy, owner ID or image ID',
    automatic_deployment=False, independent_accuracy=None)


def patch_feature(features, owner, xy):
    if features.shape != (2, 48, 96, 72) or not torch.isfinite(features).all():
        raise ValueError('Finite paired conditioned features required')
    if type(owner) is not int or owner not in (0, 1):
        raise ValueError('Invalid owner condition')
    xy = torch.as_tensor(xy, dtype=features.dtype, device=features.device)
    if xy.shape != (2,) or not torch.isfinite(xy).all():
        raise ValueError('Finite heatmap coordinate required')
    # Require the complete patch. No zero-padding or clamping missing evidence.
    if not (1 <= xy[0] <= 70 and 1 <= xy[1] <= 94):
        return None
    offsets = features.new_tensor(SETTINGS['patch_offsets'])
    yy, xx = torch.meshgrid(offsets, offsets, indexing='ij')
    grid = torch.stack(((xx + xy[0]) / 71 * 2 - 1,
                        (yy + xy[1]) / 95 * 2 - 1), -1)[None]
    return F.grid_sample(features[owner:owner+1], grid, align_corners=True,
                         mode='bilinear').mean((0, 2, 3))


def normalize_fit(x):
    if x.ndim != 2 or x.shape[1] != 48 or not len(x) or not torch.isfinite(x).all():
        raise ValueError('Finite nonempty training features required')
    return x.mean(0), x.std(0, unbiased=False).clamp_min(1e-4)


def model(arm):
    if arm == 'linear':
        return nn.Linear(48, 3)
    if arm == 'mlp':
        return nn.Sequential(nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 3))
    raise ValueError('Unknown comparison arm')


def decision(logits, expected, margin):
    if logits.shape != (3,) or not torch.isfinite(logits).all():
        raise ValueError('Finite three-class logits required')
    if expected not in (0, 1) or type(expected) is not int:
        raise ValueError('Candidate must be knee or ankle')
    if not math.isfinite(margin) or margin < 0:
        raise ValueError('Finite nonnegative rejection margin required')
    winner = int(logits.argmax())
    others = logits[torch.arange(3, device=logits.device) != expected]
    gap = float(logits[expected] - others.max())
    accepted = winner == expected and gap > margin
    reason = ('feature_class_consistent_not_verified' if accepted else
              'nonjoint_feature' if winner == 2 else
              'joint_kind_disagreement' if winner != expected else
              'insufficient_logit_margin')
    return dict(candidate_retained=accepted, reason=reason,
        predicted_feature_class=CLASSES[winner], classifier_logit_margin=gap,
        classifier_score_is_probability=False, identity_verified=False,
        measurement_eligible=False, side='unknown', clinical_angles=None,
        risk_warning=None)


def training_fit(logits, y):
    if logits.shape != (len(y), 3) or not torch.isfinite(logits).all():
        raise ValueError('Invalid training-fit logits')
    if y.dtype != torch.int64 or not torch.isin(y, torch.tensor([0, 1, 2])).all():
        raise ValueError('Invalid weak classes')
    confusion = torch.zeros(3, 3, dtype=torch.int64)
    for truth, pred in zip(y, logits.argmax(1)):
        confusion[int(truth), int(pred)] += 1
    curves = []
    for margin in SETTINGS['margins']:
        positives = [decision(logits[i], int(y[i]), margin)['candidate_retained']
                     for i in range(len(y)) if y[i] < 2]
        negatives = [any(decision(logits[i], k, margin)['candidate_retained']
                         for k in (0, 1)) for i in range(len(y)) if y[i] == 2]
        curves.append(dict(margin=margin, weak_positive_samples=len(positives),
            weak_positive_retained=sum(positives), weak_nonjoint_samples=len(negatives),
            weak_nonjoint_rejected=len(negatives)-sum(negatives)))
    return dict(weak_label_training_confusion=confusion.tolist(), curves=curves,
                independent_accuracy=None, role='training_fit_only_not_accuracy')
