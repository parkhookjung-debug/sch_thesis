"""Fixed weak-label experiment protocol; no labels inferred from predictions."""
import numpy as np

ARMS = ('original_only','flip_augmentation','flip_consistency')
SETTINGS = dict(seeds=[721,722,723],steps=60,checkpoint_every=15,hidden=32,
                learning_rate=.003,weight_decay=.001,grad_clip=1.,
                consistency_coefficient=.5,linear_warmup_steps=15,
                consistency_channel=1,weak_weight=.35,encoder_frozen=True,
                minimum_relative_gap_reduction=.20,maximum_weak_bce_increase=.02,
                minimum_weak_positive_negative_separation=.02,
                success_rule='both held-source folds, mean over fixed seeds, original-view weak BCE noninferiority',
                selection_on_competition=False,independent_ground_truth=False)


def observed_windows(windows):
    if len({w['key'] for w in windows}) != len(windows):
        raise ValueError('Duplicate source windows')
    rows = []
    for w in windows:
        weights = np.asarray(w['weak_weights'])
        targets = np.asarray(w['weak_targets'])
        if weights.shape != (4,) or targets.shape != (4,) or not np.isfinite(weights).all():
            raise ValueError('Four finite event channels required')
        if np.any((targets != 0)&(targets != 1)) or np.any(weights<0) or np.any(weights>.5):
            raise ValueError('Bounded binary weak target contract')
        if np.any(weights[[0,2,3]]!=0):
            raise ValueError('Only weak visible-grip channel may be trained')
        if weights[1]>0:
            if w['role']!='weak_train':
                raise ValueError('Probe must not become training data')
            rows.append(w)
    return rows


def training_indices(windows,groups):
    allowed = set(groups)
    if not allowed:
        raise ValueError('Training group required')
    rows = observed_windows(windows)
    selected = [i for i,w in enumerate(rows) if w['source_group'] in allowed]
    if not selected or {rows[i]['source_group'] for i in selected}!=allowed:
        raise ValueError('Requested group lacks observed weak support')
    return selected


def coefficient(step):
    if type(step) is not int or not 1<=step<=60:
        raise ValueError('Actual step1..60 required')
    return .5*min(step/15,1.)


def success(baseline,candidate):
    """Development criteria only; fewer unstable scores do not establish accuracy."""
    if baseline['gap']<=0:
        return dict(eligible=False,passed=False,reason='zero_baseline_gap',independent_accuracy=None)
    reduction = 1-candidate['gap']/baseline['gap']
    bce_increase = candidate['bce']-baseline['bce']
    separation = candidate.get('separation')
    return dict(eligible=separation is not None,passed=separation is not None and separation>=.02 and reduction>=.20 and bce_increase<=.02,
                relative_gap_reduction=float(reduction),weak_bce_increase=float(bce_increase),
                candidate_weak_positive_negative_separation=separation,
                independent_accuracy=None,clinical_effect=None)
