"""Matched linear heads on frozen RGB features; no pseudo-label training."""
import hashlib
import numpy as np

from heel_interval_v26 import validate

CLASSES = ('entanglement', 'heel_control_visible', 'other_or_none')
ARMS = ('single_frame', 'temporal_mean')
SETTINGS = dict(schema='heel-comparison-protocol-v30', arms=list(ARMS), classes=list(CLASSES),
    steps=100, seeds=[2701, 2702, 2703], lr=.01, weight_decay=.01,
    feature_dim=512, frame_count=16, optimizer='Adam', device='CPU',
    encoder_frozen=True, temporal_order_model=False, same_head_parameter_count=True,
    task='human-labelled original-source-group development comparison',
    independent_test=False, clinical_warning=False, tiou=.5,
    target_clock='actual center-frame PTS relative to clip source start',
    prediction_intervals='nearest window-center output within sampled window support',
    future_context=True, real_time_warning=False)


def features_for_arms(features, units):
    features = np.asarray(features)
    if features.ndim != 2 or features.shape[1] != 512 or not np.isfinite(features).all():
        raise ValueError('Finite 512-dimensional frame features required')
    if any(len(u['frame_rows']) != 16 or u['center_frame_row'] != u['frame_rows'][8] or
           any(type(i) is not int or not 0 <= i < len(features) for i in u['frame_rows']) for u in units):
        raise ValueError('Invalid shared frame schedule')
    return dict(single_frame=np.array([features[u['center_frame_row']] for u in units], np.float32),
                temporal_mean=np.array([features[u['frame_rows']].mean(axis=0) for u in units], np.float32))


def targets_for_units(packet, review, units):
    validate(review, packet, review['reviewer_slot'], False)
    targets = np.full(len(units), -100, np.int64)
    if not review['submitted']:
        return targets
    for i, u in enumerate(units):
        c = review['clips'][u['clip']]
        if c['scene'] != 'two_target_athletes':
            continue
        s = next((s for s in c['segments'] if s['start_s'] <= u['reference_time_s'] < s['end_s']), None)
        if s is None:
            raise ValueError('Reference frame lies outside annotation clock')
        if s['label'] in CLASSES:
            targets[i] = CLASSES.index(s['label'])
    return targets


def folds_for_units(units, targets):
    folds = []
    for group in sorted({u['source_group'] for u in units}):
        train = [i for i, u in enumerate(units) if u['source_group'] != group and targets[i] >= 0]
        held = [i for i, u in enumerate(units) if u['source_group'] == group]
        counts = {int(targets[i]) for i in train}
        blockers = []
        if 1 not in counts:
            blockers.append('no_known_heel_control_training_examples')
        if not counts.intersection({0, 2}):
            blockers.append('no_known_non_target_training_examples')
        if not any(targets[i] >= 0 for i in held):
            blockers.append('no_known_held_group_examples')
        folds.append(dict(group=group, train=train, held=held, blockers=blockers,
                          independent_test=False))
    return folds


def fit_head(train_x, train_y, held_x, seed, steps=100, lr=.01, weight_decay=.01):
    import torch
    train_x, held_x = np.asarray(train_x, np.float32), np.asarray(held_x, np.float32)
    train_y = np.asarray(train_y)
    if train_x.ndim != 2 or train_x.shape[1] != 512 or held_x.ndim != 2 or held_x.shape[1] != 512:
        raise ValueError('Shared 512-dimensional features required')
    if len(train_x) != len(train_y) or len(train_y) == 0 or train_y.dtype.kind not in 'iu' or not np.isin(train_y, [0, 1, 2]).all():
        raise ValueError('Known human targets required; unknown is never negative')
    if not np.isfinite(train_x).all() or not np.isfinite(held_x).all():
        raise ValueError('Nonfinite head input')
    if type(steps) is not int or steps <= 0 or not np.isfinite(lr) or lr <= 0 or not np.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError('Invalid optimizer settings')
    torch.set_num_threads(1); torch.manual_seed(seed); torch.use_deterministic_algorithms(True)
    head = torch.nn.Linear(512, 3); x = torch.from_numpy(train_x); y = torch.from_numpy(train_y.astype(np.int64))
    held = torch.from_numpy(held_x)
    initial = hashlib.sha256(head.weight.detach().numpy().tobytes() + head.bias.detach().numpy().tobytes()).hexdigest()
    with torch.no_grad():
        initial_loss = float(torch.nn.functional.cross_entropy(head(x), y))
        initial_predictions = head(held).argmax(dim=1).numpy().copy()
    optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        optimizer.zero_grad(); loss = torch.nn.functional.cross_entropy(head(x), y)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        loss.backward(); optimizer.step()
    with torch.no_grad():
        logits = head(held).numpy().copy(); final_loss = float(torch.nn.functional.cross_entropy(head(x), y))
    return dict(weight=head.weight.detach().numpy().copy(), bias=head.bias.detach().numpy().copy(),
                logits=logits, predictions=logits.argmax(axis=1).astype(np.int64),
                initial_predictions=initial_predictions, initial_sha256=initial,
                initial_loss=initial_loss, final_loss=final_loss, steps=steps,
                parameters=sum(p.numel() for p in head.parameters()))


def window_metrics(targets, predictions):
    targets, predictions = np.asarray(targets), np.asarray(predictions)
    if targets.shape != predictions.shape or targets.ndim != 1 or not np.isin(predictions, [0, 1, 2]).all() or not np.isin(targets, [-100, 0, 1, 2]).all():
        raise ValueError('Invalid window metrics input')
    known = targets >= 0; confusion = np.zeros((3, 3), np.int64)
    for a, b in zip(targets[known], predictions[known]):
        confusion[int(a), int(b)] += 1
    scores = []
    for k in range(3):
        tp = int(confusion[k, k]); denominator = int(confusion[k].sum() + confusion[:, k].sum())
        scores.append(2 * tp / denominator if denominator else None)
    defined = [s for s in scores if s is not None]
    return dict(confusion=confusion.tolist(), known_centers=int(known.sum()), ignored_centers=int((~known).sum()),
                accuracy=float(np.trace(confusion) / known.sum()) if known.any() else None,
                class_f1=dict(zip(CLASSES, scores)), macro_f1_defined_classes=float(np.mean(defined)) if defined else None,
                independent_samples=False)


def prediction_intervals(units, predictions, duration):
    if len(units) != len(predictions) or not units:
        raise ValueError('Nonempty corresponding windows required')
    ordered = sorted(zip(units, predictions), key=lambda pair: pair[0]['reference_time_s'])
    times = [u['reference_time_s'] for u, _ in ordered]
    if any(not 0 <= t < duration for t in times) or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError('Invalid window-center clock')
    support_start = min(u['start_s'] for u, _ in ordered)
    support_end = min(duration, max(u['end_s'] for u, _ in ordered))
    if not 0 <= support_start <= times[0] or not times[-1] < support_end <= duration:
        raise ValueError('Invalid prediction support')
    support = support_start
    for u, _ in sorted(ordered, key=lambda pair: pair[0]['start_s']):
        if u['start_s'] > support + 1e-6:
            raise ValueError('Feature support has a gap; cannot silently extrapolate')
        support = max(support, u['end_s'])
    bounds = [support_start, *[(a + b) / 2 for a, b in zip(times, times[1:])], support_end]
    result = []
    for i, (_, prediction) in enumerate(ordered):
        if prediction not in (0, 1, 2) or not bounds[i] < bounds[i + 1]:
            raise ValueError('Invalid prediction interval')
        label = CLASSES[int(prediction)]
        if result and result[-1]['label'] == label:
            result[-1]['end_s'] = bounds[i + 1]
        else:
            result.append(dict(start_s=bounds[i], end_s=bounds[i + 1], label=label))
    return result


def aggregate_clips(clips):
    complete = [c for c in clips if c['metrics']['events'] is not None]
    counts = {key: sum(c['metrics']['events'][key] for c in complete) for key in ('tp', 'fp', 'fn')}
    denominator = 2 * counts['tp'] + counts['fp'] + counts['fn']
    minutes = sum(c['duration_s'] for c in complete) / 60
    errors = [e for c in clips for e in c['metrics']['onset_errors_s']]
    return dict(event_counts=counts, event_f1=2 * counts['tp'] / denominator if denominator else None,
        event_metric_clips=len(complete), excluded_incomplete_event_clips=len(clips)-len(complete),
        event_metric_minutes=minutes, false_positive_events_per_minute=counts['fp']/minutes if minutes else None,
        onset_mae_s=float(np.mean(np.abs(errors))) if errors else None, onset_evaluable_matches=len(errors),
        known_reference_seconds=sum(c['metrics']['human_assessable_s'] for c in clips),
        unknown_reference_seconds=sum(c['metrics']['duration_counts']['human_unknown_s'] for c in clips),
        independent_test=False, clinical_results=None)
