"""Deterministic, label-free perturbation diagnostics; never pseudo-ground-truth."""
from io import BytesIO
import math
import numpy as np
from PIL import Image

VARIANTS = ('mirror', 'brightness075', 'jpeg35')
SETTINGS = dict(windows_per_case=4, brightness_factor=.75, jpeg_quality=35,
                score_change_flag=.10, comparison_threshold=.5,
                selection='four evenly spaced existing windows per case before new scores',
                purpose='unlabelled_development_stability_not_event_accuracy')


def select_windows(windows):
    if len({w['key'] for w in windows}) != len(windows):
        raise ValueError('Duplicate window keys')
    selected = []
    for case in sorted({w['clip'] for w in windows}):
        rows = sorted((w for w in windows if w['clip'] == case), key=lambda w: w['start_s'])
        if len(rows) < 4:
            raise ValueError('Four windows per case required')
        indices = [round(i * (len(rows) - 1) / 3) for i in range(4)]
        selected.extend(rows[i] for i in indices)
    return selected


def transform(frames, variant):
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError('RGB uint8 frame sequence required')
    if variant == 'mirror':
        return np.ascontiguousarray(frames[:, :, ::-1, :])
    if variant == 'brightness075':
        return np.rint(frames.astype(np.float32) * .75).astype(np.uint8)
    if variant == 'jpeg35':
        rows = []
        for frame in frames:
            buffer = BytesIO()
            Image.fromarray(frame).save(buffer, format='JPEG', quality=35, subsampling=2, optimize=False)
            buffer.seek(0)
            with Image.open(buffer) as image:
                rows.append(np.asarray(image.convert('RGB')).copy())
        return np.stack(rows)
    raise ValueError('Unknown frozen transformation')


def statistics(original, changed):
    original, changed = np.asarray(original), np.asarray(changed)
    if (original.ndim != 1 or changed.shape != original.shape or not len(original)
            or not np.isfinite(original).all() or not np.isfinite(changed).all()
            or np.any(original < 0) or np.any(original > 1) or np.any(changed < 0) or np.any(changed > 1)):
        raise ValueError('Aligned finite probability vectors required')
    delta = np.abs(changed - original)
    return dict(windows=len(delta), mean_absolute_score_change=float(delta.mean()),
                max_absolute_score_change=float(delta.max()),
                changes_at_least_point10=int(np.sum(delta >= .10)),
                threshold_crossings=int(np.sum((original >= .5) != (changed >= .5))),
                threshold=.5, event_accuracy=None, errors_corrected=None)


def prioritize(rows):
    """One window per case: internal investigation order, not training labels."""
    if any(not math.isfinite(r['diagnostic_priority']) or r['diagnostic_priority'] < 0 for r in rows):
        raise ValueError('Finite nonnegative priority required')
    result, cases = [], set()
    for row in sorted(rows, key=lambda r: (-r['diagnostic_priority'], r['key'])):
        if row['case'] in cases:
            continue
        cases.add(row['case'])
        result.append(dict(**row, training_label=None, ground_truth_approved=False,
                           action='inspect_only_not_automatic_training'))
    return result
