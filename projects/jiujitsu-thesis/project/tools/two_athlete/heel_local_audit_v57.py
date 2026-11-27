"""Post-hoc decision changes and measured local encoder cost; never tunes a head."""
import argparse
from pathlib import Path

import numpy as np
from heel_local_compare_v57 import CONDITIONS
from heel_setup_geometry_probe_v1 import read, sha, write


def changes(y, before, after):
    y, before, after = (np.asarray(a) for a in (y, before, after))
    if y.ndim != 1 or y.shape != before.shape or y.shape != after.shape or not np.isin(y, [-100, 0, 1]).all() or not np.isin(before, [0, 1]).all() or not np.isin(after, [0, 1]).all():
        raise ValueError('Corresponding known binary decisions and optional unknown targets required')
    return dict(recovered_positive=int(((y == 1) & (before == 0) & (after == 1)).sum()),
        lost_positive=int(((y == 1) & (before == 1) & (after == 0)).sum()),
        recovered_negative=int(((y == 0) & (before == 1) & (after == 0)).sum()),
        lost_negative=int(((y == 0) & (before == 0) & (after == 1)).sum()),
        changed_known=int(((y >= 0) & (before != after)).sum()),
        changed_unknown=int(((y == -100) & (before != after)).sum()))


def audit(features, comparison, out):
    plan = read(comparison/'data_plan.json'); result = read(comparison/'comparison.json')
    y = np.asarray(plan['targets'], np.int64); units = plan['units']; rows = []
    for summary in result['summaries']:
        seed, condition = summary['seed'], summary['condition']
        if condition == CONDITIONS[0]: continue
        all_before = np.empty(len(y), np.int64); all_after = np.empty(len(y), np.int64); visited = []
        per_group = []
        for ordinal, fold in enumerate(plan['folds']):
            held = fold['held']; predictions = []
            for c in (CONDITIONS[0], condition):
                job = comparison/'jobs'/str(seed)/c/str(ordinal); receipt = read(job/'receipt.json')
                if receipt['held_indices'] != held or receipt['group'] != fold['group'] or sha(job/'predictions.npy') != receipt['arrays']['predictions.npy']:
                    raise ValueError('Frozen decision mapping differs')
                predictions.append(np.load(job/'predictions.npy', allow_pickle=False))
            all_before[held], all_after[held] = predictions
            visited.extend(held)
            per_group.append(dict(group=fold['group'], **changes(y[held], *predictions)))
        if sorted(visited) != list(range(len(y))): raise ValueError('Complete unique held scope required')
        scopes = {}
        for scope in ('old216', 'new350', 'all566'):
            indices = [i for i, u in enumerate(units) if scope == 'all566' or u['cohort'] == scope]
            scopes[scope] = changes(y[indices], all_before[indices], all_after[indices])
        rows.append(dict(seed=seed, condition=condition, groups=per_group, scopes=scopes))
    cache = list((features/'cache').glob('*.json'))
    if len(cache) != 849: raise ValueError('Exactly 849 two-window local batches required')
    metadata = [read(p) for p in cache]
    forward = sum(m['forward_s'] for m in metadata); pipeline = sum(m['pipeline_s'] for m in metadata)
    result = dict(schema='heel-local-audit-v57', comparison_sha256=sha(comparison/'comparison.json'),
        decisions=rows, local_forward_total_s=forward, local_input_and_forward_s=pipeline,
        local_forward_mean_s_per_window=forward/566, local_input_and_forward_mean_s_per_window=pipeline/566,
        encoder_views=3, feature_windows=566, offline_batch_size=2,
        timing_excludes_model_load_repeat_checks_annotation_and_app=True,
        global_cost_not_included=True, real_time_validated=False, posthoc_only=True,
        optimizer_steps=0, thresholds_tuned=False, production_model_modified=False)
    out.mkdir(parents=True, exist_ok=True); write(out/'audit.json', result)
    write(out/'receipt.json', dict(output_sha256=sha(out/'audit.json'), code_sha256=sha(Path(__file__)),
        optimizer_steps=0, posthoc_only=True))
    print(dict(audited=True, comparisons=len(rows), forward_s=forward, optimizer_steps=0), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--features', type=Path, required=True)
    p.add_argument('--comparison', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); audit(a.features, a.comparison, a.output)
