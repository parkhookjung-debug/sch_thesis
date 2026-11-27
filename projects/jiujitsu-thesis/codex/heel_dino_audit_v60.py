"""Post-hoc held decision changes and extraction timing; no model selection."""
import argparse
from pathlib import Path
import numpy as np
from heel_dino_compare_v60 import CONDITIONS
from heel_local_audit_v57 import changes
from heel_setup_geometry_probe_v1 import read, sha, write


def audit(features, comparison, out):
    plan = read(comparison/'data_plan.json'); y = np.asarray(plan['targets'], np.int64); rows = []
    for seed in (2701, 2702, 2703):
        for condition in CONDITIONS[2:]:
            for baseline in CONDITIONS[:2]:
                before = np.empty(566, np.int64); after = np.empty(566, np.int64); seen = []
                for ordinal, fold in enumerate(plan['folds']):
                    held = fold['held']; values = []
                    for name in (baseline, condition):
                        p = comparison/'jobs'/str(seed)/name/str(ordinal); r = read(p/'receipt.json')
                        if r['held_indices'] != held or r['group'] != fold['group'] or sha(p/'predictions.npy') != r['arrays']['predictions.npy']:
                            raise ValueError('Held prediction mapping differs')
                        values.append(np.load(p/'predictions.npy', allow_pickle=False))
                    before[held], after[held] = values; seen += held
                if sorted(seen) != list(range(566)): raise ValueError('Complete unique held scope required')
                scopes = {}
                for scope in ('old216', 'new350', 'all566'):
                    indices = [i for i, u in enumerate(plan['units']) if scope == 'all566' or u['cohort'] == scope]
                    scopes[scope] = changes(y[indices], before[indices], after[indices])
                rows.append(dict(seed=seed, condition=condition, baseline=baseline, scopes=scopes))
    timing = {}
    for size in (224, 448):
        paths = sorted((features/'cache'/str(size)).glob('*/receipt.json'))
        records = [read(p) for p in paths]
        if len(records) != 313 or sum(len(r['frames']) for r in records) != 2502: raise ValueError('Complete unique frame accounting required')
        timing[str(size)] = dict(frames=2502, forward_s=sum(r['forward_s'] for r in records), pipeline_s=sum(r['pipeline_s'] for r in records),
            repeat_examples=sum(r['verification_examples'] for r in records), repeats_in_timing=False,
            excludes_model_load_and_full_app=True, real_time_validated=False)
    attention = []
    for p in sorted((comparison/'jobs').glob('*/dino_spatial/*/receipt.json')):
        a = np.load(p.with_name('attention.npy'), allow_pickle=False)
        if sha(p.with_name('attention.npy')) != read(p)['arrays']['attention.npy']: raise ValueError('Attention changed')
        attention.append(dict(seed=int(p.parents[2].name), group=read(p)['group'],
            mean_max_weight=float(a.max(1).mean()), mean_entropy=float(-(a*np.log(np.maximum(a, 1e-30))).sum(1).mean())))
    out.mkdir(parents=True, exist_ok=True)
    write(out/'audit.json', dict(decision_changes=rows, timing=timing, attention=attention,
        uniform_tile_weight=1/12, uniform_entropy=float(np.log(12)), posthoc_only=True, optimizer_steps=0,
        contact_explanation_validated=False, production_model_modified=False,
        comparison_sha256=sha(comparison/'comparison.json')))
    write(out/'receipt.json', dict(output_sha256=sha(out/'audit.json'), code_sha256=sha(Path(__file__)), posthoc_only=True))
    print(dict(audited=True, comparisons=30, optimizer_steps=0), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--features', type=Path, required=True)
    p.add_argument('--comparison', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); audit(a.features, a.comparison, a.output)
