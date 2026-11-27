"""Post-hoc fixed-candidate diagnostic, never a prediction or label source."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from heel_dense_owner_probe_v68 import check
from heel_setup_geometry_probe_v1 import read, sha, write


def diagnose(out):
    check(out)
    protected = {n: sha(out/n) for n in ('plan.json', 'prediction_receipt.json',
        'predictions.json', 'scored_frames.json', 'summary.json', 'result_receipt.json')}
    rows = read(out/'scored_frames.json')
    stats = Counter()
    frames = []
    for row in rows:
        eligible = row['reference']['owner_reference_eligible']
        base = row['methods']['input_slot']
        points = base['predictions']
        after = row['methods']['graph_history']['predictions']
        if len(points) != len(after):
            raise ValueError('Candidate count changed')
        changed = [i for i, (p, q) in enumerate(zip(points, after)) if p['slot'] != q['slot']]
        stats['owner_eligible_frames' if eligible else 'other_frames'] += 1
        stats['changed_candidates_eligible' if eligible else 'changed_candidates_other'] += len(changed)
        bridges = row['history_bridges']
        stats['past_inputs'] += len(bridges)
        stats['accepted_past_bridges'] += sum(b['mapping'] is not None for b in bridges)
        decisions = row['decisions'].get('graph_history', [])
        stats['supported_raw_graph_proposals'] += sum(d['proposed_slot'] is not None for d in decisions)
        stats['capacity_restored_candidates'] += sum(p.get('ownership_basis') == 'capacity_conflict_baseline' for p in after)
        f = dict(frame=row['frame']['key'],owner_eligible=eligible,changed_indices=changed,
            upper_seed_cells=None if row['seeds'] is None else [len(s) for s in row['seeds']],
            accepted_past_bridges=sum(b['mapping'] is not None for b in bridges),
            past_inputs=len(bridges),position_only_bound={},reference_nearest_distances=[])
        if eligible:
            stats['owner_reference_points'] += len(row['reference']['points'])
            stats['eligible_candidates'] += len(points)
            stats['eligible_mapping_available'] += row['fixed_input_mapping'] is not None
            for ref in row['reference']['points']:
                dist = [float(np.linalg.norm(np.asarray(p['xy'])-ref['xy']))
                    for p in points if p['kind'] == ref['kind']]
                f['reference_nearest_distances'].append(dict(kind=ref['kind'],owner=ref['owner'],
                    distance_px=min(dist) if dist else None))
            for threshold, name in ((10, 'geometry'), (20, 'geometry20')):
                geom = base[name]
                owner = base['owner' if threshold == 10 else 'owner20']
                localized = {m['reference'] for m in geom['matches']}
                owned = {m['reference'] for m in owner['matches']}
                near = {i for i, p in enumerate(f['reference_nearest_distances'])
                    if p['distance_px'] is not None and p['distance_px'] <= threshold}
                if not owned <= near or not localized <= near:
                    raise ValueError('Owner/location scoring inconsistency')
                # This optimistic bound ignores ownership capacity and anatomical side.
                f['position_only_bound'][str(threshold)] = dict(any_same_kind_candidate=len(near),
                    one_to_one_position_hits=geom['hits'],input_owner_hits=owner['hits'])
                stats[f'any_candidate_bound_{threshold}px'] += len(near)
                stats[f'one_to_one_position_bound_{threshold}px'] += geom['hits']
                stats[f'input_owner_hits_{threshold}px'] += owner['hits']
        frames.append(f)
    if any(sha(out/n) != h for n, h in protected.items()):
        raise ValueError('Diagnosis changed frozen results')
    result = dict(schema='heel-dense-owner-posthoc-v68',counts=dict(stats),frames=frames,
        protected_outputs=protected,diagnostic_code_sha256=sha(Path(__file__)),
        posthoc=True,used_for_prediction=False,thresholds_changed=False,training_steps=0,
        annotation_writes=0,independent_test=False,model_promoted=False,
        ceiling='Optimistic same-kind fixed-coordinate bound, not verified ownership or attainable model accuracy',
        seed_visual_observations='Qualitative developer inspection only; no new expert ground truth')
    write(out/'diagnostic.json', result)
    print(dict(diagnostic_counts=dict(stats),model_promoted=False),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    diagnose(parser.parse_args().output)
