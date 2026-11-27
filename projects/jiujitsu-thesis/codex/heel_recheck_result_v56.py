"""Freeze a submitted recheck and replay existing heads without training."""
import argparse
import copy
import re
from pathlib import Path

import numpy as np
from heel_binary_core_v36 import targets
from heel_contrast_ablation_v43 import score
from heel_data_ablation_v40 import verify
from heel_hook_rgb_probe_v1 import save_array
from heel_semantic_recheck_v55 import IDS
from heel_semantic_v34 import export_reference, packet_id, validate
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_spatial_attention_v55 import CONDITIONS, load, replay


def check_packet(packet):
    raw = dict(packet)
    ident = raw.pop('packet_id')
    if packet_id(raw) != ident:
        raise ValueError('Packet identity differs')


def compose(packet, previous, recheck_packet, submitted):
    check_packet(packet)
    check_packet(recheck_packet)
    for p, r in ((packet, previous), (recheck_packet, submitted)):
        status = validate(r, p, '1', False)
        if not status['submitted'] or status['pending_segments']:
            raise ValueError('Complete submitted real review required')
    if set(submitted['clips']) != set(IDS):
        raise ValueError('Exact three-clip recheck required')
    old_clips = {c['id']: c for c in packet['clips']}
    for c in recheck_packet['clips']:
        old = old_clips[c['id']]
        if any(c[k] != old[k] for k in ('duration_s', 'frame_times_s')):
            raise ValueError('Native video clock changed')
        if recheck_packet['media'][c['id']] != packet['media'][c['id']]:
            raise ValueError('Original media identity changed')
    if recheck_packet['taxonomy'] != packet['taxonomy']:
        raise ValueError('Taxonomy changed')
    merged = copy.deepcopy(previous)
    for ident in IDS:
        merged['clips'][ident] = copy.deepcopy(submitted['clips'][ident])
    validate(merged, packet, '1', False)
    return merged


def segment_at(segments, time):
    rows = [s for s in segments if s['start_s'] <= time < s['end_s']]
    if len(rows) != 1:
        raise ValueError('Exactly one covering segment required')
    return rows[0]


def audit_clip(previous, submitted):
    a, b = previous['segments'], submitted['segments']
    edges = sorted({s[k] for rows in (a, b) for s in rows for k in ('start_s', 'end_s')})
    changed_labels = changed_evidence = 0.
    for left, right in zip(edges, edges[1:]):
        old, new = segment_at(a, (left+right)/2), segment_at(b, (left+right)/2)
        if old['label'] != new['label']:
            changed_labels += right-left
        if set(old['evidence']) != set(new['evidence']):
            changed_evidence += right-left
    boundaries = lambda rows: sorted({s[k] for s in rows for k in ('start_s', 'end_s')})
    return dict(label_changed_s=changed_labels, evidence_changed_s=changed_evidence,
        boundaries_changed=boundaries(a) != boundaries(b),
        scene_changed=previous['scene'] != submitted['scene'],
        events_changed=previous['events_status'] != submitted['events_status'] or previous['events'] != submitted['events'],
        events_status=submitted['events_status'], marked_events=len(submitted['events']))


def unchanged_targets(old, new):
    old, new = np.asarray(old), np.asarray(new)
    if old.shape != new.shape or not np.array_equal(old, new):
        raise ValueError('Targets changed: cached trained heads cannot stand in for a new fit')


def submitted_review(store, packet):
    head = store/'reviewer_1/head.json'
    revision = read(head)['revision']
    if not isinstance(revision, str) or not re.fullmatch('[0-9a-f]{64}', revision):
        raise ValueError('Invalid submitted revision')
    path = head.parent/'revisions'/(revision+'.json')
    if sha(path) != revision:
        raise ValueError('Immutable revision hash differs')
    access = read(store/'access.json')
    if access['qa'] or access['packet_id'] != packet['packet_id']:
        raise ValueError('Matching real review store required')
    review = read(path)['review']
    status = validate(review, packet, '1', False)
    if not status['submitted'] or status['pending_segments']:
        raise ValueError('Review is not fully submitted')
    protected = {str(p): sha(p) for p in (head, path, store/'access.json')}
    return revision, review, status, protected


def freeze(root, out):
    base = root/'data/derived/two_athlete'
    prepared = base/'heel_semantic_recheck_v55/packet'
    packet = read(prepared/'packet.json')
    check_packet(packet)
    revision, review, status, protected = submitted_review(root/'data/annotations/heel_semantic_recheck_v55', packet)
    data = load(root, base/'heel_spatial_v55/tokens')
    old_packet, previous = data['references']['v50']
    merged = compose(old_packet, previous, packet, review)
    audit = {ident: audit_clip(previous['clips'][ident], review['clips'][ident]) for ident in IDS}
    updated = copy.copy(data)
    updated['references'] = dict(data['references'], v50=(old_packet, merged))
    updated['y'] = data['y'].copy()
    indices = [i for i, u in enumerate(data['units']) if u['reference_set'] == 'v50']
    updated['y'][indices] = targets(old_packet, merged, [data['units'][i] for i in indices])
    # Exact training-target equality is necessary for zero-training reuse.
    unchanged_targets(data['y'], updated['y'])
    if any(a['label_changed_s'] or a['evidence_changed_s'] or a['boundaries_changed'] or a['scene_changed'] or a['events_changed'] for a in audit.values()):
        raise ValueError('Recheck decisions differ: use a separately planned comparison')
    protected.update(data['protected'])
    for p in prepared.rglob('*'):
        if p.is_file():
            protected[str(p)] = sha(p)
    for ident in IDS:
        if sha(prepared/packet['media'][ident]['video']) != packet['media'][ident]['sha256']:
            raise ValueError('Recheck media changed')
    comparison = base/'heel_spatial_v55/comparison'
    deployed = read(base/'heel_spatial_v55/deployment_receipt.json')
    for p, digest in deployed['copied'].items():
        if sha(root/p) != digest:
            raise ValueError('Sealed spatial experiment changed')
        protected[str(root/p)] = digest
    protected[str(base/'heel_spatial_v55/deployment_receipt.json')] = sha(base/'heel_spatial_v55/deployment_receipt.json')
    verify(protected)
    stored = read(comparison/'comparison.json')
    summaries = []
    jobs = []
    for summary in stored['summaries']:
        seed, condition = summary['seed'], summary['condition']
        if seed not in (2701, 2702, 2703) or condition not in CONDITIONS:
            raise ValueError('Unexpected cached experiment identity')
        rows, predictions = [], []
        groups = []
        for ordinal, fold in enumerate(data['folds']):
            job = comparison/'jobs'/str(seed)/condition/str(ordinal)
            receipt = read(job/'receipt.json')
            held = fold['held']
            if receipt['held_indices'] != held or receipt['train_indices'] != fold['training']['add_submitted_candidates'] or receipt['group'] != fold['group'] or receipt['seed'] != seed or receipt['condition'] != condition or receipt['plan_sha256'] != sha(comparison/'data_plan.json'):
                raise ValueError('Cached head row identity differs')
            for name, digest in receipt['arrays'].items():
                if sha(job/name) != digest:
                    raise ValueError('Cached model array changed')
            logits, attention = replay(data['x'][held], data['tiles'][held],
                *[np.load(job/(name+'.npy'), allow_pickle=False) for name in ('weight', 'bias', 'query')])
            if not np.array_equal(logits, np.load(job/'logits.npy', allow_pickle=False)) or not np.array_equal(attention, np.load(job/'attention.npy', allow_pickle=False)):
                raise ValueError('Exact cached inference replay differs')
            pred = logits.argmax(1).astype(np.int64)
            if not np.array_equal(pred, np.load(job/'predictions.npy', allow_pickle=False)):
                raise ValueError('Cached decisions differ')
            before = score(data, held, pred)
            after = score(updated, held, pred)
            if before != after or after != summary['groups'][ordinal]['scores']:
                raise ValueError('Reference replay score differs')
            groups.append(dict(group=fold['group'], scores=after))
            rows.extend(held)
            predictions.extend(pred.tolist())
            jobs.append(dict(seed=seed, condition=condition, group=fold['group'],
                receipt_sha256=sha(job/'receipt.json'), exact_replay=True))
        if sorted(rows) != list(range(len(data['units']))):
            raise ValueError('Held rows must cover the full dataset once')
        scopes = {}
        for scope in ('old216', 'new350', 'all566'):
            positions = [j for j, i in enumerate(rows) if scope == 'all566' or data['units'][i]['cohort'] == scope]
            selected = [g for g in groups if scope == 'all566' or data['units'][next(f['held'][0] for f in data['folds'] if f['group'] == g['group'])]['cohort'] == scope]
            measured = score(updated, [rows[j] for j in positions], np.asarray(predictions, np.int64)[positions])
            prior = summary['scopes'][scope]
            if measured != {k: prior[k] for k in measured}:
                raise ValueError('Aggregate replay score differs')
            values = [g['scores']['windows']['balanced_accuracy'] for g in selected if g['scores']['windows']['balanced_accuracy'] is not None]
            if float(np.mean(values)) != prior['group_macro_balanced_accuracy']:
                raise ValueError('Source macro score differs')
            scopes[scope] = copy.deepcopy(prior)
        summaries.append(dict(seed=seed, condition=condition, scopes=scopes))
        print(dict(seed=seed, condition=condition, exact_replay=True, optimizer_steps=0), flush=True)
    if len(jobs) != 96 or len({(j['seed'], j['condition'], j['group']) for j in jobs}) != 96:
        raise ValueError('Exactly 96 distinct replay jobs required')
    result = dict(schema='heel-recheck-result-v56', revision=revision, previous_revision=data['revision'],
        status=status, clips=audit, targets=len(updated['y']), target_changes=0,
        rechecked_centers=sum(u['reference_set'] == 'v50' and u['clip'] in IDS for u in data['units']),
        scored_jobs=len(jobs), summaries=summaries, exact_inference_and_score_replay=True,
        new_unique_clips=0, new_training_examples=0, optimizer_steps=0, encoder_updates=0,
        annotation_writes=0, production_model_modified=False, reviewer_count=1,
        same_reviewer_reconfirmation=True, independent_test=False, clinical_results=None,
        tap_release_evaluation_ready=False, domain_is_provisional=True)
    target = out/revision
    target.mkdir(parents=True, exist_ok=True)
    write(target/'recheck_reference.json', export_reference(packet, review))
    reference = export_reference(old_packet, merged)
    reference['composition'] = dict(base_revision=data['revision'], recheck_revision=revision,
        replaced_clips=list(IDS), original_store_modified=False, decisions_unchanged=True)
    write(target/'composed_reference.json', reference)
    save_array(target/'targets.npy', updated['y'])
    write(target/'summary.json', result)
    write(target/'replayed_jobs.json', jobs)
    verify(protected)
    names = ('recheck_reference.json', 'composed_reference.json', 'targets.npy', 'summary.json', 'replayed_jobs.json')
    write(target/'receipt.json', dict(revision=revision, previous_revision=data['revision'],
        protected=protected, outputs={n: sha(target/n) for n in names},
        code_sha256=sha(Path(__file__)), scored_jobs=96, optimizer_steps=0, annotation_writes=0,
        reviewer_name_exported=False, access_token_exported=False, independent_test=False,
        exact_inference_and_score_replay=True))
    print(dict(submitted=True, clips=3, segments=sum(status['counts'].values()),
        target_changes=0, replayed_jobs=96, optimizer_steps=0, revision=revision), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    freeze(args.root, args.output)
