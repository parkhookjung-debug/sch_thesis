"""Adopt checked frozen features and run only on submitted, approved human labels."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from heel_comparison_core_v30 import SETTINGS, ARMS, CLASSES, features_for_arms, targets_for_units, folds_for_units, fit_head, window_metrics, prediction_intervals, aggregate_clips
from heel_hook_rgb_probe_v1 import save_array
from heel_interval_v26 import packet_id, validate, reference_export
from heel_interval_metrics_v26 import measure
from heel_setup_geometry_probe_v1 import read, sha, write

ROOT = Path('D:/Assign/JIUJITSU')
BASE = ROOT / 'data/derived/two_athlete'
OLD = BASE / 'heel_event_reference_v4'
PACKET = BASE / 'heel_interval_task_v26/packet/packet.json'
PROVENANCE = BASE / 'heel_interval_task_v26/provenance.json'
ANSWERS = ROOT / 'data/annotations/heel_interval_v26'


def prepare(legacy, output):
    output.mkdir(parents=True, exist_ok=True)
    plan = read(legacy / 'data_plan.json'); receipt = read(legacy / 'feature_receipt.json')
    inference = read(legacy / 'inference_plan.json'); packet = read(PACKET); prov = read(PROVENANCE)
    raw_packet = dict(packet); ident = raw_packet.pop('packet_id')
    if packet_id(raw_packet) != ident or plan['interval_packet_id'] != ident:
        raise ValueError('Annotation packet differs from frozen features')
    protected = {str(p): sha(p) for p in (legacy / 'data_plan.json', legacy / 'feature_receipt.json',
                 legacy / 'inference_plan.json', PACKET, PROVENANCE)}
    if receipt['plan_sha256'] != sha(legacy / 'inference_plan.json') or inference['data_plan_sha256'] != sha(legacy / 'data_plan.json'):
        raise ValueError('Feature plan chain differs')
    model = legacy / plan['model_path']
    if sha(model) != plan['model_sha256'] or inference['model_sha256'] != plan['model_sha256']:
        raise ValueError('Encoder weights differ from frozen plan')
    protected[str(model)] = plan['model_sha256']
    for path, digest in plan['protected'].items():
        if sha(Path(path)) != digest:
            raise ValueError('Original schedule input changed')
        protected[path] = digest
    sources = {c['id']: c for c in prov['source_clips']}
    rebuilt = []; tokens = {}
    for clip in sorted(c['id'] for c in packet['clips']):
        index_path = OLD / 'inputs' / clip / 'rgb_index.json'
        for n, row in sorted(read(index_path).items(), key=lambda pair: int(pair[0])):
            image = (index_path.parent / row['file']).resolve()
            if not image.is_relative_to(index_path.parent.resolve()) or sha(image) != row['sha256']:
                raise ValueError('Source frame hash differs')
            tokens[(clip, int(n))] = len(rebuilt); protected[str(image)] = row['sha256']
            rebuilt.append(dict(clip=clip, native_index=int(n), source_frame_index=row['source_frame_index'],
                source_local_s=row['source_local_s'], image=str(image), image_sha256=row['sha256']))
    if rebuilt != plan['frames']:
        raise ValueError('Independent frame schedule reconstruction differs')
    old_windows = read(OLD / 'inputs/windows.json'); units = []
    if len(old_windows) != len(plan['windows']):
        raise ValueError('Window count differs')
    for native, frozen in zip(old_windows, plan['windows']):
        indices = [tokens[(native['clip'], n)] for n in native['native_indices']]
        source = sources[native['clip']]
        if indices != frozen['frame_rows'] or frozen['center_frame_row'] != indices[8] or frozen['key'] != native['key'] or frozen['source_group'] != source['source_group'] or frozen['clip'] != native['clip'] or frozen['source_sha256'] != source['source_sha256'] or any(frozen[k] != native[k] for k in ('start_s', 'end_s')):
            raise ValueError('Shared window schedule differs')
        reference_time = rebuilt[indices[8]]['source_local_s'] - source['source_range'][0]
        if not frozen['start_s'] <= reference_time < frozen['end_s']:
            raise ValueError('Actual frame PTS outside window')
        units.append(dict(frozen, reference_time_s=reference_time))
    arrays = {}
    for name, digest in receipt['arrays'].items():
        path = legacy / name
        if sha(path) != digest:
            raise ValueError('Frozen feature array differs')
        arrays[name] = np.load(path, allow_pickle=False); protected[str(path)] = digest
    parts = []
    for entry in receipt['cache']:
        path = legacy / entry['file']
        if sha(path) != entry['sha256']:
            raise ValueError('Encoder cache differs')
        with np.load(path, allow_pickle=False) as cache:
            metadata = json.loads(str(cache['metadata']))
            if metadata['plan_sha256'] != receipt['plan_sha256'] or metadata['frame_hashes'] != [rebuilt[i]['image_sha256'] for i in metadata['indices']]:
                raise ValueError('Cached features have a different frame assignment')
            parts.append(cache['features'].copy())
        protected[str(path)] = entry['sha256']
    raw_features = np.concatenate(parts)
    if not np.array_equal(raw_features, arrays['frame_features_raw.npy']):
        raise ValueError('Raw feature rows differ from cache')
    normalized = raw_features / np.linalg.norm(raw_features, axis=1, keepdims=True)
    if not np.allclose(normalized, arrays['frame_features.npy'], rtol=1e-6, atol=1e-7):
        raise ValueError('Unit feature normalization differs')
    features_for_arms(arrays['frame_features.npy'], units)
    adoption = dict(schema='heel-comparison-adoption-v30', legacy_generator_code_sha256=plan['code_sha256'],
        exact_historical_generator_replayed=False,
        validation='Current independent reconstruction matches frozen frames/windows; cached features verified, not re-encoded',
        legacy_data_plan_sha256=sha(legacy / 'data_plan.json'), protected=protected,
        frames=len(rebuilt), windows=len(units), groups=len({u['source_group'] for u in units}),
        maximum_center_clock_adjustment_s=max(abs(u['reference_time_s'] - u['center_s']) for u in units),
        new_encoder_examples=0, new_human_labels=0, code_sha256=sha(Path(__file__)))
    write(output / 'adoption.json', adoption); write(output / 'protocol.json', SETTINGS)
    write(output / 'units.json', units); write(output / 'packet.json', packet)
    write(output / 'sources.json', prov['source_clips'])
    save_array(output / 'frame_features.npy', arrays['frame_features.npy'])
    write(output / 'input_seal.json', dict(files={n: sha(output / n) for n in
        ('adoption.json', 'protocol.json', 'units.json', 'packet.json', 'sources.json', 'frame_features.npy')},
        runner_sha256=sha(Path(__file__)), core_sha256=sha(Path(__file__).with_name('heel_comparison_core_v30.py'))))
    print(dict(prepared=True, frames=len(rebuilt), windows=len(units), new_encoder_examples=0,
               center_clock_adjustment_s=adoption['maximum_center_clock_adjustment_s']))


def snapshot(output, approvals=None):
    seal = read(output / 'input_seal.json')
    if any(sha(output / n) != h for n, h in seal['files'].items()) or seal['runner_sha256'] != sha(Path(__file__)) or seal['core_sha256'] != sha(Path(__file__).with_name('heel_comparison_core_v30.py')):
        raise ValueError('Prepared inputs or comparison code changed')
    packet = read(output / 'packet.json'); units = read(output / 'units.json')
    access = read(ANSWERS / 'access.json'); head = ANSWERS / 'reviewer_1/head.json'
    before = sha(head); revision = read(head)['revision']
    if not isinstance(revision, str) or len(revision) != 64 or any(x not in '0123456789abcdef' for x in revision):
        raise ValueError('Invalid human revision')
    path = ANSWERS / 'reviewer_1/revisions' / (revision + '.json')
    if access['qa'] is not False or access['packet_id'] != packet['packet_id'] or sha(path) != revision:
        raise ValueError('Real unchanged human annotation store required')
    review = read(path)['review']; status = validate(review, packet, '1', False)
    targets = targets_for_units(packet, review, units); folds = folds_for_units(units, targets)
    approved = set(); approvals_sha = None
    if approvals:
        approval = read(approvals); approvals_sha = sha(approvals)
        if approval.get('schema') != 'heel-source-approval-v30' or approval.get('qa_fixture') is not False or not approval.get('approved_by', '').strip():
            raise ValueError('Explicit real source-usage approval record required')
        for source in read(output / 'sources.json'):
            decision = approval['sources'].get(source['source_group'], {})
            if decision.get('optimizer_approved') is True and decision.get('source_sha256') == source['source_sha256'] and decision.get('usage_basis', '').strip():
                approved.add(source['source_group'])
    missing_sources = sorted({u['source_group'] for u in units} - approved)
    blockers = []
    if not review['submitted']:
        blockers.append('human_review_not_submitted')
    if not np.any(targets >= 0):
        blockers.append('no_known_human_targets')
    if missing_sources:
        blockers.append('source_optimizer_usage_not_approved')
    if sum(not f['blockers'] for f in folds) < 2:
        blockers.append('fewer_than_two_eligible_original_source_folds')
    if sha(head) != before:
        raise ValueError('Human review changed during snapshot; retry from latest revision')
    approval_key = approvals_sha or 'no-approvals'
    folder = output / 'runs' / revision / approval_key; folder.mkdir(parents=True, exist_ok=True)
    provenance = dict(schema='heel-comparison-run-v30', revision=revision, human_head_sha256=before,
        human_revision_sha256=sha(path), approval_sha256=approvals_sha,
        protocol_sha256=sha(output / 'protocol.json'), units_sha256=sha(output / 'units.json'),
        feature_sha256=sha(output / 'frame_features.npy'),
        core_sha256=sha(Path(__file__).with_name('heel_comparison_core_v30.py')),
        runner_sha256=sha(Path(__file__)), blockers=blockers, missing_source_approvals=missing_sources,
        eligible_folds=sum(not f['blockers'] for f in folds), folds=folds, review_status=status,
        known_centers=int(np.sum(targets >= 0)), ignored_centers=int(np.sum(targets < 0)),
        target_counts={name: int(np.sum(targets == i)) for i, name in enumerate(CLASSES)},
        qa_fixture=False, independent_test=False, real_optimizer_steps=0,
        annotation_modified=False, model_accuracy=None, clinical_results=None)
    write(folder / 'readiness.json', provenance); write(folder / 'human_snapshot.json', dict(review=review, packet=packet))
    save_array(folder / 'targets.npy', targets)
    return folder, provenance, targets, review


def run(output, approvals=None):
    import torch
    folder, readiness, targets, review = snapshot(output, approvals)
    if readiness['blockers']:
        write(folder / 'run_status.json', dict(status='not_run_missing_real_labels_or_source_approval',
            blockers=readiness['blockers'], real_optimizer_steps=0, actual_model_comparison=None,
            model_accuracy=None, clinical_results=None))
        print(dict(status='not_run', blockers=readiness['blockers'], known_centers=readiness['known_centers']))
        return
    packet = read(output / 'packet.json'); units = read(output / 'units.json'); protocol = read(output / 'protocol.json')
    if protocol != SETTINGS:
        raise ValueError('Comparison settings changed; prepare a new version')
    x = features_for_arms(np.load(output / 'frame_features.npy', allow_pickle=False), units)
    reference = reference_export(packet, review); references = {c['id']: c for c in reference['rows']}
    write(folder / 'environment.json', dict(torch=torch.__version__, numpy=np.__version__, device='CPU'))
    summaries = []; updates = 0; cache_hits = 0
    for seed in SETTINGS['seeds']:
        for arm in ARMS:
            clips = []; zero_update = []; all_targets = []; all_predictions = []
            for fold_index, fold in enumerate(readiness['folds']):
                if fold['blockers']:
                    continue
                train, held = fold['train'], fold['held']; job = folder / 'jobs' / f'fold_{fold_index}' / arm / str(seed)
                job.mkdir(parents=True, exist_ok=True); done = job / 'receipt.json'
                if done.exists():
                    record = read(done)
                    if record['readiness_sha256'] != sha(folder / 'readiness.json') or any(sha(job / n) != h for n, h in record['arrays'].items()):
                        raise ValueError('Completed head checkpoint changed')
                    predictions = np.load(job / 'predictions.npy', allow_pickle=False)
                    baseline = np.load(job / 'initial_predictions.npy', allow_pickle=False); cache_hits += 1
                else:
                    fit = fit_head(x[arm][train], targets[train], x[arm][held], seed,
                                   SETTINGS['steps'], SETTINGS['lr'], SETTINGS['weight_decay'])
                    arrays = {n: fit[n[:-4]] for n in ('weight.npy', 'bias.npy', 'logits.npy', 'predictions.npy', 'initial_predictions.npy')}
                    for name, array in arrays.items():
                        save_array(job / name, array)
                    record = dict(readiness_sha256=sha(folder / 'readiness.json'),
                        arrays={n: sha(job / n) for n in arrays}, train_indices=train, held_indices=held,
                        group=fold['group'], arm=arm, seed=seed, qa_fixture=False,
                        initial_sha256=fit['initial_sha256'], initial_loss=fit['initial_loss'], final_loss=fit['final_loss'],
                        optimizer_steps=fit['steps'], parameters=fit['parameters'])
                    write(done, record); predictions = fit['predictions']; baseline = fit['initial_predictions']; updates += fit['steps']
                all_targets.extend(targets[held].tolist()); all_predictions.extend(predictions.tolist())
                held_mapping = {i: j for j, i in enumerate(held)}
                for clip_id in sorted({units[i]['clip'] for i in held}):
                    ref = references[clip_id]
                    if ref['scene'] != 'two_target_athletes':
                        continue
                    chosen = [i for i in held if units[i]['clip'] == clip_id]
                    selected_units = [units[i] for i in chosen]
                    for vector, destination in ((predictions, clips), (baseline, zero_update)):
                        intervals = prediction_intervals(selected_units, [int(vector[held_mapping[i]]) for i in chosen], ref['duration_s'])
                        destination.append(dict(clip=clip_id, source_group=fold['group'], duration_s=ref['duration_s'],
                            predictions=intervals, metrics=measure(ref['segments'], intervals, ref['duration_s'], .5)))
            summaries.append(dict(seed=seed, arm=arm, windows=window_metrics(np.array(all_targets), np.array(all_predictions)),
                aggregate=aggregate_clips(clips), zero_update_aggregate=aggregate_clips(zero_update),
                clips=clips, zero_update_control_clips=zero_update))
    write(folder / 'comparison.json', dict(schema='heel-comparison-results-v30', scope='original-source development holdout',
        qa_fixture=False, independent_test=False, optimizer_steps_total=sum(
            read(p)['optimizer_steps'] for p in (folder / 'jobs').rglob('receipt.json')),
        excluded_folds=[f for f in readiness['folds'] if f['blockers']], summaries=summaries,
        annotation_source='single_reviewer_model_assisted', clinical_results=None,
        borrowed_pretraining_accuracy=False, uncalibrated_outputs=True))
    write(folder / 'completion.json', dict(complete=True, comparison_sha256=sha(folder / 'comparison.json'),
        answer_revision=readiness['revision'], independent_test=False, independent_paper_evaluation=False,
        reason='Development labels and previously used sources; independent final evaluation still required'))
    print(dict(complete=True, new_optimizer_steps_this_call=updates, cached_heads_this_call=cache_hits,
               independent_test=False, clinical_results=None))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--action', choices=('prepare', 'run'), required=True)
    p.add_argument('--legacy', type=Path); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--approvals', type=Path); a = p.parse_args()
    if a.action == 'prepare':
        if a.legacy is None:
            p.error('--legacy required for prepare')
        prepare(a.legacy, a.output)
    else:
        lock = a.output / '.comparison.lock'
        with lock.open('x') as f:
            f.write(str(os.getpid()))
        try:
            run(a.output, a.approvals)
        finally:
            lock.unlink(missing_ok=True)
