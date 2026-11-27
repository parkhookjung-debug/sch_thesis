"""Unlabelled video shadow ablation; never presents model agreement as accuracy."""
import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import shutil

from recovery_probe import read, digest, atomic_json
from upper_hypothesis_groups import group_candidates
from upper_sequence_experiment import verify_files
from extension_warning import ExtensionWarning, WarningConfig, projected_knee_angle, event_metrics


def run(root, output):
    common = root/'data/derived/two_athlete'
    frames = common/'upper_sequence_frames_v1'
    inference = common/'upper_sequence_rtmo_v1'
    analysis = common/'upper_sequence_analysis_v1'
    plan = read(frames/'sequence_plan.json')
    for folder in (inference, analysis):
        cp = read(folder/'checkpoint.json')
        if cp['status'] != 'complete':
            raise ValueError('Incomplete input')
        verify_files(folder, cp['files'])
    verify_files(frames, plan['files'])
    files = ('extension_warning.py', 'extension_warning_probe.py')
    contract = dict(code={name: digest(Path(__file__).parent/name) for name in files},
                    plan_sha256=digest(frames/'sequence_plan.json'),
                    analysis_sha256=digest(analysis/'checkpoint.json'),
                    config=asdict(WarningConfig()), baseline='same grouped pose, angle >=170; NOT a published warning model')
    output.mkdir(parents=True, exist_ok=True)
    if (output/'summary.json').exists():
        saved = read(output/'summary.json')
        if saved['contract'] != contract:
            raise ValueError('Changed run contract')
        verify_files(output, saved['files'])
        print('Complete shadow probe verified; no inference.')
        return
    if any(output.iterdir()):
        raise ValueError('Nonempty output without completed manifest')
    summary, artifact_hashes = {}, {}
    for name in files:
        shutil.copyfile(Path(__file__).parent/name, output/name)
        artifact_hashes[name] = digest(output/name)
    for clip in plan['clips']:
        tracking = read(analysis/(clip['name']+'.json'))['records']
        engines = {m: {} for m in ('quality_static_shadow', 'quality_predictive_shadow', 'deployable')}
        counts = {m: Counter() for m in ('angle_only_shadow', *engines)}
        all_rows = []
        for observation, tr in zip(clip['observations'], tracking):
            t = observation['task']
            source = Path(observation['result']) if observation['reused'] else inference/f'case_{observation["result_index"]:03d}.json'
            if digest(source) != tr['source_result_sha256']:
                raise ValueError('Changed input record')
            candidates = read(source)['candidates']
            groups = group_candidates(candidates, t['width'], t['height'])['groups']
            result = tr['conditions']['grouped']
            rows = []
            for g, r in zip(groups, result['rows']):
                for side, joints in [('left', (11, 13, 15)), ('right', (12, 14, 16))]:
                    angle = projected_knee_angle(g['representative_xy'], g['representative_scores'], side, t['width'], t['height'])
                    base = 'missing' if angle is None else ('threshold_positive' if angle >= 170 else 'threshold_negative')
                    counts['angle_only_shadow'][base] += 1
                    item = dict(group=g['group_index'], track=r['track_id'], side=side, projected_angle_deg=angle,
                                baseline=base, conditions={})
                    lower = [x for x in r['lower'] if x['joint'] in joints]
                    quality = r['state'] == 'continued' and len(lower) == 3 and all(x['status'] == 'continuous_unverified' for x in lower)
                    # Self-consistency is not visibility, anatomical ownership, or athlete-role verification.
                    deployable = (quality and r['identity_verified'] and r['athlete_id'] is not None
                                  and all(x['measurement_eligible'] for x in lower))
                    identity = r['track_id'] if r['track_id'] is not None else f'unassigned_group_{g["group_index"]}'
                    key = (tr['shot'], identity, side)
                    for mode in engines:
                        if key not in engines[mode]:
                            engines[mode][key] = ExtensionWarning(WarningConfig(predictive=mode != 'quality_static_shadow'))
                        eligible = deployable if mode == 'deployable' else quality
                        reasons = [] if eligible else (['identity_or_measurement_unverified'] if mode == 'deployable' else ['temporal_or_hypothesis_quality_failed'])
                        cue = engines[mode][key].step(time_s=t['pts_s'], angle_deg=angle, key=key if r['track_id'] is not None else None,
                                                     eligible=eligible, reasons=reasons)
                        cue['shadow_only'] = mode != 'deployable'
                        item['conditions'][mode] = cue
                        counts[mode][cue['state']] += 1
                        counts[mode]['events'] += int(cue['event'])
                    rows.append(item)
            all_rows.append(dict(frame=t['frame'], time_s=t['pts_s'], rows=rows))
        summary[clip['name']] = {m: dict(c) for m, c in counts.items()}
        name = clip['name']+'.json'
        atomic_json(output/name, dict(observations=all_rows, diagnostic_counts=summary[clip['name']],
                    timing='cached offline replay; frame_age_s=0 placeholder, NOT measured live latency',
                    validity='unlabelled development data; no reference events, no verified athlete identities',
                    metrics=event_metrics([], [], 1., False), clinical_use=False))
        artifact_hashes[name] = digest(output/name)
    atomic_json(output/'summary.json', dict(contract=contract, clips=summary, files=artifact_hashes,
                metrics=event_metrics([], [], 1., False), new_model_forwards=0,
                conclusion='No operational warning is authorized on these unverified poses. Shadow cues are not injury detections.'))
    print(summary, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    run(a.root, a.output)
