"""Verify the warning/latency artifacts without running pose inference."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from recovery_probe import read, digest, atomic_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run(a):
    common = a.root / 'data/derived/two_athlete'
    names = ('extension_warning_shadow_v1', 'rtmo_latency_abba_v1',
             'rtmo_device_abba_v1', 'extension_realtime_replay_v1',
             'extension_realtime_replay_v2', 'extension_realtime_replay_v3')
    verified = {}
    manifests = {}
    for name in names:
        manifest = common / name / ('summary.json' if name == names[0] else 'checkpoint.json')
        manifests[name] = digest(manifest)
        cp = read(manifest)
        if name != names[0]:
            require(cp['status'] == 'complete', f'Incomplete: {name}')
        for filename, expected in cp['files'].items():
            require(digest(common / name / filename) == expected, f'Changed: {name}/{filename}')
        verified[name] = len(cp['files'])
    shadow = common / names[0]
    clips = read(common / 'upper_sequence_frames_v1/sequence_plan.json')['clips']
    observations = angle_count = baseline_positives = slots = strict_unknown = 0
    shadow_events = {'quality_static_shadow': 0, 'quality_predictive_shadow': 0}
    for clip in clips:
        rows = read(shadow / (clip['name']+'.json'))['observations']
        observations += len(rows)
        for frame in rows:
            for row in frame['rows']:
                slots += 1
                angle_count += row['projected_angle_deg'] is not None
                baseline_positives += row['baseline'] == 'threshold_positive'
                strict = row['conditions']['deployable']
                strict_unknown += strict['state'] == 'unknown'
                require(not strict['event'], 'Unverified observation generated operational event')
                for name in shadow_events:
                    shadow_events[name] += row['conditions'][name]['event']
    require(strict_unknown == slots, 'Unexpected operational coverage')
    replay = {}
    for name in names[3:]:
        times, ages, stage_times = [], [], []
        processed = dropped = stale = 0
        for clip in clips:
            item = read(common / name / (clip['name']+'.json'))
            expected = item['stats']
            records = item['records']
            require(len(records) == expected['processed'], 'Processed count mismatch')
            require(len(item['dropped_indices']) == expected['dropped'], 'Dropped count mismatch')
            indices = [r['index'] for r in records] + item['dropped_indices']
            require(sorted(indices) == list(range(len(clip['observations']))), 'Missing/duplicate input accounting')
            require(np.isclose(np.median([r['pipeline_ms'] for r in records]), expected['pipeline_median_ms']), 'Median mismatch')
            processed += len(records)
            dropped += len(item['dropped_indices'])
            for row in records:
                times.append(row['pipeline_ms'])
                ages.append(row['output_age_ms'])
                if 'stage_ms' in row:
                    require(np.isclose(sum(row['stage_ms'].values()), row['pipeline_ms']), 'Stage sum mismatch')
                    stage_times.append(row['stage_ms'])
                for leg in row['rows']:
                    require(leg['operational_state'] == 'unknown', 'Unverified operational decision')
                    if row['output_age_ms'] > 250:
                        require(leg['shadow']['state'] == 'unknown' and not leg['shadow']['event'], 'Stale alert escaped')
                stale += row['output_age_ms'] > 250
        replay[name] = dict(processed=processed, dropped=dropped, stale_outputs=stale,
                          median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)),
                          age_p95_ms=float(np.percentile(ages, 95)),
                          inference_share=None if not stage_times else
                          sum(r['inference'] for r in stage_times)/sum(times))
    device = read(common / 'rtmo_device_abba_v1/summary.json')
    require(all(r['same_candidate_count'] for r in device['checks']), 'Candidate count differs')
    deltas = [r['ordered_coordinate_max_difference_px'] for r in device['checks']
              if r['block'] in (1, 2) and r['ordered_coordinate_max_difference_px'] is not None]
    result = dict(verified_artifact_counts=verified, observations=observations, group_leg_slots=slots,
                  raw_angles_available=angle_count, baseline_positive_frame_legs=baseline_positives,
                  shadow_events=shadow_events, operational_unknown_slots=strict_unknown,
                  operational_coverage=0., independent_reference_available=False,
                  injury_accuracy=None, event_recall=None, false_alerts_per_min=None, early_lead_time=None,
                  device_benchmark=device['stats'], gpu_max_ordered_coordinate_delta_px=max(deltas),
                  paced_replays=replay, source_manifest_hashes=manifests,
                  code_sha256=digest(Path(__file__)))
    a.output.mkdir(parents=True, exist_ok=True)
    atomic_json(a.output/'audit.json', result)
    font_path = 'C:/Windows/Fonts/arial.ttf'
    font = ImageFont.truetype(font_path, 19)
    small = ImageFont.truetype(font_path, 16)
    title = ImageFont.truetype(font_path, 26)
    canvas = Image.new('RGB', (1100, 650), '#ffffff')
    draw = ImageDraw.Draw(canvas)
    draw.text((30, 22), 'BJJ extension-cue feasibility: measured, not clinically validated', font=title, fill='#182226')
    draw.text((30, 67), 'Same-weight CPU / DirectML ABBA: preprocessing + inference + decode only', font=font, fill='#182226')
    for y, mode, color in ((110, 'cpu', '#737b82'), (155, 'dml0', '#187f79')):
        value = device['stats'][mode]['median_ms']
        draw.text((30, y), mode.upper(), font=font, fill='#182226')
        draw.rectangle((150, y, 150+value*1.8, y+25), fill=color)
        draw.text((165+value*1.8, y), f'{value:.1f} ms median', font=font, fill='#182226')
    draw.text((30, 213), 'Video-paced pipeline (sampled images; camera / decode / display excluded)', font=font, fill='#182226')
    draw.text((30, 250), 'Run         Processed / 84      Dropped       Median       p95 frame age', font=font, fill='#182226')
    for index, (name, r) in enumerate(replay.items()):
        draw.text((30, 290+index*37), f'v{index+1}                  {r["processed"]}                       {r["dropped"]}             '
                  f'{r["median_ms"]:.1f} ms          {r["age_p95_ms"]:.1f} ms', font=font, fill='#182226')
    draw.line((30, 418, 1070, 418), fill='#d9dfe1', width=2)
    draw.text((30, 442), f'Operationally eligible: 0 / {slots} group-leg observations (ownership unverified)', font=font, fill='#a12837')
    draw.text((30, 480), '3 predictive shadow events are NOT 3 correct warnings.', font=font, fill='#a12837')
    draw.text((30, 518), 'No independent event reference: accuracy, false alarms and useful lead time remain unknown.', font=font, fill='#182226')
    draw.text((30, 569), 'Unsigned 2D knee angles do not establish hyperextension or Heel Hook rotational load.', font=small, fill='#555f66')
    draw.text((30, 598), 'All clips are development samples. Runtime comparison is not an end-to-end clinical result.', font=small, fill='#555f66')
    canvas.save(a.output/'evidence.png')
    print(result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    run(p.parse_args())
