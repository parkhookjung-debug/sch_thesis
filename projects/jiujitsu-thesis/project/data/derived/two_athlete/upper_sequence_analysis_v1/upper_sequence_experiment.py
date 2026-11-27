"""Compare raw vs upper-grouped temporal association on frozen short windows."""
import argparse
from collections import Counter
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw

from environment_pose_probe import read_image
from recovery_probe import read, digest, atomic_json
from upper_hypothesis_groups import group_candidates, observation, SETTINGS as GROUP_SETTINGS
from upper_sequence_tracker import UpperTracker, SETTINGS

COLORS = [(255, 195, 0), (245, 90, 200), (50, 220, 100), (80, 160, 255), (200, 90, 40)]


def raw_groups(people, w, h):
    result = []
    for i, p in enumerate(people):
        g = group_candidates([p], w, h)['groups'][0]
        g['source_indices'], g['group_index'] = [i], i
        result.append(g)
    return result


def draw_panel(frame, groups, result, title):
    im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(im)
    for g, row in zip(groups, result['rows']):
        obs = observation(dict(xy=g['representative_xy'], scores=g['representative_scores']), im.width, im.height)
        tid = row['track_id']
        color = COLORS[(tid-1) % len(COLORS)] if tid else (160, 160, 160)
        for a, b in ((0, 5), (0, 6), (5, 6)):
            if obs['valid'][a] and obs['valid'][b]:
                draw.line([tuple(obs['xy'][a]), tuple(obs['xy'][b])], fill=color, width=3)
        upper = [j for j in (0, 5, 6) if obs['valid'][j]]
        if upper:
            p = tuple(obs['xy'][upper[0]])
            draw.text(p, f'T{tid}' if tid else '?', fill=color, stroke_width=1, stroke_fill='black')
        for item in row['lower']:
            j = item['joint']
            if not obs['valid'][j]:
                continue
            x, y = obs['xy'][j]
            if item['xy'] is not None:
                draw.ellipse((x-3, y-3, x+3, y+3), fill=color)
            else:
                draw.line((x-4, y-4, x+4, y+4), fill='red', width=2)
                draw.line((x-4, y+4, x+4, y-4), fill='red', width=2)
    panel = Image.new('RGB', (640, 416), 'white')
    panel.paste(im, (0, 40))
    d = ImageDraw.Draw(panel)
    d.text((6, 4), title, fill='black')
    d.text((6, 19), 'T = provisional ALL-PERSON ID; red X = withheld lower joint', fill='black')
    d.text((6, 401), 'Dots remain UNVERIFIED. No athlete pair / measurement / injury score.', fill='black')
    return panel


def verify_files(folder, files):
    for name, sha in files.items():
        if Path(name).is_absolute() or '..' in Path(name).parts or digest(folder/name) != sha:
            raise ValueError('Artifact changed: '+name)


def run(args):
    planpath = args.frames/'sequence_plan.json'
    plan, review = read(planpath), read(args.review)
    verify_files(args.frames, plan['files'])
    cp = read(args.results/'checkpoint.json')
    if cp['status'] != 'complete' or cp['provenance']['plan_sha256'] != digest(args.frames/'inference_plan.json'):
        raise ValueError('Incomplete or mismatched inference')
    verify_files(args.results, cp['files'])
    code = {n: Path(__file__).parent/n for n in
            ('upper_sequence_experiment.py', 'upper_sequence_tracker.py', 'upper_hypothesis_groups.py',
             'environment_pose_probe.py', 'recovery_probe.py')}
    provenance = dict(sequence_plan_sha256=digest(planpath), inference_checkpoint_sha256=digest(args.results/'checkpoint.json'),
                      review_sha256=digest(args.review), settings=SETTINGS, group_settings=GROUP_SETTINGS,
                      code_hashes={n: digest(p) for n, p in code.items()})
    checkpoint = args.output/'checkpoint.json'
    args.output.mkdir(parents=True, exist_ok=True)
    if checkpoint.exists():
        state = read(checkpoint)
        if state['provenance'] != provenance:
            raise ValueError('Changed experiment contract')
        verify_files(args.output, state['files'])
        if state['status'] == 'complete':
            print('Complete analysis verified; no model inference.', flush=True)
            return
    else:
        if any(args.output.iterdir()):
            raise ValueError('Nonempty output without checkpoint')
        state = dict(provenance=provenance, files={}, completed=[], status='in_progress')
        for name, path in {**code, 'review_snapshot.json': args.review, 'plan_snapshot.json': planpath}.items():
            shutil.copyfile(path, args.output/name)
            state['files'][name] = digest(args.output/name)
        atomic_json(checkpoint, state)
    for clip in plan['clips']:
        name = clip['name']
        if name in state['completed']:
            continue
        cuts = review['clips'][name]['cut_before_frames']
        frames = [o['task']['frame'] for o in clip['observations']]
        if any(c not in frames[1:] for c in cuts):
            raise ValueError('Cut must be an observed frame after first')
        trackers = {m: UpperTracker() for m in ('raw', 'grouped')}
        counts = {m: Counter() for m in trackers}
        ids = {m: set() for m in trackers}
        records, panels = [], []
        for obs in clip['observations']:
            t = obs['task']
            path = Path(obs['result']) if obs['reused'] else args.results/f'case_{obs["result_index"]:03d}.json'
            if obs['reused'] and digest(path) != obs['result_sha256']:
                raise ValueError('Reused observation changed')
            model = read(path)
            if any(model['task'][k] != t[k] for k in ('video_id', 'frame', 'pts_s', 'width', 'height')):
                raise ValueError('Observation identity mismatch')
            if not obs['reused'] and model['task'] != t:
                raise ValueError('Inference task mismatch')
            frame = read_image(t['image'])
            people = model['candidates']
            groups = dict(raw=raw_groups(people, t['width'], t['height']),
                          grouped=group_candidates(people, t['width'], t['height'])['groups'])
            shot = sum(t['frame'] >= c for c in cuts)
            record = dict(frame=t['frame'], pts_s=t['pts_s'], shot=shot, reused=obs['reused'],
                          source_result_sha256=digest(path), conditions={})
            pair = Image.new('RGB', (1280, 416), 'white')
            for col, mode in enumerate(trackers):
                result = trackers[mode].step(groups[mode], t['width'], t['height'], t['pts_s'], shot)
                record['conditions'][mode] = result
                c = counts[mode]
                c['candidate_groups'] += len(groups[mode])
                c['observations'] += 1
                c['shot_resets'] += int(result['shot_reset'])
                c['frames_exactly_two_groups'] += int(len(groups[mode]) == 2)
                continued = [r for r in result['rows'] if r['state'] == 'continued']
                c['frames_exactly_two_continued'] += int(len(continued) == 2)
                for r in result['rows']:
                    c[r['state']] += 1
                    if r['track_id'] is not None:
                        ids[mode].add(r['track_id'])
                    for j in r['lower']:
                        c['lower_'+j['status']] += 1
                pair.paste(draw_panel(frame, groups[mode], result,
                    f'{mode} | {name} | f{t["frame"]} PTS {t["pts_s"]:.3f} | shot {shot}'), (col*640, 0))
            records.append(record)
            panels.append(pair)
        summary = {m: dict(counts[m], unique_provisional_ids=len(ids[m])) for m in trackers}
        atomic_json(args.output/(name+'.json'), dict(records=records, summary=summary,
                    accuracy=None, identity_verified=False, selected_athlete_pair=None,
                    training_eligible=False, independent_validation=False))
        panels[0].save(args.output/(name+'.gif'), save_all=True, append_images=panels[1:], duration=150, loop=0)
        for page in range(3):
            sheet = Image.new('RGB', (1280, 416*7), 'white')
            for i, panel in enumerate(panels[page*7:(page+1)*7]):
                sheet.paste(panel, (0, i*416))
            sheet.save(args.output/f'{name}_{page+1}.jpg', quality=94)
        panels[10].save(args.output/(name+'_example.jpg'), quality=95)
        names = [name+'.json', name+'.gif', name+'_example.jpg']+[f'{name}_{i}.jpg' for i in range(1, 4)]
        for filename in names:
            state['files'][filename] = digest(args.output/filename)
        state['completed'].append(name)
        atomic_json(checkpoint, state)
        print(name, summary, flush=True)
    summary = dict(clips={c['name']: read(args.output/(c['name']+'.json'))['summary'] for c in plan['clips']},
                   new_model_forwards=80, reused_model_forwards=4, training_steps=0,
                   identity_accuracy=None, keypoint_accuracy=None, selected_athlete_pairs=0,
                   note='Continuity diagnostics only; fewer IDs or withheld points are not accuracy improvements.')
    atomic_json(args.output/'summary.json', summary)
    state['files']['summary.json'] = digest(args.output/'summary.json')
    state['status'] = 'complete'
    atomic_json(checkpoint, state)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames', type=Path, required=True)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--review', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args())
