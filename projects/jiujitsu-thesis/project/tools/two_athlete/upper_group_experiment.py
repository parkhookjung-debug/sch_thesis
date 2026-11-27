"""No-inference, resumable upper-group ablation on 27 frozen RTMO outputs."""
import argparse
import os
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

from upper_hypothesis_groups import SETTINGS, UPPER, group_candidates


def panel(image, people, grouped, label):
    im = image.copy()
    colors = [(0, 210, 255), (245, 80, 220), (0, 230, 80), (255, 130, 0)]
    if grouped is None:
        groups = [dict(representative=i, source_indices=[i], lower=[]) for i in range(len(people))]
    else:
        groups = grouped['groups']
    h, w = im.shape[:2]
    for index, group in enumerate(groups):
        person = people[group['representative']]
        points, scores = np.asarray(person['xy']), np.asarray(person['scores'])
        valid = (scores >= .3) & (points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)
        color = colors[index % len(colors)]
        for a, b in ((0, 5), (0, 6), (5, 6)):
            if valid[a] and valid[b]:
                cv2.line(im, tuple(np.rint(points[a]).astype(int)), tuple(np.rint(points[b]).astype(int)), color, 2)
        for j in UPPER:
            if valid[j]:
                p = tuple(np.rint(points[j]).astype(int))
                cv2.circle(im, p, 4, color, -1)
        if any(valid[j] for j in UPPER):
            j = next(j for j in UPPER if valid[j])
            p = tuple(np.rint(points[j]).astype(int))
            text = f'G{index} n{len(group["source_indices"])}'
            cv2.putText(im, text, p, cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
        # All alternative lower locations remain visible; none is promoted to truth.
        for member in group['source_indices']:
            p = np.asarray(people[member]['xy'])
            s = np.asarray(people[member]['scores'])
            for j in range(11, 17):
                if s[j] >= .3 and 0 <= p[j, 0] < w and 0 <= p[j, 1] < h:
                    cv2.circle(im, tuple(np.rint(p[j]).astype(int)), 3, color, 1)
        for entry in group['lower']:
            if entry['status'] == 'conflicting_hypotheses':
                for v in entry['hypotheses']:
                    cv2.drawMarker(im, tuple(np.rint(v['xy']).astype(int)), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 9, 1)
    tile = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    tile.thumbnail((590, 650))
    out = Image.new('RGB', (600, tile.height+58), 'white')
    out.paste(tile, ((600-tile.width)//2, 58))
    draw = ImageDraw.Draw(out)
    draw.text((8, 8), label, fill='black')
    draw.text((8, 28), 'G=frame-local group; red x=conflict; NO athlete ID', fill='black')
    return out


def run(args):
    sys.path.insert(0, str(args.root/'tools/two_athlete'))
    from recovery_probe import read, digest, atomic_json
    from environment_pose_probe import read_image
    import scipy
    common = args.root/'data/derived/two_athlete'
    source = common/'environment_pose_v1/rtmo'
    cp = read(source/'checkpoint.json')
    plan_path = common/'environment_review_v1/portable_plan.json'
    plan = read(plan_path)
    if cp['status'] != 'complete' or cp['provenance']['plan_sha256'] != plan['historical_plan_sha256']:
        raise ValueError('Incomplete or mismatched source')
    for name, sha in cp['files'].items():
        if digest(source/name) != sha:
            raise ValueError('Source artifact changed')
    code = {n: Path(__file__).with_name(n) for n in ('upper_group_experiment.py', 'upper_hypothesis_groups.py')}
    code.update({n: args.root/'tools/two_athlete'/n for n in ('recovery_probe.py', 'environment_pose_probe.py')})
    provenance = dict(source_checkpoint_sha256=digest(source/'checkpoint.json'),
        portable_plan_sha256=digest(plan_path), settings=SETTINGS,
        code_hashes={n:digest(p) for n,p in code.items()}, numpy=np.__version__, scipy=scipy.__version__,
        frame_count=len(plan['tasks']), selected_before_results=True, source_already_development_reviewed=True)
    for task in plan['tasks']:
        if digest(Path(task['image'])) != task['image_sha256']:
            raise ValueError('Raw frame changed')
    path = args.output/'checkpoint.json'
    if path.exists():
        state = read(path)
        if state['provenance'] != provenance:
            raise ValueError('Changed experiment; use new output')
        if len(set(state['completed'])) != len(state['completed']) or not set(state['completed']) <= set(range(len(plan['tasks']))):
            raise ValueError('Invalid completion indices')
        for name, sha in state['files'].items():
            if digest(args.output/name) != sha:
                raise ValueError('Output changed')
        if state['status'] == 'complete':
            if len(state['completed']) != len(plan['tasks']):
                raise ValueError('Premature completion')
            print('Complete grouping verified; zero model inference.')
            return
    else:
        if any(p.name != '.running.lock' for p in args.output.iterdir()):
            raise ValueError('Output not empty')
        state = dict(provenance=provenance, completed=[], files={}, status='in_progress')
        for name, p in code.items():
            shutil.copyfile(p, args.output/name)
            state['files'][name] = digest(args.output/name)
        atomic_json(path, state)
    for i in [i for i in range(len(plan['tasks'])) if i not in state['completed']][:args.max_cases]:
        task = plan['tasks'][i]
        row = read(source/f'case_{i:03d}.json')
        if any(row['task'][key] != task[key] for key in ('index', 'video_id', 'frame', 'image_sha256')):
            raise ValueError('Task correspondence mismatch')
        people = row['candidates']
        control = group_candidates(people, task['width'], task['height'], require_lower=True)
        proposed = group_candidates(people, task['width'], task['height'])
        image = read_image(task['image'])
        views = [panel(image, people, grouping, label) for grouping, label in
                 [(None, f'RAW {len(people)} upper hypotheses'),
                  (control, f'CONTROL {control["group_count"]} groups (upper+lower)'),
                  (proposed, f'UPPER ONLY {proposed["group_count"]} groups')]]
        figure = Image.new('RGB', (1800, views[0].height+30), 'white')
        ImageDraw.Draw(figure).text((10, 8), f'{task["video_id"]} frame{task["frame"]} | developer comparison, not accuracy', fill='black')
        for col, view in enumerate(views):
            figure.paste(view, (600*col, 30))
        stem = f'case_{i:03d}'
        figure.save(args.output/(stem+'.jpg'), quality=95)
        atomic_json(args.output/(stem+'.json'), dict(task=task, source_record_sha256=digest(source/f'case_{i:03d}.json'),
            control=control, proposed=proposed, new_inference=0, training_steps=0, accuracy=None))
        for suffix in ('.json', '.jpg'):
            state['files'][stem+suffix] = digest(args.output/(stem+suffix))
        state['completed'].append(i)
        atomic_json(path, state)
        print(f'{i+1}/27 raw={len(people)} control={control["group_count"]} upper={proposed["group_count"]}', flush=True)
    if len(state['completed']) == len(plan['tasks']):
        records = [read(args.output/f'case_{i:03d}.json') for i in range(len(plan['tasks']))]
        summary = dict(frames=len(records), raw=sum(r['proposed']['raw_count'] for r in records),
            control_groups=sum(r['control']['group_count'] for r in records),
            upper_groups=sum(r['proposed']['group_count'] for r in records),
            merged_groups=sum(len(g['source_indices']) > 1 for r in records for g in r['proposed']['groups']),
            conflicting_group_joint_entries=sum(e['status']=='conflicting_hypotheses' for r in records for g in r['proposed']['groups'] for e in g['lower']),
            accuracy=None, identity_verified=False, inference_count=0, training_steps=0,
            note='Candidate reduction and internal agreement are not accuracy. All source hypotheses retained.')
        atomic_json(args.output/'summary.json', summary)
        state['files']['summary.json'] = digest(args.output/'summary.json')
        state['status'] = 'complete'
        atomic_json(path, state)
    print(state['status'], len(state['completed']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-cases', type=int, default=9)
    args = p.parse_args()
    if not 1 <= args.max_cases <= 27:
        p.error('max-cases must be 1..27')
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output/'.running.lock'
    with lock.open('x') as stream:
        stream.write(str(os.getpid()))
    try:
        run(args)
    finally:
        lock.unlink()
