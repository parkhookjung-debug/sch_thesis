"""Verify appearance replay and expose candidate supply and changed assignments."""
import argparse
from collections import Counter
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw

import torso_appearance as app
import torso_temporal as temporal
from recovery_probe import atomic_json, digest, read

CODE = ('torso_appearance_audit.py', *app.CODE)
EDGES = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7),
         (2, 8), (5, 11), (8, 11), (8, 9), (9, 10), (11, 12), (12, 13)]


def supply(frame, candidates):
    counts = Counter(total=len(candidates), upper=0, shared=0, narrow_eligible=0, expanded_eligible=0)
    for c in candidates:
        u = temporal.upper(c['xy_openpose18']) is not None
        counts['upper'] += u
        counts['shared'] += c['shared_keypoint']
        if not u or c['shared_keypoint']:
            continue
        counts['narrow_eligible'] += temporal.descriptor(frame, temporal.torso_mask(c['xy_openpose18'], frame.shape)) is not None
        counts['expanded_eligible'] += app.histogram(app.color_bins(frame), app.union(app.regions(c['xy_openpose18'], frame.shape))) is not None
    return dict(counts)


def changed_preview(frame, obs, record):
    sheet = Image.new('RGB', (1500, 1000), 'white')
    d = ImageDraw.Draw(sheet)
    d.text((8, 8), f"{obs['video']} frame {obs['frame']} | model body chains, unverified", fill='black')
    valid = [xy for c in (obs['seeds'] or obs['candidates']) for xy in c['xy_openpose18'] if xy is not None]
    if not valid:
        raise ValueError('No visible candidate joints')
    coords = np.asarray(valid)
    lo = np.maximum(0, coords.min(axis=0).astype(int)-60)
    hi = np.minimum([frame.shape[1], frame.shape[0]], coords.max(axis=0).astype(int)+61)
    for slot, arm in enumerate(app.ARMS):
        pic = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        p = ImageDraw.Draw(pic)
        for state in record['states'][arm]:
            index = state['candidate_index']
            if index is None:
                continue
            c = obs['candidates'][index]
            xy = c['xy_openpose18']
            color = '#00ffff' if state['target'] == 'A' else '#ff4040'
            for a, b in EDGES:
                if xy[a] is not None and xy[b] is not None:
                    p.line([tuple(xy[a]), tuple(xy[b])], fill=color, width=4)
            for j, point in enumerate(xy):
                if point is not None:
                    x, y = point
                    p.ellipse((x-4, y-4, x+4, y+4), fill=color)
                    p.text((x+5, y), str(j), fill='white', stroke_width=1, stroke_fill='black')
        pic = pic.crop((*lo, *hi))
        pic.thumbnail((490, 840))
        sheet.paste(pic, (slot*500+(500-pic.width)//2, 55))
        d.text((slot*500+8, 30), arm, fill='black')
        for j, state in enumerate(record['states'][arm]):
            d.text((slot*500+8, 920+j*20), state['target']+': '+state.get('decision', 'seed'), fill='black')
    return sheet


def run(args):
    base, output = args.root.resolve()/'data/derived/two_athlete', args.output.resolve()
    names = ('torso_temporal_observations_v1', 'torso_temporal_recovery_v1',
             'torso_appearance_v1', 'torso_appearance_direct_v1')
    folders = [base/n for n in names]
    for folder in folders:
        state = read(folder/'progress.json')
        temporal.validate_progress(folder, state)
        if state['status'] != 'complete':
            raise ValueError('Incomplete input')
    sources = {p.name: digest(p/'progress.json') for p in folders}
    code = {n: digest(Path(__file__).with_name(n)) for n in CODE}
    done = output/'audit.json'
    if done.exists():
        audit = read(done)
        if audit['sources'] != sources or audit['code_hashes'] != code:
            raise ValueError('Changed audit provenance')
        for name, sha in {**audit['files'], **code}.items():
            if digest(output/name) != sha:
                raise ValueError('Changed audit artifact')
        print('Appearance audit verified offline.')
        return
    if any(output.iterdir()):
        raise ValueError('Nonempty audit directory')
    packet, control, replay, direct = folders
    left, right = [read(p/'progress.json') for p in (replay, direct)]
    if left != right:
        raise ValueError('Split/direct packet differs')
    timeline, differences, files = [], [], {}
    for i in range(42):
        record = read(replay/f'frame_{i:03d}.json')
        obs = read(packet/f'frame_{i:03d}.json')
        baseline = read(control/f'frame_{i:03d}.json')
        seed = read(replay/f'frame_{i//21*21:03d}.json')
        if record['states']['narrow_control'] != baseline['states']['motion_appearance']:
            raise ValueError('Control changed')
        frame = cv2.imread(str(packet/obs['image']))
        counts = supply(frame, obs['candidates'])
        timeline.append(dict(index=i, clip=obs['clip'], frame=obs['frame'], seed=obs['observation'] == 0,
                             candidate_supply=counts,
                             decisions={a: [s.get('decision', 'seed') for s in record['states'][a]] for a in app.ARMS}))
        changed = []
        for arm in app.ARMS:
            indices = []
            for j, state in enumerate(record['states'][arm]):
                if state['reference'] != seed['states'][arm][j]['reference']:
                    raise ValueError('Reference updated')
                if state['identity_verified'] or state['measurement_eligible']:
                    raise ValueError('Unverified identity promoted')
                index = state['candidate_index']
                if index is not None:
                    indices.append(index)
                if arm != 'narrow_control' and index != record['states']['narrow_control'][j]['candidate_index']:
                    changed.append(dict(arm=arm, target=state['target'], candidate=index,
                                        control=record['states']['narrow_control'][j]['candidate_index']))
            if len(indices) != len(set(indices)):
                raise ValueError('Duplicate candidate assignment')
        if changed:
            name = f'changed_{i:03d}.jpg'
            changed_preview(frame, obs, record).save(output/name, quality=95)
            files[name] = digest(output/name)
            differences.append(dict(index=i, clip=obs['clip'], frame=obs['frame'], assignments=changed, preview=name))
    for page in range(7):
        sheet = Image.new('RGB', (1200, 1140), 'white')
        for k in range(6):
            tile = Image.open(replay/f'frame_{page*6+k:03d}.jpg').resize((600, 380))
            sheet.paste(tile, ((k % 2)*600, (k//2)*380))
        name = f'review_{page:02d}.jpg'
        sheet.save(output/name, quality=95)
        files[name] = digest(output/name)
    for name in CODE:
        shutil.copyfile(Path(__file__).with_name(name), output/name)
    supply_summary = []
    for clip in range(2):
        rows = [r for r in timeline if r['clip'] == clip and not r['seed']]
        supply_summary.append(dict(clip=clip, nonseed_observations=len(rows),
                                   two_upper_groups=sum(r['candidate_supply']['upper'] >= 2 for r in rows),
                                   two_narrow_eligible=sum(r['candidate_supply']['narrow_eligible'] >= 2 for r in rows),
                                   two_expanded_eligible=sum(r['candidate_supply']['expanded_eligible'] >= 2 for r in rows)))
    audit = dict(sources=sources, code_hashes=code, files=files, split_direct_all_artifacts_exact=True,
                 control_exact_observations=42, frozen_references=True, identity_promotions=0,
                 new_inferences=0, changed_observations=differences, candidate_supply=supply_summary,
                 timeline=timeline, accuracy=None, reviewed_by_expert=False)
    atomic_json(done, audit)
    print(f'Exact control and resume checks passed; {len(differences)} changed observations.')
    print(supply_summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, default=Path('data/derived/two_athlete/torso_appearance_audit_v1'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)
