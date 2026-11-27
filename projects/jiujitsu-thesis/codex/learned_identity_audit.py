"""Check observed-only association outputs and build a two-arm visual review."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import learned_identity as learned
import upper_identity as upper
from recovery_probe import atomic_json, digest, read


def run(args):
    source_hash = learned.verified(args.observations)
    run_hash = learned.verified(args.run)
    direct_hash = learned.verified(args.direct)
    split = read(args.run/'progress.json')
    direct = read(args.direct/'progress.json')
    if split != direct or run_hash != direct_hash:
        raise ValueError('Split/direct replay differs')
    if split['provenance']['source'] != source_hash:
        raise ValueError('Observation mismatch')
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError('New audit output required')
    cases, recoveries, changes, feature_count = [], [], [], 0
    animations = [[], []]
    times = [[], []]
    for i in range(42):
        obs = read(args.observations/f'frame_{i:03d}.json')
        record = read(args.run/f'frame_{i:03d}.json')
        frame = cv2.imread(str(args.observations/obs['image']))
        anchors = upper.unique_anchors(obs['candidates'], frame.shape)
        for arm, states in record['states'].items():
            cols = [s['candidate_index'] for s in states if s['candidate_index'] is not None]
            if len(set(cols)) != len(cols):
                raise ValueError('Duplicate assignment')
            for row, s in enumerate(states):
                if s.get('identity_verified') or s.get('measurement_eligible'):
                    raise ValueError('Unverified output promoted')
                if obs['observation'] == 0:
                    continue
                col = s['candidate_index']
                if col is None:
                    if s['observed_upper'] or s['lower_body_candidates']:
                        raise ValueError('Prediction promoted to observation')
                    continue
                if s['observed_upper'] != anchors[col] or not upper.has_upper_edge(obs['candidates'][col], anchors[col]):
                    raise ValueError('Observed anchors changed or lack PAF support')
                if s['lower_body_candidates'] != upper.lower_candidates(obs['candidates'][col])[0]:
                    raise ValueError('Lower-body evidence gate bypassed')
                if s.get('reacquired'):
                    previous = read(args.run/f'frame_{i-1:03d}.json')['states'][arm][row]
                    if 'reid_pending' not in previous or previous['missed'] == 0 or record['pts_s']-previous['last_observed_s'] > 1.:
                        raise ValueError('Recovery without pending evidence or beyond deadline')
                    recoveries.append(dict(index=i, frame=record['frame'], clip=record['clip'], arm=arm, target=s['target']))
        for row, target in enumerate('AB'):
            before = record['states']['upper_motion'][row]['candidate_index']
            after = record['states']['selective_recovery'][row]['candidate_index']
            if before != after:
                changes.append(dict(index=i, frame=obs['frame'], clip=obs['clip'], target=target, before=before, after=after))
        pair = Image.new('RGB', (1000, 880), 'white')
        with Image.open(args.run/f'frame_{i:03d}.jpg') as sheet:
            pair.paste(sheet.crop((0, 0, 500, 880)), (0, 0))
            pair.paste(sheet.crop((1500, 0, 2000, 880)), (500, 0))
        ImageDraw.Draw(pair).text((8, 856), f"{obs['video']} | {obs['pts_s']:.3f}s | sampled every 3 source frames", fill='black')
        pair.save(args.output/f'compare_{i:03d}.png')
        animation = pair.copy()
        animation.thumbnail((800, 704))
        animations[obs['clip']].append(animation)
        times[obs['clip']].append(obs['pts_s'])
        thumbnail = pair.copy()
        thumbnail.thumbnail((500, 440))
        cases.append(thumbnail)
    for page in range(7):
        sheet = Image.new('RGB', (1500, 880), '#eeeeee')
        for slot, image in enumerate(cases[page*6:(page+1)*6]):
            sheet.paste(image, ((slot%3)*500, (slot//3)*440))
        sheet.save(args.output/f'sheet_{page:02d}.jpg', quality=94)
    for clip, images in enumerate(animations):
        duration = [round((b-a)*1000) for a, b in zip(times[clip], times[clip][1:])]
        duration.append(duration[-1])
        images[0].save(args.output/f'clip_{clip}_comparison.gif', save_all=True,
                       append_images=images[1:], duration=duration, loop=0, disposal=2)
    features = args.run.parent/'learned_identity_features_v1'
    learned.verified(features)
    for i in range(42):
        f = read(features/f'frame_{i:03d}.json')
        feature_count += sum(x['embedding'] is not None for x in f['features'])
        feature_count += sum(x['embedding'] is not None for x in (f['seeds'] or []))
    audit = dict(source_sha=source_hash, run_sha=run_hash, direct_sha=direct_hash,
                 artifacts_equal=True, observations_checked=42, source_observed_only=True,
                 lower_gates_preserved=True, recoveries=recoveries, selective_changes=changes,
                 region_features=feature_count, rotation_views=feature_count*4,
                 accuracy=None, identity_verified=False, visual_review_is_not_GT=True)
    audit['artifacts'] = {p.name: digest(p) for p in args.output.iterdir() if p.is_file()}
    atomic_json(args.output/'audit.json', audit)
    print(audit)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('observations', 'run', 'direct', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(parser.parse_args())
