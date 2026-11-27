"""Frozen OSNet upper-region features and bounded, two-observation reacquisition.

Experimental anonymous within-clip association, not validated identity or pose GT.
"""
import argparse
import copy
import importlib.util
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw

import upper_identity as upper
import torso_temporal as temporal
from recovery_probe import atomic_json, digest, read

MODEL_SHA = '8a07e8da38946f7cee37f4561617bf8b6d2fe8f3a4027852893ea092e46d919f'
VENDOR_SHA = 'a43b495866a4b1645cd134a30c3011592e8c6826ba4781955a135588cf46cd25'
ARMS = ('upper_motion', 'reid_local', 'reid_recovery', 'selective_recovery')
CODE = ('learned_identity.py', *upper.CODE)
SETTINGS = dict(crop_padding_scale=.25, crop_min_side=24, rotations=[0, 1, 2, 3],
                input_hw=[256, 128], local_distance=.35, local_margin=.08,
                recovery_distance=.25, recovery_margin=.12, recovery_seconds=1.,
                recovery_motion=2.5, pending_motion=.35, confirmation_observations=2,
                bank_update=False, accuracy=None, automatic_deployment=False)


def crop_box(anchors, shape, scale):
    if len(anchors) < 2 or not np.isfinite(scale) or scale <= 0:
        return None
    p = np.asarray(list(anchors.values()), float)
    h, w = shape[:2]
    if p.shape != (len(anchors), 2) or not np.isfinite(p).all():
        return None
    if (p < 0).any() or (p[:, 0] >= w).any() or (p[:, 1] >= h).any():
        return None
    lo = np.maximum([0, 0], np.floor(p.min(0)-.25*scale)).astype(int)
    hi = np.minimum([w, h], np.ceil(p.max(0)+.25*scale)+1).astype(int)
    return [*lo.tolist(), *hi.tolist()] if min(hi-lo) >= 24 else None


def normalized(v):
    v = np.asarray(v, float)
    if v.shape != (512,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-8:
        raise ValueError('Invalid learned feature')
    return v/np.linalg.norm(v)


def distance(a, b):
    return float(np.clip(1-np.dot(normalized(a), normalized(b)), 0, 2))


class Extractor:
    def __init__(self, root):
        import torch
        vendor = root/'data/derived/two_athlete/vendor/osnet_ain/osnet_ain.py'
        weights = root/'data/derived/two_athlete/models/osnet_ain_msmt17.pth'
        if digest(vendor) != VENDOR_SHA or digest(weights) != MODEL_SHA:
            raise ValueError('OSNet provenance changed')
        spec = importlib.util.spec_from_file_location('official_osnet_ain', vendor)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        torch.set_num_threads(4)
        self.torch = torch
        self.model = module.osnet_ain_x1_0(num_classes=4101, pretrained=False).eval()
        state = torch.load(weights, map_location='cpu', weights_only=True)
        self.model.load_state_dict({k.removeprefix('module.'): v for k, v in state.items()}, strict=True)

    def __call__(self, frame, anchors, candidate, scale):
        box = crop_box(anchors, frame.shape, scale)
        if box is None or not upper.has_upper_edge(candidate, anchors):
            return dict(box=None, embedding=None, reason='insufficient_unshared_upper')
        x0, y0, x1, y1 = box
        rgb = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        batch = []
        for turns in SETTINGS['rotations']:
            pic = Image.fromarray(np.rot90(rgb, turns).copy()).resize((128, 256), Image.Resampling.BILINEAR)
            array = (np.asarray(pic, np.float32)/255.-np.array([.485, .456, .406], np.float32))/np.array([.229, .224, .225], np.float32)
            batch.append(array.transpose(2, 0, 1))
        with self.torch.inference_mode():
            features = self.model(self.torch.from_numpy(np.stack(batch))).numpy()
        feature = normalized(np.mean([normalized(x) for x in features], axis=0))
        return dict(box=box, embedding=feature.tolist(), reason='upper_region_not_segmentation')


def start(output, provenance):
    if (output/'progress.json').exists():
        state = read(output/'progress.json')
        if state['provenance'] != provenance:
            raise ValueError('Changed inputs/code/settings; use new output')
        temporal.validate_progress(output, state)
        return state
    if any(p.name != '.running.lock' for p in output.iterdir()):
        raise ValueError('Nonempty output')
    state = dict(provenance=provenance, completed=[], files={}, status='in_progress')
    for name in CODE:
        shutil.copyfile(Path(__file__).with_name(name), output/name)
        state['files'][name] = digest(output/name)
    atomic_json(output/'progress.json', state)
    return state


def verified(folder):
    state = read(folder/'progress.json')
    temporal.validate_progress(folder, state)
    if state['status'] != 'complete':
        raise ValueError('Incomplete source')
    return digest(folder/'progress.json')


def extract(args):
    import torch
    provenance = dict(source=verified(args.observations), settings=SETTINGS,
                      code={n: digest(Path(__file__).with_name(n)) for n in CODE},
                      model=MODEL_SHA, vendor=VENDOR_SHA, torch=torch.__version__,
                      numpy=np.__version__, opencv=cv2.__version__, mode='extract')
    state = start(args.output, provenance)
    if state['status'] == 'complete':
        print('Feature cache verified, no inference')
        return
    extractor = Extractor(args.root)
    for i in range(len(state['completed']), min(42, len(state['completed'])+args.batch_size)):
        obs = read(args.observations/f'frame_{i:03d}.json')
        first = read(args.observations/f"frame_{obs['clip']*21:03d}.json")
        scales = [max(20., float(np.linalg.norm(np.asarray(c['xy_openpose18'][8])-c['xy_openpose18'][2]))) for c in first['seeds']]
        scale = float(np.median(scales))
        frame = cv2.imread(str(args.observations/obs['image']))
        anchors = upper.unique_anchors(obs['candidates'], frame.shape)
        features = [extractor(frame, a, c, scale) for a, c in zip(anchors, obs['candidates'])]
        seeds = None
        if obs['observation'] == 0:
            seeds = [extractor(frame, {str(j): c['xy_openpose18'][j] for j in upper.IDS if c['xy_openpose18'][j] is not None}, c, scale) for c in obs['seeds']]
            if any(s['embedding'] is None for s in seeds):
                raise ValueError('Insufficient seed features')
        record = dict(clip=obs['clip'], frame=obs['frame'], scale=scale, features=features, seeds=seeds,
                      identity_verified=False, measurement_eligible=False)
        temporal.save_case(args.output, state, i, record, [])
        print(f'OSNet feature observation {i+1}/42', flush=True)
    if len(state['completed']) == 42:
        temporal.finish(args.output, state, dict(observations=42, accuracy=None, model=MODEL_SHA))


def association(states, candidates, anchors, features, banks, now, recovery, local=None):
    if len(candidates) != len(anchors) or len(candidates) != len(features):
        raise ValueError('Candidate/feature mismatch')
    matrix = np.full((2, len(candidates)), np.inf)
    info = []
    for row, s in enumerate(states):
        details, proposals = [], []
        pending = s.pop('reid_pending', None)
        if local is not None and np.isfinite(local[0][row]).any():
            matrix[row] = local[0][row]
            info.append(copy.deepcopy(local[1][row]))
            continue
        for col, (candidate, a, f) in enumerate(zip(candidates, anchors, features)):
            common = [j for j in a if j in s['anchor_memory']]
            d = dict(reason='missing_upper_or_feature', common=common, recovery=False)
            details.append(d)
            if len(common) < 2 or not upper.has_upper_edge(candidate, common) or f['embedding'] is None:
                continue
            own, rival = distance(banks[row], f['embedding']), distance(banks[1-row], f['embedding'])
            motion = float(np.mean([np.linalg.norm(np.asarray(a[j])-s['anchor_memory'][j]) for j in common])/s['scale'])
            d.update(own=own, rival=rival, motion=motion, reason='local_gate')
            fresh = s['missed'] <= 3 and s['flow_valid'] and all(s['anchor_age'][j] <= 3 for j in common)
            if fresh and motion <= .8 and own <= .35 and rival-own >= .08:
                matrix[row, col] = .5*motion/.8+.5*own/.35
                d['reason'] = 'eligible_local'
                continue
            if not recovery or s['missed'] == 0 or not 0 < now-s['last_observed_s'] <= 1.:
                continue
            d.update(reason='recovery_gate', recovery=True)
            if own > .25 or rival-own < .12:
                continue
            last_common = [j for j in a if j in s['last_observed_upper']]
            if len(last_common) < 2 or not upper.has_upper_edge(candidate, last_common):
                continue
            displacement = float(np.mean([np.linalg.norm(np.asarray(a[j])-s['last_observed_upper'][j]) for j in last_common])/s['scale'])
            if displacement > 2.5:
                continue
            center = np.mean([a[j] for j in ('1', '2', '5') if j in a], axis=0)
            proposals.append((col, center.tolist(), own))
            d['reason'] = 'awaiting_confirmation'
        # A single unambiguous appearance proposal must persist in adjacent observations.
        if len(proposals) == 1:
            col, center, own = proposals[0]
            s['reid_pending'] = dict(center=center, time=now)
            if (pending and 0 < now-pending['time'] <= .2
                    and np.linalg.norm(np.asarray(center)-pending['center'])/s['scale'] <= .35):
                matrix[row, col] = .5*own/.25
                details[col]['reason'] = 'eligible_recovery'
        info.append(details)
    return matrix, info


def step(previous, frame, old, obs, features, banks, arm, dt):
    def callback(states, candidates, anchors, *_):
        local = upper.costs(states, candidates, anchors, frame, None, 'upper_motion') if arm == 'selective_recovery' else None
        return association(states, candidates, anchors, features, banks, obs['pts_s'],
                           arm in ('reid_recovery', 'selective_recovery'), local)
    states, info = upper.advance(previous, frame, old, obs['candidates'], None, arm, dt, callback)
    for row, s in enumerate(states):
        col = s['candidate_index']
        s['reacquired'] = False
        if col is not None:
            s.update(last_observed_s=obs['pts_s'], last_observed_upper=copy.deepcopy(s['observed_upper']))
            s.pop('reid_pending', None)
            if info[row][col]['reason'] == 'eligible_recovery':
                s['reacquired'] = True
                # Discard stale velocity after a gap; current points remain observed, not filled.
                s['kalman'] = dict(mean=[*np.mean(s['upper'], axis=0).tolist(), 0., 0.],
                                   covariance=np.diag([.05*s['scale']**2]*2+[.5*s['scale']**2]*2).tolist())
    return states, info


def preview(frame, record):
    sheet = Image.new('RGB', (500*len(ARMS), 880), 'white')
    draw = ImageDraw.Draw(sheet)
    for slot, arm in enumerate(ARMS):
        pic = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pic)
        for s in record['states'][arm]:
            for j, (x, y) in s.get('observed_upper', {}).items():
                color = '#00ffff' if s['target'] == 'A' else '#ff4040'
                d.ellipse((x-4, y-4, x+4, y+4), fill=color)
                d.text((x+5, y), s['target']+':'+j, fill='white', stroke_width=1, stroke_fill='black')
        pic.thumbnail((490, 720))
        sheet.paste(pic, (slot*500+(500-pic.width)//2, 65))
        draw.text((slot*500+8, 12), arm, fill='black')
        draw.text((slot*500+8, 32), f"frame {record['frame']} | UNVERIFIED, NOT GT", fill='black')
        for row, s in enumerate(record['states'][arm]):
            draw.text((slot*500+8, 800+row*24), f"{s['target']}: {s.get('decision', 'seed')} | recovery={s.get('reacquired', False)}", fill='black')
    return sheet


def replay(args):
    provenance = dict(source=verified(args.observations), features=verified(args.features),
                      control=verified(args.control), settings=SETTINGS,
                      code={n: digest(Path(__file__).with_name(n)) for n in CODE}, mode='replay')
    if read(args.features/'progress.json')['provenance']['source'] != provenance['source']:
        raise ValueError('Features refer to different observations')
    state = start(args.output, provenance)
    cv2.setNumThreads(1)
    if state['status'] == 'complete':
        print('Replay verified, no work')
        return
    for i in range(len(state['completed']), min(42, len(state['completed'])+args.batch_size)):
        obs = read(args.observations/f'frame_{i:03d}.json')
        f = read(args.features/f'frame_{i:03d}.json')
        if f['clip'] != obs['clip'] or f['frame'] != obs['frame'] or len(f['features']) != len(obs['candidates']):
            raise ValueError('Feature observation mismatch')
        frame = cv2.imread(str(args.observations/obs['image']))
        diagnostics = {}
        if obs['observation'] == 0:
            seed, _, _ = upper.initialize(frame, obs['seeds'])
            states = {'upper_motion': copy.deepcopy(seed)}
            for s in seed:
                s.update(last_observed_s=obs['pts_s'], last_observed_upper=copy.deepcopy(s['observed_upper']), reacquired=False)
            states.update({arm: copy.deepcopy(seed) for arm in ARMS[1:]})
        else:
            prev = read(args.observations/f'frame_{i-1:03d}.json')
            last = read(args.output/f'frame_{i-1:03d}.json')
            if obs['clip'] != prev['clip'] or obs['frame'] != prev['frame']+3:
                raise ValueError('Broken frame order')
            previous = cv2.imread(str(args.observations/prev['image']))
            dt = obs['pts_s']-prev['pts_s']
            banks = [s['embedding'] for s in read(args.features/f"frame_{obs['clip']*21:03d}.json")['seeds']]
            states = {}
            states['upper_motion'], diagnostics['upper_motion'] = upper.advance(previous, frame, last['states']['upper_motion'], obs['candidates'], None, 'upper_motion', dt)
            for arm in ARMS[1:]:
                states[arm], diagnostics[arm] = step(previous, frame, last['states'][arm], obs, f['features'], banks, arm, dt)
        control = read(args.control/f'frame_{i:03d}.json')
        if states['upper_motion'] != control['states']['upper_motion']:
            raise ValueError('Control state differs')
        if obs['observation'] and diagnostics['upper_motion'] != control['diagnostics']['upper_motion']:
            raise ValueError('Control diagnostics differ')
        record = dict(clip=obs['clip'], frame=obs['frame'], pts_s=obs['pts_s'], states=states,
                      diagnostics=diagnostics, control_exact=True, identity_verified=False, accuracy=None)
        name = f'frame_{i:03d}.jpg'
        preview(frame, record).save(args.output/name, quality=92)
        temporal.save_case(args.output, state, i, record, [name])
        print(f'ReID replay {i+1}/42; control exact', flush=True)
    if len(state['completed']) == 42:
        clips = []
        for clip in range(2):
            rows = [read(args.output/f'frame_{clip*21+k:03d}.json') for k in range(1, 21)]
            counts = {arm: {t: dict(candidates=sum(r['states'][arm][j]['candidate_index'] is not None for r in rows),
                                   recoveries=sum(r['states'][arm][j].get('reacquired', False) for r in rows),
                                   final=rows[-1]['states'][arm][j]['decision']) for j, t in enumerate('AB')} for arm in ARMS}
            clips.append(dict(clip=clip, arms=counts))
        temporal.finish(args.output, state, dict(clips=clips, accuracy=None, automatic_deployment=False,
                                                note='Candidate counts, not accuracy; assisted seeds, frozen banks.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['extract', 'replay'])
    parser.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--features', type=Path)
    parser.add_argument('--control', type=Path)
    parser.add_argument('--batch-size', type=int, default=14)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 42 or (args.mode == 'replay' and (not args.features or not args.control)):
        parser.error('Batch 1..42 and replay features/control required')
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output/'.running.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode('ascii'))
        os.close(fd)
        (extract if args.mode == 'extract' else replay)(args)
    finally:
        lock.unlink()
