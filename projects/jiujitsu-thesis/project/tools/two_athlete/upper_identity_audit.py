"""Read-only identity/lower-body separation checks and full visual review packet."""
import argparse
from collections import Counter
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw

import upper_identity as upper
import torso_temporal as temporal
from recovery_probe import atomic_json, digest, read

CODE = ('upper_identity_audit.py', *upper.CODE)


def verify_observation(record, obs, shape):
    anchors = upper.unique_anchors(obs['candidates'], shape)
    counts = Counter()
    for arm in upper.ARMS[1:]:
        selected = []
        for row, state in enumerate(record['states'][arm]):
            if state['identity_verified'] or state['measurement_eligible']:
                raise ValueError('Identity or measurement promoted')
            col = state['candidate_index']
            if col is None:
                if not state['seed_only'] and (state['observed_upper'] or state['lower_body_candidates'] or state['supported_legs']):
                    raise ValueError('Memory rendered as current observation')
                continue
            selected.append(col)
            candidate = obs['candidates'][col]
            if state['observed_upper'] != anchors[col]:
                raise ValueError('Upper points not original unshared observations')
            d = record['diagnostics'][arm][row][col]
            if d['reason'] != 'eligible_candidate' or not upper.has_upper_edge(candidate, d['common']):
                raise ValueError('Accepted identity without an upper connection')
            expected, status = upper.lower_candidates(candidate)
            if state['lower_body_candidates'] != expected or state['lower_body_status'] != status:
                raise ValueError('Lower chain gate bypassed')
            if state['supported_legs'] != list(expected):
                raise ValueError('Lower support mismatch')
            counts[arm+':accepted'] += 1
            counts[arm+':missing_hip'] += any(candidate['xy_openpose18'][j] is None for j in (8, 11))
            counts[arm+':partial_shoulder'] += not {'1', '2', '5'} <= set(state['observed_upper'])
            counts[arm+':shared_group_lower_withheld'] += candidate['shared_keypoint']
            counts[arm+':no_lower_candidate'] += not expected
        if len(selected) != len(set(selected)):
            raise ValueError('Duplicate athlete candidate')
    return counts


def focus(frame, obs, record, seeds):
    coords = [p for s in seeds for p in s['xy_openpose18'] if p is not None]
    for arm in upper.ARMS:
        for state in record['states'][arm]:
            if state['candidate_index'] is not None:
                coords.extend(p for p in obs['candidates'][state['candidate_index']]['xy_openpose18'] if p is not None)
    coords = np.asarray(coords)
    lo = np.maximum(0, np.floor(coords.min(axis=0)-70).astype(int))
    hi = np.minimum([frame.shape[1], frame.shape[0]], np.ceil(coords.max(axis=0)+70).astype(int))
    sheet = Image.new('RGB', (1500, 700), 'white')
    d = ImageDraw.Draw(sheet)
    d.text((8, 8), f"{obs['video']} frame {obs['frame']} | model observations only; not verified identity", fill='black')
    for slot, arm in enumerate(upper.ARMS):
        pic = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        p = ImageDraw.Draw(pic)
        for s in record['states'][arm]:
            if s['seed_only'] or s.get('decision') == 'unverified_candidate':
                points = s.get('observed_upper', {str(j): s['upper'][k] for k, j in enumerate((1, 2, 5))})
                color = '#00ffff' if s['target'] == 'A' else '#ff3030'
                for j, (x, y) in points.items():
                    p.ellipse((x-3, y-3, x+3, y+3), fill=color)
                    p.text((x+4, y), s['target']+':'+j, fill='white', stroke_width=1, stroke_fill='black')
                for j in ('2', '5'):
                    if '1' in points and j in points:
                        p.line([tuple(points['1']), tuple(points[j])], fill=color, width=3)
        pic = pic.crop((*lo, *hi))
        pic.thumbnail((490, 560))
        sheet.paste(pic, (slot*500+(500-pic.width)//2, 50))
        d.text((slot*500+8, 29), arm, fill='black')
        for row, s in enumerate(record['states'][arm]):
            d.text((slot*500+8, 630+row*22), s['target']+': '+s.get('decision', 'seed'), fill='black')
    return sheet


def seed_preview(frame, folder, clip):
    sheet = Image.new('RGB', (1200, 650), 'white')
    d = ImageDraw.Draw(sheet)
    for row in range(2):
        for col, j in enumerate(upper.IDS):
            path = folder/f'seed_{clip}_{row}_{j}.png'
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else np.zeros(frame.shape[:2], np.uint8)
            yy, xx = np.where(mask > 0)
            d.text((col*300+8, row*320+8), f"{'AB'[row]} anchor {j}, pixels={len(xx)}", fill='black')
            if not len(xx):
                continue
            masked = np.where((mask > 0)[:, :, None], frame, (frame*.15).astype(np.uint8))
            crop = masked[max(0, yy.min()-4):yy.max()+5, max(0, xx.min()-4):xx.max()+5]
            pic = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            factor = min(270/pic.width, 260/pic.height)
            pic = pic.resize((max(1, round(pic.width*factor)), max(1, round(pic.height*factor))))
            sheet.paste(pic, (col*300+(300-pic.width)//2, row*320+36))
    return sheet


def run(args):
    base, output = args.root.resolve()/'data/derived/two_athlete', args.output.resolve()
    names = ('torso_temporal_observations_v1', 'torso_temporal_recovery_v1', 'upper_identity_v1', 'upper_identity_direct_v1')
    folders = [base/n for n in names]
    for folder in folders:
        s = read(folder/'progress.json')
        temporal.validate_progress(folder, s)
        if s['status'] != 'complete':
            raise ValueError('Incomplete input packet')
    source = {p.name: digest(p/'progress.json') for p in folders}
    code = {n: digest(Path(__file__).with_name(n)) for n in CODE}
    done = output/'audit.json'
    if done.exists():
        audit = read(done)
        if audit['sources'] != source or audit['code_hashes'] != code:
            raise ValueError('Audit provenance changed')
        for n, sha in {**audit['files'], **code}.items():
            if digest(output/n) != sha:
                raise ValueError('Audit file changed')
        print('Upper identity audit verified offline.')
        return
    if any(output.iterdir()):
        raise ValueError('Nonempty audit output')
    packet, control, replay, direct = folders
    if read(replay/'progress.json') != read(direct/'progress.json'):
        raise ValueError('Split/direct artifacts differ')
    counts, reasons, files, timeline = Counter(), Counter(), {}, []
    for i in range(42):
        obs = read(packet/f'frame_{i:03d}.json')
        r = read(replay/f'frame_{i:03d}.json')
        baseline = read(control/f'frame_{i:03d}.json')
        if r['states']['full_control'] != baseline['states']['motion_appearance']:
            raise ValueError('Control state differs')
        frame = cv2.imread(str(packet/obs['image']))
        counts.update(verify_observation(r, obs, frame.shape))
        seed = read(packet/f'frame_{i//21*21:03d}.json')
        for arm in upper.ARMS:
            for row in r['diagnostics'].get(arm, []):
                reasons.update(arm+':'+d['reason'] for d in row)
        current = {a: [s['candidate_index'] for s in r['states'][a]] for a in upper.ARMS}
        timeline.append(dict(index=i, video=obs['video'], frame=obs['frame'], assignments=current))
        name = f'focus_{i:03d}.jpg'
        focus(frame, obs, r, seed['seeds']).save(output/name, quality=95)
        files[name] = digest(output/name)
        if obs['observation'] == 0:
            name = f"seed_patches_{obs['clip']}.jpg"
            seed_preview(frame, replay, obs['clip']).save(output/name, quality=95)
            files[name] = digest(output/name)
    for page in range(7):
        sheet = Image.new('RGB', (1500, 1050), 'white')
        for k in range(6):
            pic = Image.open(output/f'focus_{page*6+k:03d}.jpg').resize((750, 350))
            sheet.paste(pic, ((k % 2)*750, (k//2)*350))
        name = f'review_{page:02d}.jpg'
        sheet.save(output/name, quality=95)
        files[name] = digest(output/name)
    for name in CODE:
        shutil.copyfile(Path(__file__).with_name(name), output/name)
    audit = dict(sources=source, code_hashes=code, files=files, split_direct_all_artifacts_exact=True,
                 control_exact_observations=42, lower_gate_bypasses=0, predicted_points_promoted=0,
                 candidate_counts=dict(counts), candidate_gate_reasons=dict(reasons), timeline=timeline,
                 accuracy=None, expert_review=False)
    atomic_json(done, audit)
    print('42 controls and all split/direct artifacts exact; observation and lower gates passed.')
    print(dict(counts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, default=Path('data/derived/two_athlete/upper_identity_audit_v1'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)
