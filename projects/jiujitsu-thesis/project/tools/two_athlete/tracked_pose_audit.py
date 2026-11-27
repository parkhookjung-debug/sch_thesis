"""Observed-prompt and paired-input audit; no prediction is approved as GT."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import tracked_pose_refine as refine
from recovery_probe import atomic_json, digest, read

PAF_EDGES = ((1,2),(2,3),(3,4),(1,5),(5,6),(6,7),(1,8),(8,9),(9,10),
             (1,11),(11,12),(12,13))


def compare_image(rgb, obs, track, pose):
    sheet = Image.new('RGB', (1200, 760), 'white')
    d = ImageDraw.Draw(sheet)
    colors = [(0, 200, 230), (245, 60, 60)]
    x0,y0,x1,y1 = pose['pair_box']
    for slot in range(2):
        canvas = rgb.copy()
        for row, state in enumerate(track['states']['selective_recovery']):
            if slot == 0:
                col = state['candidate_index']
                c = obs['seeds'][row] if obs['observation']==0 else (obs['candidates'][col] if col is not None else None)
                if c is None:
                    continue
                xy = c['xy_openpose18']
                edges = PAF_EDGES
            else:
                p = pose['conditions']['mask_conditioned'][row]
                if p['status'] != 'predicted_unverified':
                    continue
                xy, edges = p['xy'], refine.EDGES
            h,w = rgb.shape[:2]
            valid = [point is not None and 0<=point[0]<w and 0<=point[1]<h for point in xy]
            for a,b in edges:
                if valid[a] and valid[b]:
                    cv2.line(canvas, tuple(np.rint(xy[a]).astype(int)), tuple(np.rint(xy[b]).astype(int)), colors[row], 3)
            for j,p in enumerate(xy):
                if valid[j] and (slot==0 or j<17):
                    pos = tuple(np.rint(p).astype(int))
                    cv2.circle(canvas,pos,5,colors[row],-1)
                    cv2.putText(canvas,'AB'[row]+str(j),pos,cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
        pic = Image.fromarray(canvas[y0:y1,x0:x1])
        pic.thumbnail((590,600))
        sheet.paste(pic,(slot*600+(600-pic.width)//2,90))
        d.text((slot*600+12,15), 'PAF track: raw candidate group' if slot==0 else 'Upper track + SAM region + PMPose: raw candidates',fill='black')
        d.text((slot*600+12,38),'A cyan / B red | unverified anatomy and ownership',fill='black')
        d.text((slot*600+12,58),f"{obs['video']} frame {obs['frame']} / {obs['pts_s']:.3f}s",fill='black')
    d.text((12,710),'All in-image candidates shown, including possible errors. Different joint numbering across models.',fill='black')
    d.text((12,731),'No angle measurement, no injury score, no missing-ID interpolation.',fill='black')
    return sheet


def audit(args):
    args.output.mkdir(parents=True,exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError('New audit output required')
    for stage in ('sam','pose'):
        left = refine.verify(args.run/stage,12)
        right = refine.verify(args.direct/stage,12)
        if left != right or read(args.run/stage/'progress.json') != read(args.direct/stage/'progress.json'):
            raise ValueError('Split/direct outputs differ: '+stage)
    common = args.run.parent
    observations = common/'torso_temporal_observations_v1'
    tracks = common/'learned_identity_selective_v1'
    refine.verify(observations,42)
    refine.verify(tracks,42)
    stats = dict(frames=12, masks=0, poses=0, missing_target_slots=0,
                 paired_boxes_equal=0, changed_masked_inputs=0, split_direct_equal=True,
                 accuracy=None, measurement_eligible=False, developer_review_not_GT=True)
    entries = []
    for i,index in enumerate(refine.PLAN):
        obs = read(observations/f'frame_{index:03d}.json')
        track = read(tracks/f'frame_{index:03d}.json')
        sam = read(args.run/'sam'/f'frame_{i:03d}.json')
        pose = read(args.run/'pose'/f'frame_{i:03d}.json')
        rgb = np.asarray(Image.open(observations/obs['image']).convert('RGB'))
        states = track['states']['selective_recovery']
        masks = np.stack([np.asarray(Image.open(args.run/'sam'/f'mask_{i:03d}_{r}.png'))//255 for r in range(2)])
        expected = [refine.track_prompts(s,obs['candidates'],rgb.shape) for s in states]
        if sam['prompts'] != expected or pose['prompts'] != expected:
            raise ValueError('Prompts no longer match observations')
        for row in range(2):
            if not expected[row]['xy']:
                stats['missing_target_slots'] += 1
                if masks[row].any() or any(pose['conditions'][c][row]['status']=='predicted_unverified' for c in refine.CONDITIONS):
                    raise ValueError('Missing ID was inferred')
                continue
            stats['masks'] += 1
            for c in refine.CONDITIONS:
                p = pose['conditions'][c][row]
                if p['status'] != 'predicted_unverified':
                    continue
                stats['poses'] += 1
                if p['identity_verified'] or p['measurement_eligible']:
                    raise ValueError('Unverified output approved')
                calc = refine.diagnostics(np.asarray(p['xy']),{k:np.asarray(v) for k,v in p['fields'].items()},states[row],states[1-row],masks,row)
                if calc != p['diagnostics']:
                    raise ValueError('Diagnostics changed')
                if any(j['measurement_eligible'] or j['owner_verified'] for j in calc['lower'].values()):
                    raise ValueError('Lower approval detected')
            a,b = [pose['conditions'][c][row] for c in ('mask_box','mask_conditioned')]
            if a['status']=='predicted_unverified' and b['status']=='predicted_unverified':
                if a['box'] != b['box'] or a['box'] != list(map(float,sam['mask_boxes'][row])):
                    raise ValueError('Mask comparison has different crop boxes')
                stats['paired_boxes_equal'] += 1
                u = np.asarray(Image.open(args.run/'pose'/f'input_{i:03d}_mask_box_{row}.png'))
                v = np.asarray(Image.open(args.run/'pose'/f'input_{i:03d}_mask_conditioned_{row}.png'))
                if u.shape != (256,192,3) or v.shape != u.shape or np.array_equal(u,v):
                    raise ValueError('Masked input missing or unchanged')
                stats['changed_masked_inputs'] += 1
        compare_image(rgb,obs,track,pose).save(args.output/f'compare_{i:03d}.png')
        entries.append(dict(index=index,video=obs['video'],frame=obs['frame'],pts_s=obs['pts_s'],
                            prompts=expected,pair_iou=sam['mask_diagnostics']['pair_mask_iou']))
    for kind in ('sam','pose'):
        for page in range(3):
            sheet = Image.new('RGB',(1600,1000),'white')
            for slot in range(4):
                with Image.open(args.run/kind/f'frame_{page*4+slot:03d}.jpg') as pic:
                    pic.thumbnail((790,490))
                    sheet.paste(pic,((slot%2)*800,(slot//2)*500))
            sheet.save(args.output/f'{kind}_sheet_{page}.jpg',quality=94)
    stats['entries'] = entries
    stats['source_hashes'] = {stage:digest(args.run/stage/'progress.json') for stage in ('sam','pose')}
    stats['files'] = {p.name:digest(p) for p in args.output.iterdir() if p.is_file()}
    atomic_json(args.output/'audit.json',stats)
    print({k:v for k,v in stats.items() if k not in ('files','entries')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','direct','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    audit(parser.parse_args())
