"""Verify frozen inputs, inverse geometry, whole-chain consensus and replay parity."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import masked_pose_rotation as rotation
import tracked_pose_refine as refine
from recovery_probe import atomic_json, digest, read


def audit(args):
    left = refine.verify(args.run,12)
    right = refine.verify(args.direct,12)
    if left != right or read(args.run/'progress.json') != read(args.direct/'progress.json'):
        raise ValueError('Split/direct rotation packet differs')
    args.output.mkdir(parents=True,exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError('New audit output required')
    common = args.run.parent
    baseline = common/'tracked_pose_refine_v1'
    observations = common/'torso_temporal_observations_v1'
    tracks = common/'learned_identity_selective_v1'
    totals = Counter()
    spread_rows = []
    for i,index in enumerate(refine.PLAN):
        record = read(args.run/f'frame_{i:03d}.json')
        obs = read(observations/f'frame_{index:03d}.json')
        states = read(tracks/f'frame_{index:03d}.json')['states']['selective_recovery']
        old = read(baseline/'pose'/f'frame_{i:03d}.json')
        rgb = np.asarray(Image.open(observations/obs['image']).convert('RGB'))
        h,w = rgb.shape[:2]
        masks = np.stack([np.asarray(Image.open(baseline/'sam'/f'mask_{i:03d}_{r}.png'))//255 for r in range(2)])
        for row in range(2):
            variants = [record['rotations'][k][row] for k in range(4)]
            expected = rotation.leg_consensus(variants,states[row]['scale'])
            if expected != record['consensus'][row]:
                raise ValueError('Consensus differs')
            active = old['conditions']['mask_conditioned'][row]['status']=='predicted_unverified'
            totals['active_targets' if active else 'missing_targets'] += 1
            for side,result in expected.items():
                totals[result['status']] += 1
                if active:
                    totals['active_'+result['reason']] += 1
                if result['measurement_eligible'] or result['owner_verified']:
                    raise ValueError('Consensus incorrectly approved')
                if result['xy'] is not None:
                    source = variants[result['source_rotation']//90]
                    if result['xy'] != [source['xy'][j] for j in rotation.LEGS[side]]:
                        raise ValueError('Consensus mixed or averaged joints')
            for k,p in enumerate(variants):
                if not active:
                    if p['status']=='predicted_unverified' or 'xy' in p:
                        raise ValueError('Missing target fabricated')
                    continue
                if p['identity_verified'] or p['measurement_eligible']:
                    raise ValueError('Prediction incorrectly approved')
                box = old['conditions']['mask_conditioned'][row]['box']
                if p['rotated_box'] != rotation.rotate_box(box,k,w,h):
                    raise ValueError('Rotated box changed')
                restored = rotation.restore_points(np.asarray(p['raw_rotated_xy']),k,w,h)
                if not np.array_equal(restored,np.asarray(p['xy'])):
                    raise ValueError('Inverse geometry differs')
                calc = refine.diagnostics(restored,{f:np.asarray(v) for f,v in p['fields'].items()},states[row],states[1-row],masks,row)
                if calc != p['diagnostics']:
                    raise ValueError('Diagnostics differ')
                if k==0:
                    original = old['conditions']['mask_conditioned'][row]
                    if any(p[key]!=original[key] for key in ('xy','fields','diagnostics')):
                        raise ValueError('Baseline changed')
                    current_input = np.asarray(Image.open(args.run/f'input_{i:03d}_0_{row}.png'))
                    original_input = np.asarray(Image.open(baseline/'pose'/f'input_{i:03d}_mask_conditioned_{row}.png'))
                    if not np.array_equal(current_input,original_input):
                        raise ValueError('Baseline input differs')
                totals['checked_poses'] += 1
            if active:
                xy = np.asarray([p['xy'] for p in variants])[:,11:17]
                distances = np.concatenate([np.linalg.norm(xy[a]-xy[b],axis=1) for a,b in combinations(range(4),2)])
                spread_rows.append(dict(index=index,video=obs['video'],frame=obs['frame'],target='AB'[row],
                                        median_px=float(np.median(distances)),max_px=float(distances.max()),
                                        max_scale=float(distances.max()/states[row]['scale']),not_GT_error=True))
        # Show what is actually retained, rather than a completed skeleton.
        canvas = rgb.copy()
        colors = [(0,210,240),(245,60,60)]
        for row,legs in enumerate(record['consensus']):
            for side,result in legs.items():
                if result['xy'] is not None:
                    xy = np.asarray(result['xy']).round().astype(int)
                    cv2.polylines(canvas,[xy],False,colors[row],3)
                    for p in xy:
                        cv2.circle(canvas,tuple(p),6,colors[row],-1)
        x0,y0,x1,y1 = old['pair_box']
        pic = Image.fromarray(canvas[y0:y1,x0:x1])
        pic.thumbnail((780,620))
        sheet = Image.new('RGB',(800,780),'white')
        sheet.paste(pic,((800-pic.width)//2,90))
        d = ImageDraw.Draw(sheet)
        d.text((10,10),f"{obs['video']} frame {obs['frame']} | agreement candidates, NOT verified",fill='black')
        for row,legs in enumerate(record['consensus']):
            value = ' / '.join(side+': '+('candidate' if r['xy'] is not None else 'withheld') for side,r in legs.items())
            d.text((10,35+row*20),'AB'[row]+' '+value,fill='black')
        d.text((10,742),'No line means no supported agreement candidate, not absence of the athlete.',fill='black')
        sheet.save(args.output/f'agreement_{i:03d}.png')
    for page in range(3):
        sheet = Image.new('RGB',(1600,1100),'white')
        for slot in range(4):
            with Image.open(args.run/f'frame_{page*4+slot:03d}.jpg') as p:
                p.thumbnail((795,540))
                sheet.paste(p,((slot%2)*800,(slot//2)*550))
        sheet.save(args.output/f'sheet_{page}.jpg',quality=95)
    result = dict(counts=dict(totals),spread=spread_rows,split_direct_equal=True,
                  zero_control_exact=True,run_sha=left,accuracy=None,measurement_eligible=False,
                  files={p.name:digest(p) for p in args.output.iterdir() if p.is_file()})
    atomic_json(args.output/'audit.json',result)
    print(dict(totals))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','direct','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    audit(parser.parse_args())
