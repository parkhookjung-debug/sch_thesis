"""Fixed-mask PMPose rotation ablation with conservative whole-leg agreement."""
import argparse
import importlib.metadata
from itertools import combinations
import os
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

import tracked_pose_refine as refine
import torso_temporal as temporal
from wholebody_rotation_probe import rotate_box, restore_points
from recovery_probe import atomic_json, digest, read

CODE = tuple(dict.fromkeys(('masked_pose_rotation.py','wholebody_rotation_probe.py',*refine.CODE)))
SETTINGS = dict(rotations_ccw=[0,90,180,270], masks_and_boxes_frozen=True,
                minimum_leg_agreement=3, maximum_joint_distance_scale=.2,
                selection='unique_largest_clique_then_observed_medoid',
                anatomical_left_right_swap=False, coordinates_averaged=False,
                identity_verified=False, measurement_eligible=False)
LEGS = {'left':(11,13,15),'right':(12,14,16)}


def leg_consensus(variants, scale):
    if len(variants) != 4 or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Four rotations and positive scale required')
    result = {}
    for side, ids in LEGS.items():
        eligible = []
        for k,p in enumerate(variants):
            if p['status'] != 'predicted_unverified':
                continue
            if all(not p['diagnostics']['lower'][str(j)]['review_reasons'] for j in ids):
                eligible.append(k)
        record = dict(status='withheld', reason='insufficient_eligible_rotations', eligible_rotations=eligible,
                      support=[], xy=None, source_rotation=None, measurement_eligible=False, owner_verified=False)
        if len(eligible) < 3:
            result[side] = record
            continue
        points = {k:np.asarray(variants[k]['xy'],float)[list(ids)] for k in eligible}
        if any(p.shape != (3,2) or not np.isfinite(p).all() for p in points.values()):
            raise ValueError('Invalid leg candidates')
        distances = {(a,b):float(np.linalg.norm(points[a]-points[b],axis=1).max()/scale) for a,b in combinations(eligible,2)}
        cliques = []
        for size in range(len(eligible),2,-1):
            cliques = [group for group in combinations(eligible,size) if all(distances[(a,b)] <= .2 for a,b in combinations(group,2))]
            if cliques:
                break
        if len(cliques) != 1:
            record['reason'] = 'inconsistent_rotations' if not cliques else 'multiple_incompatible_consensus_groups'
        else:
            support = cliques[0]
            costs = {k:sum(float(np.linalg.norm(points[k]-points[j],axis=1).sum()) for j in support) for k in support}
            medoid = min(support,key=lambda k:(costs[k],k))
            record.update(status='unverified_agreement_candidate',reason='three_or_more_rotations_agree',
                          support=list(support),xy=points[medoid].tolist(),source_rotation=medoid*90,
                          joint_ids=list(ids),max_distance_scale=max(distances[(a,b)] for a,b in combinations(support,2)))
        result[side] = record
    return result


def start(output, provenance):
    if (output/'progress.json').exists():
        state = read(output/'progress.json')
        if state['provenance'] != provenance:
            raise ValueError('Changed source/settings/code; new output required')
        temporal.validate_progress(output,state,expected=12)
        return state
    if any(p.name != '.running.lock' for p in output.iterdir()):
        raise ValueError('Nonempty output')
    state = dict(provenance=provenance,status='in_progress',completed=[],files={})
    for n in CODE:
        shutil.copyfile(Path(__file__).with_name(n),output/n)
        state['files'][n] = digest(output/n)
    atomic_json(output/'progress.json',state)
    return state


def picture(rgb, record, baseline, obs):
    sheet = Image.new('RGB',(1600,1050),'white')
    d = ImageDraw.Draw(sheet)
    x0,y0,x1,y1 = baseline['pair_box']
    colors = [(0,210,240),(245,60,60)]
    for k in range(4):
        for row in range(2):
            p = record['rotations'][k][row]
            canvas = rgb.copy()
            if p['status'] == 'predicted_unverified':
                xy = np.asarray(p['xy'])
                valid = (xy[:,0]>=0)&(xy[:,0]<rgb.shape[1])&(xy[:,1]>=0)&(xy[:,1]<rgb.shape[0])
                for a,b in refine.EDGES:
                    if valid[a] and valid[b]:
                        cv2.line(canvas,tuple(xy[a].round().astype(int)),tuple(xy[b].round().astype(int)),colors[row],2)
                for j in range(5,17):
                    if valid[j]:
                        pos = tuple(xy[j].round().astype(int))
                        cv2.circle(canvas,pos,5,colors[row],-1)
                        cv2.putText(canvas,str(j),pos,cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
            image = Image.fromarray(canvas[y0:y1,x0:x1])
            image.thumbnail((390,380))
            left,top = k*400,50+row*500
            sheet.paste(image,(left+(400-image.width)//2,top+55))
            d.text((left+8,top),f"{'AB'[row]} | CCW {k*90} | restored to original",fill='black')
            status = ','.join(p['diagnostics']['upper_review_reasons']) if p['status']=='predicted_unverified' else p['status']
            d.text((left+8,top+20),status[:52] or 'Upper proxy consistent; not verified',fill='black')
            if p['status']=='predicted_unverified':
                mean = np.mean(p['fields']['keypoints_oks'][11:17])
                d.text((left+8,top+442),f'Model lower expected OKS: {mean:.3f} (not measured)',fill='black')
    d.text((8,8),f"{obs['video']} frame {obs['frame']} | same masks and boxes, different orientation | NOT GT",fill='black')
    return sheet


def run(args):
    common = args.root/'data/derived/two_athlete'
    baseline = common/'tracked_pose_refine_v1'
    observations = common/'torso_temporal_observations_v1'
    tracks = common/'learned_identity_selective_v1'
    vendor = common/'vendor/BBoxMaskPose'
    model_path = common/'models/PMPose-s-1.0.0.pth'
    git = lambda *p:subprocess.check_output(['git','-C',str(vendor),*p],text=True).strip()
    if git('rev-parse','HEAD') != refine.COMMIT or git('status','--porcelain','--untracked-files=no') or digest(model_path)!=refine.POSE_HASH:
        raise ValueError('Changed model/vendor')
    provenance = dict(baseline=refine.verify(baseline/'pose',12),sam=refine.verify(baseline/'sam',12),
                      observations=refine.verify(observations,42),tracks=refine.verify(tracks,42),
                      model=refine.POSE_HASH,vendor=refine.COMMIT,settings=SETTINGS,plan=refine.PLAN,
                      code={n:digest(Path(__file__).with_name(n)) for n in CODE},
                      packages={n:importlib.metadata.version(n) for n in ('torch','numpy','opencv-python','Pillow')})
    base_prov = read(baseline/'pose'/'progress.json')['provenance']
    if base_prov['source'] != provenance['observations'] or base_prov['track'] != provenance['tracks'] or base_prov['sam'] != provenance['sam']:
        raise ValueError('Baseline contracts differ')
    cp = start(args.output,provenance)
    if cp['status']=='complete':
        print('Complete rotation packet verified without inference')
        return
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(4)
    sys.path.insert(0,str(vendor))
    from mmpose.apis import inference_topdown
    model = refine.load_pmpose(vendor,model_path)
    captured = []
    hook = model.data_preprocessor.register_forward_hook(lambda m,i,o:captured.append(o['inputs'].detach().cpu().numpy().copy()))
    try:
        for i in range(len(cp['completed']),min(12,len(cp['completed'])+args.batch_size)):
            index = refine.PLAN[i]
            obs = read(observations/f'frame_{index:03d}.json')
            track = read(tracks/f'frame_{index:03d}.json')['states']['selective_recovery']
            old = read(baseline/'pose'/f'frame_{i:03d}.json')
            bgr = cv2.imread(str(observations/obs['image']))
            h,w = bgr.shape[:2]
            masks = np.stack([np.asarray(Image.open(baseline/'sam'/f'mask_{i:03d}_{r}.png'))//255 for r in range(2)]).astype(np.uint8)
            rows = [r for r,p in enumerate(old['conditions']['mask_conditioned']) if p['status']=='predicted_unverified']
            rotations,names = [],[]
            input_sheet = Image.new('RGB',(800,600),'white')
            for k in range(4):
                results = [dict(status=p['status'],identity_verified=False,measurement_eligible=False) for p in old['conditions']['mask_conditioned']]
                if rows:
                    boxes = np.asarray([rotate_box(old['conditions']['mask_conditioned'][r]['box'],k,w,h) for r in rows],np.float32)
                    rotated_masks = np.ascontiguousarray(np.rot90(masks[rows],k,axes=(1,2)))
                    rotated_image = np.ascontiguousarray(np.rot90(bgr,k))
                    captured.clear()
                    predictions = inference_topdown(model,rotated_image,bboxes=boxes,masks=rotated_masks)
                    if len(predictions)!=len(rows) or len(captured)!=1 or captured[0].shape!=(len(rows),3,256,192):
                        raise ValueError('Invalid model input/output shape')
                    inputs = np.clip(captured[0].transpose(0,2,3,1)*[58.395,57.12,57.375]+[123.675,116.28,103.53],0,255).round().astype(np.uint8)
                    for local,row in enumerate(rows):
                        raw = np.asarray(predictions[local].pred_instances.keypoints[0])
                        fields = {f:np.asarray(getattr(predictions[local].pred_instances,f))[0] for f in refine.FIELDS}
                        if raw.shape!=(23,2) or not np.isfinite(raw).all() or any(v.shape!=(23,) or not np.isfinite(v).all() or (v<0).any() or (v>1).any() for v in fields.values()):
                            raise ValueError('Invalid predicted values')
                        xy = restore_points(raw,k,w,h)
                        pred = dict(status='predicted_unverified',xy=xy.tolist(),raw_rotated_xy=raw.tolist(),
                                    fields={f:v.tolist() for f,v in fields.items()},rotated_box=boxes[local].tolist(),
                                    diagnostics=refine.diagnostics(xy,fields,track[row],track[1-row],masks,row),
                                    identity_verified=False,measurement_eligible=False)
                        if k==0:
                            control = old['conditions']['mask_conditioned'][row]
                            if any(pred[key]!=control[key] for key in ('xy','fields','diagnostics')):
                                raise ValueError('Zero-degree control changed')
                            old_input = np.asarray(Image.open(baseline/'pose'/f'input_{i:03d}_mask_conditioned_{row}.png'))
                            if not np.array_equal(inputs[local],old_input):
                                raise ValueError('Zero-degree input changed')
                        results[row] = pred
                        name = f'input_{i:03d}_{k}_{row}.png'
                        Image.fromarray(inputs[local]).save(args.output/name)
                        names.append(name)
                        input_sheet.paste(Image.fromarray(inputs[local]),(k*200,row*290+30))
                        ImageDraw.Draw(input_sheet).text((k*200,row*290+8),f"{'AB'[row]} CCW{k*90}",fill='black')
                rotations.append(results)
            consensus = [leg_consensus([rotations[k][r] for k in range(4)],track[r]['scale']) for r in range(2)]
            record = dict(index=index,frame=obs['frame'],clip=obs['clip'],pts_s=obs['pts_s'],rotations=rotations,consensus=consensus,
                          zero_control_exact=True,identity_verified=False,measurement_eligible=False,accuracy=None)
            for name,pic in ((f'frame_{i:03d}.jpg',picture(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),record,old,obs)),(f'inputs_{i:03d}.png',input_sheet)):
                pic.save(args.output/name)
                names.append(name)
            temporal.save_case(args.output,cp,i,record,names)
            print(f'Rotation {i+1}/12: frame {obs["frame"]}, zero-degree exact',flush=True)
    finally:
        hook.remove()
    if len(cp['completed'])==12:
        records = [read(args.output/f'frame_{i:03d}.json') for i in range(12)]
        summary = dict(frames=12,zero_control_exact=True,poses=sum(p['status']=='predicted_unverified' for r in records for pair in r['rotations'] for p in pair),
                       per_rotation=[dict(degrees=k*90,upper_no_flag=sum(p['status']=='predicted_unverified' and not p['diagnostics']['upper_review_reasons'] for r in records for p in r['rotations'][k]),
                       lower_no_flag=sum(not joint['review_reasons'] for r in records for p in r['rotations'][k] if p['status']=='predicted_unverified' for joint in p['diagnostics']['lower'].values())) for k in range(4)],
                       leg_agreement_candidates=[dict(index=r['index'],target='AB'[row],side=side,**c) for r in records for row,s in enumerate(r['consensus']) for side,c in s.items() if c['xy'] is not None],
                       accuracy=None,automatic_deployment=False,measurement_eligible=False)
        temporal.finish(args.output,cp,summary)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--batch-size',type=int,default=4)
    args = parser.parse_args()
    if not 1<=args.batch_size<=12:
        parser.error('batch-size must be 1..12')
    args.output.mkdir(parents=True,exist_ok=True)
    lock = args.output/'.running.lock'
    fd = os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode('ascii'))
        os.close(fd)
        run(args)
    finally:
        lock.unlink()
