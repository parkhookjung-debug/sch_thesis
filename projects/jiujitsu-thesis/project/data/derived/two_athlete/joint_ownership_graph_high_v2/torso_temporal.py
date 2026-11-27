"""Causal torso association ablation on cached whole-body PAF observations."""
import argparse
import copy
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

from recovery_probe import atomic_json, digest, read, read_frame
from temporal_flow_probe import propagate, CONFIG as FLOW_CONFIG
from torso_paf_probe import (COMMIT, MODEL_SHA, EDGES, PAF_IDS, chain_audit,
                             shared_candidate_ids, to_image, verify as verify_paf)

PLAN = [dict(video='msa-iDEgKUs', start=51, seed_case=1, full_case=0),
        dict(video='goucySLD3Os', start=42, seed_case=6, full_case=6)]
SETTINGS = dict(observations_per_clip=21, interval_frames=3, height=368,
                min_mask_pixels=48, min_flow_points=6, max_corners=40,
                appearance_limit=.55, appearance_margin=.08,
                motion_limit=.8, assignment_margin=.15, max_missed=3,
                torso_depth=.45, descriptor_bins=[12, 4, 4], descriptor_update=False)
CODE = ('torso_temporal.py', 'torso_paf_probe.py', 'temporal_flow_probe.py', 'recovery_probe.py')
ARMS = ('motion', 'motion_appearance')
KALMAN_SETTINGS = dict(initial_position_variance=.05, initial_velocity_variance=.5,
                       measurement_variance=.03, acceleration_variance=.25)


def validate_progress(output, state, expected=42):
    if state['completed'] != list(range(len(state['completed']))) or len(state['completed']) > expected:
        raise ValueError('Progress is not a contiguous prefix')
    if state['status'] == 'complete' and len(state['completed']) != expected:
        raise ValueError('Premature completion')
    for name, sha in state['files'].items():
        if Path(name).name != name or digest(output/name) != sha:
            raise ValueError('Changed output artifact: '+name)


def start_packet(output, provenance):
    cp = output/'progress.json'
    if cp.exists():
        state = read(cp)
        if state['provenance'] != provenance:
            raise ValueError('Changed inputs/code/settings; use new output')
        validate_progress(output, state)
        return state
    if any(p.name != '.running.lock' for p in output.iterdir()):
        raise ValueError('Nonempty output')
    state = dict(provenance=provenance, status='in_progress', completed=[], files={})
    for name in CODE:
        shutil.copyfile(Path(__file__).with_name(name), output/name)
        state['files'][name] = digest(output/name)
    atomic_json(cp, state)
    return state


def save_case(output, state, i, record, names):
    name = f'frame_{i:03d}.json'
    atomic_json(output/name, record)
    for n in [name, *names]:
        state['files'][n] = digest(output/n)
    state['completed'].append(i)
    atomic_json(output/'progress.json', state)


def finish(output, state, summary):
    atomic_json(output/'summary.json', summary)
    state['files']['summary.json'] = digest(output/'summary.json')
    state['status'] = 'complete'
    atomic_json(output/'progress.json', state)


def code_hashes():
    return {name: digest(Path(__file__).with_name(name)) for name in CODE}


def extract(args):
    root, output = args.root.resolve(), args.output.resolve()
    common = root/'data/derived/two_athlete'
    old = common/'torso_paf_v1'
    old_state = read(old/'progress.json')
    verify_paf(old, old_state)
    if old_state['status'] != 'complete':
        raise ValueError('Completed seed packet required')
    vendor = common/'vendor/lightweight-openpose'
    git = lambda *x: subprocess.check_output(['git', '-C', str(vendor), *x], text=True).strip()
    if git('rev-parse', 'HEAD') != COMMIT or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Changed vendor')
    for name, sha in old_state['provenance']['vendor_python_hashes'].items():
        if digest(vendor/name) != sha:
            raise ValueError('Vendor file changed')
    model_path = common/'models/lightweight_openpose_370000.pth'
    if digest(model_path) != MODEL_SHA:
        raise ValueError('Model changed')
    receipts = [read(root/'data/derived/video_batch_v1'/p['video']/'receipt.json') for p in PLAN]
    for r in receipts:
        if digest(Path(r['source_path'])) != r['source_sha256']:
            raise ValueError('Changed source video')
    provenance = dict(plan=PLAN, settings=SETTINGS, code_hashes=code_hashes(),
                      source_sha256=[r['source_sha256'] for r in receipts],
                      source_packet_sha256=digest(old/'progress.json'),
                      model_sha256=MODEL_SHA, vendor_commit=COMMIT,
                      packages={n: importlib.metadata.version(n) for n in ('torch','numpy','opencv-python')},
                      seed_selection='previous nonblind cases with two upper matches; assisted, not GT')
    state = start_packet(output, provenance)
    if state['status'] == 'complete':
        print('Observation packet verified without decoding or inference.')
        return
    import torch
    sys.path.insert(0, str(vendor))
    from models.with_mobilenet import PoseEstimationWithMobileNet
    from modules.keypoints import extract_keypoints, group_keypoints
    from demo import infer_fast
    torch.set_num_threads(4)
    model = None
    caps = {}
    try:
        for i in range(len(state['completed']), min(42, len(state['completed'])+args.batch_size)):
            clip, offset = divmod(i, 21)
            plan, receipt = PLAN[clip], receipts[clip]
            frame_index = plan['start']+offset*3
            if clip not in caps:
                caps[clip] = cv2.VideoCapture(receipt['source_path'])
            frame = read_frame(caps[clip], frame_index)
            image_name, raw_name = f'frame_{i:03d}.png', f'raw_{i:03d}.npz'
            if not cv2.imwrite(str(output/image_name), frame):
                raise ValueError('Frame write failed')
            if offset == 0:
                expected = next(r for r in receipt['samples'] if r['source_frame_index'] == frame_index)
                # Pixel equality permits encoder metadata differences while checking decode identity.
                baseline_img = cv2.imread(str(root/'data/derived/video_batch_v1'/plan['video']/expected['file']))
                if not np.array_equal(frame, baseline_img):
                    raise ValueError('Initial source pixels differ')
                initial = read(old/f"case_{plan['full_case']:02d}.json")
                candidates = initial['candidates']
                shutil.copyfile(old/f"case_{plan['full_case']:02d}.npz", output/raw_name)
                seed = read(old/f"case_{plan['seed_case']:02d}.json")
                seeds = []
                for a in seed['upper_body_associations']:
                    if a['candidate_index'] is None:
                        raise ValueError('Two initial candidate anchors required')
                    seeds.append(seed['candidates'][a['candidate_index']])
            else:
                if model is None:
                    model = PoseEstimationWithMobileNet().eval()
                    weights = torch.load(model_path, map_location='cpu', weights_only=True)['state_dict']
                    target = model.state_dict()
                    if any(k not in weights or weights[k].shape != v.shape for k, v in target.items()):
                        raise ValueError('Missing model weights')
                    if any(k not in target and not k.startswith(('refinement_stages.1.', 'refinement_stages.2.')) for k in weights):
                        raise ValueError('Unexpected extra weights')
                    model.load_state_dict({k: weights[k] for k in target}, strict=True)
                with torch.inference_mode():
                    heatmaps, pafs, scale, pad = infer_fast(model, frame, 368, 8, 4, True)
                if not np.isfinite(heatmaps).all() or not np.isfinite(pafs).all():
                    raise ValueError('Nonfinite output')
                count, typed = 0, []
                for j in range(18):
                    count += extract_keypoints(heatmaps[:, :, j].copy(), typed, count)
                entries, points = group_keypoints(typed, pafs)
                shared = shared_candidate_ids(entries)
                candidates = []
                for k, entry in enumerate(entries):
                    mapped = [None if j < 0 else points[int(j), :2].astype(float).tolist() for j in entry[:18]]
                    xy = [None if p is None else to_image(p, scale, pad, [0,0]).tolist() for p in mapped]
                    candidates.append(dict(index=k, xy_openpose18=xy, shared_keypoint=shared[k],
                                           joint_ids=entry[:18].astype(int).tolist(), audit=chain_audit(mapped, pafs)))
                np.savez_compressed(output/raw_name, heatmaps=heatmaps, pafs=pafs, entries=entries,
                                    keypoints=points, scale=scale, pad=pad)
                seeds = None
            record = dict(clip=clip, observation=offset, frame=frame_index, video=plan['video'],
                          pts_s=caps[clip].get(cv2.CAP_PROP_POS_MSEC)/1000,
                          image=image_name, raw=raw_name, candidates=candidates, seeds=seeds,
                          reused_initial_inference=offset == 0, identity_verified=False)
            save_case(output, state, i, record, [image_name, raw_name])
            print(f'Observation {i+1}/42: frame={frame_index}, groups={len(candidates)}', flush=True)
    finally:
        for cap in caps.values():
            cap.release()
    if len(state['completed']) == 42:
        finish(output, state, dict(observations=42, reused_inferences=2, new_inferences=40,
                                  frames_per_clip=21, source_frame_interval=3, accuracy=None))


def torso_mask(points, shape):
    mask = np.zeros(shape[:2], np.uint8)
    if any(points[j] is None for j in (2,5,8,11)):
        return mask
    p = np.array([points[j] for j in (2,5,8,11)], float)
    h, w = mask.shape
    if not np.isfinite(p).all() or (p[:,0]<0).any() or (p[:,0]>=w).any() or (p[:,1]<0).any() or (p[:,1]>=h).any():
        return mask
    # Use only the upper 45% of the shoulder-to-hip quadrilateral, not the legs.
    quad = np.array([p[0], p[1], p[1]+.45*(p[3]-p[1]), p[0]+.45*(p[2]-p[0])])
    hull = cv2.convexHull(np.rint(quad).astype(np.int32))
    if cv2.contourArea(hull) < SETTINGS['min_mask_pixels']:
        return mask
    cv2.fillConvexPoly(mask, hull, 255)
    return cv2.erode(mask, np.ones((3,3), np.uint8))


def descriptor(frame, mask):
    if mask.shape != frame.shape[:2] or np.count_nonzero(mask) < SETTINGS['min_mask_pixels']:
        return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0,1,2], mask, [12,4,4], [0,180,0,256,0,256]).ravel()
    return np.sqrt(hist/hist.sum()).astype(float).tolist()


def appearance_distance(a, b):
    if a is None or b is None:
        return None
    a,b = np.asarray(a,float), np.asarray(b,float)
    if a.shape != (192,) or b.shape != (192,) or not np.isfinite([a,b]).all() or (a<0).any() or (b<0).any():
        raise ValueError('Invalid appearance descriptor')
    return float(np.linalg.norm(a-b)/np.sqrt(2))


def features(gray, mask):
    pts = cv2.goodFeaturesToTrack(gray, maxCorners=40, qualityLevel=.01, minDistance=4, mask=mask, blockSize=5)
    return [] if pts is None else [dict(point_id=str(i), xy=p.tolist()) for i,p in enumerate(pts.reshape(-1,2))]


def upper(points):
    return None if any(points[j] is None for j in (1,2,5)) else np.asarray([points[j] for j in (1,2,5)],float)


def match(cost, margin):
    from scipy.optimize import linear_sum_assignment
    cost = np.asarray(cost,float)
    if cost.ndim != 2 or cost.shape[0] != 2 or np.isnan(cost).any() or (cost<0).any():
        raise ValueError('Invalid association cost')
    n = cost.shape[1]
    matrix = np.concatenate([np.where(np.isfinite(cost),cost,1e6), np.ones((2,2))], axis=1)
    rows,cols = linear_sum_assignment(matrix)
    out = [None,None]
    for row,col in zip(rows,cols):
        if col >= n or cost[row,col] >= 1:
            continue
        alternatives = np.delete(cost[row],col)
        alternative = min(1.,float(alternatives.min())) if len(alternatives) else 1.
        if min(alternative,cost[1-row,col])-cost[row,col] >= margin:
            out[row] = int(col)
    return out


def costs_for(states, candidates, descs, arm):
    costs = np.full((2,len(candidates)),np.inf)
    diagnostics = []
    for row,state in enumerate(states):
        info = []
        for col,candidate in enumerate(candidates):
            value = dict(reason='missing_or_expired_upper_body', motion=None, appearance=None, rival=None)
            p = upper(candidate['xy_openpose18'])
            if (state['missed'] > 3 or not state['flow_valid'] or p is None or candidate['shared_keypoint']
                    or descs[col] is None):
                info.append(value)
                continue
            motion = float(np.linalg.norm(p-np.asarray(state['upper']),axis=1).mean()/state['scale'])
            app = appearance_distance(state['reference'],descs[col])
            rival = appearance_distance(states[1-row]['reference'],descs[col])
            value.update(motion=motion,appearance=app,rival=rival,reason='motion_gate')
            if motion > .8:
                info.append(value)
                continue
            if arm == 'motion_appearance':
                value['reason'] = 'appearance_gate'
                if app is None or rival is None or app > .55 or rival-app < .08:
                    info.append(value)
                    continue
                costs[row,col] = .5*motion/.8+.5*app/.55
            elif arm == 'motion':
                costs[row,col] = motion/.8
            else:
                raise ValueError('Unknown arm')
            value['reason'] = 'eligible_candidate'
            info.append(value)
        diagnostics.append(info)
    return costs,diagnostics


def initialize(frame,seeds):
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    masks = [torso_mask(s['xy_openpose18'],frame.shape) for s in seeds]
    overlap = (masks[0]>0)&(masks[1]>0)
    for m in masks:
        m[overlap] = 0
    states = []
    for i,(s,m) in enumerate(zip(seeds,masks)):
        u = upper(s['xy_openpose18'])
        d = descriptor(frame,m)
        pts = features(gray,m)
        if u is None or d is None or len(pts)<6:
            raise ValueError('Initial torso evidence insufficient; do not invent a seed')
        scale = max(20.,np.linalg.norm(np.asarray(s['xy_openpose18'][8])-np.asarray(s['xy_openpose18'][2])))
        states.append(dict(target='AB'[i],upper=u.tolist(),reference=d,points=pts,scale=float(scale),
                           missed=0,flow_valid=True,candidate_index=None,seed_only=True,
                           supported_legs=[],identity_verified=False,measurement_eligible=False))
    return states,masks


def predict_kalman(state,dt):
    if not np.isfinite(dt) or not 0 < dt <= .5:
        raise ValueError('Invalid sampled time step')
    scale=state['scale']
    kf=cv2.KalmanFilter(4,2,0,cv2.CV_64F)
    kf.transitionMatrix=np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]],float)
    kf.measurementMatrix=np.array([[1,0,0,0],[0,1,0,0]],float)
    noise=np.array([[dt*dt/2,0],[0,dt*dt/2],[dt,0],[0,dt]],float)
    kf.processNoiseCov=noise@noise.T*(.25*scale*scale)
    kf.measurementNoiseCov=np.eye(2)*(.03*scale*scale)
    if 'kalman' in state:
        kf.statePost=np.array(state['kalman']['mean'],float).reshape(4,1)
        kf.errorCovPost=np.array(state['kalman']['covariance'],float)
    else:
        center=np.asarray(state['upper']).mean(axis=0)
        kf.statePost=np.r_[center,0.,0.].reshape(4,1)
        kf.errorCovPost=np.diag([.05,.05,.5,.5])*scale*scale
    center=kf.predict()[:2,0].copy()
    return kf,center


def predict_states(previous,current,states,motion_model='flow',dt=None):
    states = copy.deepcopy(states)
    gray0,gray1 = [cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in (previous,current)]
    filters=[]
    for s in states:
        if motion_model=='flow_kalman':
            kf,center=predict_kalman(s,dt)
            filters.append(kf)
        elif motion_model!='flow':
            raise ValueError('Unknown motion model')
        old = {p['point_id']:np.asarray(p['xy']) for p in s['points']}
        moved,duplicate = propagate(gray0,gray1,s['points'])
        flow_good = len(moved)>=6 and s['missed']<=3
        valid=flow_good
        prediction_source='none'
        if flow_good:
            shift = np.median([np.asarray(p['xy'])-old[p['point_id']] for p in moved],axis=0)
            s['upper'] = (np.asarray(s['upper'])+shift).tolist()
            prediction_source='optical_flow'
        elif motion_model=='flow_kalman' and s['missed']<=3:
            shift=center-np.asarray(s['upper']).mean(axis=0)
            s['upper']=(np.asarray(s['upper'])+shift).tolist()
            valid=True
            prediction_source='bounded_kalman_prediction'
        s.update(points=moved,flow_valid=valid,duplicate_input=duplicate,seed_only=False,
                 optical_flow_valid=flow_good,prediction_source=prediction_source)
    return states,filters,gray1


def advance(previous,current,states,candidates,arm,motion_model='flow',dt=None,cost_function=None):
    states,filters,gray1 = predict_states(previous,current,states,motion_model,dt)
    masks = [torso_mask(c['xy_openpose18'],current.shape) for c in candidates]
    descs = [descriptor(current,m) for m in masks]
    costs,diagnostics = (cost_function or costs_for)(states,candidates,descs,arm)
    assignment = match(costs,.15)
    for row,s in enumerate(states):
        col = assignment[row]
        s.update(candidate_index=col,supported_legs=[])
        if motion_model=='flow_kalman':
            kf=filters[row]
            if col is not None:
                kf.correct(upper(candidates[col]['xy_openpose18']).mean(axis=0).reshape(2,1))
            s['kalman']=dict(mean=kf.statePost.ravel().tolist(),covariance=kf.errorCovPost.tolist())
        if col is None:
            s['missed'] += 1
            s['decision'] = 'lost' if s['missed']>3 or not s['flow_valid'] else 'abstain'
            continue
        candidate = candidates[col]
        s.update(upper=upper(candidate['xy_openpose18']).tolist(),missed=0,
                 decision='unverified_candidate',points=features(gray1,masks[col]))
        s['supported_legs'] = [side for side,v in candidate['audit']['legs'].items() if v['torso_and_chain_supported']]
        # The initial appearance remains fixed, even after an accepted match.
    return states,diagnostics


def draw_frame(frame,records,label):
    sheet = Image.new('RGB',(1200,730),'white')
    for slot,arm in enumerate(ARMS):
        pic = Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pic)
        for s in records[arm]:
            color = '#00bcd4' if s['target']=='A' else '#ff4040'
            for p in s['points']:
                x,y = p['xy']
                d.ellipse((x-2,y-2,x+2,y+2),fill=color)
            u = np.asarray(s['upper'])
            if s.get('decision')=='unverified_candidate' or s['seed_only']:
                d.line([tuple(u[1]),tuple(u[0]),tuple(u[2])],fill=color,width=4)
                d.text(tuple(u[0]),s['target']+' candidate',fill='white',stroke_width=1,stroke_fill='black')
        pic.thumbnail((580,630))
        sheet.paste(pic,(slot*600+(600-pic.width)//2,55))
        draw = ImageDraw.Draw(sheet)
        draw.text((slot*600+8,28),arm,fill='black')
        for j,s in enumerate(records[arm]):
            draw.text((slot*600+8,690+j*17),f"{s['target']}: {s.get('decision','seed')} ; pts={len(s['points'])} ; legs={len(s['supported_legs'])}",fill='black')
    ImageDraw.Draw(sheet).text((8,8),label+' | unverified identity, not accuracy | dots are texture points, NOT joints',fill='black')
    return sheet


def replay(args):
    root,output = args.root.resolve(),args.output.resolve()
    packet = args.observations.resolve()
    observed = read(packet/'progress.json')
    validate_progress(packet,observed)
    if observed['status']!='complete':
        raise ValueError('Completed observation packet required')
    provenance = dict(source_sha256=digest(packet/'progress.json'),settings=SETTINGS,flow_settings=FLOW_CONFIG,
                      code_hashes=code_hashes(),opencv=cv2.__version__,numpy=np.__version__,
                      arms=list(ARMS),causal=True,frozen_initial_appearance=True,
                      motion_model=args.motion_model,kalman_settings=KALMAN_SETTINGS if args.motion_model=='flow_kalman' else None)
    state = start_packet(output,provenance)
    if state['status']=='complete':
        print('Temporal ablation verified without inference or replay.')
        return
    cv2.setNumThreads(1)
    for i in range(len(state['completed']),min(42,len(state['completed'])+args.batch_size)):
        obs = read(packet/f'frame_{i:03d}.json')
        frame = cv2.imread(str(packet/obs['image']))
        names = []
        if obs['observation']==0:
            seeds,masks = initialize(frame,obs['seeds'])
            records = {arm:copy.deepcopy(seeds) for arm in ARMS}
            diagnostics = {}
            for j,m in enumerate(masks):
                name = f'seed_{obs["clip"]}_{j}.png'
                cv2.imwrite(str(output/name),m)
                names.append(name)
        else:
            last = read(output/f'frame_{i-1:03d}.json')
            previous_obs = read(packet/f'frame_{i-1:03d}.json')
            if last['clip']!=obs['clip'] or previous_obs['frame']+3!=obs['frame']:
                raise ValueError('Broken temporal order')
            previous = cv2.imread(str(packet/previous_obs['image']))
            records,diagnostics = {},{}
            for arm in ARMS:
                records[arm],diagnostics[arm] = advance(previous,frame,last['states'][arm],obs['candidates'],arm,
                                                      args.motion_model,obs['pts_s']-last['pts_s'])
        name = f'frame_{i:03d}.jpg'
        draw_frame(frame,records,f"{obs['video']} frame {obs['frame']}").save(output/name,quality=92)
        names.append(name)
        result = dict(clip=obs['clip'],frame=obs['frame'],observation=obs['observation'],pts_s=obs['pts_s'],
                      states=records,diagnostics=diagnostics,accuracy=None,identity_verified=False)
        save_case(output,state,i,result,names)
        print(f'Temporal observation {i+1}/42',flush=True)
    if len(state['completed'])==42:
        summary = dict(clips=[],accuracy=None,id_switches=None,automatic_deployment=False,
                       note='Non-seed counts are unverified candidate coverage, not correctness.')
        for clip,p in enumerate(PLAN):
            values = [read(output/f'frame_{clip*21+k:03d}.json') for k in range(1,21)]
            arms = {}
            for arm in ARMS:
                arms[arm] = {t:dict(candidate_observations=sum(r['states'][arm][j]['candidate_index'] is not None for r in values),
                                   supported_leg_chains=sum(len(r['states'][arm][j]['supported_legs']) for r in values),
                                   final_decision=values[-1]['states'][arm][j]['decision']) for j,t in enumerate('AB')}
            disagreements = sum(r['states']['motion'][j]['candidate_index'] != r['states']['motion_appearance'][j]['candidate_index'] for r in values for j in range(2))
            summary['clips'].append(dict(video=p['video'],nonseed_observations=20,arms=arms,
                                         differing_assignments=disagreements,
                                         duration_s=values[-1]['pts_s']-read(output/f'frame_{clip*21:03d}.json')['pts_s']))
        finish(output,state,summary)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['extract','replay'])
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--observations',type=Path,default=Path('data/derived/two_athlete/torso_temporal_observations_v1'))
    parser.add_argument('--batch-size',type=int,default=14)
    parser.add_argument('--motion-model',choices=['flow','flow_kalman'],default='flow')
    args=parser.parse_args()
    if not 1<=args.batch_size<=42:
        parser.error('Use 1..42 observations')
    args.output.mkdir(parents=True,exist_ok=True)
    lock=args.output/'.running.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode('ascii'))
        os.close(fd)
        (extract if args.stage=='extract' else replay)(args)
    finally:
        lock.unlink()
