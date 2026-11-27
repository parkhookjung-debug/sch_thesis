"""Bounded publisher-data expansion. Heuristic eligibility is never ground truth."""
import argparse
from collections import Counter
import copy
import io
from pathlib import Path, PurePosixPath
import re
import shutil
import zipfile

import numpy as np
from PIL import Image, ImageDraw
from public_bjj_prepare import RangeFile, IMAGES_URL
from recovery_probe import atomic_json, digest, read

SETTINGS = dict(score_threshold=.7, opponent_margin=.04, min_segment=.04,
                max_segment=.65, max_length_ratio=3., min_body=6,
                min_lower=3, exclusion_radius_frames=90, per_stratum=2)
CODE = ('vicos_expansion.py', 'public_bjj_prepare.py', 'recovery_probe.py')
EDGES = [(5,7),(7,9),(6,8),(8,10),(5,6),(5,11),(6,12),(11,12),
         (11,13),(13,15),(12,14),(14,16)]


def family(position):
    if position == '5050_guard':
        return position
    for name in ('open_guard','closed_guard','half_guard'):
        if position in (name+'1',name+'2'):
            return name
    return None


def screen_pair(row, size=None):
    poses = np.asarray([row['pose1'],row['pose2']], dtype=float)
    if poses.shape != (2,17,3) or not np.isfinite(poses).all():
        raise ValueError('Expected finite pair of COCO17 publisher poses')
    xy, scores = poses[:,:,:2],poses[:,:,2]
    span = float(np.linalg.norm(np.ptp(xy.reshape(-1,2),axis=0)))
    if span < 20:
        raise ValueError('Degenerate pose pair')
    all_keep, all_reasons = [],[]
    for person in range(2):
        other = 1-person
        reliable_other = xy[other,scores[other]>=SETTINGS['score_threshold']]
        reasons = [[] for _ in range(17)]
        for j in range(17):
            if scores[person,j] < SETTINGS['score_threshold']:
                reasons[j].append('low_publisher_score')
            if len(reliable_other) and np.linalg.norm(reliable_other-xy[person,j],axis=1).min() < SETTINGS['opponent_margin']*span:
                reasons[j].append('near_opponent_candidate')
            if size is not None and not (0 <= xy[person,j,0] < size[0] and 0 <= xy[person,j,1] < size[1]):
                reasons[j].append('outside_image')
        # Reject a whole leg chain when any endpoint is ambiguous. This sacrifices
        # difficult/foreshortened examples rather than manufacturing their visibility.
        for chain in ((11,13,15),(12,14,16)):
            a,b,c = xy[person,list(chain)]
            lengths = np.array([np.linalg.norm(a-b),np.linalg.norm(b-c)])/span
            plausible = (lengths.min() >= SETTINGS['min_segment']
                         and lengths.max() <= SETTINGS['max_segment']
                         and lengths.max()/max(lengths.min(),1e-9) <= SETTINGS['max_length_ratio'])
            if not plausible or any(reasons[j] for j in chain):
                for j in chain:
                    reasons[j].append('leg_chain_ambiguous_or_degenerate')
        all_keep.append([j for j in range(17) if not reasons[j]])
        all_reasons.append(reasons)
    lower = [sum(j>=11 for j in keep) for keep in all_keep]
    eligible = all(len(k)>=SETTINGS['min_body'] for k in all_keep) and min(lower)>=SETTINGS['min_lower']
    rank = (min(lower),sum(lower),sum(map(len,all_keep)),float(scores.mean()))
    return dict(keep=all_keep,reasons=all_reasons,lower_counts=lower,
                eligible=eligible,rank=rank,span=span,identity_verified=False)


def select(rows, excluded):
    pools = {}
    counts = Counter()
    for row in rows:
        key = row.get('image','')
        if not re.fullmatch(r'\d{7}',key):
            raise ValueError('Unexpected image id')
        prefix,fam = key[:2],family(row.get('position'))
        if prefix not in ('00','01','02','03','04','05') or fam is None or not all(k in row for k in ('pose1','pose2')):
            continue
        if any(prefix==old[:2] and abs(int(key[2:])-int(old[2:])) <= SETTINGS['exclusion_radius_frames'] for old in excluded):
            continue
        verdict = screen_pair(row)
        counts['scanned'] += 1
        if verdict['eligible']:
            pools.setdefault((prefix,fam),[]).append((row,verdict))
            counts['eligible'] += 1
    chosen = []
    for key,values in sorted(pools.items()):
        # Fixed groups are acquisition strata, never independent athlete/bout splits.
        if len(values)<20:
            continue
        values.sort(key=lambda x:int(x[0]['image'][2:]))
        for block in (values[:len(values)//2],values[len(values)//2:]):
            valid = [x for x in block if not any(x[0]['image'][:2]==r['image'][:2]
                     and abs(int(x[0]['image'][2:])-int(r['image'][2:]))<=90 for r in chosen)]
            if valid:
                chosen.append(copy.deepcopy(max(valid,key=lambda x:(x[1]['rank'],x[0]['image']))[0]))
    if not chosen or len(chosen)>32:
        raise ValueError('Unexpected bounded selection size')
    return chosen,dict(counts)


def weak_rows(source, width, height, image_file, sha):
    verdict = screen_pair(source,(width,height))
    result = []
    for p,name in enumerate(('pose1','pose2')):
        raw = np.asarray(source[name])
        good = raw[raw[:,2]>=SETTINGS['score_threshold'],:2]
        lo,hi = good.min(axis=0),good.max(axis=0)
        pad = .12*np.maximum(hi-lo,20)
        box = np.r_[np.maximum(lo-pad,0),np.minimum(hi+pad,[width-1,height-1])].tolist()
        keep = verdict['keep'][p]
        result.append(dict(sample_id=source['image']+':'+name,image_id=source['image'],
            publisher_instance_id=name,image_file=image_file,image_sha256=sha,width=width,height=height,
            bbox_xyxy=box,keep_indices=keep,owner_hypothesis='publisher instance; unverified automatic geometric screen',
            hold_reason='score, opponent proximity and whole-leg geometry; not independent anatomical review',
            keypoints=[dict(xy=v[:2],publisher_score=v[2],visibility=None,
                label_origin='publisher_auto_pose_with_manual_selection') for v in source[name]],
            selection_reasons=verdict['reasons'][p],split='development_quarantine',
            group_ids=['ViCoS_BJJ:unresolved_subject_pool'],global_athlete_id=None,
            identity_verified=False,training_eligible=False,automatic_weak_eligible=verdict['eligible']))
    return result


def verify(output,state):
    for name,sha in state['files'].items():
        path = (output/name).resolve()
        if not path.is_relative_to(output.resolve()) or digest(path)!=sha:
            raise ValueError('Changed or invalid output: '+name)
    if state['status']=='complete' and len(state['completed'])!=state['selected']:
        raise ValueError('Premature completion')


def preview(image, rows, path):
    canvas = Image.new('RGB',(1200,650),'white')
    for p,row in enumerate(rows):
        picture = image.copy()
        draw = ImageDraw.Draw(picture)
        draw.rectangle(row['bbox_xyxy'],outline='yellow',width=2)
        for a,b in EDGES:
            if a in row['keep_indices'] and b in row['keep_indices']:
                draw.line(tuple(row['keypoints'][a]['xy']+row['keypoints'][b]['xy']),fill='cyan',width=3)
        for j,point in enumerate(row['keypoints']):
            x,y = point['xy']
            color = 'cyan' if j in row['keep_indices'] else 'red'
            draw.ellipse((x-3,y-3,x+3,y+3),fill=color)
            draw.text((x+3,y),str(j),fill=color)
        picture.thumbnail((590,550))
        canvas.paste(picture,(p*600+(600-picture.width)//2,60+(550-picture.height)//2))
        ImageDraw.Draw(canvas).text((p*600+10,15),row['sample_id']+' | weak targets NOT GT',fill='black')
    ImageDraw.Draw(canvas).text((10,630),'Cyan=automatic trial target; red=held. Source identity/visibility remains unverified.',fill='black')
    canvas.save(path,quality=95)


def run(args):
    root,output = args.root.resolve(),args.output.resolve()
    annotations = root/'data/external/vicos_bjj_v1/annotations.json'
    subset = root/'data/external/vicos_bjj_v1/subset_v1'
    provenance = dict(annotations_sha256=digest(annotations),settings=SETTINGS,
        existing_subset_sha256=digest(subset/'manifest.json'),
        code_hashes={n:digest(Path(__file__).with_name(n)) for n in CODE},
        source_url='https://www2.vicos.si/resources/jiujitsu/',license='CC BY-NC-SA 4.0')
    state_path = output/'progress.json'
    if state_path.exists():
        state = read(state_path)
        if state['provenance']!=provenance:
            raise ValueError('Inputs/code changed; use new output')
        verify(output,state)
        if state['status']=='complete':
            print('Expansion complete; verified offline without download.')
            return
        plan = read(output/'plan.json')
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError('Untracked nonempty output')
        output.mkdir(parents=True,exist_ok=True)
        old = read(subset/'candidates.json')['items']
        chosen,counts = select(read(annotations),[r['image_id'] for r in old])
        plan = dict(rows=chosen,screen_counts=counts,independent_ground_truth=False)
        atomic_json(output/'plan.json',plan)
        files = {'plan.json':digest(output/'plan.json')}
        for name in CODE:
            shutil.copyfile(Path(__file__).with_name(name),output/name)
            files[name] = digest(output/name)
        state = dict(provenance=provenance,status='in_progress',selected=len(chosen),
                     completed=[],files=files,transfer_bytes_completed_sessions=0,archive_identity=None)
        atomic_json(state_path,state)
    if args.plan_only:
        print(f"Plan {state['selected']} images; {plan['screen_counts']}")
        return
    (output/'images').mkdir(exist_ok=True)
    remote = RangeFile(IMAGES_URL,budget=32*1024*1024)
    identity = dict(size=remote.size,etag=remote.etag)
    if state['archive_identity'] not in (None,identity):
        raise ValueError('Archive changed across sessions')
    state['archive_identity'] = identity
    atomic_json(state_path,state)
    with zipfile.ZipFile(remote) as zipped:
        members = {}
        for item in zipped.infolist():
            name = PurePosixPath(item.filename)
            if name.suffix.lower() in ('.jpg','.jpeg','.png'):
                if name.stem in members:
                    raise ValueError('Ambiguous image id')
                members[name.stem]=item
        pending = [r for r in plan['rows'] if r['image'] not in state['completed']]
        for source in pending[:args.max_images]:
            key = source['image']
            info = members[key]
            if max(info.file_size,info.compress_size)>4*1024*1024:
                raise ValueError('Oversized archive member')
            data = zipped.read(info)
            image = Image.open(io.BytesIO(data)).convert('RGB')
            image.load()
            name = 'images/'+key+PurePosixPath(info.filename).suffix.lower()
            (output/name).write_bytes(data)
            rows = weak_rows(source,*image.size,name,digest(output/name))
            atomic_json(output/(key+'.json'),dict(source=source,rows=rows,archive_member=info.filename))
            preview(image,rows,output/(key+'.jpg'))
            for file in (name,key+'.json',key+'.jpg'):
                state['files'][file]=digest(output/file)
            state['completed'].append(key)
            atomic_json(state_path,state)
            print(f"Downloaded {len(state['completed'])}/{state['selected']}: {key}",flush=True)
    state['transfer_bytes_completed_sessions'] += remote.transferred
    if len(state['completed'])==state['selected']:
        rows = [s for r in plan['rows'] for s in read(output/(r['image']+'.json'))['rows']]
        summary = dict(images=state['selected'],person_samples=len(rows),
            automatic_weak_body_points=sum(len(r['keep_indices']) for r in rows),
            automatic_weak_lower_points=sum(sum(j>=11 for j in r['keep_indices']) for r in rows),
            eligible_person_samples=sum(r['automatic_weak_eligible'] for r in rows),
            identity_verified=False,independent_ground_truth=False,optimizer_steps=0,
            source_poses_unchanged=True,full_archive_downloaded=False,
            range_bytes_completed_sessions=state['transfer_bytes_completed_sessions'])
        atomic_json(output/'summary.json',summary)
        state['files']['summary.json']=digest(output/'summary.json')
        state['status']='complete'
    atomic_json(state_path,state)
    print(state['status'], 'session transfer bytes',remote.transferred)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,default=Path('data/external/vicos_bjj_v1/expansion_v1'))
    parser.add_argument('--max-images',type=int,default=24)
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args()
    if not 1<=args.max_images<=32:
        parser.error('Use 1..32 images per invocation')
    run(args)
