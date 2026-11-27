"""Artifact-only audit of matched early conditioning; never estimates accuracy."""
import argparse
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch
from PIL import Image,ImageDraw

from contact_learning_audit import equal_state
from contact_pose_learning import verified
from contact_pose_probe import automatic_pair
from early_upper_video import ARMS,image_path,render
from prompt_feature_adapter import gaussian_prompts
from recovery_probe import atomic_json,digest,read

RUNS=('early_upper_late_v1','early_upper_zero_v1',
      'early_upper_prompt_v1','early_upper_prompt_direct_v1')


def history_without_timing(saved):
    return [{k:v for k,v in row.items() if k!='step_ms'} for row in saved['history']]


def assert_learning_equal(a,b):
    for key in ('head','adapter','optimizer'):
        if not equal_state(a[key],b[key]):raise ValueError('Different learning state: '+key)
    if history_without_timing(a)!=history_without_timing(b):
        raise ValueError('Different non-timing optimization history')


def collapse_diagnostic(predictions,box,threshold=.3):
    """Coincident output is a diagnostic, not proof of a wrong anatomical match."""
    scale=max(float(box[2]-box[0]),float(box[3]-box[1]))
    if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid crop scale')
    counts={}
    for arm,pair in predictions.items():
        xy=np.asarray([p['xy'] for p in pair],dtype=float)
        scores=np.asarray([p['scores'] for p in pair],dtype=float)
        valid=(scores[:,11:17]>=threshold).all(0)&np.isfinite(xy[:,11:17]).all(axis=(0,2))
        separation=np.linalg.norm(xy[0,11:17]-xy[1,11:17],axis=1)/scale
        counts[arm]=dict(confident_same_joint_slots=int(valid.sum()),
            coincident_slots=int((valid&(separation<=.02)).sum()),
            normalized_separations=separation[valid].tolist(),accuracy=None)
    return counts


def run(args):
    source=args.artifacts;cache=source/'early_upper_prefix_v1';cp=verified(cache)
    if len(cp['entries'])!=32 or [e['index'] for e in cp['entries']]!=list(range(32)):
        raise ValueError('Incomplete prefix cache')
    oldcache=args.previous/'contact_pair_features_v1';verified(oldcache)
    holdout=set()
    for i in range(32):
        a=torch.load(cache/f'entry_{i:03d}.pt',weights_only=True)
        b=torch.load(oldcache/f'entry_{i:03d}.pt',weights_only=True)
        if any(not equal_state(a[k],v) for k,v in b.items()):
            raise ValueError('Changed original weak input/label/approval')
        if a['source_entry_sha256']!=digest(oldcache/f'entry_{i:03d}.pt'):
            raise ValueError('Source cache changed')
        if a['tokens'].shape!=(1,192,384) or a['occluded_tokens'].shape!=(1,192,384):
            raise ValueError('Wrong captured tokens')
        if a['split']!='weak_train':holdout.add(a['image_id'])
    if holdout!={'0107048','0204401'}:raise ValueError('Old holdout changed')
    summaries={};states={};checkpoints={}
    for name in RUNS:
        folder=source/name;state=verified(folder);s=read(folder/'summary.json')
        saved=torch.load(folder/'step_00096.pt',weights_only=True)
        if (state['step']!=96 or saved['step']!=96 or len(saved['history'])!=96
                or saved['provenance']!=state['provenance']
                or s['accuracy'] is not None or s['automatic_deployment'] is not False
                or s['original_model_unchanged'] is not True or s['head_buffers_unchanged'] is not True):
            raise ValueError('Invalid completed learning claim')
        if [h['step'] for h in saved['history']]!=list(range(1,97)) or any(h['image_id'] in holdout for h in saved['history']):
            raise ValueError('Missing steps or holdout entered optimization')
        summaries[name]=s;states[name]=saved;checkpoints[name]=digest(folder/'progress.json')
    if len({s['initial_fingerprint'] for s in summaries.values()})!=1 or len({s['trainable_parameters'] for s in summaries.values()})!=1:
        raise ValueError('Unmatched capacity/initialization')
    assert_learning_equal(states[RUNS[2]],states[RUNS[3]])
    oldlate=args.previous/'contact_head_spatial_occlusion_v1';verified(oldlate)
    assert_learning_equal(states[RUNS[0]],torch.load(oldlate/'step_00096.pt',weights_only=True))
    video_cache=source/'early_upper_video_prefix_v1';vcp=verified(video_cache)
    compare=source/'early_upper_video_compare_v1';ccp=verified(compare)
    if any([e['index'] for e in c['entries']]!=list(range(21)) for c in (vcp,ccp)):
        raise ValueError('Incomplete video comparison')
    rows=[];diagnostics=[];old_matches=0
    for i in range(21):
        r=read(compare/f'case_{i:03d}.json');c=read(video_cache/f'case_{i:03d}.json')
        path=image_path(c,video_cache)
        if digest(path)!=r['image_sha256'] or c['image_sha256']!=r['image_sha256']:
            raise ValueError('Video pixels changed')
        if (r['identity_verified'] is not False or r['measurement_eligible'] is not False
                or r['risk_warning'] is not None or r['accuracy'] is not None):
            raise ValueError('Unverified output promoted')
        with Image.open(path) as im:w,h=im.size
        pair,groups=automatic_pair(r['raw_candidates'],w,h)
        if pair!=r['proposal'] or groups!=r['upper_groups']:raise ValueError('Pair changed')
        e=torch.load(video_cache/f'entry_{i:03d}.pt',weights_only=True)
        if e['eligible']!=(pair is not None):raise ValueError('Eligibility mismatch')
        if pair:
            maps,counts=gaussian_prompts(pair['anchors'],r['metadata']['input_center'],r['metadata']['input_scale'])
            if not np.array_equal(maps,e['prompts'].numpy()) or counts!=r['prompt_counts']:
                raise ValueError('Current upper prompts changed')
            with np.load(compare/f'raw_{i:03d}.npz',allow_pickle=False) as a:
                if (not np.array_equal(a['heatmaps'][0,0],a['heatmaps'][0,1])
                        or not np.array_equal(a['heatmaps'][2,0],a['heatmaps'][2,1])
                        or not np.array_equal(a['heatmaps'][3,::-1],a['swapped'])):
                    raise ValueError('Equal control or exchange failed')
                if i<12:
                    with np.load(args.previous/'contact_new_video_probe_v3'/f'raw_{i:03d}.npz',allow_pickle=False) as b:
                        if not np.array_equal(a['heatmaps'][0],b['heatmaps'][0]) or not np.array_equal(a['heatmaps'][1],b['heatmaps'][3]):
                            raise ValueError('Previous base/late video prediction changed')
                    old_matches+=1
            diagnostics.append(dict(index=i,video_id=r['video_id'],frame=r['frame'],
                arms=collapse_diagnostic(r['predictions'],pair['box'])))
        elif r['predictions']:raise ValueError('Withheld frame has predictions')
        rows.append(r)
    if len({(r['video_id'],r['frame']) for r in rows})!=21 or len({r['video_id'] for r in rows[12:]})!=1:
        raise ValueError('Duplicated video frame or wrong new source count')
    for i,r in enumerate(rows):
        image=cv2.imdecode(np.fromfile(str(image_path(r,video_cache)),np.uint8),cv2.IMREAD_COLOR)
        picture=render(image,dict(r,status=''))
        ImageDraw.Draw(picture).text((8,803),r['status']+' | SCORES >= 0.3; NOT GT OR A SAFETY WARNING',fill='black')
        picture.save(args.output/f'compare_{i:03d}.jpg',quality=95)
    for page in range(7):
        sheet=Image.new('RGB',(1200,1845),'white')
        for slot in range(3):
            with Image.open(args.output/f'compare_{page*3+slot:03d}.jpg') as tile:
                sheet.paste(tile.resize((1200,615)),(0,615*slot))
        sheet.save(args.output/f'comparison_sheet_{page}.jpg',quality=95)
    protected=read(args.previous/'contact_learning_audit_v1'/'audit.json')['protected_files_sha256']
    for p,sha in protected.items():
        if digest(args.root/p)!=sha:raise ValueError('Protected file changed: '+p)
    eligible=sum(e['eligible'] for e in vcp['entries'])
    aggregate={arm:dict(confident_same_joint_slots=sum(d['arms'][arm]['confident_same_joint_slots'] for d in diagnostics),
        coincident_slots=sum(d['arms'][arm]['coincident_slots'] for d in diagnostics),accuracy=None) for arm in ARMS}
    report=dict(conditions=3,replications=1,actual_optimizer_updates=384,
        matched_trainable_parameters=summaries[RUNS[0]]['trainable_parameters'],matched_initialization=True,
        resumed_48_plus_48_equals_direct_96=True,new_late_equals_previous_late=True,
        exact_previous_base_and_late_video_frames=old_matches,weak_cache_original_fields_unchanged=32,
        new_training_full_backbone_forwards=64,new_training_suffix_replays=64,
        training_and_weak_evaluation_head_batch2_forwards=960,
        training_and_weak_evaluation_suffix_batch2_forwards=736,
        video_frames=21,new_videos=1,new_frames=9,reused_detector_frames=12,new_rtmo_forwards=9,
        video_full_backbone_forwards=eligible,video_suffix_replays=eligible,
        comparison_head_batch2_forwards=5*eligible,comparison_suffix_batch2_forwards=3*eligible,
        upper_pair_hypothesis_frames=eligible,withheld_frames=21-eligible,
        summaries=summaries,collapse_diagnostics=diagnostics,collapse_totals=aggregate,
        independent_accuracy=None,tracking_accuracy=None,clinical_warning_validation=None,
        new_human_annotations=0,youtube_training_frames=0,automatic_deployment=False,
        protected_files_sha256=protected,provenance=dict(
            cache_sha256=digest(cache/'progress.json'),training_progress=checkpoints,
            video_cache_sha256=digest(video_cache/'progress.json'),video_compare_sha256=digest(compare/'progress.json'),
            audit_code_sha256=digest(Path(__file__))))
    shutil.copyfile(Path(__file__),args.output/Path(__file__).name)
    report['evidence_files_sha256']={p.name:digest(p) for p in args.output.iterdir() if p.suffix in ('.jpg','.py')}
    atomic_json(args.output/'audit.json',report)
    print('Audit passed: 384 updates; exact resumed/direct and old late; accuracy unknown')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts',type=Path,required=True)
    p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True);run(args)
