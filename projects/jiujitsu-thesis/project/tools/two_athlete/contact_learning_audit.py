"""Audit completed weak experiments and raw-source probes, without inference."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from contact_pose_learning import verified, learned_fingerprint
from contact_pose_probe import automatic_pair
from prompt_feature_adapter import gaussian_prompts
from recovery_probe import read, digest, atomic_json

FOLDERS = ('contact_head_easy_v1','contact_head_clean_v1','contact_head_occlusion_v1',
           'contact_head_spatial_clean_v1','contact_head_spatial_occlusion_v1',
           'contact_head_occlusion_direct_v1')


def equal_state(a,b):
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(equal_state(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return type(a)==type(b) and len(a)==len(b) and all(equal_state(x,y) for x,y in zip(a,b))
    return a==b


def run(args):
    source=args.workspace/'output';cache=source/'contact_pair_features_v1'
    cp=verified(cache)
    entries=[torch.load(cache/f'entry_{i:03d}.pt',weights_only=True) for i in range(32)]
    if len(cp['entries'])!=32: raise ValueError('Wrong pair cache count')
    holdout={e['image_id'] for e in entries if e['split']!='weak_train'}
    if holdout!={'0107048','0204401'}: raise ValueError('Original diagnostic split changed')
    for e in entries:
        if (e['identity_verified'] is not False or e['independent_ground_truth'] is not False
                or e['weak_optimization_authorized'] is not True
                or e['natural_visibility_known'] is not False or e['weights'][:,17:].any()
                or not torch.isin(e['weights'],torch.tensor([0.,1.])).all()):
            raise ValueError('False GT/visibility/extra-joint promotion')
        maps,counts=gaussian_prompts(e['anchors'],e['metadata']['input_center'],
            e['metadata']['input_scale'],tuple(e['features'].shape[-2:]))
        if not np.array_equal(maps,e['prompts'].numpy()) or counts!=e['prompt_counts']:
            raise ValueError('Upper-only prompt mismatch')
    reports={}; states={}; training_cps={}
    for name in FOLDERS:
        folder=source/name; state=verified(folder);summary=read(folder/'summary.json')
        saved=torch.load(folder/'step_00096.pt',weights_only=True)
        if state['step']!=96 or saved['step']!=96 or saved['provenance']!=state['provenance']:
            raise ValueError('Training cursor mismatch')
        if (summary['accuracy'] is not None or summary['independent_validation'] is not False
                or summary['automatic_deployment'] is not False or len(saved['history'])!=96
                or summary['head_changed'] is not True or summary['original_model_unchanged'] is not True):
            raise ValueError('False training/evaluation claim')
        if {h['step'] for h in saved['history']}!=set(range(1,97)):
            raise ValueError('Missing optimizer step')
        if any(e['image_id'] in holdout for e in saved['history']):
            raise ValueError('Diagnostic holdout entered optimization')
        reports[name]=summary;states[name]=saved;training_cps[name]=state
    if len({r['initial_fingerprint'] for r in reports.values()})!=1 or len({r['trainable_parameters'] for r in reports.values()})!=1:
        raise ValueError('Unequal initialization/capacity')
    resumed=states['contact_head_occlusion_v1'];direct=states['contact_head_occlusion_direct_v1']
    for key in ('head','adapter','optimizer','provenance'):
        if not equal_state(resumed[key],direct[key]): raise ValueError('Resume differs: '+key)
    histories=[[{k:v for k,v in h.items() if k!='step_ms'} for h in s['history']] for s in (resumed,direct)]
    if histories[0]!=histories[1]: raise ValueError('Resumed sample/objective history differs')
    probes={};allrows=[]
    for name in ('contact_new_video_probe_v2','contact_new_video_probe_v3'):
        folder=source/name;state=verified(folder);summary=read(folder/'summary.json')
        rows=[read(folder/f'case_{i:03d}.json') for i in range(12)]
        if state['completed']!=list(range(12)):raise ValueError('Probe incomplete')
        for i,r in enumerate(rows):
            if digest(Path(r['image']))!=r['image_sha256'] or r['accuracy'] is not None or r['measurement_eligible'] is not False or r['identity_verified'] is not False or r['risk_warning'] is not None:
                raise ValueError('Probe source or unsupported claim changed')
            from PIL import Image as PILImage
            with PILImage.open(r['image']) as im:width,height=im.size
            pair,groups=automatic_pair(r['raw_candidates'],width,height)
            if pair!=r['proposal'] or groups!=r['upper_groups']:
                raise ValueError('Automatic pair changed')
            with np.load(folder/f'raw_{i:03d}.npz',allow_pickle=False) as data:
                if pair:
                    maps,counts=gaussian_prompts(pair['anchors'],r['metadata']['input_center'],
                        r['metadata']['input_scale'],tuple(data['features'].shape[-2:]))
                    if not np.array_equal(maps,data['prompts']) or counts!=r['prompt_counts']:
                        raise ValueError('Probe prompt mismatch')
                    if not np.array_equal(data['heatmaps'][0,0],data['heatmaps'][0,1]) or not np.array_equal(data['swapped'],data['heatmaps'][-1,::-1]):
                        raise ValueError('Base equality/prompt exchange failed')
            allrows.append(r)
        probes[name]=dict(summary=summary,progress_sha256=digest(folder/'progress.json'))
        for page in range(4):
            sheet=Image.new('RGB',(1200,1170),'white')
            for slot in range(3):
                with Image.open(folder/f'compare_{page*3+slot:03d}.jpg') as tile:
                    tile=tile.resize((1200,390));sheet.paste(tile,(0,slot*390))
            sheet.save(args.output/(name+f'_sheet_{page}.jpg'),quality=95)
    table={}
    for name,r in reports.items():
        table[name]={key:r['final'][key]['lower_weak_peak_distance_heatmap_median'] for key in
            ('contact_train_clean','contact_train_synthetic_occluded',
             'old_image_holdout_not_subject_independent_clean',
             'old_image_holdout_not_subject_independent_synthetic_occluded')}
    protected={
        'data/derived/two_athlete/models/MaskPose-s-1.1.0.pth':'2ace4a217ca9182d88278c5e5dbd4e66688cac0c6a28030c0e2c9fd1ba804100',
        'data/annotations/landmark_review_v1/reviewer_1/head.json':'d83aa4cbf8c27eeb26bb7f28309a807294c6ea0a7407fa385b76c0a2e958a863',
        'data/annotations/landmark_review_v1/reviewer_2/head.json':'44fa758fbf404d2859585b8a7eca3e0476831d6fba94f480e5a0c1c2d0b4b9cb',
        'data/annotations/identity_feedback_v1/head.json':'87da71ec527c500819a69584e5fd755a5bf5cba58c299dbda74f2eb9fc3400d5'}
    for path,sha in protected.items():
        if digest(args.root/path)!=sha:raise ValueError('Protected file changed: '+path)
    report=dict(pair_cache_records=32,unique_source_images=16,unique_train_images=14,
        unique_diagnostic_holdout_images=2,hard_contact_images=6,
        source_frame_views_including_flip=32,synthetic_cutouts=32,
        fresh_training_backbone_forwards=sum(e['clean_backbone_forward']+e['occluded_backbone_forward'] for e in cp['entries']),
        clean_feature_cache_reuses=sum(not e['clean_backbone_forward'] for e in cp['entries']),
        selected_weak_body_points_including_flips=sum(int(e['weights'].sum()) for e in entries),
        selected_weak_lower_points_including_flips=sum(int(e['weights'][:,11:17].sum()) for e in entries),
        actual_optimizer_updates=sum(r['actual_updates'] for r in reports.values()),
        experimental_conditions=5,replication_conditions=1,
        matched_initialization=True,matched_trainable_parameters=reports[FOLDERS[0]]['trainable_parameters'],
        resumed_48_plus_48_equals_direct_96_model_optimizer_history=True,
        lower_weak_peak_distance_heatmap_table=table,probes=probes,
        new_unique_videos=2,new_unique_sampled_frames=12,probe_frame_executions=24,
        new_rtmo_forwards=24,new_probe_backbone_forwards=18,new_probe_head_batch2_forwards=90,
        independent_accuracy=None,athlete_tracking_accuracy=None,clinical_warning_validation=None,
        automatic_deployment=False,new_human_annotations=0,protected_files_sha256=protected,
        conclusion='No demonstrated independent tracking or injury-warning improvement; retain experimental checkpoints only.',
        provenance=dict(cache_sha256=digest(cache/'progress.json'),
            training_progress_sha256={n:digest(source/n/'progress.json') for n in FOLDERS},
            audit_code_sha256=digest(Path(__file__))))
    atomic_json(args.output/'audit.json',report)
    print('Audit passed:',report['actual_optimizer_updates'],'actual updates; 48+48 == 96; 24 probe frames; accuracy unknown')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True);run(args)
