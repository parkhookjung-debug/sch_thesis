"""Artifact and mechanism checks; weak target fit is not tracking accuracy."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from bjj_head_train import fingerprint
from prompt_feature_experiment import check_files
from prompt_feature_adapter import gaussian_prompts
from recovery_probe import atomic_json, digest, read
from torso_temporal import validate_progress


def equal(a,b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and torch.equal(a,b)
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def run(args):
    base=args.base
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Use empty audit output')
    args.output.mkdir(parents=True,exist_ok=True)
    folders=['prompt_pair_features_v2','prompt_feature_conditioned_v1','prompt_feature_control_v1',
             'prompt_feature_conditioned_direct_v1','prompt_feature_ranked_v1','prompt_feature_ranked_control_v1',
             'prompt_feature_video_v1','prompt_feature_ranked_video_v1']
    for name in folders:
        cp=read(base/name/'progress.json')
        check_files(base/name,cp)
        if cp['status']!='complete':
            raise ValueError('Incomplete packet: '+name)
    resumed=torch.load(base/'prompt_feature_conditioned_v1/step_00096.pt',weights_only=True)
    direct=torch.load(base/'prompt_feature_conditioned_direct_v1/step_00096.pt',weights_only=True)
    if not equal(resumed,direct):
        raise ValueError('Actual resumed and direct checkpoints differ')
    cache=base/'prompt_pair_features_v2'
    counts={'weak_train':dict(pairs=0,body=0,lower=0),'image_holdout_not_subject_independent':dict(pairs=0,body=0,lower=0)}
    seen={k:set() for k in counts}
    for i in range(20):
        e=torch.load(cache/f'entry_{i:03d}.pt',weights_only=True)
        maps,n=gaussian_prompts(e['anchors'],e['metadata']['input_center'],e['metadata']['input_scale'],tuple(e['features'].shape[-2:]))
        if not np.array_equal(e['prompts'].numpy(),maps) or n!=e['prompt_counts'] or e['features'].shape!=(1,384,16,12):
            raise ValueError('Paired feature/prompt contract changed')
        if (not e['eligible'] or e['identity_verified'] or not e['weak_label_only']
                or not torch.equal(e['teacher'][0],e['teacher'][1]) or e['weights'][:,17:].count_nonzero()):
            raise ValueError('Weak supervision contract changed')
        seen[e['split']].add(e['image_id'])
        c=counts[e['split']]
        c['pairs']+=1
        c['body']+=int(e['weights'].sum())
        c['lower']+=int(e['weights'][:,11:17].sum())
    if seen['weak_train'] & seen['image_holdout_not_subject_independent']:
        raise ValueError('Image split leakage')
    for k in counts:
        counts[k]['images']=len(seen[k])
    summaries={name:read(base/name/'summary.json') for name in folders[1:6]}
    if len({s['initial_adapter_fingerprint'] for s in summaries.values()})!=1:
        raise ValueError('Different adapter initialization')
    for a,b in ((folders[1],folders[2]),(folders[4],folders[5])):
        x=torch.load(base/a/'step_00096.pt',weights_only=True)
        y=torch.load(base/b/'step_00096.pt',weights_only=True)
        if [(h['image_id'],h['flip']) for h in x['history']]!=[(h['image_id'],h['flip']) for h in y['history']]:
            raise ValueError('Different optimization schedule')
    video_counts={}
    for label,folder in (('plain',base/'prompt_feature_video_v1'),('ranked',base/'prompt_feature_ranked_video_v1')):
        cp=read(folder/'progress.json')
        validate_progress(folder,cp)
        eligible=0
        for i in range(42):
            r=read(folder/f'frame_{i:03d}.json')
            with np.load(folder/f'raw_{i:03d}.npz',allow_pickle=False) as raw:
                h,p=raw['heatmaps'],raw['prompts']
                if not np.array_equal(h[0,0],h[0,1]) or not np.array_equal(h[1,0],h[1,1]) or not np.array_equal(raw['swapped'],h[2,::-1]):
                    raise ValueError('Condition control/swap mismatch')
                expected,n=gaussian_prompts(r['anchors'],r['metadata']['input_center'],r['metadata']['input_scale'])
                if not np.array_equal(p,expected) or n!=r['prompt_counts']:
                    raise ValueError('Video prompt mismatch')
            for row,n in enumerate(r['prompt_counts']):
                eligible+=n>=2
                for arm,preds in r['predictions'].items():
                    if (preds[row]['xy'] is None)!=(n<2) or preds[row]['identity_verified'] or preds[row]['measurement_eligible']:
                        raise ValueError('Missing prompt or approval contract changed')
            other=read(base/('prompt_feature_ranked_video_v1' if label=='plain' else 'prompt_feature_video_v1')/f'frame_{i:03d}.json')
            if any(r[k]!=other[k] for k in ('box','anchors','metadata','prompt_counts')):
                raise ValueError('Video ablation inputs changed')
        video_counts[label]=dict(frames=42,eligible_athlete_times=eligible,withheld_athlete_times=84-eligible)
        for page in range(7):
            sheet=Image.new('RGB',(1500,1575),'white')
            for slot in range(6):
                with Image.open(folder/f'compare_{page*6+slot:03d}.jpg') as p:
                    p.thumbnail((750,525))
                    sheet.paste(p,((slot%2)*750,(slot//2)*525))
            sheet.save(args.output/f'{label}_sheet_{page}.jpg',quality=95)
    for page in range(4):
        sheet=Image.new('RGB',(1200,900),'white')
        for slot in range(6):
            i=page*6+slot
            if i<20:
                with Image.open(cache/f'input_{i:03d}.png') as p:
                    sheet.paste(p,((slot%2)*600,(slot//2)*300))
        sheet.save(args.output/f'inputs_{page}.jpg',quality=95)
    for clip in range(2):
        sequence=[]
        for i in range(clip*21,(clip+1)*21):
            sheet=Image.new('RGB',(1000,720),'white')
            frame=read(base/'prompt_feature_video_v1'/f'frame_{i:03d}.json')['frame']
            for col,(label,name) in enumerate((('Upper-conditioned','prompt_feature_video_v1'),('Plus weak ownership loss','prompt_feature_ranked_video_v1'))):
                with Image.open(base/name/f'compare_{i:03d}.jpg') as p:
                    p=p.crop((1000,30,1500,1015))
                    p.thumbnail((485,680))
                    sheet.paste(p,(col*500+(500-p.width)//2,35))
                ImageDraw.Draw(sheet).text((col*500+8,8),f'{label} | frame {frame} | UNVERIFIED',fill='black')
            sequence.append(sheet)
        sequence[0].save(args.output/f'clip_{clip}.gif',save_all=True,append_images=sequence[1:],duration=300,loop=0,optimize=False)
    result=dict(public_counts=counts,video_counts=video_counts,actual_adapter_optimizer_history_resume_exact=True,
                same_initialization=True,same_training_order=True,weak_labels_not_ground_truth=True,
                accuracy=None,independent_validation=False,automatic_deployment=False,
                source_sha={name:digest(base/name/'progress.json') for name in folders},
                files={p.name:digest(p) for p in args.output.iterdir() if p.is_file()})
    atomic_json(args.output/'audit.json',result)
    print(counts,video_counts)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())
