"""Verify the current-mask crop ablation without interpreting consistency as accuracy."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from prompt_feature_adapter import gaussian_prompts
from prompt_feature_experiment import check_files
from prompt_feature_video import union_mask_boxes
from recovery_probe import atomic_json, digest, read
from tracked_pose_refine import PLAN
from torso_temporal import validate_progress


def run(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Use an empty audit directory')
    args.output.mkdir(parents=True,exist_ok=True)
    sam=args.root/'data/derived/two_athlete/tracked_pose_refine_v1/sam'
    validate_progress(sam,read(sam/'progress.json'),12)
    names=('prompt_feature_maskbox_v2','prompt_feature_ranked_maskbox_v2')
    fixed=('prompt_feature_video_v1','prompt_feature_ranked_video_v1')
    counts={}
    for name,old in zip(names,fixed):
        folder=args.base/name
        cp=read(folder/'progress.json')
        check_files(folder,cp)
        validate_progress(folder,cp,12)
        if cp['status']!='complete' or cp['provenance']['sam']!=digest(sam/'progress.json'):
            raise ValueError('Incomplete or different mask source')
        eligible=changed=0
        for i,source in enumerate(PLAN):
            r=read(folder/f'frame_{i:03d}.json')
            baseline=read(args.base/old/f'frame_{source:03d}.json')
            prior=read(sam/f'frame_{i:03d}.json')
            if (r['source_index']!=source or r['box']!=union_mask_boxes(prior,source)
                    or r['anchors']!=baseline['anchors'] or r['frame']!=baseline['frame']):
                raise ValueError('Crop/source mismatch')
            changed+=r['box']!=baseline['box']
            with np.load(folder/f'raw_{i:03d}.npz',allow_pickle=False) as raw:
                h=raw['heatmaps']
                if (not np.array_equal(h[0,0],h[0,1]) or not np.array_equal(h[1,0],h[1,1])
                        or not np.array_equal(raw['swapped'],h[2,::-1])):
                    raise ValueError('Control/swap mismatch')
                p,n=gaussian_prompts(r['anchors'],r['metadata']['input_center'],r['metadata']['input_scale'])
                if not np.array_equal(p,raw['prompts']) or n!=r['prompt_counts']:
                    raise ValueError('Prompt mismatch')
                if name==names[1]:
                    other=read(args.base/names[0]/f'frame_{i:03d}.json')
                    if any(r[k]!=other[k] for k in ('box','anchors','metadata','prompt_counts')):
                        raise ValueError('Ablation input mismatch')
                    with np.load(args.base/names[0]/f'raw_{i:03d}.npz',allow_pickle=False) as raw0:
                        for key in ('features','prompts'):
                            if not np.array_equal(raw[key],raw0[key]):
                                raise ValueError('Actual ablation input mismatch')
                        if not np.array_equal(h[0],raw0['heatmaps'][0]):
                            raise ValueError('Baseline output changed')
            for row,n in enumerate(r['prompt_counts']):
                eligible+=n>=2
                for predictions in r['predictions'].values():
                    pred=predictions[row]
                    if ((pred['xy'] is None)!=(n<2) or pred['identity_verified'] or pred['measurement_eligible']):
                        raise ValueError('Approval/withholding mismatch')
        counts[name]=dict(frames=12,eligible_athlete_times=eligible,withheld_athlete_times=24-eligible,
                          boxes_different_from_fixed=changed)
        for page in range(3):
            sheet=Image.new('RGB',(1500,1050),'white')
            for slot in range(4):
                with Image.open(folder/f'compare_{page*4+slot:03d}.jpg') as tile:
                    tile.thumbnail((750,525))
                    sheet.paste(tile,((slot%2)*750,(slot//2)*525))
            sheet.save(args.output/f'{name}_sheet_{page}.jpg',quality=95)
    # All panels use the same source frame; crop changes remain visibly explicit.
    for i,source in enumerate(PLAN):
        sheet=Image.new('RGB',(1500,1050),'white')
        for col,(name,index,title) in enumerate(((fixed[0],source,'Fixed crop + upper prompt'),
                                               (names[0],i,'Mask union crop + upper prompt'),
                                               (names[1],i,'Mask union + upper prompt + rank loss'))):
            with Image.open(args.base/name/f'compare_{index:03d}.jpg') as tile:
                sheet.paste(tile.crop((1000,30,1500,1015)),(col*500,35))
            ImageDraw.Draw(sheet).text((col*500+6,10),title,fill='black')
        r=read(args.base/names[0]/f'frame_{i:03d}.json')
        ImageDraw.Draw(sheet).text((8,1028),f"{r['video']} frame {r['frame']} | UNVERIFIED; no accuracy claim",fill='black')
        sheet.save(args.output/f'crop_compare_{i:03d}.jpg',quality=95)
    atomic_json(args.output/'audit.json',dict(counts=counts,accuracy=None,independent_validation=False,
        approval=False,source_sha={n:digest(args.base/n/'progress.json') for n in names+fixed},
        files={p.name:digest(p) for p in args.output.iterdir() if p.is_file()}))
    print(counts)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())
