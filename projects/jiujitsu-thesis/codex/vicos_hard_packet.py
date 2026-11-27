"""Separate mask-failure exclusions from unresolved point ownership; no training."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from expanded_weak_train import select_rows
from maskpose_probe import EDGES
from publisher_weak_data import checked_path,weak_targets23
from recovery_probe import atomic_json,digest,read
from weak_adaptation import validate_scope


def mask_only_ids(point_review,mask_review):
    if (point_review['source_progress_sha256']!=mask_review['source_progress_sha256']
            or not set(point_review['excluded_images'])<=set(mask_review['excluded_images'])):
        raise ValueError('Changed source or lost point-ownership exclusions')
    for review in (point_review,mask_review):
        if (review.get('reviewer_kind')!='AI_developer_nonblind_exclusion_only_not_expert_GT'
                or review.get('coordinates_edited') is not False
                or review.get('independent_ground_truth') is not False):
            raise ValueError('Wrong review scope')
    return sorted(set(mask_review['excluded_images'])-set(point_review['excluded_images']))


def run(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Use empty output')
    packet=args.root/'data/external/vicos_bjj_v1/expansion_v1'
    point_path=args.root/'config/weak_expansion_review_v2.json'
    mask_path=args.root/'config/mask_training_review_v1.json'
    scope_path=args.root/'config/weak_training_scope_v1.json'
    validate_scope(read(scope_path))
    point_review,mask_review=read(point_path),read(mask_path)
    ids=mask_only_ids(point_review,mask_review)
    source_rows=select_rows(packet,point_review)
    rows=[r for r in source_rows if r['image_id'] in ids]
    if len(ids)!=6 or len(rows)!=12 or set(ids)!={r['image_id'] for r in rows}:
        raise ValueError('Expected six mask-only exclusions')
    args.output.mkdir(parents=True,exist_ok=True)
    summary=[]
    for index,key in enumerate(ids):
        pair=sorted([r for r in rows if r['image_id']==key],key=lambda r:r['sample_id'])
        if len(pair)!=2 or pair[0]['image_sha256']!=pair[1]['image_sha256']:
            raise ValueError('Pair source mismatch')
        image_path=checked_path(packet.resolve(),pair[0]['image_file'])
        if digest(image_path)!=pair[0]['image_sha256']:
            raise ValueError('Changed source image')
        with Image.open(image_path) as image:
            image=image.convert('RGB')
        overlay=image.copy(); draw=ImageDraw.Draw(overlay)
        xy=[]; masks=[]; reasons=[]
        for i,row in enumerate(pair):
            coords,weights,why=weak_targets23(row,.5)
            xy.append(coords[0]); masks.append(weights[0]); reasons.append(why)
            color=('red','cyan')[i]
            for a,b in EDGES:
                if weights[0,a] and weights[0,b]:
                    draw.line([tuple(coords[0,a]),tuple(coords[0,b])],fill=color,width=3)
            for j in np.flatnonzero(weights[0]):
                x,y=coords[0,j]
                draw.ellipse((x-4,y-4,x+4,y+4),fill=color)
                draw.text((x+5,y),str(j),fill=color)
        canvas=Image.new('RGB',(1500,800),'white')
        for col,tile in enumerate((image,overlay)):
            tile.thumbnail((735,690))
            canvas.paste(tile,(col*750+(750-tile.width)//2,60))
        ImageDraw.Draw(canvas).text((10,10),f'{key} | Original / retained publisher weak points | NOT verified ownership',fill='black')
        ImageDraw.Draw(canvas).text((10,32),'Mask failure is not a point-quality approval. Prior point exclusions unchanged; no coordinates edited.',fill='black')
        canvas.save(args.output/f'case_{index:02d}.jpg',quality=95)
        weights=np.stack(masks)
        upper=[int(w[[0,5,6]].sum()) for w in weights]
        row=dict(image_id=key,source_rows=pair,prior_mask_exclusion=mask_review['excluded_images'][key],
                 weak_selection_reasons=reasons,weak_body_points=int(weights.sum()),
                 weak_lower_points=int(weights[:,11:17].sum()),upper_prompt_counts=upper,
                 shared_crop_prompt_eligible=min(upper)>=2,identity_verified=False,
                 optimization_authorized=False,independent_ground_truth=False)
        atomic_json(args.output/f'case_{index:02d}.json',row)
        np.savez_compressed(args.output/f'candidate_{index:02d}.npz',xy=np.stack(xy),
                            prior_weak_selection=weights,approved_loss_weights=np.zeros_like(weights))
        summary.append({k:v for k,v in row.items() if k not in ('source_rows','weak_selection_reasons')})
    for page in range(2):
        sheet=Image.new('RGB',(1500,1200),'white')
        for slot in range(3):
            with Image.open(args.output/f'case_{page*3+slot:02d}.jpg') as tile:
                tile.thumbnail((1500,400))
                sheet.paste(tile,((1500-tile.width)//2,slot*400))
        sheet.save(args.output/f'sheet_{page}.jpg',quality=95)
    atomic_json(args.output/'audit.json',dict(cases=summary,point_exclusions_preserved=sorted(point_review['excluded_images']),
        optimizer_updates=0,accuracy=None,training_authorized=False,
        provenance={str(p.relative_to(args.root)):digest(p) for p in (point_path,mask_path,scope_path,packet/'progress.json')},
        code_sha256=digest(Path(__file__)),files={p.name:digest(p) for p in args.output.iterdir() if p.is_file()}))
    print('Mask-only candidates:',len(ids),'; prior weak body:',sum(r['weak_body_points'] for r in summary),
          '; lower:',sum(r['weak_lower_points'] for r in summary),'; prompt eligible:',sum(r['shared_crop_prompt_eligible'] for r in summary),
          '; still not approved training labels')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())
