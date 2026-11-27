"""Render previously licensed weak training frames for separate AI point review."""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw
from buctd_domain_data import select_pairs, training_pixels
from recovery_probe import atomic_json, digest

SELECTED=('0003712','0008130','0102694','0107048','0204401','0206961','0306728','0506778')


def run(root, output):
    if output.exists():
        raise ValueError('New inspection output required')
    output.mkdir(parents=True)
    pairs,provenance=select_pairs(root)
    rows=[]
    for pair in pairs:
        if pair['image_id'] not in SELECTED:
            continue
        rgb,boxes,xy,valid,condition=training_pixels(pair,False)
        img=Image.fromarray(rgb)
        raw=output/(pair['image_id']+'_raw.png');img.save(raw)
        draw=ImageDraw.Draw(img)
        for r,color in enumerate(('#007d91','#c45500')):
            for j in (0,5,6):
                if condition[r,j]:
                    x,y=xy[r,j]
                    draw.ellipse((x-4,y-4,x+4,y+4),fill=color)
                    draw.text((x+5,y),f'{r}:{j}',fill=color,stroke_width=1,stroke_fill='white')
        img.save(output/(pair['image_id']+'_upper.png'))
        rows.append(dict(image_id=pair['image_id'],raw_sha256=digest(raw),
            original_sha256=pair['image_sha256'],original_dimensions=[pair['rows'][0]['width'],pair['rows'][0]['height']],
            upper_xy=xy[:,:11].tolist(),upper_valid=condition[:,:11].tolist(),
            sample_ids=[r['sample_id'] for r in pair['rows']]))
    atomic_json(output/'manifest.json',dict(rows=rows,publisher_source=provenance,
        selection_before_new_model_output=True,coordinate_space='existing 640x360 letterbox',
        no_lower_prediction_overlay=True,not_ground_truth=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.root,a.output)
