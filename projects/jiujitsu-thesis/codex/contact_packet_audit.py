"""Render full-body publisher projections and audit their single-view candidate contract."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from contact_projection_loader import load_packet, require_trainable
from recovery_probe import atomic_json, digest

EDGES=((5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16))


def run(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Use empty audit output')
    pairs=load_packet(args.packet)
    args.output.mkdir(parents=True,exist_ok=True)
    diagnostics=[]
    for i,(row,tensors) in enumerate(pairs):
        try:
            require_trainable(tensors)
        except ValueError:
            pass
        else:
            raise ValueError('Candidate-only training rejection failed')
        with Image.open(args.packet/row['image_file']) as source:
            rgb=source.convert('RGB')
        boxes=np.asarray([s['publisher_mesh_box_xyxy'] for s in row['subjects']])
        low=boxes[:,:2].min(0); high=boxes[:,2:].max(0)
        margin=.1*max(high-low)
        x0,y0=np.maximum(0,np.floor(low-margin)).astype(int)
        x1,y1=np.minimum([rgb.width,rgb.height],np.ceil(high+margin)).astype(int)
        if x1<=x0 or y1<=y0:
            raise ValueError('No in-image crop')
        overlay=rgb.copy(); draw=ImageDraw.Draw(overlay)
        for person,color in enumerate(('red','cyan')):
            xy=tensors['xy'][person]; avail=tensors['candidate_available'][person]
            for a,b in EDGES:
                if avail[a] and avail[b]:
                    draw.line([tuple(xy[a]),tuple(xy[b])],fill=color,width=5)
            for j in range(5,17):
                if avail[j]:
                    x,y=xy[j]
                    draw.ellipse((x-7,y-7,x+7,y+7),fill=color)
                    draw.text((x+8,y+3),str(j),fill=color)
        sheet=Image.new('RGB',(1500,850),'white')
        for col,image in enumerate((rgb,overlay)):
            tile=image.crop((int(x0),int(y0),int(x1),int(y1)))
            tile.thumbnail((735,750))
            sheet.paste(tile,(col*750+(750-tile.width)//2,55))
        ImageDraw.Draw(sheet).text((10,10),f"{i:02d} | {row['source']['sequence']} frame {row['source']['frame']} | cam01 only",fill='black')
        ImageDraw.Draw(sheet).text((10,30),'Publisher projection, NOT verified visible joints. Red aria01, cyan aria02. Shoulder/arm/hip/knee/ankle.',fill='black')
        ImageDraw.Draw(sheet).text((10,823),'No nose/eyes/ears/heel/toe mapping. All optimization weights ZERO; source IDs are not global athlete IDs.',fill='black')
        sheet.save(args.output/f'body_{i:02d}.jpg',quality=95)
        np.savez_compressed(args.output/f'input_{i:02d}.npz',**{k:v for k,v in tensors.items() if isinstance(v,np.ndarray)})
        diagnostics.append(dict(index=i,source=row['source'],in_image_body_candidates=int(tensors['candidate_available'].sum()),
                                in_image_lower_candidates=int(tensors['candidate_available'][:,11:17].sum()),
                                nonzero_training_weights=int(np.count_nonzero(tensors['loss_weights'])),
                                crop=[int(x0),int(y0),int(x1),int(y1)]))
    for page in range((len(pairs)+3)//4):
        sheet=Image.new('RGB',(1500,850),'white')
        for slot in range(4):
            i=page*4+slot
            if i<len(pairs):
                with Image.open(args.output/f'body_{i:02d}.jpg') as tile:
                    tile.thumbnail((750,425))
                    sheet.paste(tile,((slot%2)*750,(slot//2)*425))
        sheet.save(args.output/f'sheet_{page:02d}.jpg',quality=95)
    atomic_json(args.output/'audit.json',dict(source_checkpoint_sha256=digest(args.packet/'checkpoint.json'),
        rows=diagnostics,trainable_samples=0,optimizer_updates=0,accuracy=None,
        source_groups=sorted({t['group'] for _,t in pairs}),
        code_sha={n:digest(Path(__file__).with_name(n)) for n in ('contact_packet_audit.py','contact_projection_loader.py')},
        files={p.name:digest(p) for p in args.output.iterdir() if p.is_file()}))
    print('Single-view candidate samples:',len(pairs),'; training rejected for every sample; no model inference')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())
