"""Deterministic region contact sheets; visualization is not human truth."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from heel_setup_geometry_probe_v1 import read,sha,write


def run(out):
    tasks=read(out/'method_plan.json')['tasks'];regions=read(out/'regions.json')
    by_index={r['index']:r for r in regions}
    folder=out/'previews';folder.mkdir(exist_ok=True)
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',17)
    snapshots=[]
    for ref,clip in sorted({(t['reference_set'],t['clip']) for t in tasks}):
        selected=[t for t in tasks if t['reference_set']==ref and t['clip']==clip]
        slots=np.linspace(0,len(selected)-1,4).astype(int)
        sheet=Image.new('RGB',(960,1200),'white');draw=ImageDraw.Draw(sheet)
        for ordinal,j in enumerate(slots):
            task=selected[j];r=by_index[task['index']];row=task['center']
            if sha(Path(row['image']))!=row['image_sha256']:raise ValueError('Preview source changed')
            y=ordinal*300
            with Image.open(row['image']) as image:
                full=image.convert('RGB');marked=full.copy()
                if r['effective_crop']:ImageDraw.Draw(marked).rectangle(r['bounds'],outline='#009999',width=4)
                crop=full.crop(r['bounds']) if r['effective_crop'] else full.copy();crop.thumbnail((480,270))
                sheet.paste(marked.resize((480,270)),(0,y+25))
                sheet.paste(crop,(480+(480-crop.width)//2,y+25+(270-crop.height)//2))
            label='context hypothesis, NOT verified contact' if r['effective_crop'] else 'full scene fallback'
            draw.text((6,y+2),f"{clip} {task['reference_time_s']:.2f}s | {label}",font=font,fill='black')
            snapshots.append(dict(reference_set=ref,clip=clip,index=task['index'],effective_crop=r['effective_crop']))
        path=folder/(ref+'_'+clip+'.png')
        if path.exists():
            with Image.open(path) as image:
                if not np.array_equal(np.array(image),np.array(sheet)):raise ValueError('Frozen preview changed')
        else:sheet.save(path)
    write(out/'preview_receipt.json',dict(regions_sha256=sha(out/'regions.json'),snapshots=snapshots,
        files={p.name:sha(p) for p in folder.glob('*.png')},human_labels=False,accuracy=None))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
