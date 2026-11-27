"""Display-only upper prompt input panels and complete four-panel comparisons."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
import upper_robust_v1 as exp
from recovery_probe import read, digest, atomic_json
from buctd_domain import verify
from rotation_occlusion_review_v1 import render


def run(a):
    prov,_,packet=exp.contract(a);verify(a.run/'inputs',prov)
    a.preview_output.mkdir(parents=True,exist_ok=True)
    for index in (0,16,28,34):
        canvas=Image.new('RGB',(1728,828),'white');d=ImageDraw.Draw(canvas)
        for col,variant in enumerate(('clean','noisy','stress')):
            row=torch.load(a.run/'inputs'/f'train_{index:03d}_{variant}.pt',weights_only=True)
            for owner in range(2):
                tensor=row['tensor'][owner].numpy()
                rgb=(tensor[:3].transpose(1,2,0)*np.array([.229,.224,.225])+np.array([.485,.456,.406]))*255
                condition=tensor[3:].transpose(1,2,0)
                rgb=np.clip(rgb,0,255).astype('uint8');condition=np.clip(condition,0,255).astype('uint8')
                combined=np.concatenate((rgb,condition),axis=1)
                im=Image.fromarray(combined)
                x=col*576;y=owner*414
                canvas.paste(im,(x,y+30))
                d.text((x+6,y+6),f"{row['image_id']} | owner {owner} | {variant} RGB + upper",fill='black')
        canvas.save(a.preview_output/f'inputs_{index:03d}.jpg',quality=95)
    cases=[(f'old_{i:03d}',packet['tasks'][i]['image']) for i in (2,11,20,23,32,41)]
    cases += [(f"demo_{r['frame']:06d}",str(a.demo_intake/r['file'])) for r in read(a.demo_upper/'upper.json')['rows'] if r['eligible']]
    for key,path in cases:
        doc=read(a.run/f'{key}.json')
        for variant,conditions in doc['conditions'].items():
            display={**conditions,'original RGB / no prediction':[]}
            render(Image.open(path).convert('RGB'),display).save(a.preview_output/f'{key}_{variant}.jpg',quality=95)
    atomic_json(a.preview_output/'preview.json',dict(contract=prov,summary_sha256=digest(a.run/'summary.json'),
        display_only=True,new_model_forwards=0,independent_accuracy=None,
        files={p.name:digest(p) for p in a.preview_output.glob('*.jpg')},code_sha256=digest(Path(__file__))))


if __name__=='__main__':
    p=exp.defaults();p.add_argument('--preview-output',type=Path,default=Path('output/upper_robust_preview_v1'))
    run(p.parse_args())
