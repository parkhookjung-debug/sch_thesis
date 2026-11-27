"""Readable AI-region sheet and weak-fit-only scientific comparison figure."""
import argparse
from pathlib import Path
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from recovery_probe import read,atomic_json,digest


def run(args):
    if args.output.exists():raise ValueError('Fresh preview output required')
    args.output.mkdir(parents=True)
    labels=read(args.labels)
    sheet=Image.new('RGB',(1280,1600),'white')
    for i,row in enumerate(labels['frames']):
        pic=Image.open(args.inspect/(row['image_id']+'_upper.png')).convert('RGB')
        draw=ImageDraw.Draw(pic)
        for owner,kind,x,y,radius in row['points']:
            color='#007d91' if owner==0 else '#c45500'
            draw.ellipse((x-radius,y-radius,x+radius,y+radius),outline=color,width=2)
            draw.text((x+4,y+4),f'{owner}:{kind}',fill=color,stroke_width=1,stroke_fill='white')
        for kind,x,y in row['uncertain']:
            draw.ellipse((x-8,y-8,x+8,y+8),outline='#777777',width=2)
            draw.text((x+4,y+4),'?:'+kind,fill='#555555',stroke_width=1,stroke_fill='white')
        x,y=(i%2)*640,(i//2)*400
        sheet.paste(pic,(x,y+40));d=ImageDraw.Draw(sheet)
        d.text((x+8,y+8),row['image_id']+' / AI approximate regions / side unknown / NOT expert GT',fill='black')
    sheet.save(args.output/'AI_training_regions.jpg',quality=95)
    base=read(args.experiment/'summary.json')['training_fit_only']
    extra=read(args.rank/'summary.json')['training_fit_only']
    rows=[base['frozen_grouped'],base['AI_regions'],base['AI_ownership'],extra]
    names=['Frozen','AI Regions','AI + Owner','Owner Only']
    colors=['#66727d','#007d91','#c45500','#33936c']
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for axis,key,title in zip(axes,['partial_region_mse','weak_ownership_margin'],['Partial-region MSE','Ownership Margin Loss']):
        values=[r[key] for r in rows]
        axis.bar(names,values,color=colors)
        axis.set_title(title+' (lower is better)',fontsize=11)
        axis.spines[['top','right']].set_visible(False)
        axis.tick_params(axis='x',labelsize=9)
        axis.set_ylim(0,max(values)*1.22)
        for i,v in enumerate(values):axis.text(i,v+max(values)*.025,f'{v:.4f}',ha='center',fontsize=9)
    fig.suptitle('Training Fit to AI Weak Labels Only - NOT Recognition Accuracy',fontsize=12)
    fig.savefig(args.output/'weak_fit_only.png',dpi=160);plt.close(fig)
    atomic_json(args.output/'manifest.json',dict(files={p.name:digest(p) for p in args.output.iterdir() if p.is_file()},
        labels_sha256=digest(args.labels),summary_sha256=digest(args.experiment/'summary.json'),
        rank_summary_sha256=digest(args.rank/'summary.json'),independent_accuracy=None))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--labels',type=Path,default=Path(__file__).with_name('ai_owner_seed_v1.json'))
    p.add_argument('--inspect',type=Path,required=True);p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--rank',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())
