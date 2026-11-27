"""Scientific confusion-matrix figure for the sealed, non-promoted models."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from heel_setup_geometry_probe_v1 import read, sha, write


def run(out):
    result=read(out/'comparison.json')
    conditions=['old_only','add_new_BJJ','add_new_BJJ_and_Sambo']
    titles=['Old training only','New BJJ training added','New BJJ + Sambo training added']
    fig,axes=plt.subplots(1,3,figsize=(12,4.8),layout='constrained')
    for ax,condition,title in zip(axes,conditions,titles):
        rows=[s for s in result['summaries'] if s['condition']==condition and s['arm']=='single_frame']
        if len(rows)!=3 or len({str(s['primary']['windows']['confusion']) for s in rows})!=1:
            raise ValueError('Figure requires the three actual seed results to agree')
        c=np.array(rows[0]['primary']['windows']['confusion'])
        fractions=c/c.sum(axis=1,keepdims=True)
        ax.imshow(fractions,cmap='Greys',vmin=0,vmax=1)
        for a in range(2):
            for b in range(2):
                ax.text(b,a,f'{c[a,b]}\n({fractions[a,b]:.1%})',ha='center',va='center',fontsize=13,
                        color='white' if fractions[a,b]>.5 else '#111111')
        ax.set_xticks([0,1],['No heel grip','Heel grip'])
        ax.set_yticks([0,1],['No heel grip','Heel grip'])
        ax.set_xlabel('Model output',fontsize=11); ax.set_ylabel('Human-confirmed state',fontsize=11)
        ax.set_title(title,fontsize=11,pad=12)
        ax.spines[['top','right','left','bottom']].set_visible(False)
    fig.suptitle('Adding data did not establish useful state discrimination',fontsize=15)
    fig.supxlabel('Fixed old evaluation: 72 overlapping windows / 2 source groups. '
                  'Single-frame heads; all 3 seeds agree. Development only.',fontsize=10)
    path=out/'confusion_v40.png'
    if path.exists(): raise ValueError('Figure already exists; preserve it')
    fig.savefig(path,dpi=150); plt.close(fig)
    write(out/'figure_receipt.json',dict(code_sha256=sha(Path(__file__)),
        input_sha256=sha(out/'comparison.json'),image_sha256=sha(path),
        independent_test=False,optimizer_steps=0,annotation_writes=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); a=p.parse_args(); run(a.output)
