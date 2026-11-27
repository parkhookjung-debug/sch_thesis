"""Post-hoc attention and changed-decision diagnostic; never relabel or tune."""
import argparse
from pathlib import Path
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write


def run(tokens,comparison,out):
    plan=read(comparison/'data_plan.json');result=read(comparison/'comparison.json')
    a=np.load(tokens/'tiles.npy',allow_pickle=False)
    cosine=((a.sum(1)**2).sum(1)-35)/(35*34);rows=[]
    for seed in result['protocol']['seeds']:
        for condition in result['protocol']['conditions'][1:]:
            changes=[];maximum=[];entropy=[]
            for ordinal,fold in enumerate(plan['folds']):
                old=comparison/'jobs'/str(seed)/'v54_frozen'/str(ordinal)
                new=comparison/'jobs'/str(seed)/condition/str(ordinal)
                p=np.load(old/'predictions.npy',allow_pickle=False);q=np.load(new/'predictions.npy',allow_pickle=False)
                attention=np.load(new/'attention.npy',allow_pickle=False)
                maximum.extend(attention.max(1).tolist());entropy.extend((-(attention*np.log(np.maximum(attention,1e-30))).sum(1)).tolist())
                for pos,i in enumerate(fold['held']):
                    if p[pos]!=q[pos]:
                        u=plan['units'][i]
                        changes.append(dict(index=i,key=u['key'],clip=u['clip'],source_group=u['source_group'],
                            reference_time_s=u['reference_time_s'],submitted_target=plan['targets'][i],before=int(p[pos]),after=int(q[pos])))
            rows.append(dict(seed=seed,condition=condition,changed_centers=changes,
                corrected_centers=sum(c['submitted_target']==c['after'] for c in changes),
                newly_wrong_centers=sum(c['submitted_target']==c['before'] for c in changes),
                mean_max_tile_weight=float(np.mean(maximum)),mean_attention_entropy=float(np.mean(entropy))))
    out.mkdir(parents=True,exist_ok=True)
    write(out/'diagnostic.json',dict(schema='heel-spatial-diagnostic-v55',rows=rows,
        uniform_tile_weight=1/35,uniform_entropy=float(np.log(35)),
        within_window_tile_cosine_quantiles=np.quantile(cosine,[0,.25,.5,.75,1]).tolist(),
        comparison_sha256=sha(comparison/'comparison.json'),tiles_sha256=sha(tokens/'tiles.npy'),
        post_hoc_diagnostic=True,attention_is_not_contact_truth=True,optimizer_steps=0,annotation_writes=0))
    print([(r['seed'],r['condition'],len(r['changed_centers']),r['corrected_centers'],r['newly_wrong_centers']) for r in rows],flush=True)


if __name__=='__main__':
    stage=Path(__file__).resolve().parent
    p=argparse.ArgumentParser();p.add_argument('--tokens',type=Path,default=stage/'output/heel_spatial_tokens_v55')
    p.add_argument('--comparison',type=Path,default=stage/'output/heel_spatial_comparison_v55')
    p.add_argument('--output',type=Path,default=stage/'output/heel_spatial_diagnostic_v55');a=p.parse_args()
    run(a.tokens,a.comparison,a.output)
