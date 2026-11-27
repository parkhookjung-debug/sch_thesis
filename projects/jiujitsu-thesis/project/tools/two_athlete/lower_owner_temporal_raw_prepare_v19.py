"""Seed-source ablation registered after tracking coverage, before GT scoring."""
import argparse
from copy import deepcopy
from pathlib import Path
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from lower_owner_temporal_prepare_v19 import verify,image,BASE
from lower_owner_temporal_v19 import patch,validate_queries,LOWER


def raw_queries(pair,frame,offset):
    out=[]
    for slot,p in enumerate(pair['wholebody'] or []):
        for j,kind in LOWER.items():
            xy=np.asarray(p['xy'][j],float);s=p['scores'][j]
            if (not np.isfinite(xy).all() or not np.isfinite(s) or s<=0 or
                not 0<=xy[0]<640 or not 0<=xy[1]<360):continue
            desc=patch(frame,xy)
            if desc is None:continue
            out.append(dict(group=pair['task']['key'],start=offset,slot=slot,joint=j,kind=kind,
                xy=xy.tolist(),descriptor=desc,identity_verified=False,seed_anatomy_verified=False))
    return out


def prepare(source,phase):
    if (source/'analysis/summary.json').exists():raise ValueError('Do not register after GT scoring')
    original=verify(source);plan=deepcopy(original)
    if (phase/'plan.json').exists():verify(phase);return
    for t in plan['tasks']:
        if t['status'] not in ('eligible_prefix','no_lower_seeds'):continue
        queries=[q for q in t['queries'] if q['kind']=='upper']
        for key in t['past_pair_keys']:
            pair=read(BASE/'heel_event_fallback_v12/inference/cache'/(key+'.json'))
            offset=next(i for i,f in enumerate(t['prefix']) if f['native_index']==pair['task']['native_index'])
            queries.extend(raw_queries(pair,image(Path(t['prefix'][offset]['path'])),offset))
        validate_queries(queries,len(t['prefix']));t['queries']=queries
        t['status']='eligible_prefix' if any(q['kind']!='upper' for q in queries) else 'no_lower_seeds'
    plan['seed_source']='raw_current_rtmw_from_past_pair_no_agreement_gate'
    plan['registration_after_tracking_coverage_before_gt_scoring']=True
    plan['agreement_source_plan_sha256']=sha(source/'plan.json')
    plan['code_sha256'][Path(__file__).name]=sha(Path(__file__))
    phase.mkdir(parents=True,exist_ok=True);write(phase/'plan.json',plan)
    print(dict(eligible=sum(t['status']=='eligible_prefix' for t in plan['tasks']),
               lower_seeds={t['frame']['key']:sum(q['kind']!='upper' for q in t['queries']) for t in plan['tasks']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--phase',type=Path,required=True)
    a=p.parse_args();prepare(a.source,a.phase)
