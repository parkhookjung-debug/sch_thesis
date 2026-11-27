"""Check initial-control decisions/rankings across the two installed CPU runtimes."""
import argparse
from pathlib import Path
import numpy as np
import torch
from heel_setup_geometry_probe_v1 import read,sha,write
from lower_owner_supervised_prepare_v20 import verify
from lower_owner_supervised_train_v20 import samples
from lower_owner_supervised_v20 import ARMS,DIMS,SETTINGS,OwnerKindHead


def audit(phase):
    plan=verify(phase);data=samples(phase);old=read(phase/'zero_update_control/predictions.json');torch.set_num_threads(1)
    new=[];predictions=[];max_error=0.;sign_changes=kind_changes=rank_changes=0
    for fold in plan['folds']:
        for arm in ARMS:
            models=[]
            for seed in SETTINGS['seeds']:
                state=torch.load(phase/'training'/fold['held_out_source']/arm/str(seed)/'state_000.pt',map_location='cpu',weights_only=True)
                m=OwnerKindHead(DIMS[arm]);m.load_state_dict(state['model']);models.append((m,state))
            for role in ('gt','candidates'):
                for r in data[role]:
                    if r['frame'] not in fold['test_frames']:continue
                    index=r.get('reference_index',r.get('candidate_index'));baseline=next(x for x in old if x['frame']==r['frame'] and x['arm']==arm and x['role']==role and x['index']==index)
                    values=[]
                    for m,state in models:
                        with torch.no_grad():o,k=m(r['x'][arm][None],state['mean'],state['scale'])
                        values.append((float(o[0]),k[0].tolist()))
                    owner=sum(v[0] for v in values)/len(values);kind=torch.tensor([v[1] for v in values]).mean(0).tolist()
                    error=max(abs(owner-baseline['owner_logit']),max(abs(a-b) for a,b in zip(kind,baseline['kind_logits'])));max_error=max(max_error,error)
                    sign_changes+=int((owner>0)!=(baseline['owner_logit']>0));kind_changes+=int(np.argmax(kind)!=np.argmax(baseline['kind_logits']))
                    predictions.append(dict(baseline,owner_logit=owner,kind_logits=kind,
                        seed_logits=[dict(seed=seed,owner_logit=v[0],kind_logits=v[1]) for seed,v in zip(SETTINGS['seeds'],values)]))
                    new.append(dict(frame=r['frame'],arm=arm,role=role,index=index,kind=r['point']['kind'],owner_logit=owner,old_owner_logit=baseline['owner_logit']))
    for frame in {r['frame'] for r in new}:
        for arm in ARMS:
            for kind in ('knee','ankle'):
                rows=sorted((r for r in new if r['frame']==frame and r['arm']==arm and r['role']=='candidates' and r['kind']==kind),key=lambda x:x['index'])
                if not np.array_equal(np.argsort([r['owner_logit'] for r in rows],kind='stable'),np.argsort([r['old_owner_logit'] for r in rows],kind='stable')):
                    rank_changes+=1
    write(phase/'zero_update_control/same_runtime_predictions.json',predictions)
    write(phase/'zero_update_control/runtime_parity.json',dict(torch=str(torch.__version__),checked_rows=len(new),maximum_logit_absolute_difference=max_error,
        owner_sign_mismatches=sign_changes,kind_argmax_mismatches=kind_changes,within_kind_candidate_ranking_mismatches=rank_changes,optimizer_updates=0,
        main_control_uses_same_torch211_runtime_as_trained_predictions=True,
        original_control_runtime='torch2.1 CPU',comparison_runtime='torch2.11 CPU'))
    print(read(phase/'zero_update_control/runtime_parity.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);audit(p.parse_args().phase)
