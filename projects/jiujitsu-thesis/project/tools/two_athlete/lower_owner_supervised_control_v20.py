"""Post-result zero-update ablation; identical normalization and capacity decoder."""
import argparse
from pathlib import Path
from collections import Counter
import torch
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from lower_owner_supervised_prepare_v20 import verify,PARTIAL
from lower_owner_supervised_train_v20 import samples
from lower_owner_supervised_v20 import ARMS,DIMS,SETTINGS,OwnerKindHead
from lower_owner_supervised_score_v20 import decode
from lower_owner_evaluate_v16 import evaluate


def control(phase):
    plan=verify(phase);data=samples(phase);torch.set_num_threads(1)
    folder=phase/'zero_update_control';folder.mkdir(exist_ok=True)
    write(folder/'plan.json',dict(protocol='post-training-score diagnostic, not preregistered',
        optimizer_updates=0,normalization='identical training-fold statistics as step100',
        same_fixed_seeds=SETTINGS['seeds'],capacity_decoder_sha256=sha(Path(__file__).with_name('lower_owner_supervised_score_v20.py')),
        original_summary_sha256=sha(phase/'analysis/summary.json'),code_sha256=sha(Path(__file__))))
    scored=[];fit=[]
    for fold in plan['folds']:
        for arm in ARMS:
            models=[]
            for seed in SETTINGS['seeds']:
                sub=phase/'training'/fold['held_out_source']/arm/str(seed);cp=read(sub/'progress.json')
                before=torch.load(sub/'state_000.pt',map_location='cpu',weights_only=True)
                after=torch.load(sub/cp['checkpoint'],map_location='cpu',weights_only=True)
                if not torch.equal(before['mean'],after['mean']) or not torch.equal(before['scale'],after['scale']):raise ValueError('Normalization mismatch')
                m=OwnerKindHead(DIMS[arm]);m.load_state_dict(before['model']);m.eval();models.append((seed,m,before['mean'],before['scale']))
                trained=OwnerKindHead(DIMS[arm]);trained.load_state_dict(after['model']);trained.eval()
                rr=[r for r in data['gt'] if r['frame'] in fold['train_frames']]
                x=torch.stack([r['x'][arm] for r in rr])
                with torch.no_grad():own,joint=trained(x,after['mean'],after['scale'])
                fit.append(dict(fold=fold['held_out_source'],arm=arm,seed=seed,points=len(rr),
                    train_owner_correct=sum((v>0)==bool(r['owner_target']) for v,r in zip(own.tolist(),rr)),
                    train_kind_correct=sum(int(v)==r['kind_target'] for v,r in zip(joint.argmax(1).tolist(),rr))))
            for role in ('gt','candidates'):
                for r in data[role]:
                    if r['frame'] not in fold['test_frames']:continue
                    values=[]
                    if all(r['x'][a] is not None for a in ARMS):
                        for seed,m,mean,scale in models:
                            with torch.no_grad():o,k=m(r['x'][arm][None],mean,scale)
                            values.append(dict(seed=seed,owner_logit=float(o[0]),kind_logits=k[0].tolist()))
                    scored.append(dict(frame=r['frame'],arm=arm,role=role,index=r.get('reference_index',r.get('candidate_index')),
                        owner_logit=sum(v['owner_logit'] for v in values)/len(values) if values else None,
                        kind_logits=torch.tensor([v['kind_logits'] for v in values]).mean(0).tolist() if values else None,
                        owner_target=r.get('owner_target'),kind_target=r.get('kind_target'),seed_logits=values))
    previous={r['frame']['key']:r for r in read(PARTIAL/'analysis/frames.json')};oracle={a:Counter() for a in ARMS};automatic={a:Counter() for a in ARMS};frames=[]
    for r in plan['records']:
        key=r['key'];original=previous[key]['methods']['partial_rtmw']['predictions'];mapping={int(k):v for k,v in r['fixed_input_owner_mapping'].items()};methods={}
        for arm in ARMS:
            for row in (x for x in scored if x['frame']==key and x['arm']==arm and x['role']=='gt'):
                oracle[arm].update(dict(points=1,owner_correct=int(row['owner_logit'] is not None and (row['owner_logit']>0)==bool(row['owner_target'])),
                    kind_correct=int(row['kind_logits'] is not None and np.argmax(row['kind_logits'])==row['kind_target'])))
            logits=[x['owner_logit'] for x in sorted((x for x in scored if x['frame']==key and x['arm']==arm and x['role']=='candidates'),key=lambda x:x['index'])]
            pred=decode(original,logits);result=evaluate(r['reference']['points'],pred,mapping,10.,True)
            automatic[arm].update(dict(reference_points=len(r['reference']['points']),owner_hits=result['hits'],reassigned=sum(p['slot']!=p['input_slot'] for p in pred)))
            methods[arm]=dict(predictions=pred,owner=result)
        frames.append(dict(frame=r['frame'],image=r['image'],methods=methods))
    write(folder/'predictions.json',scored);write(folder/'frames.json',frames)
    write(folder/'summary.json',dict(conditional={a:dict(s) for a,s in oracle.items()},automatic={a:dict(s) for a,s in automatic.items()},
        training_fit=fit,additional_optimizer_updates=0,original_optimizer_updates=1200,
        protocol_after_first_trained_score=True,independent_test=False,model_promoted=False))
    print(read(folder/'summary.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);control(p.parse_args().phase)
