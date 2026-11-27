"""Score zero-update logits produced with the same runtime as trained heads."""
import argparse
from pathlib import Path
from collections import Counter
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from lower_owner_supervised_prepare_v20 import verify,PARTIAL
from lower_owner_supervised_score_v20 import decode
from lower_owner_evaluate_v16 import evaluate


def score(phase):
    plan=verify(phase);folder=phase/'zero_update_control/same_runtime';folder.mkdir(exist_ok=True)
    source=phase/'zero_update_control/same_runtime_predictions.json';rows=read(source)
    previous={r['frame']['key']:r for r in read(PARTIAL/'analysis/frames.json')};oracle={a:Counter() for a in ('local','upper_route')};automatic={a:Counter() for a in oracle};frames=[]
    for r in plan['records']:
        key=r['key'];original=previous[key]['methods']['partial_rtmw']['predictions'];mapping={int(k):v for k,v in r['fixed_input_owner_mapping'].items()};methods={}
        for arm in oracle:
            for x in (x for x in rows if x['frame']==key and x['arm']==arm and x['role']=='gt'):
                oracle[arm].update(dict(points=1,owner_correct=int((x['owner_logit']>0)==bool(x['owner_target'])),kind_correct=int(np.argmax(x['kind_logits'])==x['kind_target'])))
            logits=[x['owner_logit'] for x in sorted((x for x in rows if x['frame']==key and x['arm']==arm and x['role']=='candidates'),key=lambda x:x['index'])]
            pred=decode(original,logits);owned=evaluate(r['reference']['points'],pred,mapping,10.,True)
            automatic[arm].update(dict(reference_points=len(r['reference']['points']),owner_hits=owned['hits'],reassigned=sum(p['slot']!=p['input_slot'] for p in pred)))
            methods[arm]=dict(predictions=pred,owner=owned)
        frames.append(dict(frame=r['frame'],image=r['image'],methods=methods))
    write(folder/'frames.json',frames);write(folder/'summary.json',dict(automatic={a:dict(v) for a,v in automatic.items()},conditional={a:dict(v) for a,v in oracle.items()},
        control_logits_torch_runtime='2.11 CPU, same as trained predictions',source_prediction_sha256=sha(source),
        optimizer_updates=0,protocol_after_first_trained_score=True,independent_test=False,model_promoted=False))
    print(read(folder/'summary.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);score(p.parse_args().phase)
