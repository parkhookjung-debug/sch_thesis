"""Immutable post-hoc control contrasts; never fed into inference or training."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_mask_candidates_probe_v69 import check
from heel_mask_candidates_v69 import CONDITIONS


def diagnose(out):
    plan=check(out)
    protected={n:sha(out/n) for n in ('plan.json','inference_receipt.json','prediction_receipt.json',
        'predictions.json','scored_frames.json','summary.json','result_receipt.json')}
    rows=read(out/'scored_frames.json'); counts=Counter(); contrasts=[]; inputs=[]
    for r in rows:
        key=r['frame']['key']
        if r['reference']['owner_reference_eligible']:
            for radius,field in ((10,'owner'),(20,'owner20')):
                for baseline in ('input_rtmw','no_mask','geometry_025','appearance_current_025'):
                    old={p['reference'] for p in r['methods'][baseline][field]['matches']}
                    new={p['reference'] for p in r['methods']['appearance_history_025'][field]['matches']}
                    counts[f'{baseline}_gained_{radius}px']+=len(new-old)
                    counts[f'{baseline}_lost_{radius}px']+=len(old-new)
                    contrasts.append(dict(frame=key,radius_px=radius,baseline=baseline,
                        candidate='appearance_history_025',gained=sorted(new-old),lost=sorted(old-new)))
        if r['torso_gate']:
            original=np.load(out/'cache'/(key+'_no_mask_inputs.npy'),allow_pickle=False)
            counts['pair_frames']+=1
            counts['torso_gate_rejected_slots']+=sum(not p['consistent'] for p in r['torso_gate'])
            counts['same_current_history_candidate_lists']+=r['methods']['appearance_current_025']['predictions']==r['methods']['appearance_history_025']['predictions']
            changes={}
            for condition in list(CONDITIONS)[1:]:
                actual=np.load(out/'cache'/(key+'_'+condition+'_inputs.npy'),allow_pickle=False)
                delta=np.abs(actual-original)
                changes[condition]=dict(changed_values=int(np.count_nonzero(delta)),
                    mean_abs_normalized_delta=float(delta.mean()),max_abs_normalized_delta=float(delta.max()))
            inputs.append(dict(frame=key,actual_input_contrasts=changes))
    if any(sha(out/n)!=h for n,h in protected.items()): raise ValueError('Frozen results changed')
    write(out/'diagnostic.json',dict(schema='heel-mask-candidate-posthoc-v69',counts=dict(counts),
        owner_contrasts=contrasts,actual_inputs=inputs,protected_outputs=protected,
        diagnostic_code_sha256=sha(Path(__file__)),posthoc=True,used_for_prediction=False,
        thresholds_changed=False,annotation_writes=0,training_steps=0,model_promoted=False,
        independent_test=False,reference_revision=plan['reference_revision']))
    print(dict(diagnostic_counts=dict(counts),model_promoted=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True)
    diagnose(p.parse_args().output)
