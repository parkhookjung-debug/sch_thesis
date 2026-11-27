"""Post-result simplicity control: one trainable bounded bias, no held tuning."""
import argparse
from pathlib import Path

import numpy as np

from heel_balanced_repeat_v37 import class_weights
from heel_contrast_ablation_v43 import score
from heel_guarded_residual_v47 import inputs,corrected_logits,transitions,PROTOCOL
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read,sha,write


def fit_bias(base,y,anchor):
    import torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    teacher=torch.tensor(np.asarray(base,np.float32));yy=torch.tensor(np.asarray(y,np.int64))
    weights=torch.tensor(class_weights(np.asarray(y,np.int64)));keep=torch.tensor(np.asarray(anchor,bool))
    if keep.shape!=(len(y),):raise ValueError('Training-only anchor required')
    bias=torch.nn.Parameter(torch.zeros(()));optimizer=torch.optim.Adam([bias],lr=PROTOCOL['lr'],weight_decay=PROTOCOL['weight_decay'])
    for _ in range(PROTOCOL['steps']):
        optimizer.zero_grad();logits,delta=corrected_logits(teacher,bias.expand(len(y)),True)
        loss=torch.nn.functional.cross_entropy(logits,yy,weight=weights)
        if keep.any():
            t=PROTOCOL['preservation_temperature']
            loss=loss+PROTOCOL['preservation_lambda']*torch.nn.functional.kl_div(
                torch.nn.functional.log_softmax(logits[keep]/t,dim=1),
                torch.nn.functional.softmax(teacher[keep]/t,dim=1),reduction='batchmean')*t*t
        if not torch.isfinite(loss):raise ValueError('Nonfinite bias control loss')
        loss.backward();optimizer.step()
    return float(bias.detach())


def run(root,out):
    import torch
    data,z,folds,teacher,protected=inputs(root)
    main=read(out/'comparison.json')
    for p,h in read(out/'data_plan.json')['protected'].items():
        if sha(Path(p))!=h:raise ValueError('Frozen main inputs changed')
    settings=dict(phase='post-result simplicity diagnostic, not pre-registered main experiment',
        original_protocol=PROTOCOL,parameters=1,held_truth_used_for_fitting=False,
        code_sha256=sha(Path(__file__)),main_comparison_sha256=sha(out/'comparison.json'),
        threshold_search=False,independent_test=False)
    write(out/'bias_control_plan.json',settings)
    summaries=[];updates=0
    for seed in PROTOCOL['seeds']:
        all_rows=[];all_p=[];all_base=[];per_group=[];same=[]
        for ordinal,fold in enumerate(folds):
            tr=fold['training']['add_contrast_BJJ'];held=fold['held']
            old=teacher/'jobs'/str(seed)/'temporal_mean'/'add_contrast_BJJ'/str(ordinal)
            receipt=read(old/'receipt.json')
            if receipt['train_indices']!=tr or receipt['held_indices']!=held:raise ValueError('Teacher split differs')
            base=data['x']['temporal_mean']@np.load(old/'weight.npy').T+np.load(old/'bias.npy')
            anchor=np.asarray([data['units'][i]['reference_set']=='old' for i in tr])&(base[tr].argmax(1)==data['y'][tr])
            job=out/'bias_jobs'/str(seed)/str(ordinal);job.mkdir(parents=True,exist_ok=True)
            if (job/'receipt.json').exists():
                record=read(job/'receipt.json')
                if record['plan_sha256']!=sha(out/'bias_control_plan.json') or record['train_indices']!=tr or record['held_indices']!=held:
                    raise ValueError('Bias control checkpoint differs')
                if sha(job/'predictions.npy')!=record['predictions_sha256']:raise ValueError('Bias control output differs')
                bias=record['raw_bias']
            else:bias=fit_bias(base[tr],data['y'][tr],anchor);updates+=100
            with torch.no_grad():ll,dd=corrected_logits(torch.from_numpy(base[held]),torch.full((len(held),),bias),True)
            pred=ll.numpy().argmax(1).astype(np.int64)
            if np.any(pred[np.abs(base[held,1]-base[held,0])>PROTOCOL['bound']]!=base[held].argmax(1)[np.abs(base[held,1]-base[held,0])>PROTOCOL['bound']]):
                raise ValueError('Bias control changed protected teacher decision')
            save_array(job/'predictions.npy',pred)
            write(job/'receipt.json',dict(plan_sha256=sha(out/'bias_control_plan.json'),seed=seed,group=fold['group'],
                train_indices=tr,held_indices=held,raw_bias=bias,actual_delta=float(dd[0]),parameters=1,
                optimizer_steps=100,predictions_sha256=sha(job/'predictions.npy'),teacher_updates=0))
            mlp=np.load(out/'jobs'/str(seed)/'bounded_motion_residual'/str(ordinal)/'predictions.npy')
            same.append(dict(group=fold['group'],different_predictions=int((pred!=mlp).sum())))
            all_rows.extend(held);all_p.extend(pred.tolist());all_base.extend(base[held].argmax(1).tolist())
            per_group.append(dict(group=fold['group'],scores=score(data,held,pred)))
        scores=score(data,all_rows,all_p);macro=[p['scores']['windows']['balanced_accuracy'] for p in per_group]
        summaries.append(dict(seed=seed,scores=scores,per_group=per_group,
            transitions=transitions(data['y'][all_rows],all_base,all_p),MLP_prediction_differences=same,
            group_macro_balanced_accuracy=float(np.mean([v for v in macro if v is not None]))))
    for p,h in protected.items():
        if sha(Path(p))!=h:raise ValueError('Prior input changed')
    write(out/'bias_control_result.json',dict(settings=settings,summaries=summaries,optimizer_steps_total=900,
        teacher_updates=0,encoder_updates=0,independent_test=False,promoted_model=False))
    print(dict(complete=True,optimizer_steps_this_run=updates,optimizer_steps_total=900,
        differences_from_MLP=[sum(g['different_predictions'] for g in s['MLP_prediction_differences']) for s in summaries]),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.root,a.output)
