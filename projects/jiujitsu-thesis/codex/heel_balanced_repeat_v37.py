"""Post-v36 exploratory balancing. New YouTube candidates are not human labels."""
import argparse
from pathlib import Path
import hashlib
import numpy as np

from heel_binary_core_v36 import PROTOCOL as BASE_PROTOCOL, ARMS, targets, folds, features_for_arms, metrics, interval_metrics, aggregate_duration
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read,sha,write

PROTOCOL=dict(BASE_PROTOCOL,schema='heel-balanced-repeat-v37',
    class_weight_rule='N_train/(2 * train_class_count), calculated on known training centers only',
    study_status='exploratory follow-up after seeing v36 failure; not independent confirmation',
    new_video_labels_used=False,new_video_supervised_training=False)


def class_weights(y):
    y=np.asarray(y)
    if y.ndim!=1 or not np.isin(y,[0,1]).all() or y.dtype.kind not in 'iu':raise ValueError('Known integer training classes required')
    counts=np.bincount(y,minlength=2)
    if np.any(counts==0):raise ValueError('Both training classes required')
    return (len(y)/(2*counts)).astype(np.float32)


def fit(x,y,h,seed):
    import torch
    weights=class_weights(y)
    torch.set_num_threads(1);torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    model=torch.nn.Linear(512,2);xx=torch.from_numpy(np.asarray(x,np.float32));yy=torch.from_numpy(y.astype(np.int64));hh=torch.from_numpy(np.asarray(h,np.float32))
    if not torch.isfinite(xx).all() or not torch.isfinite(hh).all():raise ValueError('Nonfinite features')
    initial=hashlib.sha256(model.weight.detach().numpy().tobytes()+model.bias.detach().numpy().tobytes()).hexdigest()
    ww=torch.from_numpy(weights)
    with torch.no_grad():initial_loss=float(torch.nn.functional.cross_entropy(model(xx),yy,weight=ww))
    optimizer=torch.optim.Adam(model.parameters(),lr=PROTOCOL['lr'],weight_decay=PROTOCOL['weight_decay'])
    for _ in range(PROTOCOL['steps']):
        optimizer.zero_grad();loss=torch.nn.functional.cross_entropy(model(xx),yy,weight=ww)
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        loss.backward();optimizer.step()
    with torch.no_grad():logits=model(hh).numpy().copy();final_loss=float(torch.nn.functional.cross_entropy(model(xx),yy,weight=ww))
    return dict(weight=model.weight.detach().numpy().copy(),bias=model.bias.detach().numpy().copy(),logits=logits,
        predictions=logits.argmax(1).astype(np.int64),initial_sha256=initial,initial_loss=initial_loss,final_loss=final_loss,
        train_class_weights=weights.tolist(),steps=PROTOCOL['steps'],parameters=1026)


def run(base,out):
    out.mkdir(parents=True,exist_ok=True);write(out/'protocol.json',PROTOCOL)
    baseline=read(base/'comparison.json');unit=read(base/'units.json');snapshot=read(base/'human_snapshot.json')
    x=features_for_arms(np.load(base/'frame_features.npy',allow_pickle=False),unit)
    y=np.load(base/'targets.npy',allow_pickle=False)
    if not np.array_equal(y,targets(snapshot['packet'],snapshot['review'],unit)):raise ValueError('Human target replay differs')
    plan=read(base/'data_plan.json');stage=Path(read(base/'deployment_receipt.json')['replay_working_directory'])
    protected={str(Path(p) if Path(p).is_absolute() else stage/p):h for p,h in plan['protected'].items()}
    for p in (base/'comparison.json',base/'frame_features.npy',base/'targets.npy',base/'units.json',base/'human_snapshot.json'):
        protected[str(p.resolve())]=sha(p)
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Baseline/human/source input differs')
    identity=dict(protected=protected,runner_sha256=sha(Path(__file__)),protocol_sha256=sha(out/'protocol.json'))
    write(out/'input_identity.json',identity);schedule=folds(unit,y);summaries=[];updates=0
    for seed in PROTOCOL['seeds']:
        for arm in ARMS:
            clips=[];all_y=[];all_p=[]
            for ordinal,fold in enumerate(schedule):
                tr,held=fold['train'],fold['held'];job=out/'jobs'/str(seed)/arm/str(ordinal);job.mkdir(parents=True,exist_ok=True)
                old=read(base/'jobs'/str(seed)/arm/str(ordinal)/'receipt.json')
                if (job/'receipt.json').exists():
                    r=read(job/'receipt.json')
                    if r['input_identity_sha256']!=sha(out/'input_identity.json') or any(sha(job/n)!=h for n,h in r['arrays'].items()):raise ValueError('Balanced checkpoint differs')
                    pred=np.load(job/'predictions.npy',allow_pickle=False)
                else:
                    fitted=fit(x[arm][tr],y[tr],x[arm][held],seed)
                    if fitted['initial_sha256']!=old['initial_sha256']:raise ValueError('Not paired with frozen v36 initialization')
                    arrays={n:fitted[n[:-4]] for n in ('weight.npy','bias.npy','logits.npy','predictions.npy')}
                    for n,a in arrays.items():save_array(job/n,a)
                    write(job/'receipt.json',dict(input_identity_sha256=sha(out/'input_identity.json'),
                        seed=seed,arm=arm,group=fold['group'],train_indices=tr,held_indices=held,
                        arrays={n:sha(job/n) for n in arrays},optimizer_steps=fitted['steps'],parameters=fitted['parameters'],
                        train_class_weights=fitted['train_class_weights'],initial_sha256=fitted['initial_sha256'],
                        initial_loss=fitted['initial_loss'],final_loss=fitted['final_loss'],new_video_labels_used=False))
                    pred=fitted['predictions'];updates+=fitted['steps']
                all_y.extend(y[held].tolist());all_p.extend(pred.tolist())
                for ident in sorted({unit[i]['clip'] for i in held}):
                    positions=[j for j,i in enumerate(held) if unit[i]['clip']==ident]
                    clip=next(c for c in snapshot['packet']['clips'] if c['id']==ident)
                    clips.append(interval_metrics(clip,snapshot['review'],[unit[held[j]] for j in positions],pred[positions]))
            reference=next(s for s in baseline['summaries'] if s['arm']==arm and s['seed']==seed)
            summaries.append(dict(seed=seed,arm=arm,windows=metrics(all_y,all_p),aggregate=aggregate_duration(clips),clips=clips,
                frozen_unweighted_windows=reference['windows'],frozen_unweighted_aggregate=reference['aggregate']))
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Original inputs changed')
    write(out/'comparison.json',dict(schema='heel-balanced-results-v37',summaries=summaries,protocol=PROTOCOL,
        optimizer_steps_total=sum(read(p)['optimizer_steps'] for p in (out/'jobs').rglob('receipt.json')),
        independent_test=False,new_video_supervised_training=False,clinical_results=None,exploratory=True))
    print(dict(complete=True,new_optimizer_steps=updates,new_video_labels_used=False,independent_test=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.base,a.output)
