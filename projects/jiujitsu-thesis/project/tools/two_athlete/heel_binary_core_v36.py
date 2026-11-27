"""Matched binary heads: visible grip versus observable non-target states."""
import hashlib
import bisect
import numpy as np

from heel_comparison_core_v30 import features_for_arms, prediction_intervals, aggregate_clips
from heel_interval_metrics_v26 import measure

ARMS = ('single_frame', 'temporal_mean')
PROTOCOL = dict(schema='heel-binary-protocol-v36', arms=list(ARMS), seeds=[2701,2702,2703],
    steps=100, lr=.01, weight_decay=.01, feature_dim=512, head_parameters=1026,
    output_classes=['observable_non_target','heel_control_visible'],
    mapping={'entanglement':0,'other_or_none':0,'other_foot_control':0,'heel_control_visible':1,'unassessable':-100},
    encoder_frozen=True, future_context=True, order_sensitive=False, realtime=False,
    decision='argmax of two uncalibrated logits; no test tuning',
    selection='two previously reviewed CC-signaled instructional sources; no new selection by scores',
    independent_test=False, clinical_results=None, tiou=.5)
PROTOCOL['window_rule']='fixed 1.28s/0.32s grid plus end-anchored 1.28s context, before any model results'
PROTOCOL['pretraining_amendment']='grid-only sampling omitted short end-state centers; initial preparation refused training'


def window_schedule(times,duration):
    from heel_hook_regions_v1 import temporal_windows
    result=temporal_windows(times,duration)
    if not result:raise ValueError('Clip too short for fixed context')
    start=duration-1.28
    if abs(result[-1]['start_s']-start)>1e-6:
        requested=[start+i*.08 for i in range(16)]
        indices=[bisect.bisect_right(times,t+1e-8)-1 for t in requested]
        if any(i<0 for i in indices) or max(t-times[i] for t,i in zip(requested,indices))>.06:
            raise ValueError('End context lacks native temporal coverage')
        result.append(dict(key='w_end',start_s=start,end_s=duration,native_indices=indices))
    return result


def targets(packet, review, units):
    from heel_semantic_v34 import validate
    validate(review,packet,'1',False)
    if not review['submitted']: raise ValueError('Submitted human truth required')
    result=[]
    for unit in units:
        decision=review['clips'][unit['clip']]
        row=next((s for s in decision['segments'] if s['start_s']<=unit['reference_time_s']<s['end_s']),None)
        if row is None: raise ValueError('Human clock mismatch')
        result.append(PROTOCOL['mapping'][row['label']] if decision['scene']=='two_target_athletes' else -100)
    return np.array(result,np.int64)


def folds(units,y):
    if len(units)!=len(y): raise ValueError('Target schedule mismatch')
    result=[]
    for group in sorted({u['source_group'] for u in units}):
        train=[i for i,u in enumerate(units) if u['source_group']!=group and y[i]>=0]
        held=[i for i,u in enumerate(units) if u['source_group']==group]
        if {int(y[i]) for i in train}!={0,1}: raise ValueError('Both training classes required in every group fold')
        if not any(y[i]>=0 for i in held): raise ValueError('No known held targets')
        result.append(dict(group=group,train=train,held=held))
    if len(result)<2: raise ValueError('At least two original-source folds required')
    return result


def fit(train_x,y,held_x,seed):
    import torch
    train_x=np.asarray(train_x,np.float32); held_x=np.asarray(held_x,np.float32); y=np.asarray(y)
    if train_x.ndim!=2 or held_x.ndim!=2 or train_x.shape[1]!=512 or held_x.shape[1]!=512 or len(y)!=len(train_x) or not len(y):
        raise ValueError('Finite shared feature rows required')
    if not np.isfinite(train_x).all() or not np.isfinite(held_x).all() or y.dtype.kind not in 'iu' or not np.isin(y,[0,1]).all():
        raise ValueError('Known binary training targets required')
    torch.set_num_threads(1); torch.manual_seed(seed); torch.use_deterministic_algorithms(True)
    head=torch.nn.Linear(512,2); x=torch.from_numpy(train_x); yy=torch.from_numpy(y.astype(np.int64)); h=torch.from_numpy(held_x)
    initial=hashlib.sha256(head.weight.detach().numpy().tobytes()+head.bias.detach().numpy().tobytes()).hexdigest()
    with torch.no_grad():
        initial_predictions=head(h).argmax(1).numpy().copy(); first_loss=float(torch.nn.functional.cross_entropy(head(x),yy))
    optimizer=torch.optim.Adam(head.parameters(),lr=PROTOCOL['lr'],weight_decay=PROTOCOL['weight_decay'])
    for _ in range(PROTOCOL['steps']):
        optimizer.zero_grad(); loss=torch.nn.functional.cross_entropy(head(x),yy)
        if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
        loss.backward(); optimizer.step()
    with torch.no_grad():
        logits=head(h).numpy().copy(); last_loss=float(torch.nn.functional.cross_entropy(head(x),yy))
    return dict(weight=head.weight.detach().numpy().copy(),bias=head.bias.detach().numpy().copy(),
        logits=logits,predictions=logits.argmax(1).astype(np.int64),initial_predictions=initial_predictions,
        initial_sha256=initial,initial_loss=first_loss,final_loss=last_loss,
        optimizer_steps=PROTOCOL['steps'],parameters=sum(p.numel() for p in head.parameters()))


def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p)
    if y.shape!=p.shape or y.ndim!=1 or not np.isin(y,[-100,0,1]).all() or not np.isin(p,[0,1]).all():
        raise ValueError('Invalid binary metric arrays')
    c=np.zeros((2,2),np.int64)
    for a,b in zip(y,p):
        if a>=0: c[int(a),int(b)]+=1
    tn,fp,fn,tp=map(int,c.ravel()); pos=tp+fn;neg=tn+fp
    return dict(confusion=c.tolist(),known_centers=int(c.sum()),
        accuracy=(tp+tn)/int(c.sum()) if c.sum() else None,
        positive_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        positive_recall=tp/pos if pos else None,specificity=tn/neg if neg else None,
        balanced_accuracy=(tp/pos+tn/neg)/2 if pos and neg else None,
        windows_are_not_independent_samples=True)


def interval_metrics(clip,review,units,p):
    decision=review['clips'][clip['id']]; merged=[]
    for s in decision['segments']:
        label='heel_control_visible' if s['label']=='heel_control_visible' else 'unassessable' if s['label']=='unassessable' else 'other_or_none'
        if merged and merged[-1]['label']==label: merged[-1]['end_s']=s['end_s']
        else: merged.append(dict(start_s=s['start_s'],end_s=s['end_s'],label=label))
    for i,s in enumerate(merged): s['onset_evaluable']=bool(s['label']=='heel_control_visible' and i and merged[i-1]['label']!='unassessable')
    predictions=prediction_intervals(units,p,clip['duration_s'])
    for s in predictions:
        if s['label']=='entanglement': s['label']='other_or_none'
    return dict(clip=clip['id'],duration_s=clip['duration_s'],predictions=predictions,
        metrics=measure(merged,predictions,clip['duration_s'],PROTOCOL['tiou']))


def aggregate_duration(clips):
    result=aggregate_clips(clips)
    counts={k:sum(c['metrics']['duration_counts'][k] for c in clips) for k in ('tp_s','fp_s','fn_s','tn_s','human_unknown_s','model_abstain_s')}
    pos=counts['tp_s']+counts['fn_s']
    result.update(duration_counts=counts,target_time_recall=counts['tp_s']/pos if pos else None)
    return result
