"""Duration and temporal-IoU metrics; incomplete human truth never becomes negative."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from heel_interval_v26 import finite


def overlap(a,b):return max(0.,min(a['end_s'],b['end_s'])-max(a['start_s'],b['start_s']))


def tiou(a,b):
    common=overlap(a,b);union=a['end_s']-a['start_s']+b['end_s']-b['start_s']-common
    return common/union if union>0 else 0.


def validate_predictions(rows,duration):
    end=0.
    for r in rows:
        if r['label'] not in ('heel_control_visible','entanglement','other_or_none','abstain'):raise ValueError('Invalid model state')
        if not finite(r['start_s']) or not finite(r['end_s']) or not 0<=r['start_s']<r['end_s']<=duration or r['start_s']<end:
            raise ValueError('Invalid prediction interval')
        end=r['end_s']


def measure(reference,predicted,duration,threshold=.5):
    if not finite(duration) or duration<=0:raise ValueError('Positive finite clip duration required')
    if not finite(threshold) or not 0<threshold<=1:raise ValueError('Invalid temporal IoU threshold')
    validate_predictions(predicted,duration)
    last=0.
    for r in reference:
        if r['label'] not in ('heel_control_visible','entanglement','other_or_none','unassessable'):raise ValueError('Human review incomplete')
        if not finite(r['start_s']) or not finite(r['end_s']) or not 0<=r['start_s']<r['end_s']<=duration or r['start_s']!=last:
            raise ValueError('Human reference must partition clip')
        last=r['end_s']
    if last!=duration:raise ValueError('Uncovered reference tail')
    totals=dict(tp_s=0.,fp_s=0.,fn_s=0.,tn_s=0.,model_abstain_s=0.,human_unknown_s=0.)
    for g in reference:
        seconds=g['end_s']-g['start_s']
        if g['label']=='unassessable':totals['human_unknown_s']+=seconds;continue
        positive=g['label']=='heel_control_visible';covered=0.
        for p in predicted:
            dt=overlap(g,p)
            if not dt:continue
            covered+=dt
            if p['label']=='abstain':
                totals['model_abstain_s']+=dt
                if positive:totals['fn_s']+=dt
            elif positive:totals['tp_s' if p['label']=='heel_control_visible' else 'fn_s']+=dt
            else:totals['fp_s' if p['label']=='heel_control_visible' else 'tn_s']+=dt
        gap=seconds-covered
        if gap>1e-8:
            totals['model_abstain_s']+=gap
            if positive:totals['fn_s']+=gap
    known=duration-totals['human_unknown_s']
    result=dict(duration_counts=totals,human_assessable_s=known,
        human_coverage=known/duration if duration else None,
        model_answer_coverage=1-totals['model_abstain_s']/known if known else None,
        specificity_reported=False,events=None,onset_errors_s=[],
        temporal_iou_threshold=threshold,event_metric_status='human_unknown_prevents_complete_event_scoring')
    if totals['human_unknown_s']>0:return result
    # Merge adjacent equal states so incidental UI/model subdivisions do not create extra events.
    def target(rows):
        merged=[]
        for r in rows:
            if r['label']!='heel_control_visible':continue
            if merged and merged[-1]['end_s']==r['start_s']:merged[-1]['end_s']=r['end_s']
            else:merged.append(dict(r))
        return merged
    gt,pp=target(reference),target(predicted);matches=[]
    if gt and pp:
        ious=np.array([[tiou(g,p) for p in pp] for g in gt])
        costs=np.zeros((len(gt),len(pp)+len(gt)))
        costs[:,:len(pp)]=np.where(ious>=threshold,-(len(gt)+1)-ious,1.)
        a,b=linear_sum_assignment(costs)
        matches=[dict(gt=int(i),prediction=int(j),tiou=float(ious[i,j])) for i,j in zip(a,b) if j<len(pp) and ious[i,j]>=threshold]
    tp=len(matches);fp=len(pp)-tp;fn=len(gt)-tp
    result['events']=dict(tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        false_positive_events_per_minute=fp*60/duration if duration else None,matches=matches)
    result['event_metric_status']='development_metric_not_independent_accuracy'
    for m in matches:
        g,p=gt[m['gt']],pp[m['prediction']]
        if g.get('onset_evaluable') is True:result['onset_errors_s'].append(p['start_s']-g['start_s'])
    return result
