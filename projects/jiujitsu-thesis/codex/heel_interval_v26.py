"""Model-assisted temporal development labels, never independent injury truth."""
import copy
import hashlib
import json
import math

LABELS=('entanglement','heel_control_visible','other_or_none','unassessable','unreviewed')
EVIDENCE=('heel_control','leg_control')


def canonical(value):return json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf-8')
def packet_id(value):return hashlib.sha256(canonical(value)).hexdigest()
def finite(value):return type(value) in (int,float) and math.isfinite(value)


def blank(packet,slot,qa=False):
    return dict(schema='heel-interval-review-v26',packet_id=packet['packet_id'],reviewer_slot=slot,
        qa_fixture=qa,annotation_source='qa_fixture' if qa else 'human_model_assisted',
        prediction_exposure=True,purpose='development_annotation_not_independent_evaluation',
        submitted=False,reviewer_name='',clips={c['id']:dict(scene='unreviewed',
            segments=[dict(id=s['id'],start_s=s['start_s'],end_s=s['end_s'],label='unreviewed',
                reviewed=False,evidence=[]) for s in c['draft_segments']],
            events=[],events_status='not_reviewed') for c in packet['clips']})


def validate(review,packet,slot,qa=False):
    template=blank(packet,slot,qa)
    if not isinstance(review,dict) or set(review)!=set(template):raise ValueError('Unexpected review fields')
    for k in ('schema','packet_id','reviewer_slot','qa_fixture','annotation_source','prediction_exposure','purpose'):
        if type(review[k])!=type(template[k]) or review[k]!=template[k]:raise ValueError('Provenance changed')
    if type(review['submitted']) is not bool or not isinstance(review['reviewer_name'],str) or len(review['reviewer_name'])>100:
        raise ValueError('Invalid reviewer fields')
    if not isinstance(review['clips'],dict) or set(review['clips'])!=set(template['clips']):raise ValueError('Clip set changed')
    pending=0;counts={k:0 for k in LABELS};duration=0.;completed=0
    for c in packet['clips']:
        r=review['clips'][c['id']]
        if not isinstance(r,dict) or set(r)!={'scene','segments','events','events_status'}:raise ValueError('Clip fields changed')
        if r['scene'] not in ('unreviewed','two_target_athletes','unassessable_scene'):raise ValueError('Invalid scene')
        if r['events_status'] not in ('not_reviewed','none_visible','marked','unassessable'):raise ValueError('Invalid event assessment')
        rows=r['segments'];end=0.;ids=set();done=r['scene']!='unreviewed'
        if not isinstance(rows,list) or not 1<=len(rows)<=500:raise ValueError('Invalid segment count')
        for row in rows:
            if not isinstance(row,dict) or set(row)!={'id','start_s','end_s','label','reviewed','evidence'}:raise ValueError('Invalid segment fields')
            if not isinstance(row['id'],str) or not 1<=len(row['id'])<=100 or row['id'] in ids:raise ValueError('Duplicate segment ID')
            ids.add(row['id']);a,b=row['start_s'],row['end_s']
            if not finite(a) or not finite(b) or not 0<=a<b<=c['duration_s'] or a!=end:raise ValueError('Segments must partition the exact clip clock')
            end=b
            if row['label'] not in LABELS or type(row['reviewed']) is not bool:raise ValueError('Invalid segment decision')
            if row['reviewed']!=(row['label']!='unreviewed'):raise ValueError('Unreviewed draft cannot be human confirmed')
            if not isinstance(row['evidence'],list) or len(set(row['evidence']))!=len(row['evidence']) or any(x not in EVIDENCE for x in row['evidence']):raise ValueError('Invalid evidence')
            if row['label']=='heel_control_visible' and set(row['evidence'])!=set(EVIDENCE):raise ValueError('Heel control requires both visible evidence checks')
            if row['label']!='heel_control_visible' and row['evidence']:raise ValueError('Evidence applies only to visible heel control')
            if r['scene']=='unassessable_scene' and row['label'] not in ('unreviewed','unassessable'):raise ValueError('Excluded scene cannot contain target labels')
            counts[row['label']]+=1;duration+=b-a
            if not row['reviewed']:pending+=1;done=False
        if end!=c['duration_s']:raise ValueError('Uncovered clip tail')
        if not isinstance(r['events'],list) or len(r['events'])>100:raise ValueError('Invalid event count')
        events=set()
        for event in r['events']:
            if not isinstance(event,dict) or set(event)!={'id','type','time_s','verified'}:raise ValueError('Invalid event fields')
            if not isinstance(event['id'],str) or event['id'] in events:raise ValueError('Duplicate event ID')
            events.add(event['id'])
            if event['type'] not in ('tap_visible','release_visible') or not finite(event['time_s']) or not 0<=event['time_s']<c['duration_s'] or event['verified'] is not True:raise ValueError('Invalid visible event')
            if r['scene']=='unassessable_scene':raise ValueError('Excluded scene has no confirmed event')
        if bool(r['events'])!=(r['events_status']=='marked'):raise ValueError('Events and event assessment disagree')
        completed+=done
    if review['submitted'] and (pending or completed!=len(packet['clips']) or not review['reviewer_name'].strip()):raise ValueError('Submission requires all states, scenes, and reviewer name')
    return dict(pending_segments=pending,completed_clips=completed,clips=len(packet['clips']),counts=counts,
                covered_s=duration,submitted=review['submitted'],independent_test=False,optimizer_approved=False)


def reference_export(packet,review,qa=False):
    validate(review,packet,review['reviewer_slot'],qa)
    if qa or not review['submitted']:raise ValueError('Submitted real human development review required')
    rows=[]
    for c in packet['clips']:
        r=copy.deepcopy(review['clips'][c['id']]);merged=[]
        for s in r['segments']:
            if merged and merged[-1]['label']==s['label'] and merged[-1]['evidence']==s['evidence']:
                merged[-1]['end_s']=s['end_s']
            else:merged.append(dict(s))
        for i,s in enumerate(merged):
            prior=merged[i-1] if i else None;next_=merged[i+1] if i+1<len(merged) else None
            s['onset_evaluable']=bool(s['label']=='heel_control_visible' and prior and prior['label'] not in ('unreviewed','unassessable'))
            s['offset_evaluable']=bool(s['label']=='heel_control_visible' and next_ and next_['label'] not in ('unreviewed','unassessable'))
            s['clip_start_censored']=s['start_s']==0
            s['clip_end_censored']=s['end_s']==c['duration_s']
        rows.append(dict(id=c['id'],duration_s=c['duration_s'],scene=r['scene'],segments=merged,
                         events=r['events'],events_status=r['events_status']))
    return dict(schema='heel-interval-export-v26',packet_id=packet['packet_id'],rows=rows,
        annotation_source='human_model_assisted',prediction_exposure=True,independent_test=False,
        optimizer_approved=False,training_steps=0,injury_labels=None,
        purpose='development_annotation_not_independent_evaluation')
