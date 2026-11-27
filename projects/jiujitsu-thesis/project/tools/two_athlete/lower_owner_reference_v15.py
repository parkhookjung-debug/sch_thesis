"""Side-free human ownership labels; no automatic coordinates or training approval."""
import copy
import hashlib
import json
import math

POINTS=('torso','knee_1','knee_2','ankle_1','ankle_2')
STATES=('unreviewed','visible','occluded','out_of_frame','owner_uncertain')
IDENTITIES=('unreviewed','identifiable','uncertain','not_visible')


def canonical(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf-8')


def packet_id(packet):return hashlib.sha256(canonical(packet)).hexdigest()


def blank(packet,slot,qa=False):
    if slot not in ('1','2'):raise ValueError('Invalid reviewer')
    athlete=lambda:dict(identity='unreviewed',points={j:dict(state='unreviewed',xy=None) for j in POINTS})
    return dict(schema='lower-owner-v15',packet_id=packet['packet_id'],reviewer_slot=slot,
        reviewer_name='',expert_confirmed=False,prediction_exposure='unreviewed',
        annotation_source='qa' if qa else 'human',model_assisted=False,submitted=False,
        anatomical_side='unknown',limb_pairing_verified=False,purpose='development_evaluation_not_training',
        cases={c:dict(A='',B='') for c in sorted({f['case'] for f in packet['frames']})},
        frames={f['key']:dict(athletes={a:athlete() for a in ('A','B')},notes='') for f in packet['frames']})


def validate(review,packet,slot,qa=False):
    base=blank(packet,slot,qa)
    if not isinstance(review,dict) or set(review)!=set(base):raise ValueError('Unexpected fields')
    for key in ('schema','packet_id','reviewer_slot','annotation_source','model_assisted',
                'anatomical_side','limb_pairing_verified','purpose'):
        if type(review[key])!=type(base[key]) or review[key]!=base[key]:raise ValueError('Immutable provenance changed')
    if type(review['submitted']) is not bool or type(review['expert_confirmed']) is not bool:raise ValueError('Invalid attestation')
    if not isinstance(review['reviewer_name'],str) or len(review['reviewer_name'])>100:raise ValueError('Invalid name')
    if review['prediction_exposure'] not in ('unreviewed','no','yes','uncertain'):raise ValueError('Invalid exposure')
    if not isinstance(review['cases'],dict) or set(review['cases'])!=set(base['cases']):raise ValueError('Changed cases')
    for case,people in review['cases'].items():
        if not isinstance(people,dict) or set(people)!={'A','B'} or any(not isinstance(x,str) or len(x)>200 for x in people.values()):
            raise ValueError('Invalid athlete descriptors')
        if review['submitted'] and any(not x.strip() for x in people.values()):raise ValueError('Describe both case-scoped athletes')
    if not isinstance(review['frames'],dict) or set(review['frames'])!=set(base['frames']):raise ValueError('Changed frames')
    reviewed=visible=0
    for frame in packet['frames']:
        row=review['frames'][frame['key']]
        if not isinstance(row,dict) or set(row)!={'athletes','notes'} or not isinstance(row['notes'],str) or len(row['notes'])>2000:
            raise ValueError('Invalid frame')
        if not isinstance(row['athletes'],dict) or set(row['athletes'])!={'A','B'}:raise ValueError('Invalid athletes')
        current=[]
        for person in row['athletes'].values():
            if not isinstance(person,dict) or set(person)!={'identity','points'} or person['identity'] not in IDENTITIES:
                raise ValueError('Invalid identity')
            if not isinstance(person['points'],dict) or set(person['points'])!=set(POINTS):raise ValueError('Changed target list')
            if review['submitted'] and person['identity']=='unreviewed':raise ValueError('Identity incomplete')
            for name,point in person['points'].items():
                if not isinstance(point,dict) or set(point)!={'state','xy'} or point['state'] not in STATES:raise ValueError('Invalid point')
                xy=point['xy']
                if point['state']=='visible':
                    if (person['identity']!='identifiable' or not isinstance(xy,list) or len(xy)!=2 or
                        not all(type(v) in (int,float) and math.isfinite(v) for v in xy) or
                        not 0<=xy[0]<frame['width'] or not 0<=xy[1]<frame['height']):raise ValueError('Visible point needs identified owner and in-frame coordinate')
                    visible+=1;current.append((name.split('_')[0],xy))
                elif xy is not None:raise ValueError('Uncertain/invisible coordinates must be null')
                reviewed+=point['state']!='unreviewed'
                if review['submitted'] and point['state']=='unreviewed':raise ValueError('Incomplete point')
        if review['submitted']:
            for i,(kind,xy) in enumerate(current):
                if any(kind==other and math.dist(xy,p)<2 for other,p in current[i+1:]):
                    raise ValueError('Duplicate same-kind coordinate: distinguish or mark uncertain')
    if review['submitted'] and (not review['reviewer_name'].strip() or review['prediction_exposure']=='unreviewed'):
        raise ValueError('Name and prior model exposure declaration required')
    return dict(reviewed=reviewed,total=len(packet['frames'])*10,visible=visible,submitted=review['submitted'],
                independent_test=False,ground_truth_approved=False,training_approved=False)


def export_reference(review,packet,slot,qa=False):
    status=validate(review,packet,slot,qa)
    if qa or review['annotation_source']!='human':raise ValueError('QA is not human reference')
    if not status['submitted']:raise ValueError('Incomplete human review')
    return dict(reference=copy.deepcopy(review),status='single_review_pending_second_review_or_adjudication',
                independent_test=False,training_approved=False)
