"""Audit submitted correction labels without self-training or changing human answers."""
import argparse
from collections import Counter
import copy
from itertools import combinations
import math
from pathlib import Path

from heel_setup_geometry_probe_v1 import read,sha,write
from lower_candidate_correction_export_v22 import export
from lower_candidate_review_v21 import validate

SETTINGS=dict(close_point_warning_px=6.,max_knees_two_people=4,max_ankles_two_people=4,
    max_total_joints_two_people=8,max_kind_per_known_owner=2,nonjoint_from_exclusion=False,
    warning_resolution='quarantine entire frame, not automatic deletion or relabeling',
    model_assisted_evaluation_eligible=False,training_steps=0)


def analyze(packet,review):
    status=validate(review,packet,review['reviewer_slot'])
    if not review['submitted'] or not status['ready']:raise ValueError('Submitted complete human review required')
    exported=export(packet,review);frames=[];all_labels=[]
    for f in packet['frames']:
        r=review['frames'][f['key']]
        entries=[dict(id=i,**copy.deepcopy(p)) for i,p in r['labels'].items()]+copy.deepcopy(r['extra'])
        positive=[p for p in entries if p['kind'] in ('knee','ankle')]
        kinds=Counter(p['kind'] for p in entries);owners=Counter(p['owner'] for p in positive)
        warnings=[]
        if r['scope']=='two_athletes':
            for k,limit in (('knee',4),('ankle',4)):
                if kinds[k]>limit:warnings.append(dict(code='two_person_kind_capacity',kind=k,count=kinds[k],limit=limit,
                    candidate_ids=[p['id'] for p in positive if p['kind']==k]))
            if len(positive)>8:warnings.append(dict(code='two_person_joint_capacity',count=len(positive),limit=8,
                candidate_ids=[p['id'] for p in positive]))
            for owner in ('A','B'):
                for k in ('knee','ankle'):
                    ps=[p for p in positive if p['owner']==owner and p['kind']==k]
                    if len(ps)>2:warnings.append(dict(code='known_owner_kind_capacity',owner=owner,kind=k,count=len(ps),limit=2,
                        candidate_ids=[p['id'] for p in ps]))
        for a,b in combinations(positive,2):
            if a['kind']!=b['kind']:continue
            d=math.dist(a['xy'],b['xy'])
            if d<=SETTINGS['close_point_warning_px'] and (a['owner']==b['owner'] or 'unknown' in (a['owner'],b['owner'])):
                warnings.append(dict(code='nearby_same_kind_possible_duplicate',kind=a['kind'],distance_px=d,
                    candidate_ids=[a['id'],b['id']],automatic_ground_truth_decision=False))
        frame_rows=[e for e in exported['rows'] if e['frame']==f['key']]
        frames.append(dict(key=f['key'],source_id=f['case'],scope=r['scope'],labels=entries,
            counts=dict(kinds),positive=len(positive),owner_counts=dict(owners),warnings=warnings,
            training_candidate_only=r['scope']=='two_athletes' and not warnings,
            action_counts=dict(Counter(e['human_action'] for e in frame_rows))))
        all_labels.extend(entries)
    total=Counter(p['kind'] for p in all_labels);actions=Counter(r['human_action'] for r in exported['rows'])
    quarantined=[f for f in frames if not f['training_candidate_only']]
    candidates=[r for r in exported['rows'] if next(f for f in frames if f['key']==r['frame'])['training_candidate_only']]
    corrected_negative=sum(p['kind']=='nonjoint' for p in all_labels)
    reasons=[]
    if not exported['optimizer_approved']:reasons.append('optimizer approval and media reuse rights not verified')
    if quarantined:reasons.append('anatomical capacity / near-duplicate warnings require review')
    if corrected_negative==0:reasons.append('no explicitly reviewed nonjoint examples; no three-class detector training')
    if len({r['source_id'] for r in exported['rows']})<2:reasons.append('only one original source; no source-held-out comparison')
    if not actions.get('corrected_ai_draft',0) and not actions.get('manual_added',0):
        reasons.append('all retained positives unchanged from AI; no correction-target transfer signal established')
    summary=dict(submitted=True,annotation_source=review['annotation_source'],model_assisted=True,
        frames=len(frames),original_sources=len({f['case'] for f in packet['frames']}),total_labels=len(all_labels),
        kind_counts=dict(total),positive_labels=len(exported['rows']),human_actions=dict(actions),
        known_owner_labels=sum(p['owner'] in ('A','B') for p in all_labels),
        unknown_owner_labels=sum(p['owner']=='unknown' for p in all_labels),explicit_nonjoint_labels=corrected_negative,
        quarantine_frames=[f['key'] for f in quarantined],quarantine_positive_labels=sum(f['positive'] for f in quarantined),
        unflagged_candidate_labels=len(candidates),unflagged_known_owner_labels=sum(r['owner'] in ('A','B') for r in candidates),
        not_authorized_for_optimizer=True,readiness_reasons=reasons,independent_accuracy=None,
        before_after_learning_result=None,new_model_calls=0,training_steps=0,answers_changed=False,
        accepted_count_is_not_model_accuracy=True)
    return dict(settings=SETTINGS,summary=summary,frames=frames,
        safe_candidate_export=dict(rows=candidates,optimizer_approved=False,rights_verified=False,independent_test=False,
            selection='unflagged preparation subset, not a validated GT set or test denominator'))


def run(packet_path,answers,output):
    output.mkdir(parents=True,exist_ok=True);packet=read(packet_path/'packet.json')
    head=read(answers/'reviewer_1/head.json')['revision'];revision=answers/'reviewer_1/revisions'/(head+'.json')
    if sha(revision)!=head:raise ValueError('Human revision integrity failure')
    review=read(revision)['review'];protected={str(revision.resolve()):sha(revision),str((packet_path/'packet.json').resolve()):sha(packet_path/'packet.json')}
    for f in packet['frames']:
        p=packet_path/'frames'/(f['key']+'.png')
        if sha(p)!=f['image_sha256']:raise ValueError('Raw image changed')
        protected[str(p.resolve())]=sha(p)
    write(output/'plan.json',dict(revision=head,packet_sha256=sha(packet_path/'packet.json'),protected=protected,
        settings=SETTINGS,code_sha256=sha(Path(__file__)),audit_after_human_submission=True,public_preregistered=False))
    result=analyze(packet,review)
    write(output/'human_export.json',{**export(packet,review), 'revision':head,'revision_sha256':head})
    write(output/'snapshot.json',dict(packet=packet,review=review,revision=head))
    write(output/'analysis.json',result)
    write(output/'candidate_export.json',result['safe_candidate_export'])
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Source changed during read-only audit')
    print(result['summary'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,required=True);p.add_argument('--answers',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.packet,a.answers,a.output)
