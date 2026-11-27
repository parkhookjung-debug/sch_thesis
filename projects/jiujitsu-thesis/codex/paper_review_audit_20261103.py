"""Read-only CPU audit of primary results, RQ2 contrast, and residual oracle swaps."""
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import random
import sys

ROOT = Path(r'D:\Assign\JIUJITSU')
BASE = ROOT/'data/derived/two_athlete/eval_v98_merged/v99_38g'
sys.path.insert(0, str(ROOT/'tools/two_athlete'))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9

meta = {g:v for g,v in json.loads((BASE/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision']=='include'}
ann = {g:r for g,r in e8.load_slot(BASE/'annotations',1).items() if g in meta}
assert len(ann)==38 and all(int(g[1:])<81 for g in ann)
pred = {g:e9.add_hips(json.loads((BASE/'inference/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8'))) for g in ann}
orig = ev.match_athletes
counts = Counter()
oracle_counts = Counter()
by = defaultdict(lambda: defaultdict(Counter))
oracle_evidence = Counter()
no_own = Counter()
details = []

try:
    with e9.with_hips():
        for g in ann:
            pf = {f['source_frame_index']:f['people'] for f in pred[g]['frames']}
            for f in ann[g]['frames']:
                if f['review_status']!='complete':
                    continue
                people = pf[f['source_frame_index']]
                ar = {a['athlete_id']:a for a in f['athletes']}
                auto_rows = ev.score_frame(f, people, .05)
                for r in auto_rows:
                    if r['outcome']!='undecidable':
                        counts[r['outcome']] += 1
                        by[g][r['occlusion']][r['outcome']] += 1
                def score(a,b):
                    ev.match_athletes = lambda gt,preds: {'A':a,'B':b}
                    try:
                        return ev.score_frame(f,people,.05)
                    finally:
                        ev.match_athletes=orig
                opts=[None]+list(range(len(people)))
                def rank(rs,a,b):
                    return (sum(r['outcome']=='correct' for r in rs), -sum(r['outcome']=='opponent_swap' for r in rs), (a is not None)+(b is not None))
                pairs=[(a,b) for a,b in itertools.product(opts,opts) if a is None or a!=b]
                best=max(((rank(score(a,b),a,b),a,b) for a,b in pairs),key=lambda x:x[0])
                picks=dict(A=best[1],B=best[2])
                rs=score(best[1],best[2])
                for r in rs:
                    if r['outcome']!='undecidable':
                        oracle_counts[r['outcome']]+=1
                    if r['outcome']!='opponent_swap':
                        continue
                    aid=r['athlete']; opp='B' if aid=='A' else 'A'; typ=r['joint_type']; name=r['joint']
                    own_pred=people[picks[aid]] if picks[aid] is not None else None
                    opp_pred=people[picks[opp]] if picks[opp] is not None else None
                    gt_points=[(n,ar[aid]['keypoints'][n]['xy']) for n in ev.JOINT_TYPES[typ]
                               if ar[aid]['keypoints'][n]['occlusion'] in ('L0','L1','L2') and ar[aid]['keypoints'][n]['xy'] is not None]
                    matched=ev.unordered(gt_points,ev.candidates(own_pred,typ)).get(name)
                    scale=ev.diag(ar[aid]['body_box']); xy=ar[aid]['keypoints'][name]['xy']
                    opp_gt=[ar[opp]['keypoints'][n]['xy'] for n in ev.JOINT_TYPES[typ] if ar[opp]['keypoints'][n]['xy'] is not None] if ar[opp]['identity_visibility']=='identifiable' else []
                    direct=bool(matched is not None and any(ev.dist(matched[1],q)/scale<=.05 for q in opp_gt))
                    reverse=any(ev.dist(xy,c[1])/scale<=.05 for c in ev.candidates(opp_pred,typ))
                    assert direct or reverse
                    label='both' if direct and reverse else 'own_prediction_near_opponent_gt' if direct else 'own_gt_near_opponent_slot_only'
                    oracle_evidence[label]+=1
                    no_own['no_linked_instance' if own_pred is None else 'no_matched_joint' if matched is None else 'matched_joint_present']+=1
                    details.append(dict(group=g,frame=f['source_frame_index'],athlete=aid,joint=name,evidence=label,
                                        linked_instance=picks[aid],matched_prediction_present=matched is not None))
finally:
    ev.match_athletes=orig

assert counts==Counter(correct=1097,opponent_swap=369,position_drift=247,missing=51),counts
assert oracle_counts==Counter(correct=1323,opponent_swap=100,position_drift=281,missing=60),oracle_counts
groups=sorted(ann)
def pooled(sample,level):
    c=sum(by[g][level]['opponent_swap'] for g in sample)
    n=sum(sum(by[g][level].values()) for g in sample)
    return c,n
levels={l:dict(zip(('swap','n'),pooled(groups,l))) for l in ('L0','L1','L2')}
for row in levels.values(): row['rate']=row['swap']/row['n']
rng=random.Random(1103); samples={label:[] for label in ('L2_minus_L1','L2_minus_L0')}
for _ in range(2000):
    smp=[rng.choice(groups) for _ in groups]
    values={l:pooled(smp,l) for l in levels}
    for label,other in (('L2_minus_L1','L1'),('L2_minus_L0','L0')):
        if values['L2'][1] and values[other][1]:
            samples[label].append(values['L2'][0]/values['L2'][1]-values[other][0]/values[other][1])
contrasts={}
for label,other in (('L2_minus_L1','L1'),('L2_minus_L0','L0')):
    vals=sorted(samples[label]); n=len(vals)
    contrasts[label]=dict(difference=levels['L2']['rate']-levels[other]['rate'],ci=[vals[int(.025*n)],vals[int(.975*n)-1]],valid_resamples=n)
out=dict(protocol='paper_review_protocol_20261103.md',primary_counts=dict(counts),oracle_counts=dict(oracle_counts),
         swap_by_occlusion=levels,exploratory_paired_group_contrasts=contrasts,bootstrap=dict(groups=38,resamples=2000,seed=1103),
         oracle_swap_evidence=dict(oracle_evidence),oracle_own_prediction_availability=dict(no_own),oracle_swap_rows=details,
         note='Exploratory review diagnostics; not a preregistered replacement for the paper analyses. No original files modified.')
Path(__file__).with_suffix('.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in out.items() if k!='oracle_swap_rows'},ensure_ascii=False,indent=2))
