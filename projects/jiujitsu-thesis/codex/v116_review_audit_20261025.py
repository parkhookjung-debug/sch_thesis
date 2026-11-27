"""Independent CPU scoring of saved v116 predictions; no model loading or source edits."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT=Path(r'D:\Assign\JIUJITSU'); BASE=ROOT/'data/derived/two_athlete'; F13=BASE/'followup13_v116'
sys.path.insert(0,str(ROOT/'tools/two_athlete'))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9
ANN=e8.load_slot(BASE/'eval_v98_merged/v99_38g/annotations',1)
SETTINGS=['P1_T1','P1_T1n1','P1_T1n3','P1_T1n5']
LOWER=('left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle')
score=json.loads((F13/'score.json').read_text(encoding='utf-8')); states=defaultdict(dict)
old_match=ev.match_athletes
def fixed(gt,preds): return {a:(i if gt[a] is not None else None) for i,a in enumerate('AB')}
def empty(): return dict(box_xyxy=[0,0,1,1],lower={n:dict(xy=[0,0],score=0) for n in LOWER})
click_counts=Counter(); no_first_click=Counter(); group_stats={}
with e9.with_hips():
    try:
        ev.match_athletes=fixed
        for ds in ('dev','holdout'):
            for pf in sorted((F13/'prompts'/ds).glob('*.json')):
                pr=json.loads(pf.read_text(encoding='utf-8')); g=pr['group']; assert g in ANN and int(g[1:])<81
                frames={f['source_frame_index']:f for f in ANN[g]['frames']}
                for name in SETTINGS:
                    pred=json.loads((F13/'pose'/name/ds/f'{g}.json').read_text(encoding='utf-8'))['frames']
                    for k in pr['scored_keyframes']:
                        rec=pred.get(str(k),{})
                        P=[rec[a] if rec.get(a,{}).get('mode') not in (None,'none') else empty() for a in 'AB']
                        for r in ev.score_frame(frames[k],P,.05):
                            if r['outcome']!='undecidable': states[name][(g,k,r['athlete'],r['joint'])]=r['outcome']
                for budget in (1,3,5):
                    tr=json.loads((F13/'track'/f'T1n{budget}'/ds/g/'track.json').read_text(encoding='utf-8'))
                    for aid,c in tr['correction'].items():
                        actual=sum(x['n']<=budget for x in c['clicks'])
                        stored=c['n_clicks'][str(budget)]
                        assert actual==stored,(g,aid,budget,actual,stored)
                        click_counts[budget]+=actual; no_first_click[budget]+=c['no_first_click']
    finally: ev.match_athletes=old_match
pooled={}; transitions={}; per_group=defaultdict(dict)
for name,rs in states.items():
    assert rs.keys()==states['P1_T1'].keys()
    c=Counter(rs.values()); n=len(rs)
    for metric,outcome in [('accuracy','correct'),('swap','opponent_swap'),('drift','position_drift'),('missing','missing')]:
        assert abs(c[outcome]/n-score['stats'][name][metric])<1e-12,(name,metric)
    pooled[name]=dict(n=n,**c)
    if name!='P1_T1': transitions[name]=dict(Counter(states['P1_T1'][key]+' -> '+o for key,o in rs.items()))
    by=defaultdict(Counter)
    for key,o in rs.items():by[key[0]][o]+=1
    for g,cg in by.items():per_group[g][name]=dict(n=sum(cg.values()),**cg)
assert [click_counts[k] for k in (1,3,5)]==[66,129,147]
changes=[]
for g,ss in per_group.items():
    b=ss['P1_T1']; t=ss['P1_T1n5']
    changes.append(dict(group=g,n=b['n'],correct_diff=t.get('correct',0)-b.get('correct',0),
                        swap_diff=t.get('opponent_swap',0)-b.get('opponent_swap',0)))
out=dict(saved_statistics_reproduced=True,click_counts_verified=True,pooled=pooled,transitions=transitions,
         click_counts=dict(click_counts),no_first_click=dict(no_first_click),per_group=per_group,group_changes=changes,
         note='Exploratory review of saved development predictions. No new bootstrap or multiplicity correction performed.')
Path(__file__).with_suffix('.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(reproduced=True,pooled=pooled,transitions_5click=transitions['P1_T1n5'],click_counts=dict(click_counts),
                      groups_correct_up=sum(x['correct_diff']>0 for x in changes),groups_correct_down=sum(x['correct_diff']<0 for x in changes),
                      groups_swap_down=sum(x['swap_diff']<0 for x in changes),groups_swap_up=sum(x['swap_diff']>0 for x in changes)),indent=2))
