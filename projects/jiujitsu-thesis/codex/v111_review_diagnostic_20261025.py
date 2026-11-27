"""Review saved v111 outputs only. No model loading, source edits, or new labels."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(r'D:\Assign\JIUJITSU')
sys.path.insert(0, str(ROOT / 'tools/two_athlete'))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9
import numpy as np
from PIL import Image

BASE = ROOT / 'data/derived/two_athlete'
F9 = BASE / 'followup9_v111'
ANN = e8.load_slot(BASE / 'eval_v98_merged/v99_38g/annotations', 1)
LOWER = ('left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle')
SETTINGS = [f'{p}_{t}' for p in ('P1','P2') for t in ('T1','T2','T3')]
sc = json.loads((F9 / 'score.json').read_text(encoding='utf-8'))
states = defaultdict(dict)
starts = []
group_stats = defaultdict(dict)
original_match = ev.match_athletes

def fixed(gt, preds):
    return {'A': 0 if gt['A'] is not None else None,
            'B': 1 if gt['B'] is not None else None}

def empty():
    return dict(box_xyxy=[0,0,1,1],lower={n:dict(xy=[0,0],score=0) for n in LOWER})

def frac(mask, athlete, occ):
    pts = [p['xy'] for p in athlete['keypoints'].values()
           if p.get('xy') is not None and p.get('occlusion') in occ]
    hits = 0
    for x, y in pts:
        x, y = int(round(x)), int(round(y))
        hits += bool(0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y,x])
    return dict(points=len(pts), hits=hits, fraction=hits/len(pts) if pts else None)

with e9.with_hips():
    for ds in ('dev','holdout'):
        for pf in sorted((F9/'prompts'/ds).glob('*.json')):
            pr = json.loads(pf.read_text(encoding='utf-8')); g = pr['group']
            assert g in ANN and int(g[1:]) < 81
            frames = {f['source_frame_index']: f for f in ANN[g]['frames']}
            keys = pr['scored_keyframes']
            bp = e9.add_hips(json.loads((BASE/'eval_v98_merged/v99_38g/inference/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8')))
            bp = {f['source_frame_index']:f['people'] for f in bp['frames']}
            for k in keys:
                for r in ev.score_frame(frames[k], bp[k], .05):
                    if r['outcome'] != 'undecidable': states['B0'][(g,k,r['athlete'],r['joint'])] = r['outcome']
            ev.match_athletes = fixed
            try:
                for setting in SETTINGS:
                    path = F9/'pose'/setting/ds/f'{g}.json'
                    pred = json.loads(path.read_text(encoding='utf-8'))['frames'] if path.exists() else {}
                    for k in keys:
                        pp = pred.get(str(k),{})
                        P = [pp.get(a) if pp.get(a,{}).get('mode') not in (None,'none') else empty() for a in 'AB']
                        for r in ev.score_frame(frames[k],P,.05):
                            if r['outcome'] != 'undecidable': states[setting][(g,k,r['athlete'],r['joint'])] = r['outcome']
            finally:
                ev.match_athletes = original_match
            for track in ('T1','T2','T3'):
                start = pr['k0'] if track == 'T3' else pr['kstar']
                mp = F9/'track'/track/ds/g/f'kf_{start:05d}.png'
                if not mp.exists(): continue
                lab = np.asarray(Image.open(mp))
                packet_root = BASE / ('eval_keyframes_v79/packets' if ds == 'dev' else 'holdout_v96/packets')
                with Image.open(packet_root/g/'frames'/f'{start:05d}.png') as packet_image:
                    assert packet_image.size == (lab.shape[1],lab.shape[0]), (g,track,packet_image.size,lab.shape)
                athletes = {a['athlete_id']:a for a in frames[start]['athletes']}
                for a,b,bit in [('A','B',1),('B','A',2)]:
                    mask = (lab & bit) > 0
                    starts.append(dict(group=g, subset=ds, track=track, frame=start, athlete=a,
                                       own_visible=frac(mask,athletes[a],{'L0'}), other_visible=frac(mask,athletes[b],{'L0'}),
                                       own_judged=frac(mask,athletes[a],{'L0','L1','L2'}),
                                       other_judged=frac(mask,athletes[b],{'L0','L1','L2'})))

pooled = {}
for name, rs in states.items():
    assert rs.keys() == states['B0'].keys(), name
    c = Counter(rs.values()); n = len(rs)
    for metric,outcome in [('accuracy','correct'),('swap','opponent_swap'),('missing','missing'),('drift','position_drift')]:
        assert abs(c[outcome]/n-sc['pooled'][name][metric]) < 1e-12, (name,metric)
    pooled[name] = dict(n=n,**c)
    by = defaultdict(Counter)
    for key, outcome in rs.items(): by[key[0]][outcome] += 1
    for g,cg in by.items():
        n_g=sum(cg.values()); group_stats[g][name]=dict(n=n_g,accuracy=cg['correct']/n_g,**cg)

transitions = {}
for name in ('P1_T1','P2_T3'):
    transitions[name] = dict(Counter(f'{outcome} -> {states[name][key]}' for key,outcome in states['B0'].items()))
cv = Counter()
for g,pick in sc['cv_picks'].items():
    for key,outcome in states[pick].items():
        if key[0] == g: cv[outcome]+=1
assert abs(cv['correct']/sum(cv.values())-sc['cv']['accuracy'])<1e-12
worst=[]
for g,stats in group_stats.items():
    pick=sc['cv_picks'][g]; b=stats['B0']; p=stats[pick]
    worst.append(dict(group=g,pick=pick,n=b['n'],base_accuracy=b['accuracy'],picked_accuracy=p['accuracy'],
                      correct_difference=p.get('correct',0)-b.get('correct',0)))
worst.sort(key=lambda d:d['correct_difference'])
out=dict(note='Exploratory read-only review. Starts use lower-joint containment proxies, not pixel mask GT. Frame paths excluded from training.',
         exact_saved_statistics_reproduced=True,pooled=pooled,transitions=transitions,cv_counts=dict(cv),
         cv_worst_groups=worst,per_group=group_stats,initial_masks=starts)
target=Path(__file__).with_suffix('.json')
target.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(reproduced=True,mask_coordinate_sizes_checked=True,pooled=pooled,
                      transitions=transitions,cv_counts=cv,worst_groups=worst[:3]),ensure_ascii=False,indent=2))
