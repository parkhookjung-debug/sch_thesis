"""Read-only CPU audit per review_protocol_20261029.md. No model loading or main-score writes."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(r'D:\Assign\JIUJITSU'); BASE=ROOT/'data/derived/two_athlete'; B=BASE/'eval_v98_merged/v99_38g'; F=BASE/'followup15_v118'
sys.path.insert(0,str(ROOT/'tools/two_athlete'))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9

meta={g:v for g,v in json.loads((B/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision']=='include'}
ann={g:r for g,r in e8.load_slot(B/'annotations',1).items() if g in meta}
assert len(ann)==38 and all(int(g[1:])<81 for g in ann)
paths={'base':B/'inference/vitpose_b','new':F/'inference/vitpose_b_v118'}
pred={name:{g:json.loads((p/f'{g}.json').read_text(encoding='utf-8')) for g in ann} for name,p in paths.items()}
frame_count=0; instances=0
for g in ann:
    aa={f['source_frame_index']:f['people'] for f in pred['base'][g]['frames']}
    bb={f['source_frame_index']:f['people'] for f in pred['new'][g]['frames']}
    assert aa.keys()==bb.keys(),g
    for k in aa:
        assert len(aa[k])==len(bb[k]),(g,k)
        for p,q in zip(aa[k],bb[k]):
            assert p['box_xyxy']==q['box_xyxy'],(g,k,p['box_xyxy'],q['box_xyxy'])
            instances+=1
        frame_count+=1
saved=json.loads((F/'score.json').read_text(encoding='utf-8'))
def key(r):return (r['group'],r['source_frame_index'],r['athlete'],r['joint'])
def summary(rows):
    c=Counter(r['outcome'] for r in rows.values()); n=len(rows)
    return dict(n=n,counts=dict(c),accuracy=c['correct']/n,swap=c['opponent_swap']/n,missing=c['missing']/n)
rows={}
old_threshold=ev.SCORE_MIN
try:
    for label,threshold in [('standard_0.3',0.3),('no_score_gate',float('-inf'))]:
        ev.SCORE_MIN=threshold; rows[label]={}
        for name in paths:
            rr=e9.evaluate(ann,pred[name],meta,.05)
            rows[label][name]={key(r):r for r in rr if r['outcome']!='undecidable'}
            assert len(rows[label][name])==1764
finally:ev.SCORE_MIN=old_threshold
for name in paths:
    r=summary(rows['standard_0.3'][name]); s=saved['summary'][name]
    for metric in ('accuracy','swap','missing'):assert abs(r[metric]-s[metric])<1e-12,(name,metric)
    assert r['counts'].get('position_drift',0)==s['n_drift']
base=rows['standard_0.3']['base']; new=rows['standard_0.3']['new']; ng=rows['no_score_gate']['new']
assert base.keys()==new.keys()==ng.keys()
trans=Counter(base[k]['outcome']+' -> '+new[k]['outcome'] for k in base)
drop=Counter(ng[k]['outcome'] for k in new if new[k]['outcome']=='missing')
common={k for k in base if base[k]['outcome']!='missing' and new[k]['outcome']!='missing'}
commonstats={name:summary({k:rows['standard_0.3'][name][k] for k in common}) for name in paths}
out=dict(protocol='review_protocol_20261029.md',known_results_reproduced=True,
         identical_detector_boxes=True,frames=frame_count,instances=instances,
         summaries={label:{name:summary(rr) for name,rr in models.items()} for label,models in rows.items()},
         transition_standard=dict(trans),new_missing_with_gate_removed=dict(drop),common_output_subset=commonstats,
         note='Exploratory diagnostics only. No new success criterion, bootstrap, model inference, or independent evaluation.')
Path(__file__).with_suffix('.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=False,indent=2))
