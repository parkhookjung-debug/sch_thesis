"""Audit (2026-10-24, read-only, CPU): the paper's oracle_assignment picks the best instance for A and B independently (may reuse one
instance, and the opponent instance used for swap checks stays the automatic one). Here: best ONE-TO-ONE assignment per frame
(A,B distinct or none) maximising correct joints, scored with the normal 'auto' path. Output followup8_v110/oracle_1to1.json"""
import collections, itertools, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import eval_v77 as ev, eval_v78 as e8, eval_v79 as e9
D = HERE.parent.parent.parent/'data/derived/two_athlete'; B = D/'eval_v98_merged/v99_38g'
sys.stdout.reconfigure(encoding='utf-8'); ev.SCORE_MIN = 0.3
meta = {g: v for g, v in json.loads((B/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
ann = {g: r for g, r in e8.load_slot(B/'annotations', 1).items() if g in meta}
pred = {g: e9.add_hips(json.loads((B/'inference/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8'))) for g in ann}
orig = ev.match_athletes; tot = collections.Counter(); reuse = 0; diffs = 0
with e9.with_hips():
    for g, r in ann.items():
        pf = {f['source_frame_index']: f['people'] for f in pred[g]['frames']}
        for f in r['frames']:
            if f['review_status'] != 'complete': continue
            P = pf[f['source_frame_index']]; best = None
            opts = [None] + list(range(len(P)))
            for a, b in itertools.product(opts, opts):
                if a is not None and a == b: continue
                ev.match_athletes = lambda gt, preds, a=a, b=b: {'A': a, 'B': b}
                rec = ev.score_frame(f, P, 0.05, 'auto')
                c = collections.Counter(x['outcome'] for x in rec)
                key = (c['correct'], -c['opponent_swap'], (a is not None) + (b is not None))
                if best is None or key > best[0]: best = (key, c)
            ev.match_athletes = orig
            tot.update(best[1])
n = sum(v for k, v in tot.items() if k != 'undecidable')
out = dict(outcomes=dict(tot), n=n, accuracy=tot['correct'] / n, swap=tot['opponent_swap'] / n)
(D/'followup8_v110/oracle_1to1.json').write_text(json.dumps(out, indent=1), encoding='utf-8'); print(out)
