"""v110 diagnosis (exploratory, after both rules failed the pre-set bar): joint-level outcome cross-tab RTMW vs SAM 3D Body (same boxes)."""
import collections, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import eval_v77 as ev, eval_v78 as e8, eval_v79 as e9
D = HERE.parent.parent.parent/'data/derived/two_athlete'; B = D/'eval_v98_merged/v99_38g'
sys.stdout.reconfigure(encoding='utf-8'); ev.SCORE_MIN = 0.3
meta = {g: v for g, v in json.loads((B/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
ann = {g: r for g, r in e8.load_slot(B/'annotations', 1).items() if g in meta}
rd = lambda p: json.loads(p.read_text(encoding='utf-8'))
out = {}
for c, rn, sn in (('det', 'rtmo_rtmw', 'sam3d_det'), ('gt', 'rtmw_gtbox', 'sam3d_gt')):
    a = e9.evaluate(ann, {g: rd(B/'inference'/rn/f'{g}.json') for g in ann}, meta, 0.05)
    b = e9.evaluate(ann, {g: rd(D/'models_v109/inference'/sn/f'{g}.json') for g in ann}, meta, 0.05)
    t = collections.Counter((x['outcome'], y['outcome']) for x, y in zip(a, b) if x['outcome'] != 'undecidable')
    occ = collections.Counter((x['occlusion'], x['outcome'], y['outcome']) for x, y in zip(a, b) if x['outcome'] == 'opponent_swap')
    out[c] = {f'{k[0]}|{k[1]}': v for k, v in sorted(t.items())}; out[c + '_swaps_by_occ'] = {'|'.join(k): v for k, v in sorted(occ.items())}
    sw = sum(v for k, v in t.items() if k[0] == 'opponent_swap'); both = t[('opponent_swap', 'opponent_swap')]
    print(c, 'RTMW swaps', sw, '-> SAM also swap', both, 'SAM correct', t[('opponent_swap', 'correct')], 'SAM drift', t[('opponent_swap', 'position_drift')])
    print(c, 'RTMW correct', sum(v for k, v in t.items() if k[0] == 'correct'), '-> SAM correct', t[('correct', 'correct')], 'SAM drift', t[('correct', 'position_drift')], 'SAM swap', t[('correct', 'opponent_swap')])
(D/'followup8_v110/diag_v110.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
