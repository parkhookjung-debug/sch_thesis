"""v112 oracle audit (.venv, CPU, stored predictions only; 38 groups, RTMO->RTMW, v88/v99 scoring @0.05*s, score >= 0.3).
(a) independent oracle = eval_v77 'oracle_assignment' (best instance per athlete chosen independently; may reuse one instance;
    opponent instance for the swap test stays the automatic one)
(b) swap-only: the automatic pair (a0, b0) or its exchange (b0, a0)
(c) one-to-one: any distinct pair of instances (or none) - exhaustive search, equivalent to an assignment (Hungarian) optimum
(d) joint-wise upper bound: a scorable joint is 'correct' if ANY instance has a same-type joint (score >= 0.3) within 0.05*s
Selection key for (b)/(c): most correct joints, then fewest opponent swaps, then more athletes linked.
Output: data/derived/two_athlete/eval_v112_oracle/audit.json"""
import collections
import itertools
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v77 as ev
import eval_v78 as e8
import eval_v79 as e9

D = HERE.parent.parent/'data/derived/two_athlete'
B = D/'eval_v98_merged/v99_38g'
OUT = D/'eval_v112_oracle'


def main():
    sys.stdout.reconfigure(encoding='utf-8'); ev.SCORE_MIN = 0.3; OUT.mkdir(parents=True, exist_ok=True)
    meta = {g: v for g, v in json.loads((B/'group_meta.json').read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = {g: r for g, r in e8.load_slot(B/'annotations', 1).items() if g in meta}
    assert not any(g in {f'G{i}' for i in range(81, 200)} for g in ann)
    pred = {g: e9.add_hips(json.loads((B/'inference/rtmo_rtmw'/f'{g}.json').read_text(encoding='utf-8'))) for g in ann}
    orig = ev.match_athletes
    rows = {k: [] for k in ('auto', 'a_indep', 'b_swap', 'c_1to1', 'd_joint')}
    reuse = 0; loss_frames = 0; loss_joints = 0
    with e9.with_hips():
        for g, r in ann.items():
            pf = {f['source_frame_index']: f['people'] for f in pred[g]['frames']}
            for f in r['frames']:
                if f['review_status'] != 'complete': continue
                P = pf[f['source_frame_index']]
                usable = {a['athlete_id']: (a['body_box'] if a['identity_visibility'] == 'identifiable' else None) for a in f['athletes']}
                auto = orig(usable, P)
                def score(a, b):
                    ev.match_athletes = lambda gt, preds: {'A': a, 'B': b}
                    try: return ev.score_frame(f, P, 0.05, 'auto')
                    finally: ev.match_athletes = orig
                tag = lambda recs: [dict(x, group=g) for x in recs]
                rows['auto'] += tag(score(auto.get('A'), auto.get('B')))
                ra = ev.score_frame(f, P, 0.05, 'oracle_assignment'); rows['a_indep'] += tag(ra)
                # which instances did (a) choose? (same rule as eval_v77: per athlete, max over [None]+all by (#correct, linked))
                opts = [None] + list(range(len(P))); pick = {}
                for aid in ('A', 'B'):
                    other = 'B' if aid == 'A' else 'A'
                    def nc(o, aid=aid, other=other):
                        rec = score(o, auto.get(other)) if aid == 'A' else score(auto.get(other), o)
                        return sum(x['outcome'] == 'correct' for x in rec if x['athlete'] == aid)
                    pick[aid] = max(opts, key=lambda o: (nc(o), o is not None)) if usable.get(aid) is not None and f['shot_or_replay_transition'] is not True else auto.get(aid)
                if pick['A'] is not None and pick['A'] == pick['B']: reuse += 1
                key = lambda recs, a, b: (sum(x['outcome'] == 'correct' for x in recs), -sum(x['outcome'] == 'opponent_swap' for x in recs), (a is not None) + (b is not None))
                cand_b = [(auto.get('A'), auto.get('B')), (auto.get('B'), auto.get('A'))]
                best_b = max(((key(score(a, b), a, b), a, b) for a, b in cand_b), key=lambda t: t[0]); rows['b_swap'] += tag(score(best_b[1], best_b[2]))
                cand_c = [(a, b) for a, b in itertools.product(opts, opts) if a is None or a != b]
                best_c = max(((key(score(a, b), a, b), a, b) for a, b in cand_c), key=lambda t: t[0]); rc = score(best_c[1], best_c[2]); rows['c_1to1'] += tag(rc)
                ci, cc = sum(x['outcome'] == 'correct' for x in ra), best_c[0][0]
                if cc < ci: loss_frames += 1; loss_joints += ci - cc
                # (d) joint-wise: correct if any instance has a same-type joint within thr
                for x in rc:
                    y = dict(x, group=g)
                    if x['outcome'] != 'undecidable':
                        a = next(at for at in f['athletes'] if at['athlete_id'] == x['athlete']); s = ev.diag(a['body_box']); xy = a['keypoints'][x['joint']]['xy']
                        hit = any(ev.dist(xy, c[1]) / s <= 0.05 for p in P for c in ev.candidates(p, x['joint_type']))
                        y['outcome'] = 'correct' if hit else ('missing' if not any(ev.candidates(p, x['joint_type']) for p in P) else 'position_drift')
                    rows['d_joint'].append(y)
    def summ(rs):
        sc = [x for x in rs if x['outcome'] != 'undecidable']; c = collections.Counter(x['outcome'] for x in sc); n = len(sc)
        by = collections.defaultdict(lambda: [0, 0, 0])
        for x in sc: v = by[x['group']]; v[0] += x['outcome'] == 'correct'; v[1] += x['outcome'] == 'opponent_swap'; v[2] += 1
        gs = sorted(by); rng = random.Random(112); A, S = [], []
        for _ in range(2000):
            smp = [rng.choice(gs) for _ in gs]; t = [sum(by[q][i] for q in smp) for i in range(3)]; A.append(t[0] / t[2]); S.append(t[1] / t[2])
        A.sort(); S.sort(); q = lambda v: [v[50], v[1949]]
        return dict(n=n, correct=c['correct'], accuracy=c['correct'] / n, acc_ci=q(A), swap=c['opponent_swap'], swap_rate=c['opponent_swap'] / n, swap_ci=q(S),
                    drift=c['position_drift'], missing=c['missing'])
    res = {k: summ(v) for k, v in rows.items()}
    res['independent_oracle_reused_same_instance_frames'] = reuse
    res['one_to_one_lower_than_independent'] = dict(frames=loss_frames, joints=loss_joints)
    (OUT/'audit.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    for k, v in res.items(): print(k, v)


if __name__ == '__main__':
    main()
