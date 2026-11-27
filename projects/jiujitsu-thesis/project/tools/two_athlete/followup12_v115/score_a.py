"""v115 scoring (.venv; plan docs/followup12_plan_v115.md): B0, v111 P1_T1, v113 P1_T1c, v115 P1_T1a on the same 1,223 joints.
Criterion: v115 vs B0 swap-difference 95% CI upper < 0 and accuracy-difference CI lower > -0.02 (paired group bootstrap 1,000, seed 115).
Output followup12_v115/score.json"""
import collections
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'followup9_v111')); sys.path.insert(0, str(HERE.parent))
import eval_v101_method as M
import score as S

F9 = M.D/'followup9_v111'; F10 = M.D/'followup10_v113'; F12 = M.D/'followup12_v115'


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    for name, src in (('P1_T1', F9/'pose/P1_T1'), ('P1_T1c', F10/'pose/P1_T1c')):   # read-only copies of stored results
        for ds in ('dev', 'holdout'):
            dst = F12/'pose'/name/ds
            if not dst.exists(): shutil.copytree(src/ds, dst)
    S.F9 = F12; S.SET = ['P1_T1', 'P1_T1c', 'P1_T1a']
    data = {ds: M.load(ds) for ds in ('dev', 'holdout')}
    by = {ds: S.rows_for(ds, data[ds]) for ds in data}
    rows = {n: by['dev'][n] + by['holdout'][n] for n in ('B0', 'P1_T1', 'P1_T1c', 'P1_T1a')}
    key = lambda r: (r['group'], r['frame'], r['athlete'], r['joint'])
    b0 = {key(r): r['outcome'] for r in rows['B0']}
    def pres(n):
        t = collections.Counter((b0[key(r)], r['outcome']) for r in rows[n]); c = sum(v for (a, _), v in t.items() if a == 'correct')
        return dict(rate=t[('correct', 'correct')] / c, table={f'{a}->{b}': v for (a, b), v in sorted(t.items())})
    res = dict(stats={n: S.stat(r) for n, r in rows.items()},
               v115_vs_B0=S.boot(rows['P1_T1a'], rows['B0'], N=1000, seed=115), v115_vs_v111=S.boot(rows['P1_T1a'], rows['P1_T1'], N=1000, seed=115),
               v115_vs_v113=S.boot(rows['P1_T1a'], rows['P1_T1c'], N=1000, seed=115), v113_vs_B0=S.boot(rows['P1_T1c'], rows['B0'], N=1000, seed=115),
               preservation={n: pres(n) for n in ('P1_T1', 'P1_T1c', 'P1_T1a')})
    c = res['v115_vs_B0']; res['criterion'] = dict(swap_ci_below_0=c['swap_ci'][1] < 0, noninferior_0_02=c['acc_ci'][0] > -0.02); res['pass'] = all(res['criterion'].values())
    nm = json.loads((F12/'naming.json').read_text(encoding='utf-8'))
    res['naming'] = dict(groups=len(nm), failed=[x['group'] for x in nm if x.get('failed') or x.get('status')], swapped=sum(bool(x.get('swapped')) for x in nm),
                         k0_quality=dict(collections.Counter(('양호' if all(v == '양호' for v in x['k0_quality'].values()) else min(x['k0_quality'].values(), key=['상대 선택', '두 사람 혼합', '자기 일부 누락', '미확정', '양호'].index)) if x.get('k0_quality') else 'n/a' for x in nm)))
    clicks = []
    for ds in ('dev', 'holdout'):
        for p in (F12/'track/raw'/ds).glob('*/track.json'):
            t = json.loads(p.read_text(encoding='utf-8')); clicks += [c_['n_pos'] + c_['n_neg'] for c_ in t['correction'].values()]
    res['clicks'] = dict(targets=len(clicks), with_clicks=sum(x > 0 for x in clicks), total=sum(clicks))
    (F12/'score.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: o.item()), encoding='utf-8')
    for k in ('stats', 'v115_vs_B0', 'v115_vs_v111', 'v115_vs_v113', 'v113_vs_B0', 'criterion', 'pass', 'naming', 'clicks'): print(k, res[k])
    print('preservation', {k: round(v['rate'], 3) for k, v in res['preservation'].items()})


if __name__ == '__main__':
    main()
