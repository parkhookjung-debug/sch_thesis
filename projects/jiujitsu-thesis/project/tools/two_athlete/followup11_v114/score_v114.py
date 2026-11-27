"""v114 one-time scoring (.venv; plan docs/followup11_plan_v114.md) - run ONLY after the user finished judging.
Primary: judged opponent-swap rate = items where the judged athlete is the other athlete / judgeable items (A, B, neither).
Secondary: neither rate, missing rate (claims without a present point / all athlete x joint x keyframe claims), output rate,
clicks / time / failures from the start-fix saves. Comparison click5 - box, paired group bootstrap 1,000 (seed 114); rtmw reported.
Output followup11_v114/score.json"""
import collections
import json
from pathlib import Path
import random
import sys

ROOT = Path('D:/Assign/JIUJITSU'); F14 = ROOT/'data/derived/two_athlete/followup11_v114'
STORE = ROOT/'data/annotations/judge_v114'; SAVE = ROOT/'data/annotations/startfix_v114'


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    if (F14/'score.json').exists(): raise SystemExit('already scored once; not re-run')
    key = json.loads((F14/'judge/key.json').read_text(encoding='utf-8'))['claims']; lab = {}
    for line in (STORE/'judgments.jsonl').read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        r = json.loads(line)
        if r['label'] == 'UNDO': lab.pop(r['item'], None)
        else: lab[r['item']] = r['label']
    per = {m: collections.defaultdict(lambda: collections.Counter()) for m in ('box', 'click5', 'rtmw')}
    for c in key:
        P = per[c['method']][c['g']]; P['claims'] += 1
        if not c['present']: P['missing'] += 1; continue
        P['present'] += 1; l = lab.get(c['item'])
        if l is None: P['unjudged'] += 1; continue
        if l == 'unsure': P['unsure'] += 1; continue
        P['judgeable'] += 1
        if l == 'neither': P['neither'] += 1
        elif l == c['athlete']: P['own'] += 1
        else: P['swap'] += 1
    tot = lambda m: sum((per[m][g] for g in per[m]), collections.Counter())
    summ = {m: dict(tot(m), swap_rate=tot(m)['swap'] / max(1, tot(m)['judgeable']), neither_rate=tot(m)['neither'] / max(1, tot(m)['judgeable']),
                    missing_rate=tot(m)['missing'] / max(1, tot(m)['claims']), output_rate=tot(m)['present'] / max(1, tot(m)['claims'])) for m in per}
    gs = sorted(set(per['box']) | set(per['click5'])); rng = random.Random(114); d = []
    rate = lambda m, smp: sum(per[m][g]['swap'] for g in smp) / max(1, sum(per[m][g]['judgeable'] for g in smp))
    for _ in range(1000):
        smp = [rng.choice(gs) for _ in gs]; d.append(rate('click5', smp) - rate('box', smp))
    d.sort()
    diff = dict(diff=rate('click5', gs) - rate('box', gs), ci=[d[25], d[974]])
    saves = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(SAVE.glob('G8*.json'))]
    effort = dict(groups=len(saves), seconds=[s['seconds'] for s in saves], clicks=[s[a].get('n_clicks', len(s[a]['clicks'])) for s in saves for a in 'AB'],
                  failed=sum(bool(s[a].get('failed')) for s in saves for a in 'AB'), changed_frame=sum(bool(s.get('changed_frame')) for s in saves))
    res = dict(summary=summ, click5_minus_box=diff, criterion_pass=diff['ci'][1] < 0, effort=effort,
               unjudged=sum(tot(m)['unjudged'] for m in per), per_group={m: {g: dict(v) for g, v in per[m].items()} for m in per})
    (F14/'score.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({k: res[k] for k in ('summary', 'click5_minus_box', 'criterion_pass', 'effort', 'unjudged')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
