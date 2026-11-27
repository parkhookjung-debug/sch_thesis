"""v101 test B scoring (run ONCE, after the human ownership judging of G81-G88 is finished; protocol docs/followup3_protocol_v101.md §4).
Per claim (method, group, frame, athlete, joint) with a shown item: the human label (last non-UNDO label of that item) is
  correct  = label equals the claimed athlete;  wrong = the other athlete ('opponent') or 'neither';  excluded = 'unsure' / not judged.
Ownership accuracy = correct / (correct + wrong). Paired group bootstrap (1,000, seed 101) of M101 - B1; verdict
'개선 확인' if the lower bound > 0, otherwise '확인 안 됨'. Auxiliary (not in the frozen protocol, defined before judging):
coverage = shown joints / expected joints (2 athletes x 6 joints x test keyframes) and knee/ankle-only accuracy.
Output: followup3_v101/judge_score.json and docs/followup3_judge_result_v101.md (refuses to overwrite)."""
import collections
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
J = ROOT/'data/derived/two_athlete/holdout_v101/judge'
STORE = ROOT/'data/annotations/judge_v101'
OUT = ROOT/'data/derived/two_athlete/followup3_v101/judge_score.json'
DOC = ROOT/'docs/followup3_judge_result_v101.md'
N_BOOT = 1000


def labels():
    done = {}
    for line in (STORE/'judgments.jsonl').read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        r = json.loads(line)
        if r['label'] == 'UNDO': done.pop(r['item'], None)
        else: done[r['item']] = r['label']
    return done


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    if OUT.exists() or DOC.exists(): raise SystemExit('이미 채점했습니다(1회 규칙). 기존 결과: ' + str(OUT))
    key = json.loads((J/'key.json').read_text(encoding='utf-8'))['claims']; lab = labels()
    n_items = len(json.loads((J/'items.json').read_text(encoding='utf-8'))['items'])
    rows = []
    for c in key:
        out = 'absent'
        if c['present']:
            l = lab.get(c['item'])
            if l is None: out = 'unjudged'
            elif l == 'unsure': out = 'unsure'
            elif l == c['athlete']: out = 'correct'
            elif l == 'neither': out = 'neither'
            else: out = 'opponent'
        rows.append(dict(c, outcome=out, ka=c['joint'].split('_')[1] in ('knee', 'ankle')))
    methods = sorted({r['method'] for r in rows})

    def acc(rs):
        c = sum(r['outcome'] == 'correct' for r in rs); w = sum(r['outcome'] in ('opponent', 'neither') for r in rs)
        return c, w

    def summ(rs):
        cnt = collections.Counter(r['outcome'] for r in rs); c, w = acc(rs); ka = acc([r for r in rs if r['ka']])
        return dict(expected=len(rs), counts=dict(cnt), accuracy=c / (c + w) if c + w else None,
                    opponent_rate=cnt['opponent'] / (c + w) if c + w else None, coverage=1 - cnt['absent'] / len(rs) if rs else None,
                    knee_ankle_accuracy=ka[0] / sum(ka) if sum(ka) else None)

    res = {m: summ([r for r in rows if r['method'] == m]) for m in methods}
    per_group = {m: {g: summ([r for r in rows if r['method'] == m and r['g'] == g]) for g in sorted({r['g'] for r in rows})} for m in methods}
    by = {m: collections.defaultdict(lambda: [0, 0, 0]) for m in methods}
    for r in rows:
        v = by[r['method']][r['g']]; v[0] += r['outcome'] == 'correct'; v[1] += r['outcome'] in ('opponent', 'neither'); v[2] += r['outcome'] == 'opponent'
    gs = sorted({r['g'] for r in rows}); rng = random.Random(101); da, do = [], []
    for _ in range(N_BOOT):
        s = [rng.choice(gs) for _ in gs]
        a = [sum(by['M101'][g][i] for g in s) for i in range(3)]; b = [sum(by['B1'][g][i] for g in s) for i in range(3)]
        if a[0] + a[1] and b[0] + b[1]:
            da.append(a[0] / (a[0] + a[1]) - b[0] / (b[0] + b[1])); do.append(a[2] / (a[0] + a[1]) - b[2] / (b[0] + b[1]))
    da.sort(); do.sort(); q = lambda v: [v[int(.025 * len(v))], v[int(.975 * len(v)) - 1]]
    ci, cio = q(da), q(do); verdict = '개선 확인' if ci[0] > 0 else '확인 안 됨'
    judged = collections.Counter(lab.values())
    out = dict(protocol='docs/followup3_protocol_v101.md §4', items=n_items, judged=dict(judged), unjudged_items=n_items - len(lab),
               results=res, per_group=per_group, M101_minus_B1=dict(acc_diff_ci95=ci, opp_rate_diff_ci95=cio, groups=len(gs), n_boot=N_BOOT), verdict=verdict)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    f = lambda v: '—' if v is None else f'{v:.3f}'
    L = ['# 외부 시험 B (G81~) 소유권 판정 채점 결과 v101', '',
         f'- 프로토콜: docs/followup3_protocol_v101.md §4 (1회 채점). 판정 문항 {n_items}개, 판정 {sum(judged.values())}개 '
         f'(A {judged["A"]}, B {judged["B"]}, 둘 다 아님 {judged["neither"]}, 판단 불가 {judged["unsure"]}), 미판정 {n_items - len(lab)}개.',
         '- 사람 판정 1인(정답 좌표 아님, 소유권만). 위치 정확도는 재지 않았다.', '',
         '| 방법 | 소유권 정확도 | 상대 선수로 판정 비율 | 무릎·발목 정확도 | 관절 표시율(보조) |', '| --- | ---: | ---: | ---: | ---: |']
    names = {'B1': 'B1 키프레임 추적(한 번 지정)', 'M101': 'M101 (v101 고정 방법)'}
    for m in methods:
        s = res[m]; L.append(f"| {names.get(m, m)} | {f(s['accuracy'])} | {f(s['opponent_rate'])} | {f(s['knee_ankle_accuracy'])} | {f(s['coverage'])} |")
    L += ['', f'- **M101 − B1 정확도 차이 95% 구간: {ci[0]*100:+.1f} ~ {ci[1]*100:+.1f}%p** (그룹 {len(gs)}개 bootstrap {N_BOOT}회), '
          f'상대 판정 비율 차이 {cio[0]*100:+.1f} ~ {cio[1]*100:+.1f}%p.', f'- **판정: {verdict}** (구간 하한 > 0이면 개선 확인).', '',
          '## 그룹별 소유권 정확도', '', '| 그룹 | ' + ' | '.join(methods) + ' |', '| --- |' + ' ---: |' * len(methods)]
    for g in gs: L.append(f'| {g} | ' + ' | '.join(f(per_group[m][g]['accuracy']) for m in methods) + ' |')
    DOC.write_text('\n'.join(L) + '\n', encoding='utf-8'); print('\n'.join(L))


if __name__ == '__main__':
    main()
