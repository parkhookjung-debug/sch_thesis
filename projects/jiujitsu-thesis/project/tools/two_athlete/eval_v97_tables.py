"""v97 (.venv): result tables (Korean markdown) from candidates_{dev,harmony}.json, harmony_warn.json, finetune_eval.json
-> data/derived/two_athlete/nolabel_v97/tables.md (used to write docs/nolabel_results_v97.md)."""
import json
from pathlib import Path

V97 = Path('D:/Assign/JIUJITSU/data/derived/two_athlete/nolabel_v97')
NAMES = {'base': '기준선: RTMW + 정답 박스 연결(v88)', 'oracle': '상한: 정답 연결', 'trk_reinit': '추적 연결(직전 지정, v90)', 'legs_reinit': '다리 재배정(직전 지정, v90)',
         'trk_once': '추적 연결(한 번 지정)', 'legs_once': '다리 재배정(한 번 지정)', 'A1_gate': 'A1 마스크 연결(기억 제한)', 'A1_nogate': 'A1 마스크 연결(제한 없음)',
         'A2_gate': 'A2 마스크 다리 배정(기억 제한)', 'A2_nogate': 'A2 마스크 다리 배정(제한 없음)', 'A3_gate': 'A3 마스크 조건 입력 RTMW', 'A3B_gate': 'A3 + B 합의(탐색 조합)', 'A1_box': '[탐색] A1 박스 프롬프트', 'A2_box': '[탐색] A2 박스 프롬프트', 'A2B_box': '[탐색] A2+B 박스 프롬프트', 'A3_box': '[탐색] A3 박스 프롬프트', 'A3B_box': '[탐색] A3+B 박스 프롬프트',
         'A2B_gate': 'A2 + B 합의', 'A2B_nogate': 'A2(제한 없음) + B 합의', 'B1_base': 'B1 7모델 합의(기준선 위)', 'B2_legs_once': 'B2 합의(다리 재배정 위)',
         'C1_median': 'C1 중앙값 다듬기', 'C2_oneeuro': 'C2 One-Euro 다듬기', 'B2C1': 'C1 + B 합의'}
ORDER = list(NAMES)


def f3(x): return '—' if x is None else f'{x:.3f}'


def ci(v, pct=False): return '—' if not v else (f'{v[0]*100:+.1f}–{v[1]*100:+.1f}%p' if pct else f'{v[0]:+.3f}–{v[1]:+.3f}')


def cand_table(d, ka=False):
    L = ['| 방법 | 판정 관절 | 정확도 @5% | @10% | 상대 혼입 (비율) | 정확도 차이 95% CI | 혼입 비율 차이 95% CI | L0 / L1 / L2 | 무릎각 오차 중앙값 | 상대 관절 무릎각 | OKS≥0.5 |',
         '| --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: |']
    for m in ORDER:
        if m not in d['methods']: continue
        v = d['methods'][m]; s = v['summary']; b = v['vs_base_knee_ankle'] if ka else v['vs_base']
        if ka:
            k = s['knee_ankle']
            L.append(f"| {NAMES[m]}{'' if v['complete'] else ' (일부)'} | {k['n']} | {f3(k['accuracy'])} | — | {k['opponent']} ({f3(k['opponent_rate'])}) | {ci(b['acc_diff'], True)} | {ci(b['opp_rate_diff'], True)} | — | — | — | — |")
            continue
        o = s['by_occ']; kn = s['knee']; me = '—' if kn['median_err'] is None else f"{kn['median_err']:.1f}°"
        L.append(f"| {NAMES[m]}{'' if v['complete'] else ' (일부)'} | {s['n']} | {f3(s['accuracy'])} | {f3(s['acc10'])} | {s['opponent']} ({f3(s['opponent_rate'])}) | {ci(b['acc_diff'], True)} | "
                 f"{ci(b['opp_rate_diff'], True)} | {' / '.join(f3(o[l]['accuracy']) for l in ('L0', 'L1', 'L2'))} | "
                 f"{me} | {f3(kn['opp_share'])} | {f3(s['oks']['pass50'])} |")
    return L


def cat_table(d):
    L = ['| 방법 | 전체 뒤바뀜 | 다른 인스턴스로 고침 가능 | 섞임 | 기준선에서 혼입 없던 선수 |', '| --- | ---: | ---: | ---: | ---: |']
    for m in ORDER:
        if m not in d['methods']: continue
        c = d['methods'][m]['summary']['swap_by_cat']
        L.append(f"| {NAMES[m]} | {c.get('relink_fixable_label_swap', 0)} | {c.get('relink_fixable', 0)} | {c.get('mixed', 0)} | {c.get('ok', 0)} |")
    return L


def main():
    import sys; sys.stdout.reconfigure(encoding='utf-8')
    L = ['# v97 표 (자동 생성)', '']
    for ds in ('dev', 'harmony'):
        p = V97/f'candidates_{ds}.json'
        if not p.exists(): continue
        d = json.loads(p.read_text(encoding='utf-8'))
        L += [f'## 후보 비교 — {ds}', ''] + cand_table(d) + ['']
        if ds == 'dev':
            L += ['### 남은 혼입 관절의 기준선 유형(v90 link_diag)', ''] + cat_table(d) + ['']
            if 'E2' in d:
                e = d['E2']; L += ['### E2 (174장 전체) B1 합의', '', f"- 기준선 {f3(e['base']['accuracy'])} (혼입 {e['base']['opponent']}), B1 {f3(e['B1']['accuracy'])} (혼입 {e['B1']['opponent']}), 차이 {ci(e['B1_vs_base']['acc_diff'], True)}", '']
        else:
            L += ['### 무릎·발목만', ''] + cand_table(d, ka=True) + ['']
    p = V97/'harmony_warn.json'
    if p.exists():
        h = json.loads(p.read_text(encoding='utf-8'))
        L += ['## Harmony4D 영상 경고 확인', '', f"그룹 {h['groups']}, 관절 {h['joints']}, 혼입 비율 {f3(h['opponent_rate'])}", '',
              '| 범위 | 혼입 비율 | AUROC 점수 / 경고 / 결합 | 경고−점수 CI | 결합−점수 CI | 20% 제외: 점수 / 결합 (혼입, 정확도) | 30% 제외: 점수 / 결합 |', '| --- | ---: | --- | --- | --- | --- | --- |']
        for part in ('all', 'knee_ankle'):
            r = h[part]; a = r['auroc']; rm = r['removal']
            cell = lambda x: f"{f3(rm[f'score@{x}']['opponent'])}/{f3(rm[f'mean_rank@{x}']['opponent'])}, {f3(rm[f'score@{x}']['accuracy'])}/{f3(rm[f'mean_rank@{x}']['accuracy'])}"
            L.append(f"| {'전체' if part == 'all' else '무릎·발목'} | {f3(r['opponent_rate'])} | {f3(a['score'])} / {f3(a['warn'])} / {f3(a['mean_rank'])} | {ci(r['ci'].get('auroc_warn_minus_score'))} | "
                     f"{ci(r['ci'].get('auroc_mean_rank_minus_score'))} | {cell(20)} | {cell(30)} |")
        L += ['', f"제외 없음 정확도 {f3(h['all']['all']['accuracy'])}; 결합 20% 제외 시 혼입 변화 CI {ci(h['all']['ci'].get('opp_drop_vs_none_20'), True)}, 30% {ci(h['all']['ci'].get('opp_drop_vs_none_30'), True)}", '']
    p = V97/'finetune_eval.json'
    if p.exists():
        fe = json.loads(p.read_text(encoding='utf-8'))
        for ds in ('dev', 'harmony'):
            if ds not in fe: continue
            L += [f'## D 미세조정 — {ds}', '', '| 모델 | 정확도 @5% | @10% | 상대 혼입 | 무릎·발목 정확도 | 원래 ViTPose-B 대비 차이 CI | 무릎·발목 차이 CI | RTMW 대비 차이 CI | L0 / L1 / L2 |',
                  '| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |']
            for m, v in fe[ds].items():
                s = v['summary']; o = s['by_occ']
                L.append(f"| {m} | {f3(s['accuracy'])} | {f3(s['acc10'])} | {s['opponent']} | {f3(s['knee_ankle']['accuracy'])} | {ci(v['vs_vitpose_b']['acc_diff'], True)} | "
                         f"{ci(v['vs_vitpose_b_knee_ankle']['acc_diff'], True)} | {ci(v['vs_rtmw']['acc_diff'], True)} | {' / '.join(f3(o[l]['accuracy']) for l in ('L0', 'L1', 'L2'))} |")
            L.append('')
        if 'training' in fe: L += ['학습: ' + '; '.join(f"{p}% = 사람 crop {t['crops']}개, 시퀀스 {t['sequences']}개, {t['steps']} step, {t['sec']}초" for p, t in fe['training'].items()), '']
    (V97/'tables.md').write_text('\n'.join(L) + '\n', encoding='utf-8'); print('\n'.join(L))


if __name__ == '__main__':
    main()
