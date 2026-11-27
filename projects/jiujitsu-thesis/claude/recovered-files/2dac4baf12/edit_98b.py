import json
p_in = 'D:/Assign/JIUJITSU/docs/paper_draft_v98.md'
p_out = 'D:/Assign/JIUJITSU/docs/paper_draft_v98b.md'
sc = json.load(open('D:/Assign/JIUJITSU/data/derived/two_athlete/models_v108/scores.json', encoding='utf-8'))
S, C, AP = sc['summary'], sc['comparisons'], sc['ap']
s = open(p_in, encoding='utf-8').read()
CH = []


def rep(a, b, where, note):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80])
    s = s.replace(a, b, 1); CH.append((where, note))


rep('**논문 초안 v98 — 2026-10-23', '**논문 초안 v98b — 2026-10-23', '머리', '판 번호')

rep('주 모델의 정확도가 가장 높았지만 ViTPose-B·PMPose-S와 구간이 겹친다.',
    '평가한 7개 모델 중에서는 주 모델의 정확도가 가장 높았지만(부록 G의 사후 비교 제외), ViTPose-B·PMPose-S와 구간이 겹친다.',
    '6.1절', '"가장 높았다"의 범위를 "평가한 7개 모델 중(부록 G의 사후 비교 제외)"으로 명시')

rep('RTMW 정확도는 설정에 따라 0.582–0.701로 달랐지만, 30개 설정 모두에서 1위였다.',
    'RTMW 정확도는 설정에 따라 0.582–0.701로 달랐지만, 30개 설정 모두에서 7개 모델 중 1위였다.',
    '6.11절', '"1위"의 범위(7개 모델 중) 명시')

PARA = '''
**더 큰 모델로 바꿔도 상대 혼입은 줄지 않았다(사후 추가 비교, 부록 G).** 규칙을 미리 고정한 뒤, 이미 본 38그룹 자료에 같은 계열의 더 큰 공개 모델 3개(PMPose-L·H, ViTPose++-H)를 추가로 돌렸다.
큰 모델은 위치 이탈을 줄였다(PMPose-S 0.141 → H 0.114, ViTPose-B 0.141 → ViTPose++-H 0.091). 그러나 상대 혼입 비율은 6개 모델 모두 0.21–0.24, 상대 가림(L2)에서는 0.30–0.32에 머물렀다.
같은 계열에서 크기만 바꿨을 때 상대 혼입의 차이는 95% 구간이 모두 0을 포함했다. 정답 박스를 입력해도 상대 혼입은 0.175–0.210이 남았다.
여기서 정답 박스 입력은 6.4절의 정답 박스 진단과 같은 개입이다. 상대 혼입을 2/3 줄인 정답 선수 연결(예측된 사람 중 정답 선수를 고름)과는 다르다.
이 결과는 병목이 위치가 아니라 소유권이라는 결론을 지지한다.
공개 가중치 ViTPose++-H는 RTMW보다 정확도가 높았다(0.651 대 0.622, 차이 +0.030, 95% 구간 0.009–0.052). 다만 주 모델은 미리 정한 규칙대로 RTMW로 유지한다. ViTPose++-H는 요청한 CrowdPose 학습판이 아니라 COCO·AIC·MPII 등 6개 자료로 학습한 판이며, 이미 본 자료에서 고른 비교다.
'''
rep('두 순위의 Kendall τ는 0.43(95% 구간 0.33–0.62)이었다. 구간이 1에 닿지 않으므로, 두 지표가 같은 순위를 내는 재표본은 드물었다.\n',
    '두 순위의 Kendall τ는 0.43(95% 구간 0.33–0.62)이었다. 구간이 1에 닿지 않으므로, 두 지표가 같은 순위를 내는 재표본은 드물었다.\n' + PARA,
    '6.11절 끝', '사후 추가 비교 한 단락(큰 모델 3개, 혼입 그대로, ViTPose++-H가 RTMW보다 높음과 단서, 정답 박스 입력과 정답 연결의 구분)')

rep('**오류는 주로 선수 연결 단계에서 생긴다.** 정답 선수 연결을 주면 상대 혼입이 2/3 줄었지만, 정답 박스는 거의 줄이지 못했다(그림 10).\n',
    '**오류는 주로 선수 연결 단계에서 생긴다.** 정답 선수 연결을 주면 상대 혼입이 2/3 줄었지만, 정답 박스는 거의 줄이지 못했다(그림 10).\n'
    '같은 계열의 더 큰 모델로 바꿔도 상대 혼입은 그대로였다(6.11절, 부록 G).\n',
    '7장', '모델을 키워도 혼입은 그대로라는 한 문장')

NM = [('rtmo_rtmw', 'rtmw_gtbox', 'RTMW(주 모델)'), ('pmpose_s', 'pmpose_s_gtbox', 'PMPose-S'), ('pmpose_l', 'pmpose_l_gtbox', 'PMPose-L*'),
      ('pmpose_h', 'pmpose_h_gtbox', 'PMPose-H*'), ('vitpose_b', 'vitpose_b_gtbox', 'ViTPose-B'), ('vitpose_plus_h', 'vitpose_plus_h_gtbox', 'ViTPose++-H*')]
f3 = lambda x: f'{x:.3f}'
t1 = ['표 G1. 검출 박스 조건(기존 RTMO-L 박스, 판정 관절 1,764개; * = 사후 추가 모델)', '',
      '| 모델 | 정확도 (95% CI) | 위치만 | 상대 혼입 | 위치 이탈 | 누락 | L2 상대 혼입 | AP | RTMW − 모델 (95% 구간, Holm p) |',
      '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
for d, g, n in NM:
    x = S[d]; k = 'det|' + d
    cmp = f"{C[k]['diff']:+.3f} ({C[k]['lo']:.3f} – {C[k]['hi']:.3f}, {C[k]['p_holm']:.3f})" if k in C else '—'
    t1.append(f"| {n} | {f3(x['accuracy'])} ({f3(x['ci'][0])}–{f3(x['ci'][1])}) | {f3(x['position_only'])} | {f3(x['swap'])} | {f3(x['drift'])} | {f3(x['missing'])} | {f3(x['occ']['L2']['swap'])} | {f3(AP[d])} | {cmp} |")
t2 = ['', '표 G2. 정답 박스 조건(진단; 사람이 그린 몸 박스 입력)', '',
      '| 모델 | 정확도 (95% CI) | 상대 혼입 | 위치 이탈 | 누락 | 상대 혼입 수: 검출 → 정답 박스 | RTMW − 모델 (95% 구간, Holm p) |',
      '| --- | --- | ---: | ---: | ---: | --- | --- |']
for d, g, n in NM:
    x = S[g]; k = 'gt|' + d
    cmp = f"{C[k]['diff']:+.3f} ({C[k]['lo']:.3f} – {C[k]['hi']:.3f}, {C[k]['p_holm']:.3f})" if k in C else '—'
    t2.append(f"| {n} | {f3(x['accuracy'])} ({f3(x['ci'][0])}–{f3(x['ci'][1])}) | {f3(x['swap'])} | {f3(x['drift'])} | {f3(x['missing'])} | {S[d]['n_swap']} → {x['n_swap']} | {cmp} |")
t3 = ['', '표 G3. 같은 계열에서 모델 크기를 바꿨을 때 상대 혼입 비율의 차이(검출 박스, 짝지은 그룹 bootstrap 2,000회)', '',
      '| 비교 | 상대 혼입 차이 (작은 모델 − 큰 모델) | 95% 구간 |', '| --- | ---: | --- |']
for k, lab in (('swap|pmpose_l', 'PMPose-S − PMPose-L'), ('swap|pmpose_h', 'PMPose-S − PMPose-H'), ('swap|vitpose_plus_h', 'ViTPose-B − ViTPose++-H')):
    t3.append(f"| {lab} | {C[k]['diff']:+.3f} | {C[k]['lo']:.3f} – {C[k]['hi']:.3f} |")
APPG = ('\n\n## 부록 G. 사후 추가 모델 비교 (6.11절)\n\n'
        '규칙 문서는 models_plan_v108(2026-10-23 19:58 저장, SHA-256은 결과 폴더의 plan_sha256.txt)이다. 이미 본 38그룹 자료에서 한 사후 비교이며, 본 결과(표 2와 기존 7개 모델)는 바꾸지 않는다.\n'
        '추가 모델은 공개 가중치를 학습·조정 없이 썼다. PMPose-L·H는 BBoxMaskPose 공개 가중치이고, PMPose-S와 같은 코드와 입력(256×192, 마스크 없음)으로 돌렸다.\n'
        'ViTPose++-H는 ViTPose 저자 조직의 공개 가중치다. 학습 자료는 COCO·AIC·MPII·AP-10K·APT-36K·COCO-WholeBody이며, CrowdPose 학습판(ViTPose-H*)은 내려받기가 막혀 쓰지 못했다.\n'
        '채점은 본문과 같다(관절 문턱 0.3, IoU 연결, 0.05·s). Holm 보정은 각 조건 안의 추가 모델 3개끼리 했다. PMPose-S·ViTPose-B의 정답 박스 조건은 비교 기준으로 이번에 새로 돌렸다. 기존 검출 박스 결과를 다시 돌린 재현 확인에서 ViTPose-B는 완전히 같았고, PMPose-S는 하체 관절 8,790개 중 3개만 달랐다.\n\n'
        + '\n'.join(t1 + t2 + t3) + '\n')
s = s.rstrip('\n') + APPG
log = ('### v98b에서 바뀐 점\n\n| 위치 | 바뀐 내용 |\n| --- | --- |\n' + '\n'.join(f'| {w} | {n} |' for w, n in CH) +
       '\n| 부록 G(새 부록) | 사후 추가 모델 비교: 검출 박스(표 G1)·정답 박스(표 G2) 조건, 모델 크기별 상대 혼입 차이(표 G3) |\n\n'
       '초록과 결론은 바꾸지 않았다. 기존 숫자와 인용 번호는 v98과 기계 대조로 바뀌지 않았음을 확인했다.\n\n')
rep('### v98에서 바뀐 점\n', log + '### v98에서 바뀐 점\n', '부록 D', 'v98b 변경 기록')
open(p_out, 'w', encoding='utf-8').write(s)
for w, n in CH: print(w, '|', n)
