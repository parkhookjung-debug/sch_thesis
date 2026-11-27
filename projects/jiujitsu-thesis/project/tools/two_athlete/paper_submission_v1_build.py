"""Submission text builder: docs/paper_draft_v98j.md -> docs/paper_submission_v1.md (v98j untouched). Numbers and citations are carried over; section 8's detail
moves to appendix D, the change log is dropped, internal version labels become experiment numbers."""
from pathlib import Path
import re

D = Path('D:/Assign/JIUJITSU/docs'); L = (D/'paper_draft_v98j.md').read_text(encoding='utf-8').split('\n')
ANN = '3448932ce154d90f6dc98baf89f6acda982f9c857c0b1b363692b6bc419e6168'
TITLE = L[0][2:]
seg = lambda a, b: L[a - 1:b]                      # 1-indexed inclusive
find = lambda t: next(i + 1 for i, x in enumerate(L) if x.startswith(t))
EXP = {'v101': 1, 'v102': 2, 'v103': 3, 'v105': 4, 'v106': 5, 'v111': 6, 'v113': 7, 'v115': 8, 'v116': 9, 'v118': 10, 'v114': 11}


def sub(text, pairs):
    for a, b in pairs:
        assert a in text, a[:50]
        text = text.replace(a, b)
    return text


COVER = f"""<div class="cover">
<div class="c-kind">졸업논문</div>
<div class="c-title">{TITLE}</div>
<div class="c-who">순천향대학교 AI빅데이터학과<br>박상현</div>
<div class="c-adv">지도교수 김재윤 교수</div>
<div class="c-date">2026년 12월</div>
</div>
"""

ABS_K = """## 초록

브라질리언 주짓수(BJJ)의 다리 얽힘 자세에서는 두 선수의 다리가 교차하고 밀착해, 영상 분석의 전제인 선수별 관절 위치를 얻기 어렵다.
본 연구는 학습 없이 쓰는 기성 2D 포즈 추정 파이프라인(RTMO→RTMW)과 비교 모델 6종이 단일 카메라 공개 영상의 고관절·무릎·발목에서 어떻게 실패하는지 평가한다.
오류는 위치 오류와 소유권 오류로 나누고, 관절별 가림 수준에 따라 비교하였다. 자료는 38그룹의 키프레임 234장(판정 관절 1,764개)이다.

주요 결과는 다섯 가지다.
첫째, 주 모델의 정확도는 0.622(95% 신뢰구간 0.547–0.694)였고, 보임 0.66, 자기 가림 0.55, 상대 가림 0.43으로 낮아졌다.
둘째, 가장 흔한 오류는 상대 선수의 관절을 잡는 상대 혼입으로, 판정 관절의 21%였고 상대 가림에서는 30%에 달했다.
셋째, 정답을 기준으로 예측된 사람을 일대일로 다시 고르면 상대 혼입이 369개에서 100개로 줄어, 선수 연결 단계를 개선할 여지가 컸다.
넷째, 2D 무릎 각도의 26.3%는 상대 관절을 썼고, 이때 오차 중앙값은 41.9°였다(자기 관절만 쓴 경우 6.9°). 관절 점수가 0.8 이상이어도 20%가 상대 관절이었다.
다섯째, 표준 지표(OKS 기반 AP)로 채점하면 모델 순위가 달라졌고, 표준 합격선을 통과한 선수의 16–34%에 상대 관절이 섞여 있었다.

후속 실험에서 시작 마스크 보정은 개발 자료의 모의 클릭에서 상대 혼입을 줄이고 정확도를 높였다.
그러나 실제 사용자 클릭과 새 경기 8그룹의 눈가림 판정에서는 상대 혼입이 줄지 않았다(0.320 → 0.348, 차이 +0.029, 95% 구간 −0.003 – +0.058).
본 결과는 한 명이 만든 정답에 기반한 탐색적 2D 평가이며, 부상 위험이나 관절 부하를 추정하지 않는다.

핵심어: 주짓수, 다리 얽힘, 2D 포즈 추정, 가림, 선수 소유권, 오류 분석
"""

ABS_E = """## Abstract

In Brazilian jiu-jitsu (BJJ) leg entanglement, the athletes' legs cross and press together, making athlete-specific joint positions hard to obtain.
We evaluate how an off-the-shelf 2D pose pipeline (RTMO→RTMW) and six comparison models fail on hips, knees and ankles in single-camera public videos.
Errors were split into position and ownership errors by occlusion level, on 234 keyframes from 38 groups (1,764 scorable joints).

Five findings stand out.
First, accuracy was 0.622 (95% CI 0.547–0.694), falling from 0.66 (visible) to 0.55 (self-occlusion) and 0.43 (opponent-occlusion).
Second, opponent-joint swaps were the most frequent error (21%; 30% under opponent-occlusion).
Third, ground-truth-based one-to-one re-selection of predicted instances cut swaps from 369 to 100, leaving large room to improve athlete assignment.
Fourth, 26.3% of 2D knee angles used an opponent joint (median error 41.9° vs 6.9°), and 20% of joints scoring ≥0.8 were opponent joints.
Fifth, OKS-based AP reordered models, and 16–34% of athletes passing OKS ≥0.5 contained an opponent joint.

In follow-up experiments, start-mask correction with simulated clicks improved development data.
However, real user clicks on eight new-match groups did not reduce opponent swaps in blinded judgment (0.320 to 0.348; difference +0.029, 95% interval −0.003 to +0.058).
This exploratory, single-annotator 2D evaluation does not estimate injury risk.

Keywords: Brazilian jiu-jitsu, leg entanglement, 2D pose estimation, occlusion, joint ownership
"""

S8 = """## 8. 후속 실험과 향후 연구

상대 혼입을 줄이려는 후속 실험 가운데 기준을 충족한 것은 모의 클릭의 시작 마스크 보정뿐이었고, 그 효과는 실제 사용자 시험에서 재현되지 않았다.
이 장의 수치는 실사용 확인 실험을 빼면 개발 자료의 탐색 결과이므로, 본문 결론의 근거로 쓰지 않는다. 세부 수치는 부록 D, 실험별 규칙과 판정은 부록 E에 있다.

표 13. 후속 실험 요약(세부는 부록 D)

| 접근 | 주요 결과 | 판정 |
| --- | --- | --- |
| 영상 추적 + 다리 재배정 | 개발 자료 상대 혼입 208 → 104; 독립 실전 10그룹 정확도 0.575 → 0.345 | 독립 시험에서 개선 미확인 |
| 마스크로 상대 가리기 | 개발 자료 상대 혼입 208 → 108; 독립 실전 10그룹 정확도 0.575 → 0.469 | 독립 시험에서 개선 미확인 |
| 영상 기반 상대 관절 경고 | 개발 자료 AUROC 0.840; 독립 실전 10그룹 0.530(신뢰도 점수 0.660) | 독립 시험 미통과 |
| 마스크 추적 → 마스크 조건 포즈(실험 3·4) | 실전 제3자 넘어감 34 → 13 | 후보 아님 |
| 첫 장 지정 보완(실험 5·6) | 실전 정확도 0.618; 교차검증 정확도 차이 −0.079 | 후보 아님 |
| 시작 마스크 보정, 모의 클릭(실험 7·9) | 상대 혼입 0.153 → 0.097; 정확도 0.636 → 0.692 | 개발 자료 기준 통과 |
| 시작과 클릭의 자동화(실험 8) | 정확도 0.387 | 미통과 |
| 상대 다리 붙여넣기 학습(실험 10) | 상대 혼입 0.230 → 0.217; 누락 120 → 172 | 미통과 |
| 실사용 확인, 사람 클릭·새 경기(실험 11) | 판정 혼입률 0.320 → 0.348 | 미통과 |
| 관절 지정 입력, 모의 클릭(실험 12) | 클릭하지 않은 관절 혼입 0.183 → 0.129; 정확도 0.510 → 0.482 | 미통과 |

세 가지를 배웠다.
첫째, 개발 자료의 개선은 독립 자료로 잘 옮겨지지 않았다. 추적과 마스크 방법은 개발 자료에서 유망했지만 독립 실전 시험에서 개선이 확인되지 않았다.
둘째, 시작 정보의 정확성이 결과를 크게 좌우했다. 정답 점으로 흉내 낸 클릭은 상대 혼입을 줄였지만, 시작을 자동으로 정하면 정확도가 크게 떨어졌다.
셋째, 모의 클릭의 개선은 실제 입력으로는 확인되지 않았다. 사용자는 선수당 평균 3.6회 클릭했고, 16개 선수 시작 중 8개에 실패 표시가 붙었다.

실사용 확인 실험의 판정 혼입률은 출력 점에 대한 사람 판정이라 모의 클릭의 좌표 채점 수치와 직접 비교할 수 없다. 또한 8그룹이라 작은 효과를 가려낼 힘이 약하고, 위치 정확도는 확인하지 않았다.

향후 연구는 세 방향이다.
첫째, 실전 다리 얽힘 자료를 늘리고 주석자를 더해 본 평가를 확인해야 한다.
둘째, 남은 혼입이 무릎·발목의 부분 혼입에 몰려 있는 만큼, 사람 단위 연결보다 관절 단위 소유권 판단을 다뤄야 한다.
셋째, 몸 전체를 3D로 맞추는 모델의 결과를 2D 관절의 소유권 판단에 쓰는 방법을 시험할 수 있다. 새 방법의 확증에는 아직 쓰지 않은 새 경기가 필요하다.
"""

# ---------- appendix D: the old section 8, relabelled ----------
d = '\n'.join(seg(628, 697))
d = sub(d, [
    ('**이 장의 수치는 평가 자료와 같은 프레임으로 방법을 정하고 고친 개발용·탐색 결과이며, 독립 시험 자료로 확인하지 않았다.** 그래서 본문 결론의 근거로 쓰지 않는다.',
     '이 부록은 8장의 세부 수치를 모은다. **D.7을 빼면 평가 자료와 같은 프레임으로 방법을 정하고 고친 개발용·탐색 결과이며, 본문 결론의 근거로 쓰지 않는다.**'),
    (' 새 그룹 검증에는 점을 찍는 대신 "A인가 B인가"만 고르는 소유권 판정 도구를 쓸 계획이다.', ''),
    ('G71–G80 15장의 2차 검토 완료(아직 끝나지 않았으며 완료 시 일치도에 반영), 주석자 내 일치도 측정이 필요하다.', 'G71–G80 15장의 2차 검토 완료, 주석자 내 일치도 측정이 필요하다.'),
    ('아래는 마지막 v114 문단을 빼면 모두 **이미 여러 번 본 개발 자료**', '아래는 모두 **이미 여러 번 본 개발 자료**'),
    ('방법마다 결과를 보기 전에 규칙과 합격 기준을 고정했다(부록 E). 후속 탐색 중 v113·v116은 개발 자료의 조건별 기준을 충족했다. 다만 반복 사용한 자료이고 정답 점으로 흉내 낸 보정이므로, 독립 실사용 검증과 구분하며 본문 결론의 근거로 쓰지 않는다.',
     '방법마다 결과를 보기 전에 규칙과 합격 기준을 고정했다(부록 E). 실험 7과 9는 개발 자료의 조건별 기준을 충족했다. 다만 반복 사용한 자료이고 정답 점으로 흉내 낸 보정이므로, 독립 실사용 검증과 구분한다.'),
    (' 다음 단계는 박스와 선수당 최대 5개 보정 클릭을 포함한 고정 절차로 선수를 지정한 뒤 새 독립 자료에서 시험하는 것이다. 그 시험 결과는 이 절 끝의 v114 문단에 있다.', ' 그래서 이후 실험은 시작 정보에 집중하였다.'),
    ('**8.1 ', '**D.1 '), ('**8.2 ', '**D.2 '), ('**8.3 ', '**D.3 '), ('**8.4 ', '**D.4 '), ('**8.5 후속 탐색 요약.**', '**D.5 후속 탐색 요약.**'),
    ('표 10b. 첫 장 지정 보완(v111)의', '표 D2. 첫 장 지정 보완(실험 6)의'), ('표 10. 후속 탐색 방법별', '표 D1. 후속 탐색 방법별'),
    ('학습으로 상대 다리를 무시하게 하는 시도(v118)는 기준을', '**D.6 상대 다리 붙여넣기 학습(실험 10).** 학습으로 상대 다리를 무시하게 하는 시도는 기준을'),
    ('시작 보정을 실제 사람 입력으로 확인한 시험(v114)은 기준을 통과하지 못했다. 이 시험만 개발 자료가 아니라 새 경기 8그룹(G81–G88)이다. 사용자가 같은 시작 장면',
     '**D.7 실사용 확인 실험(실험 11).** 시작 보정을 실제 사람 입력으로 확인한 시험은 기준을 통과하지 못했다. 이 시험만 개발 자료가 아니라 새 경기 8그룹(G81–G88)이다. 사용자가 같은 시작 장면'),
    ('라 v116의 좌표 채점 수치와', '라 실험 9의 좌표 채점 수치와'),
    ('**8.6 3D 몸 모델로 소유권 판단.**', """**D.8 관절 지정 입력(실험 12).** 마스크 영역 클릭 대신 "이 점이 이 선수의 무릎"처럼 선수와 관절을 지정하는 입력을 SAM 3D Body의 내장 프롬프트 경로로 시험하였다. 클릭은 보이는 무릎·발목의 정답 점으로 흉내 내어 선수당 최대 2개를 넣었다(38그룹, 클릭한 관절 692개).
모델은 입력에 분명히 반응했다. 클릭한 관절과 입력점의 거리 중앙값은 28.6px에서 1.9px로 줄었고, 다른 선수의 이동량은 0.65px로 작았다. 다만 상대 선수의 무릎을 입력해도 그쪽으로 끌려갔다.
클릭하지 않은 관절 1,072개에서 상대 혼입은 0.183에서 0.129로 줄었지만(차이 −0.054, 95% 구간 −0.091 – −0.024), 정확도도 0.510에서 0.482로 떨어져(차이 −0.028, 95% 구간 −0.055 – −0.005) 미리 정한 조건을 충족하지 못했다.
줄어든 혼입은 대부분 위치 이탈로 바뀌었다(혼입 → 정답 9개, 혼입 → 위치 이탈 65개, 정답 → 위치 이탈 59개). 그래서 후속 프레임 전달 단계는 진행하지 않았다. 이 결과는 SAM 3D Body에 한정된다.

**D.9 3D 몸 모델로 소유권 판단.**"""),
    ('사후 비교(6.11절, 부록 G)', '사후 비교(6.11절, 부록 G)'),
    ('이 수치는 사후 진단이며 검정이 아니다.', '이 수치는 사후 진단이며 검정이 아니다.'),
])
for v, n in sorted(EXP.items(), key=lambda kv: -len(kv[0])): d = d.replace(v + ' 고정', f'실험 {n} 고정').replace(f'(v{v[1:]},', f'(실험 {n},').replace(f'({v})', f'(실험 {n})').replace(v, f'실험 {n}')

# ---------- sections 1-7 ----------
body = '\n'.join(seg(45, 625))
body = sub(body, [
    ('; 2026-10-08 확보', ''), ('2차 주석은 2026-10-09에 약 20분 동안', '2차 주석은 약 20분 동안'),
    ('이전 판의 진단은 선수마다 따로 골라', '선수별 독립 선택 진단은 선수마다 따로 골라'), ('선수별 독립 선택; 이전 판', '선수별 독립 선택'),
    ('(시드 112, eval_v112_oracle)', '(시드 112)'), ('분석 규칙은 채점 전에 문서로 고정했고(2026-10-23),', '분석 규칙은 채점 전에 문서로 고정했고,'),
    ('그림 1. 자료 수집·전처리·평가 흐름(숫자는 각 단계 기록 문서에서 확인).', '그림 1. 자료 수집·전처리·평가 흐름.'),
    ('8장은 이 질문에 대한 탐색 결과를 정리한다.', '8장은 이 질문에 대한 후속 실험을 정리한다.'),
    (' 28그룹 결과와의 차이는 부록 D의 "v93 변경 숫자 목록"에 있다.', ''),
])

s9 = '\n'.join(seg(699, 724))
s9 = sub(s9, [
    ('G71–G80 15장의 2차 검토는 아직 끝나지 않았다(완료 시 일치도에 반영).', 'G71–G80 15장의 2차 검토는 완료하지 못해 일치도에 넣지 않았다.'),
    (' G71–G80 15장의 2차 검토는 아직 끝나지 않았다.\n', '\n'),
    ('(8.2·8.3절)', '(부록 D.2·D.3)'),
    ('- **실사용 시험(v114)**: 새 경기 8그룹뿐이고 클릭과 판정을 모두 사용자 1인이 했다. 좌표 정답이 없어 위치 정확도는 평가하지 않았다. G81–G88은 이제 결과를 보았으므로 최종 시험 자료로 다시 쓸 수 없다.',
     '- **실사용 확인 실험**: 새 경기 8그룹뿐이고 클릭과 판정을 모두 저자 1인이 했다. 좌표 정답이 없어 위치 정확도는 평가하지 않았다. 이 8그룹은 결과를 보았으므로 최종 시험 자료로 다시 쓸 수 없다.'),
    ('- **향후 연구(8장)**:', '- **후속 실험(8장)**:'),
])
s10 = '\n'.join(seg(726, 734))
s10 = sub(s10, [('개발 자료에서만 본 탐색적 결과다(8.5절).', '개발 자료에서만 본 탐색적 결과다(8장).')])
ethics = '\n'.join(seg(736, 738)).replace('## 연구윤리·자료 이용·재현성', '## 연구윤리와 자료 이용')
ethics = sub(ethics, [('별도 연구윤리 심의 대상이 아니다(2026-10-14).', '별도 연구윤리 심의 대상이 아니다.')])
ref_end = find('## 부록 C.') - 1
refs = '\n'.join(seg(757, ref_end)).rstrip()

appA = '\n'.join(seg(743, 750))
appA = sub(appA, [('## 부록 A. 이전 보정 시도(v69–v72)와 채택하지 않은 이유', '## 부록 A. 이전 보정 시도와 채택하지 않은 이유'), ('- v69 선수', '- 선수'), ('- v70 포즈', '- 포즈'), ('- v72 RGB', '- RGB')])
appB = '\n'.join(seg(752, 755))
appB = sub(appB, [('(`eval_v78.py` 구현)', '(구현)'), ('(`agreement_v89.py`; 35장·16그룹, 6.7절 완료)', '(35장·16그룹, 6.7절 완료)')])

c0 = find('## 부록 C.'); c1 = find('## 부록 D.') - 1
appC = '\n'.join(seg(c0, c1)).rstrip()
G8 = [('G81', '실사용 확인', 'TerritórioTupiniquim', 'nxoLqZfS2EA'), ('G82', '실사용 확인', 'Simon Doyle', 'Y0D2qjWux10'), ('G83', '실사용 확인', '롤링베어', 'dCiuMqVsdh8'), ('G84', '실사용 확인', 'Strong For Life Method', 'XRE0bBAnE48'),
      ('G85', '실사용 확인', 'Jimmy C', 'ypMzDNxuQuM'), ('G86', '실사용 확인', 'EarthToMemphis', 'E98Esroe3yk'), ('G87', '실사용 확인', 'Living Jiu Jitsu', 'xGvLNTYPKvM'), ('G88', '실사용 확인', 'Enithing Goes', 'nThenpQVpL4')]
rows = '\n'.join(f'| {g} | {k} | {c} | https://www.youtube.com/watch?v={v} | Creative Commons Attribution license (reuse allowed) |' for g, k, c, v in G8)
vic = next(x for x in appC.split('\n') if x.startswith('| V01–V03'))
appC = appC.replace(vic, rows + '\n' + vic)

# ---------- appendix E ----------
e0 = find('## 부록 E.'); f0 = find('## 부록 F.'); g0 = find('## 부록 G.')
tab = [x for x in seg(e0, f0 - 1) if x.startswith('| v')]
order = ['v101', 'v102', 'v103', 'v105', 'v106', 'v111', 'v113', 'v115', 'v116', 'v118', 'v114']; out = []
for x in tab:
    c = [y.strip() for y in x.strip('|').split('|')]
    out.append((EXP[c[0]], c[1], c[3], c[4]))
out.sort()
appE = ['## 부록 E. 후속 실험의 사전 고정 규칙과 판정', '', '각 실험의 규칙과 합격 기준은 채점 전에 문서로 고정하고 해시를 기록하였다. 채점 뒤 규칙을 바꾸지 않았다.', '', '| 실험 | 방법 | 합격 기준 | 판정 |', '| --- | --- | --- | --- |']
for n, m, k, r in out:
    r = r.replace('B: 사용자 판정 대기', 'B: 실시하지 않음').replace('B0 대비', '기준 시작 대비'); k = k.replace('B0 대비', '기준 시작 대비').replace('새 G81–G88', '새 8그룹')
    r = r.replace('v116과', '실험 9와'); m = m.replace('새 경기 G81–G88', '새 경기 8그룹')
    appE.append(f'| {n} | {m} | {k} | {r} |')
appE.append('| 12 | 선수·관절 지정 입력(SAM 3D Body, 정답 점 모의 클릭, 선수당 최대 2개) | 클릭하지 않은 관절에서 혼입 차이 < 0 및 정확도 차이 > −0.02(다음 단계 진행 조건) | 미통과(혼입 −5.4%p, 정확도 −2.8%p) |')
appE += ['', '새 경기 8그룹은 실험 11 전까지 어떤 방법 개발에도 쓰지 않았다.']
appE = '\n'.join(appE)

appF = '\n'.join(seg(f0, g0 - 1)).rstrip()
appF = re.sub(r'규칙 문서는 supp_plan_v107s\([^)]*\)다\. ', '규칙은 채점 전에 문서로 고정하였다. ', appF)
appG = '\n'.join(seg(g0, len(L))).rstrip()
appG = re.sub(r'규칙 문서는 models_plan_v108\([^)]*\)이다\. ', '규칙은 채점 전에 문서로 고정하였다. ', appG)
appG = re.sub(r'이 표의 규칙 문서는 models_plan_v109\([^)]*\)다\. ', '이 표의 규칙도 실행 전에 문서로 고정하였다. ', appG)

env = L[741 - 1]
env = sub(env, [('최종 주석 revision 해시: [미기입: 제출 직전 기입].', f'평가 주석 76개 파일의 통합 SHA-256: {ANN}.')])
appH = f"""## 부록 H. 재현 정보

코드는 프로젝트 폴더의 `tools/two_athlete/`에 있고, 모델 가중치의 해시는 추론 결과 파일에 기록하였다. 원본 영상은 배포하지 않는다. 자료 설명은 Datasheets[63] 항목에 맞춰 3장과 부록 C에 정리하였다.

{env}"""

doc = '\n\n'.join([COVER, ABS_K, ABS_E, '<!--TOC-->', body.rstrip(), S8.rstrip(), s9.rstrip(), s10.rstrip(), ethics.rstrip(), refs, appA, appB, appC,
                   '## 부록 D. 후속 실험 세부\n\n' + d.strip(), appE, appF, appG, appH]) + '\n'
doc = doc.replace('(7–8장) 순으로', '(7–8장) 순으로')
(D/'paper_submission_v1.md').write_text(doc, encoding='utf-8'); print('ok', len(doc))
