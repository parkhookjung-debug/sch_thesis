"""v95: docs/paper_draft_v95.md from a COPY of docs/paper_draft_v94.md (v94 untouched). Results numbers unchanged (38-group v99).
Changes: v95 change list + professor-comment checklist up front (old edit history/notes -> appendix D), prior-work comparison table (2.4),
three contributions in 1장 and 10장, limitation on the failed correction methods (v100), agreement note (new 15-frame review pending),
figures 6-9 drawn (were placeholders) and renumbered in reading order, tables renumbered (4b/4c order, 9->8, 10->9),
inline file-path parentheses removed from the body (kept in the reproducibility section), reference list formatting unified."""
import re
from pathlib import Path

ROOT = Path('D:/Assign/JIUJITSU')
SRC = ROOT/'docs/paper_draft_v94.md'
DST = ROOT/'docs/paper_draft_v95.md'
FIG = '../data/derived/two_athlete/paper_v95'


def rep(s, a, b, cnt=1):
    assert a in s, 'ANCHOR MISSING: ' + a[:80]
    return s.replace(a, b, cnt)


def main():
    s = SRC.read_text(encoding='utf-8')
    # ---------- split header: title / old history+notes / rest ----------
    title_end = s.index('\n') + 1
    i_author = s.index('저자: 박상현'); i_v93 = s.index('## v93 변경 숫자 목록'); i_abs = s.index('## 초록')
    history = s[title_end:i_author].strip()
    notes = s[s.index('\n', i_author) + 1:i_v93].strip()
    v93list = s[i_v93:i_abs].strip()
    author = s[i_author:s.index('\n', i_author)]
    body = s[i_abs:]

    head = """
**논문 초안 v95 — 2026-10-14 / 학과 학술제(포스터·발표 10/21), 최종 논문 12/4 / 제출본 아님**

""" + author + """

## v95에서 바뀐 점

| 위치 | 바뀐 내용 |
| --- | --- |
| 2.4절 | 선행 연구 3편과의 차이 표(표 0) 추가: Hudovernik·Skočaj 2022, Ronchi·Perona 2017, Harmony4D 2024 |
| 1장 끝·10장 | 기여 3가지를 명시(① 위치+소유권 채점과 가림 수준별 평가 ② 오류를 검출·연결 단계로 분해, 정답 연결 시 혼입 369 → 134 ③ 표준 지표로는 이 문제가 보이지 않음) |
| 6.2·6.4·6.6·6.10절 | 비어 있던 그림을 실제로 그려 넣고 읽는 순서대로 번호를 다시 붙임(그림 6 가림별 결과 유형, 그림 7 대표 실패 사례, 그림 8 점수로 걸러낼 때의 곡선, 그림 9 원인 분석) |
| 6.6절 | 점수 상위 비율별 곡선 수치 추가(상위 20%만 남겨도 상대 혼입 약 11%) |
| 6.7절 | 독립 실전 세트의 2차 검토(15장)가 진행 중임을 명시. 일치도는 기존 35장 값 |
| 9장 | 소유권 보정법(추적+재배정, 마스크, 영상 경고)이 독립 실전 시험에서 실패했고 향후 연구라는 한계 추가 |
| 표 번호 | 4b·4c를 본문 순서대로 바꿈, 표 9 → 표 8, 표 10 → 표 9 (7.1절 삭제로 비었던 8번을 채움) |
| 형식 | 본문의 작업 파일 경로 괄호를 지움(재현성 절과 부록에 남김). 작업 이력·편집 메모·v93 숫자 변경표는 부록 D로 옮김. 참고문헌 형식 통일 |
| 숫자 | **결과 숫자는 v93·v94와 같다(38그룹 234장, v99).** 새로 계산한 것은 그림 8의 곡선 값뿐이다. |

지도교수 의견(2026-10-13) 반영 상태:

| 의견 | 반영 위치 |
| --- | --- |
| 데이터 전처리 과정 보완 | 3.3절, 그림 1 |
| 주어진 데이터 설명(EDA) | 3.4절, 표 1c·1d, 그림 2–5 |
| 데이터는 많을수록 좋음 | 독립 실전 10그룹 추가 → 38그룹 234장(3.2절, 6장 전체) |
| 영상 추적 결과는 향후 연구로 | 8장(본문 결과에서 제외), 9장 한계 |
| 다리 얽힘 가설 미지지 원인 설명·향후 연구 연결 | 6.10절, 7장, 8.4절 |
| 영상·ViCoS 그림 출처 표기 | 그림 7 아래 출처, 부록 C |

"""
    body = rep(body, '기여: (1) 가림 수준·선수 소유권 라벨을 포함한 단일 카메라 BJJ 다리 얽힘 평가 자료와 사전 고정 규약,\n(2) 위치 이탈/상대 혼입/누락/판단 불가를 구분한 오류 분석, (3) 2D 하체 운동학 분석이 가능한 조건에 대한 실증적 근거.',
               """본 연구의 기여는 세 가지다.
- **① 위치+소유권 채점과 가림 수준별 평가**: 단일 카메라 BJJ 다리 얽힘 영상에서 하체 관절을 "위치"와 "어느 선수의 관절인가(소유권)"로 함께 채점하고, 관절별 가림 수준(보임·자기 가림·상대 가림·판단 불가)에 따라 나누어 평가하였다. 평가 자료와 규약은 결과를 보기 전에 고정하였다.
- **② 오류를 검출·연결 단계로 분해**: 정답 몸 박스와 정답 선수 연결을 차례로 주는 진단으로, 상대 관절 혼입의 약 2/3가 관절 검출이 아니라 예측 인스턴스와 선수를 연결하는 단계에서 생김을 보였다(정답 연결 시 혼입 369 → 134).
- **③ 표준 지표의 맹점**: 같은 예측을 표준 지표(OKS 기반 AP)로 채점하면 상대 관절이 섞인 선수의 상당수가 "맞은 사람"으로 남고 모델 순위도 달라져, 밀착 장면에서는 소유권을 따로 재야 함을 보였다.""")

    # ---------- 2.4 prior-work comparison table ----------
    table0 = """

표 0. 선행 연구와 본 연구의 차이

| 연구 | 한 일 | 보지 않은 것 |
| --- | --- | --- |
| Hudovernik·Skočaj 2022 [14] | 주짓수 스파링 영상 1,248프레임(선수 2,496명)을 직접 표시해 포즈 추정을 평가(AP), 사람 단위 추적의 오연결 0.41% 보고 [확인 필요: 수치는 원문 전문으로 재확인] | 관절 단위 소유권, 가림 수준별 분석, 다리 얽힘 장면 |
| Ronchi·Perona 2017 [3] | 다인 포즈 오류를 위치(Jitter·Inversion·Swap·Miss)·점수·배경으로 분해. Swap = 다른 사람의 같은 관절 위치에 놓인 예측 | 밀착 격투, 가림 수준, 단일 카메라 바닥 그래플링 |
| Harmony4D 2024 [17] | 레슬링·MMA 등 밀착 상호작용을 20대 이상 다시점 카메라로 촬영(약 166만 장, 208시퀀스, 24명), 2D·3D 포즈·메시 정답 제공 | 주짓수 바닥 다리 얽힘 기술, 관절 소유권 지표 |
| **본 연구** | 단일 카메라 주짓수 영상 38그룹 234장을 사람이 표시, 관절 단위 위치+소유권 채점, 가림 수준·장면·활동별 분석, 오류 단계 분해, 표준 지표와 비교 | 3D·운동 부하, 부상 위험 예측 |
"""
    body = rep(body, '관절 단위의 소유권 오류를 가림 수준별로 나누어 평가하거나 다리 얽힘 장면을 따로 분석하지는 않았다.',
               '관절 단위의 소유권 오류를 가림 수준별로 나누어 평가하거나 다리 얽힘 장면을 따로 분석하지는 않았다(표 0).')
    body = rep(body, '\n### 2.5 격투기 포즈와 운동학 검증', table0 + '\n### 2.5 격투기 포즈와 운동학 검증')

    # ---------- figures ----------
    for old in ('그림 7. 가림 수준별 오류 유형 누적 막대(표 3) — [작성 예정]\n\n', '그림 8. 신뢰도 문턱별 출력 비율–정확도 곡선 — [작성 예정]\n\n'):
        body = rep(body, old, '')
    body = rep(body, '그림 9. 대표 실패 사례(인스턴스 하나가 두 선수의 다리를 덮는 경우, 상대 관절로 계산된 무릎각; CC 영상·ViCoS 프레임, 부록 C 출처 표기) — [작성 예정]\n', '')
    body = rep(body, '### 6.2 가림 수준별 오류 (RQ1·RQ2, 표 3, 그림 7)', '### 6.2 가림 수준별 오류 (RQ1·RQ2, 표 3, 그림 6)')
    body = rep(body, 'L1·L2 구간은 판정 관절이 적어(201·217) 넓으며, L1과 L2의 정확도 차이는 구간이 겹친다.',
               f'L1·L2 구간은 판정 관절이 적어(201·217) 넓으며, L1과 L2의 정확도 차이는 구간이 겹친다.\n\n![그림 6]({FIG}/fig7_occlusion_outcomes.png)\n\n그림 6. 주 모델의 가림 수준별 결과 유형(표 3의 비율).')
    body = rep(body, '같은 정답 박스를 DWPose-L에 주면 0.428로 자동(0.419)과 비슷해, 박스보다 포즈 모델 자체의 차이가 컸다.',
               '같은 정답 박스를 DWPose-L에 주면 0.428로 자동(0.419)과 비슷해, 박스보다 포즈 모델 자체의 차이가 컸다.\n'
               '그림 7은 상대 혼입이 가장 많았던 프레임의 예로, 두 선수 몸 박스가 크게 겹친 상태에서 한 선수에 연결된 예측의 다리 관절이 상대 선수의 다리 위에 놓였다.\n\n'
               f'![그림 7]({FIG}/fig9_failure_example.png)\n\n그림 7. 대표 실패 사례(G36; 영상 출처는 그림 아래와 부록 C, YouTube Creative Commons Attribution).')
    body = rep(body, '**확신이 높은 상대 관절**은 남는다.',
               '**확신이 높은 상대 관절**은 남는다. 관절 점수 상위 비율만 남기면 정확도는 0.656(전체)에서 0.824(상위 50%), 0.856(상위 20%)으로 오르지만, '
               f'남은 관절 중 상대 혼입은 19.6%에서 13.2%, 10.8%로만 줄었다(그림 8).\n\n![그림 8]({FIG}/fig8_confidence_curve.png)\n\n그림 8. 관절 점수 상위 비율별 정확도와 상대 혼입 비율(RTMW).')
    body = rep(body, f'![그림 6](../data/derived/two_athlete/eda_v99/fig_w1_forest.png)', f'![그림 9]({FIG}/fig9_forest.png)')
    body = rep(body, '그림 6. RTMW 관절 결과의 요인(M3, 38그룹; 빨강은 구간이 1을 포함하지 않는 변수).', '그림 9. RTMW 관절 결과의 요인(M3, 38그룹; 빨강은 구간이 1을 포함하지 않는 변수).')
    body = rep(body, '### 6.10 왜 어려운가: 원인 분석 (탐색적, 표 10, 그림 6)', '### 6.10 왜 어려운가: 원인 분석 (탐색적, 표 10, 그림 9)')
    body = rep(body, '### 6.6 신뢰도 점수로 걸러낼 수 있는가 (RQ4, 그림 8)', '### 6.6 신뢰도 점수로 걸러낼 수 있는가 (RQ4, 그림 8)')
    body = rep(body, '### 6.4 오류의 발생 단계: 오라클 진단 (표 5)', '### 6.4 오류의 발생 단계: 오라클 진단 (표 5, 그림 7)')

    # ---------- tables renumber ----------
    body = body.replace('표 4b', '\x00T4B').replace('표 4c', '표 4b').replace('\x00T4B', '표 4c')
    body = body.replace('표 9', '\x00T9').replace('표 10', '표 9').replace('\x00T9', '표 8')

    # ---------- 6.7 / 9 ----------
    body = rep(body, '2차 주석자 1명이 1차 주석·모델 출력 없이 35장(16그룹)을 독립 주석하였다',
               '2차 주석자 1명이 1차 주석·모델 출력 없이 35장(16그룹, 기존 28그룹에서 선정)을 독립 주석하였다. 독립 실전 세트(G71–G80)의 2차 검토 15장은 진행 중이며, 이 절의 일치도는 기존 35장 값이다. 2차 주석자는')
    body = rep(body, '이 절의 일치도는 기존 35장 값이다. 2차 주석자는(G10', '이 절의 일치도는 기존 35장 값이다(G10')
    body = rep(body, '- **향후 연구(8장)**: 평가 자료로 방법을 정한 개발용 결과이며 독립 시험 자료가 없다. ViCoS는 원본 영상이 없어 영상 방법에서 제외되었다.',
               '- **소유권 보정법의 실패**: 사람 단위 추적+다리 재배정, 마스크로 상대를 가린 재추정, 영상 기반 상대 관절 경고는 개발 자료에서는 유망했으나, 규칙을 미리 고정한 독립 실전 10그룹 시험에서 모두 개선이 확인되지 않았다(8.2·8.3절). 오류를 줄이는 방법은 이 논문의 결과가 아니라 향후 연구다.\n'
               '- **향후 연구(8장)**: 평가 자료로 방법을 정한 개발용 결과와 독립 시험 결과를 함께 적었다. ViCoS는 원본 영상이 없어 영상 방법에서 제외되었다.')
    body = rep(body, '이 결론은 한 명이 만든 정답(2차 주석자 1명·35장으로 일치도 확인)',
               '본 연구의 기여는 (1) 다리 얽힘 하체 관절의 위치+소유권 채점과 가림 수준별 평가, (2) 오류를 검출·연결 단계로 분해해 혼입의 약 2/3가 선수 연결 단계에서 생김을 보인 것(정답 연결 시 369 → 134), '
               '(3) 표준 지표(OKS/AP)로는 이 문제가 드러나지 않음을 보인 것이다. 이 결론은 한 명이 만든 정답(2차 주석자 1명·35장으로 일치도 확인)')

    body = rep(body, '\n자세한 수치는 `docs/eda_v98.md`에 있다.', '')
    # ---------- remove inline file-path parentheses from the body (before the reproducibility section) ----------
    cut = body.index('## 연구윤리·자료 이용·재현성')
    main_, tail = body[:cut], body[cut:]
    main_ = re.sub(r'\s?\((?:`[^`]*`(?:, |; | 및 )?)+\)', '', main_)
    main_ = re.sub(r'\(([^()`]*?)[;,] ?`[^`]*`(?:, `[^`]*`)*\)', r'(\1)', main_)
    main_ = main_.replace('(숫자는 각 단계 기록 문서에서 확인)', '(숫자는 각 단계 기록 문서에서 확인)')
    body = main_ + tail

    # ---------- references: unify '[확인 필요]' spacing ----------
    body = re.sub(r'\.\s*\[확인 필요\]', '. [확인 필요]', body)

    # ---------- appendix D: history ----------
    body = body.rstrip('\n') + '\n\n## 부록 D. 판 변경 기록과 편집 메모\n\n' + history.replace('\n', '\n\n') + '\n\n' + notes + '\n\n' + v93list.replace('## v93 변경 숫자 목록', '### v93 변경 숫자 목록') + '\n'
    out = s[:title_end] + head + body
    assert '[작성 예정]' not in out
    DST.write_text(out, encoding='utf-8'); print('written', len(out.splitlines()))


if __name__ == '__main__':
    main()
