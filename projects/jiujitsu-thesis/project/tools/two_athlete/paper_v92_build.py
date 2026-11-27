"""v98: build docs/paper_draft_v92.md from a COPY of docs/paper_draft_v91c.md (v91c untouched) with the professor's revisions:
3.3 data preprocessing (+fig 1), 3.4 EDA (+tables/figures), 6.10 cause analysis, follow-up results (v90, v92-v97) moved out of the
results into a short '8. 향후 연구' section, sections renumbered (8 한계 -> 9, 9 결론 -> 10), appendix C data sources.
Evaluation numbers are the v88 numbers of v91c (unchanged). Every replacement asserts that its anchor exists."""
import csv
import json
from pathlib import Path

ROOT = Path('D:/Assign/JIUJITSU')
SRC = ROOT/'docs/paper_draft_v91c.md'
DST = ROOT/'docs/paper_draft_v92.md'
FIG = '../data/derived/two_athlete/eda_v98'
WFIG = '../data/derived/two_athlete/why_hard_v98'


def rep(s, old, new, count=1):
    assert s.count(old) >= 1, old[:80]
    return s.replace(old, new) if count == 0 else s.replace(old, new, count)


def main():
    s = SRC.read_text(encoding='utf-8')
    eda = json.loads((ROOT/'data/derived/two_athlete/eda_v98/eda.json').read_text(encoding='utf-8'))
    wh = json.loads((ROOT/'data/derived/two_athlete/why_hard_v98/results.json').read_text(encoding='utf-8'))

    # ---------- header ----------
    s = rep(s, '**작업 원고 v91c — 2026-10-10 / 결과 입력(v88, 174장) / 2차 주석 일치도 / 표준 지표 비교(6.9) / 후속 탐색(7.1) / 제출본 아님**',
            '**작업 원고 v92 — 2026-10-14 / v91c 복사 후 수정 / 결과(v88, 174장)는 v91c와 같음 / 제출본 아님**\n'
            '(v92: 지도교수 지침 반영 — 3.3절 데이터 수집과 전처리(그림 1), 3.4절 탐색적 데이터 분석(표 1c·1d, 그림 2–5), 6.10절 원인 분석(탐색적 로지스틱 회귀, 표 10, 그림 6) 추가. '
            '영상 추적·혼입 경고·마스크 추적 등 후속 결과(v90, v92–v97)는 본문 결과에서 빼고 8장 "향후 연구"로 옮겨 짧게 적음(개발용). 장 번호: 한계 9장, 결론 10장. 부록 C 자료 출처 추가.)')
    s = rep(s, '저자: [미기입] · 소속: [미기입] · 제출처·양식: [미기입]',
            '저자: 박상현 (순천향대학교 AI빅데이터학과, 20221267) · 지도교수: [미기입] · 제출처: 학과 학술제(포스터·발표 예선 10/21, 최종 논문 12/4)')
    s = rep(s, '재검토·반복 측정 시 6.7절과 8장 첫 항목 문구를 바꾼다.', '재검토·반복 측정 시 6.7절과 9장 첫 항목 문구를 바꾼다.')
    # cross-references to the limitations chapter (8 -> 9) before the new chapter 8 is inserted
    s = rep(s, '조건 간 차이는 혼재 요인을 포함한다(8장).', '조건 간 차이는 혼재 요인을 포함한다(6.10절, 9장).')
    s = rep(s, '(v88, 별도 저장·이력 보존; 8장).', '(v88, 별도 저장·이력 보존; 3.3절, 9장).')
    s = rep(s, '(프레임당 중앙값 26초; 8장).', '(프레임당 중앙값 26초; 9장).')

    # ---------- abstract ----------
    s = rep(s, '후속 탐색으로 영상 추적과 다리 단위 재배정을 적용하자 상대 혼입은 약 절반으로 줄었으나 정확도 향상은 불확실했다(개발용 결과).\n',
            '다리 얽힘 장면이 비교군보다 어렵다는 가설은 지지되지 않았다. 탐색적 회귀에서 정답 여부는 장면 유형과 관계가 없었고(오즈비 1.07, 95% 구간 0.46–2.17), '
            '관절 단위 상대 가림(0.32배), 두 선수 박스 겹침(1 SD당 0.67배), 실전 장면(0.39배)과 관련되었다. 다리 얽힘은 상대 가림이 많지만 시연 비중이 높아 두 효과가 상쇄된 것으로 보인다.\n')

    # ---------- 3.3 / 3.4 new, 3.3 -> 3.5 ----------
    occ = eda['occlusion_by_joint']; oc = eda['occlusion_by_condition']
    pct = lambda d, k: f"{d.get(k, 0)} ({d.get(k, 0) / sum(d.values()) * 100:.0f}%)"
    at = eda['annotation_time']
    new3 = f"""### 3.3 데이터 전처리

![그림 1. 자료 수집·전처리·평가 흐름]({FIG}/fig_p1_preprocessing_flow.png)

그림 1. 자료 수집·전처리·평가 흐름(숫자는 각 단계 기록 문서에서 확인; `docs/preprocessing_v98.md`).

1. **키프레임 추출.** 선별 구간 안의 (i+0.5)/10 위치(i=0–9) 10장을 원본 해상도 PNG로 추출하였다(프레임 번호 = round(t·fps), 원본 해시·디코딩 시각 고정).
   사람이 장면을 보고 고르지 않았고, 흐림·전환 프레임이 뽑혀도 대체하지 않고 판단 불가로 기록하도록 하였다(최종 174장 중 전환 표시 0장).
2. **정답 표시.** 모델 출력을 보이지 않는 전용 도구로, 프레임마다 선수 A/B, 선수별 몸 박스(보이는 몸 전체), 엉덩이·무릎·발목 좌우 6관절, 관절별 가림 4단계(L0 보임·L1 자기 가림·L2 상대 가림·L3 판단 불가), 자세, 장면 전환을 표시하였다(4장).
   저장 이력으로 추정한 1차 표시 시간은 프레임 완료 간격 중앙값 {at['median_s']:.0f}초(사분위 {at['q1']:.0f}–{at['q3']:.0f}초)였다.
3. **몸 박스 수정.** 1차 평가 뒤 점검에서 몸 박스 318개 중 규약(머리부터 발끝까지)에 맞는 것은 45개뿐이었다(다리 미포함 127, 관절 불일치 141, A·B 뒤바뀜 5).
   박스는 선수 대응과 거리 정규화(s)를 정하므로, 같은 주석자가 점·가림·자세는 그대로 두고 박스만 다시 그렸다(171장, 박스 336개 교체; 이력 보존, 평가는 복사본으로 수행).
4. **2차 검토.** 결과를 보기 전에 정한 35장(16그룹)을 2차 주석자 1명이 1차 정답 없이 독립 표시하였다(6.7절).
5. **모델 추론과 채점.** 동결된 7개 모델을 학습·조정 없이 실행하고(3.5절), 선수 몸 박스 대각선 5% 문턱과 소유권 규칙으로 관절마다 정답/상대 혼입/위치 이탈/누락/판단 불가를 정하였다(5장).

### 3.4 탐색적 데이터 분석

표 1c. 관절 종류·장면별 가림 수준(관절 2,088개; 괄호는 행 비율)

| 구분 | L0 보임 | L1 자기 가림 | L2 상대 가림 | L3 판단 불가 |
| --- | ---: | ---: | ---: | ---: |
| 엉덩이(696) | {pct(occ['hip'], 'L0')} | {pct(occ['hip'], 'L1')} | {pct(occ['hip'], 'L2')} | {pct(occ['hip'], 'L3')} |
| 무릎(696) | {pct(occ['knee'], 'L0')} | {pct(occ['knee'], 'L1')} | {pct(occ['knee'], 'L2')} | {pct(occ['knee'], 'L3')} |
| 발목(696) | {pct(occ['ankle'], 'L0')} | {pct(occ['ankle'], 'L1')} | {pct(occ['ankle'], 'L2')} | {pct(occ['ankle'], 'L3')} |
| 다리 얽힘(1,236) | {pct(oc['leg_entanglement'], 'L0')} | {pct(oc['leg_entanglement'], 'L1')} | {pct(oc['leg_entanglement'], 'L2')} | {pct(oc['leg_entanglement'], 'L3')} |
| 비교군(672) | {pct(oc['comparison'], 'L0')} | {pct(oc['comparison'], 'L1')} | {pct(oc['comparison'], 'L2')} | {pct(oc['comparison'], 'L3')} |
| ViCoS(180) | {pct(oc['vicos_live_sparring'], 'L0')} | {pct(oc['vicos_live_sparring'], 'L1')} | {pct(oc['vicos_live_sparring'], 'L2')} | {pct(oc['vicos_live_sparring'], 'L3')} |

표 1d. 장면별 촬영·겹침 특성(선수 크기 = 몸 박스 대각선 ÷ 화면 대각선, 카메라 거리 대용; IoU = 두 선수 몸 박스 겹침)

| 장면 | 선수 크기 중앙값 (사분위) | 두 선수 IoU 중앙값 (사분위) | 프레임당 L2 관절 평균 | L2가 있는 프레임 |
| --- | --- | --- | ---: | ---: |
""" + '\n'.join(f"| {n} | {eda['box_rel_diag'][c]['median']:.2f} ({eda['box_rel_diag'][c]['q1']:.2f}–{eda['box_rel_diag'][c]['q3']:.2f}) | "
                  f"{eda['iou'][c]['median']:.2f} ({eda['iou'][c]['q1']:.2f}–{eda['iou'][c]['q3']:.2f}) | {eda['l2_per_frame_mean'][c]:.2f} | "
                  f"{eda['frames_with_any_l2'][c]}/{eda['sample'][c]['frames']} |"
                  for n, c in (('다리 얽힘', 'leg_entanglement'), ('비교군', 'comparison'), ('ViCoS', 'vicos_live_sparring'))) + f"""

![그림 2]({FIG}/fig_e1_sample_composition.png)

그림 2. 평가 표본 구성(장면 × 복장 × 활동 유형, 프레임 수).

![그림 3]({FIG}/fig_e2_occlusion_distribution.png)

그림 3. 관절 종류별·장면별 가림 수준 분포.

![그림 4]({FIG}/fig_e3_group_occlusion.png)

그림 4. 그룹별 가림 수준 비율.

![그림 5]({FIG}/fig_e4_size_overlap.png)

그림 5. 선수 크기와 두 선수 겹침의 분포.

탐색적 분석에서 네 가지가 보였다.
(1) **다리 얽힘은 상대 가림이 많지만 쉬운 촬영 조건도 함께 가진다.** 판정 가능 관절 중 L2는 다리 얽힘 18.3%, 비교군 6.9%였고(6.3절),
L2가 하나라도 있는 프레임도 72% 대 34%였다. 반면 다리 얽힘은 시연이 대부분(14/17그룹)이고 선수가 크게 찍혔다(크기 중앙값 0.57 대 0.51).
(2) **두 선수 박스는 거의 항상 크게 겹친다**(IoU 중앙값 0.55, 0.4 이상인 프레임 139/172). 박스만으로 두 선수를 가르기 어렵다.
(3) **엉덩이는 정답 자체가 불확실하다.** 판단 불가가 41%로 가장 많고, 2차 검토의 가림 κ도 가장 낮았다(0.56).
(4) **그룹마다 가림 구성이 크게 다르다.** 판정 가능 관절 중 L2 비율은 0%에서 42%까지 퍼져 있어, 관절을 독립 표본으로 다루지 않고 그룹 단위 불확실성을 쓴다(5장).
자세한 수치는 `docs/eda_v98.md`에 있다.

### 3.5 평가 대상 모델(동결)"""
    s = rep(s, '### 3.3 평가 대상 모델(동결)', new3)
    s = rep(s, '그림 1. 데이터 선정 흐름(검색 116 → 고유 4,326 → 새 3,569 → 관련 2,751 → CC 409 → 파일 85 → 그룹 55 → 포함 25 → 키프레임 250 → 주석 완료 159 + ViCoS 15 = 174)\n\n', '')
    s = rep(s, '그림 2. 가림 수준별 오류 유형 누적 막대(표 3) — [작성 예정]', '그림 7. 가림 수준별 오류 유형 누적 막대(표 3) — [작성 예정]')
    s = rep(s, '그림 3. 신뢰도 문턱별 출력 비율–정확도 곡선 — [작성 예정]', '그림 8. 신뢰도 문턱별 출력 비율–정확도 곡선 — [작성 예정]')
    s = rep(s, '그림 4. 대표 실패 사례(인스턴스 하나가 두 선수의 다리를 덮는 경우, 상대 관절로 계산된 무릎각; CC 영상만, 출처 표기) — [작성 예정]',
            '그림 9. 대표 실패 사례(인스턴스 하나가 두 선수의 다리를 덮는 경우, 상대 관절로 계산된 무릎각; CC 영상·ViCoS 프레임, 부록 C 출처 표기) — [작성 예정]')
    s = rep(s, '### 6.2 가림 수준별 오류 (RQ1·RQ2, 표 3, 그림 2)', '### 6.2 가림 수준별 오류 (RQ1·RQ2, 표 3, 그림 7)')
    s = rep(s, '### 6.6 신뢰도 점수로 걸러낼 수 있는가 (RQ4, 그림 3)', '### 6.6 신뢰도 점수로 걸러낼 수 있는가 (RQ4, 그림 8)')
    s = rep(s, '이 분해는 사후 기술 분석이며 RQ3의 결론(지지되지 않음)을 바꾸지 않는다.', '이 분해는 사후 기술 분석이며 RQ3의 결론(지지되지 않음)을 바꾸지 않는다. 여러 요인을 함께 넣은 원인 분석은 6.10절에 있다.')

    # ---------- 6.10 cause analysis (inserted before 7. 논의) ----------
    def orr(oc_, model, term):
        t = wh[oc_][model]['terms'][term]; return f"{t['OR']:.2f} ({t['OR_ci_boot'][0]:.2f}–{t['OR_ci_boot'][1]:.2f})"
    M0, M3 = 'M0 장면만', 'M3 + 크기·겹침·관절 종류'
    rows = ['다리 얽힘(대 비교군)', 'ViCoS 실전 스파링(대 비교군)', '자기 가림 L1(대 L0)', '상대 가림 L2(대 L0)', '실전(대 시연·드릴)', '선수 크기(+1 SD)', '두 선수 겹침 IoU(+1 SD)', '무릎(대 엉덩이)', '발목(대 엉덩이)']
    tab = '\n'.join(f"| {r} | {orr('correct', M0, r) if r in wh['correct'][M0]['terms'] else '—'} | {orr('correct', M3, r)} | {orr('opponent_swap', M3, r)} |" for r in rows)
    c = wh['composition']
    sec610 = f"""### 6.10 왜 어려운가: 원인 분석 (탐색적, 표 10, 그림 6)

**이 절은 결과를 본 뒤 계획한 탐색적 분석이며 인과를 보이지 않는다.** 주 모델의 판정 관절 1,364개(28그룹)에서 정답 여부와 상대 혼입 여부를 결과 변수로,
가림 수준·실전 여부·장면 유형·선수 크기·두 선수 몸 박스 IoU·관절 종류를 설명 변수로 하는 로지스틱 회귀를 맞추었다.
관절은 그룹 안에서 묶여 있으므로 그룹 bootstrap(2,000회)과 그룹 군집 강건 표준오차로 구간을 구하였고, 두 구간은 거의 같았다.
장면만 넣은 모형(M0)부터 변수를 차례로 더해 장면 효과가 어떻게 바뀌는지 보았다(`docs/why_hard_v98.md`).

표 10. RTMW 관절 결과의 오즈비(95% 그룹 bootstrap 구간). M3은 표의 변수를 모두 넣은 모형

| 변수 | 정답: 장면만(M0) | 정답: 전체(M3) | 상대 혼입: 전체(M3) |
| --- | --- | --- | --- |
{tab}

![그림 6]({WFIG}/fig_w1_forest.png)

그림 6. RTMW 관절 결과의 요인(M3; 빨강은 구간이 1을 포함하지 않는 변수).

**장면 효과는 어느 모형에서도 보이지 않았다**(다리 얽힘 대 비교군 오즈비 0.86–1.32, 모두 구간이 1을 포함). 대신 정답을 낮춘 것은
관절 단위의 **상대 가림**(0.32배), **자기 가림**(0.52배), **두 선수 박스 겹침**(1 SD당 0.67배), **실전 장면**(0.39배)이었다.
상대 혼입은 상대 가림(1.70배)과 겹침(1.84배)에서 늘었고 자기 가림에서는 늘지 않았다(1.01배). 이는 6.2절의 기술 통계와 같은 방향이다.
다리 얽힘이 비교군보다 어렵지 않았던 것은 구성 차이가 서로 반대로 작용했기 때문으로 보인다.
다리 얽힘은 상대 가림(판정 관절의 {c['leg_entanglement']['L2'] * 100:.1f}% 대 {c['comparison']['L2'] * 100:.1f}%)과 겹침(관절 기준 IoU 중앙값 {c['leg_entanglement']['iou']:.2f} 대 {c['comparison']['iou']:.2f})이 많아 불리하지만,
실전 비율이 낮고(관절 기준 {c['leg_entanglement']['live'] * 100:.0f}% 대 {c['comparison']['live'] * 100:.0f}%) 선수가 크게 찍혀(관절 기준 크기 중앙값 {c['leg_entanglement']['size']:.2f} 대 {c['comparison']['size']:.2f}) 유리하다.
가림을 넣으면 다리 얽힘의 오즈비가 1.09 → 1.22로 커지고, 실전 여부를 넣으면 0.86으로 작아지는 변화도 이 상쇄와 맞는다.
YouTube 25그룹만으로 복장을 더하면 도복은 노기보다 상대 혼입 오즈가 0.29배(0.12–0.56)로 낮았는데, 다리 얽힘 그룹은 노기가 많았다(11/17).
실전 다리 얽힘 그룹이 3개뿐이어서 "실전·다리 얽힘·노기·상대 가림이 겹치는 조건이 가장 어렵다"는 예측은 이 자료로 검증할 수 없고, 8장의 향후 연구로 남긴다.

## 7. 논의"""
    s = rep(s, '## 7. 논의', sec610)

    # ---------- discussion RQ3 paragraph ----------
    s = rep(s, '다만 이는 표본이 작은(비교군 8그룹, L2 관절 30개) 사후 해석이며 인과를 보인 것은 아니다.',
            '여러 요인을 함께 넣은 탐색적 회귀에서도 장면 효과는 없었고, 상대 가림·두 선수 겹침·실전 여부가 오류와 관련되었다(6.10절). '
            '즉 다리 얽힘이 어렵다면 그 이유는 장면 이름이 아니라 상대 가림과 겹침을 자주 만드는 데 있고, 이 표본에서는 시연 위주 촬영이 그 불리함을 가렸다. '
            '다만 이는 표본이 작은(비교군 8그룹, L2 관절 30개) 사후 해석이며 인과를 보인 것은 아니다.')

    # ---------- move 7.1 to chapter 8 (future work) ----------
    a = s.index('### 7.1 후속 탐색: 영상 추적으로 소유권을 바로잡을 수 있는가'); b = s.index('## 8. 한계')
    s = s[:a] + s[b:]
    future = """## 8. 향후 연구

**이 장의 수치는 평가 자료와 같은 프레임으로 방법을 정하고 고친 개발용·탐색 결과이며 독립 시험 자료로 확인하지 않았다.** 본문 결론의 근거로 쓰지 않는다.

**8.1 영상 추적으로 소유권 바로잡기.** 주 모델의 상대 혼입 293개 중 63%는 인스턴스 연결만 바꾸면 고칠 수 있는 형태였다(A·B가 통째로 바뀜 137, 다른 인스턴스에 연결 48; 나머지 108은 한 인스턴스 안에 두 선수 다리가 섞임).
YouTube 25그룹의 키프레임 사이를 약 10fps로 다시 처리해, 직전 키프레임에서 선수를 한 번 지정한 뒤 추적하자(관절 1,062개) 상대 혼입이 208 → 129(사람 단위 추적), 104(다리 단위 재배정)로 줄었으나
정확도 차이는 +0.039(−0.025 – +0.113)로 불확실했다(`docs/track_link_v90.md`). 처음 한 번만 지정하고 끝까지 추적하면 이득이 거의 사라졌다(혼입 173, 정확도 0.647).

**8.2 상대 관절 경고.** 단일 프레임 특징만으로 만든 경고는 신뢰도 점수보다 낫지 않았다(v92). 추적에서 얻은 시간 단서를 쓴 경고는 상대 혼입을 AUROC 0.840(2–6초마다 재지정)·0.771(처음 한 번 지정)로 가려내
신뢰도 점수(0.589)보다 높았고, 점수와 결합해 상위 20%를 제외하면 남은 관절의 상대 혼입이 18.4% → 13.6–14.3%로 줄었다(v93–v95). 그러나 혼입이 드문 공개 자료(Harmony4D, 2.4%)에서는 이 이점이 재현되지 않았다(v97).

**8.3 마스크로 상대 가리기.** SAM 2[32]로 두 선수 마스크를 추적하고 상대 부분을 가린 영상으로 RTMW를 다시 실행하면 상대 혼입이 208 → 108로 줄었다(정확도 0.648 → 0.702, 차이 구간 −1.8 – +12.4%p).
선수 지정 프레임에서는 효과가 컸지만(0.698 → 0.839), 시간이 지나며 두 선수 마스크가 뒤바뀌어 Harmony4D에서는 오히려 기준선보다 나빴다. 실험실 레슬링 자료(Harmony4D)로 ViTPose-B를 미세조정하면 그 자료에서는 좋아졌으나 본 자료에서는 나빠졌다(0.570 → 0.47–0.49).
따라서 다음 과제는 포즈 모델 교체보다 **두 선수의 정체성 유지**(방해물 인식 기억[33], 포즈 기반 재지정, 소수 클릭 보정[31])이다(`docs/nolabel_results_v97.md`, `docs/research_plan_v98.md`).

**8.4 자료 확대.** 실전 다리 얽힘이 3그룹뿐이라 장면 효과(RQ3)를 실전 조건에서 다시 볼 수 없었다. 방법을 정하는 데 쓰지 않은 실전 10그룹(G71–G80, 60장)의 독립 시험 세트와 사전 고정한 채점 규칙을 준비했고(`docs/holdout_set_v96.md`),
남은 키프레임 91장과 함께 표시가 끝나면 같은 규약으로 합본 평가를 새 버전으로 수행한다(`tools/two_athlete/eval_v98_merged.py`). 2차 주석자 확대와 주석자 내 일치도 측정도 필요하다.

## 9. 한계"""
    s = rep(s, '## 8. 한계', future)
    s = rep(s, '## 9. 결론', '## 10. 결론')
    s = rep(s, '- **후속 탐색(7.1)**: 평가 자료로 방법을 정한 개발용 결과이며 독립 시험 자료가 없다. ViCoS는 원본 영상이 없어 제외되었다.',
            '- **원인 분석(6.10)**: 결과를 본 뒤 계획한 탐색적 회귀이며 다중 비교를 보정하지 않았다. 그룹 단위 변수(장면·실전·복장)는 28그룹(복장은 25그룹)뿐이라 구간이 넓다.\n'
            '- **향후 연구(8장)**: 평가 자료로 방법을 정한 개발용 결과이며 독립 시험 자료가 없다. ViCoS는 원본 영상이 없어 영상 방법에서 제외되었다.')
    s = rep(s, '후속 탐색에서 영상 추적은 상대 혼입을 줄였으나, 이는 독립 자료로 확인하지 않은 개발용 결과다.',
            '다리 얽힘 장면이 더 어렵다는 가설은 지지되지 않았고, 원인 분석은 장면 범주보다 상대 가림·두 선수 겹침·실전 여부가 오류와 관련됨을 보였다. 영상 추적·마스크를 이용한 소유권 보정은 향후 연구로 남긴다.')
    s = rep(s, '연구윤리 검토 여부: [미기입]. 공개 영상이라는 이유로 면제를 가정하지 않는다.',
            '연구윤리: 공개 영상(다운로드 시점 CC 표시)과 공개 연구 자료(ViCoS, CC BY-NC-SA 4.0)만 사용하였고, 지도교수 확인 결과 별도 연구윤리 심의 대상이 아니다(2026-10-14).')
    s = rep(s, '자료 이용: 다운로드 시점 CC 표시 영상만 파일로 보관하였고, 그림에는 채널·URL·라이선스를 표기한다. 원 게시자의 권리 보유는 별도 확인 사항이다.',
            '자료 이용: 다운로드 시점 CC 표시 영상만 파일로 보관하였고, 영상 프레임을 쓰는 그림에는 채널·URL·라이선스를 표기한다(부록 C). 원 게시자의 권리 보유는 별도 확인 사항이다.')
    s = rep(s, '재현성: 코드 `tools/two_athlete/`(segment_scan_v76,', '재현성: 코드 `tools/two_athlete/`(전처리·EDA·원인 분석: eda_v98, preproc_flow_v98, why_hard_v98; segment_scan_v76,')

    # ---------- references ----------
    s = rep(s, '[31] Ge H, et al. IMPose: Interactive Multi-person Pose Estimation with Dynamic Correction Propagation. arXiv:2606.04480, 2026.',
            '[31] Ge H, et al. IMPose: Interactive Multi-person Pose Estimation with Dynamic Correction Propagation. arXiv:2606.04480, 2026.\n'
            '[32] Ravi N, et al. SAM 2: Segment Anything in Images and Videos. arXiv:2408.00714, 2024. [확인 필요]\n'
            '[33] Videnovic J, Lukežič A, Kristan M. A Distractor-Aware Memory for Visual Object Tracking with SAM2. CVPR 2025. [확인 필요]')

    # ---------- appendix C: data sources ----------
    rows_ = []
    with (ROOT/'data/derived/two_athlete/segment_selection_v76/segments_v76.csv').open(encoding='utf-8-sig') as fh:
        for r in csv.DictReader(fh):
            if r['decision'] == 'include': rows_.append(r)
    rows_.sort(key=lambda r: r['source_group'])
    cond = {'leg_entanglement': '다리 얽힘', 'comparison': '비교군'}
    app = ['', '## 부록 C. 자료 출처', '',
           '본 연구의 그림·표에 쓰인 영상 프레임은 아래 자료에서만 가져온다. YouTube 영상은 다운로드 시점에 Creative Commons 표시가 있던 영상이다(라이선스는 YouTube 표시 그대로).', '',
           '| 그룹 | 장면 | 채널 | 영상 | 라이선스 |', '| --- | --- | --- | --- | --- |']
    for r in rows_:
        app.append(f"| {r['source_group']} | {cond.get(r['condition'], r['condition'])} | {r['channel']} | {r['url']} | {r['license']} |")
    app += ['| V01–V03 | 실전 스파링 | ViCoS Lab (University of Ljubljana) | ViCoS Brazilian Jiu-Jitsu Positions Dataset, https://vicos.si/resources/jiujitsu/ | CC BY-NC-SA 4.0 (Hudovernik & Skočaj, MMSports\'22 [14]) |', '']
    s = s.rstrip('\n') + '\n' + '\n'.join(app)
    DST.write_text(s, encoding='utf-8')
    print('written', DST, len(s.splitlines()), 'lines')


if __name__ == '__main__':
    main()
