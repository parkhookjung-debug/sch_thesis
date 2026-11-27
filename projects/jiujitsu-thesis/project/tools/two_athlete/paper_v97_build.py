"""v97: docs/paper_draft_v97.md from a COPY of docs/paper_draft_v96.md (v96 untouched). Results numbers of the main study unchanged.
Changes (user OK 2026-10-17, no department template):
  8.5 follow-up summary table (표 10) + three lessons, all exploratory; appendix E (pre-registered rules and verdicts, half page);
  one sentence in abstract and conclusion; literature from docs/literature_collection_v104.md into 2.2, 2.4-2.5, 6.5, 6.6, 6.9 and the
  ethics section; references [28] completed, [39]-[47] added; change table up front."""
from pathlib import Path

ROOT = Path('D:/Assign/JIUJITSU')
SRC = ROOT/'docs/paper_draft_v96.md'
DST = ROOT/'docs/paper_draft_v97.md'


def rep(s, a, b):
    assert a in s, 'ANCHOR MISSING: ' + a[:80]
    return s.replace(a, b, 1)


def extra(s):
    """coordinator brief 2026-10-17: extra literature (cloud-collected, numbers to be checked against originals -> [확인 필요] in refs),
    figure 10 (three failure stages) in chapter 7."""
    s = rep(s, '이는 하체 동작을 영상으로 정량화하려는 동기가 된다.',
            '이는 하체 동작을 영상으로 정량화하려는 동기가 된다. 역학 연구에서도 무릎은 주요 부상 부위다. 2009년 노기 세계선수권 분석에서 부상은 1,000노출당 38.6건이었고 무릎이 가장 흔한 부위 중 하나였으며[48], '
            '수련자 1,287명 설문에서는 6개월 안에 59.2%가 부상을 겪었고 무릎이 가장 많았다[49]. 프로 선수 부상 215건 중 무릎이 32.6%였다는 보고도 있다[50]. '
            'IBJJF는 2021년 1월부터 갈색·검은띠 성인 노기 경기에서 힐훅과 니 리핑을 허용했다[51][52](수치·조항은 원문 대조 전).')
    s = rep(s, '두 선수가 밀착한 다리 얽힘 장면에서 이러한 소유권 오류가',
            '스포츠 영상에서 기성 포즈 추정의 실패도 보고되었다. 레슬링 결승 영상 1,763장에서 MediaPipe는 하지 관절의 10–12%를 검출하지 못하거나 실제 선수 위치와 어긋났고[53], '
            'OpenPose가 두 사람에 걸쳐 한 선수의 관절을 만드는 실패가 109건 중 45건 관찰되었다[54]. 스키 낙상 장면에서는 PCK가 0.91에서 0.51로 떨어졌다[56]. '
            '2025년 스포츠 포즈 추정 체계적 고찰(50편)에서 다인 연구는 15편이었고 그래플링 연구는 없었다[55].\n두 선수가 밀착한 다리 얽힘 장면에서 이러한 소유권 오류가')
    s = rep(s, '영상 기반의 개인별 부상 위험 예측을 검증한 것은 아니다.',
            '영상 기반의 개인별 부상 위험 예측을 검증한 것은 아니다.\n'
            '국내 연구로는 주짓수 띠별 부상 조사(n=104)[68], 유도 185경기 영상 분석[69], 스쿼트 무릎각의 MediaPipe·Kinovea 비교(ICC > 0.89)[70]가 있고, '
            '다중 작업자 낙상 탐지 연구가 OpenPose가 신체 부위를 다른 사람에게 붙이는 문제를 서술했다[67]. 그러나 주짓수·유도·레슬링 영상에서 포즈 추정의 관절 소유권을 측정한 국내 논문은 찾지 못했다(2026년 10월 기준 검색).')
    s = rep(s, '그러나 단일 카메라 밀착 그래플링에서 관절 소유권을 사람 정답으로 직접 잰 평가는 찾지 못했다(2026년 10월 기준 검색).',
            'OKS-net은 예측 OKS를 학습하며 Swap(1.1%)·Inversion(2.3%) 오류를 분석했고[57], PoseTrack21은 관절별 가림 표시와 관절 단위 추적 지표를 제공해 본 연구와 가장 가까운 선례다[58]. '
            '합성 자료 JTA는 다른 사람에 의한 가림과 자기 가림을 따로 표시했다[59]. '
            '그러나 국내외 모두에서 단일 카메라 밀착 그래플링의 관절 소유권을 사람 정답으로 직접 잰 평가는 찾지 못했다(2026년 10월 기준 검색).')
    s = rep(s, '자기·상대 가림이 겹치면 L2.', '자기·상대 가림이 겹치면 L2. 자기 가림과 다른 사람에 의한 가림을 나누는 방식은 JTA[59]·PoseTrack21[58]과 같다.')
    s = rep(s, '몸 박스 IoU(6.7절).', '몸 박스 IoU(6.7절). 다중 인스턴스 일치도의 틀은 KαLOS[62]를 참고하였다.')
    s = rep(s, '프레임을 독립 표본으로 재표집하지 않는다.',
            '프레임을 독립 표본으로 재표집하지 않는다. 같은 그룹 안 관절은 서로 독립이 아니어서 독립 가정의 표준오차가 크게 과소평가될 수 있고[60], '
            '모델 순위도 표본에 따라 쉽게 바뀌므로[61] 구간과 함께 보고한다.')
    s = rep(s, '점수가 높아도 **다른 선수의 관절**일 수 있음을 보인다.',
            '점수가 높아도 **다른 선수의 관절**일 수 있음을 보인다. 동물 포즈 연구에서도 발이 좌우로 뒤바뀐 예측의 신뢰도가 0.98–1.00으로 높게 나왔고[64], '
            '같은 관절 위치가 박스에 따라 정답도 오답도 될 수 있는 구조가 다른 사람의 관절을 잡는 원리로 지적되었다[65].')
    s = rep(s, '따라서 밀착 장면에서 모델을 고르거나 비교할 때는 위치 지표와 별도로 소유권을 재는 지표가 필요하다.',
            '따라서 밀착 장면에서 모델을 고르거나 비교할 때는 위치 지표와 별도로 소유권을 재는 지표가 필요하다.\n\n'
            '![그림 10](../data/derived/two_athlete/paper_v97/fig10_failure_stages.png)\n\n'
            '그림 10. 실패의 세 단계(표 5의 진단 수치). ① 사람 검출 ② 선수 연결 ③ 한 사람 예측 안에서 다리 섞임. 혼입의 약 2/3는 ②에서 생겼다.')
    s = rep(s, '두 선수 장면에서는 그 위에 상대 관절 혼입이 더해진다.',
            '두 선수 장면에서는 그 위에 상대 관절 혼입이 더해진다. 가림의 영향이 가려진 관절에만 머물지 않고 주변 관절로 퍼진다는 보고[66]도 상대 가림 관절 주변의 위치 이탈을 설명한다.')
    s = rep(s, '평가 재현 명령은 `docs/eval_results_v88.md`.', '평가 재현 명령은 `docs/eval_results_v88.md`. 자료 설명은 Datasheets[63] 항목에 맞춰 3장과 부록 C에 정리했다.')
    s = rep(s, '[24] Examination of 2D frontal and sagittal markerless motion capture: Implications for markerless applications. PLoS ONE 2023. [저자 확인 필요]',
            '[24] Wade L, et al. Examination of 2D frontal and sagittal markerless motion capture: Implications for markerless applications. PLoS ONE 2023. [저자 목록 확인 필요]')
    refs = """
[48] Kreiswirth EM, Myer GD, Rauh MJ. Incidence of injury among male Brazilian jiujitsu fighters at the World Jiu-Jitsu No-Gi Championship 2009. J Athl Train. 2014;49(1). [수치 원문 대조 필요]
[49] Moriarty C, Charnoff J, Felix ER. Injury rate and pattern among Brazilian jiu-jitsu practitioners: A survey study. Phys Ther Sport. 2019;39. [수치 원문 대조 필요]
[50] Nery 외. 프로 주짓수 선수 부상 분석. Open Sports Sci J. 2023;16. [제목·저자 확인 필요]
[51] International Brazilian Jiu-Jitsu Federation (IBJJF). 경기 규정 변경(2021-01-01 시행, 갈색·검은띠 노기 힐훅·니 리핑 허용). [조항 번호 확인 필요]
[52] Spanias 외. Revista de Artes Marciales Asiáticas. 2022;17(2). [제목·저자 확인 필요]
[53] Latyshev 외. 레슬링 결승 영상의 MediaPipe 포즈 추정 분석. 2023. [서지 확인 필요]
[54] Martin 외. CVPR Workshops 2021 (스포츠 영상 OpenPose 실패 분석). [제목 확인 필요]
[55] Aulton 외. 스포츠 포즈 추정 체계적 고찰. Sports Med Open. 2025;11:155. [제목 확인 필요]
[56] Zwölfer M, et al. 스키 낙상 장면의 2D 포즈 추정 평가. arXiv 2021. [제목 확인 필요]
[57] Zhao 외. OKS-net. IEEE Trans Circuits Syst Video Technol. 2020. [확인 필요]
[58] Döring A, Chen D, Amin S, Rajasegaran J, Gall J. PoseTrack21: A Dataset for Person Search, Multi-Object Tracking and Multi-Person Pose Tracking. CVPR 2022. [저자 확인 필요]
[59] Fabbri M, Lanzi F, Calderara S, Palazzi A, Vezzani R, Cucchiara R. Learning to Detect and Track Visible and Occluded Body Joints in a Virtual World (JTA). ECCV 2018.
[60] Miller E. Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations. arXiv 2024. [확인 필요]
[61] Maier-Hein L, et al. Why rankings of biomedical image analysis competitions should be interpreted with care. Nat Commun. 2018;9:5217.
[62] Tschirschwitz D, et al. KαLOS finds Consensus: A Meta-Algorithm for Evaluating Inter-Annotator Agreement in Complex Vision Tasks. CVPR 2026. [확인 필요]
[63] Gebru T, et al. Datasheets for Datasets. Commun ACM. 2021;64(12):86–92.
[64] Biderman D, et al. Lightning Pose: improved animal pose estimation via semi-supervised learning, Bayesian ensembling and cloud-native open-source tools. Nat Methods. 2024. [확인 필요]
[65] Dai 외. RSGNet: Relation based Skeleton Graph Network for Crowded Scenes Pose Estimation. AAAI 2021. [확인 필요]
[66] Kocabas M, Huang C-HP, Hilliges O, Black MJ. PARE: Part Attention Regressor for 3D Human Body Estimation. ICCV 2021.
[67] 김정수. 다중 작업자 낙상 탐지(OpenPose 기반). 2024. [제목·학술지 확인 필요]
[68] 박재용. 주짓수 수련자의 띠별 부상 실태(n=104). 2025. [제목·학술지 확인 필요]
[69] 김태완. 유도 경기 185경기 영상 분석. 2020. [제목·학술지 확인 필요]
[70] Qiu, Liu, Park. 스쿼트 무릎각의 MediaPipe와 Kinovea 비교. 2026. [제목·학술지 확인 필요]"""
    anchor = '[47] Legewie N, Nassauer A.'
    i = s.index(anchor); j = s.index('\n', i)
    s = s[:j] + refs + s[j:]
    return s


def main():
    s = SRC.read_text(encoding='utf-8')
    s = rep(s, '**논문 초안 v96 — 2026-10-15', '**논문 초안 v97 — 2026-10-17')
    s = rep(s, '지도교수: [미기입]', '지도교수: 김재윤 교수')
    s = rep(s, '## v96에서 바뀐 점\n', """## v97에서 바뀐 점

| 위치 | 바뀐 내용 |
| --- | --- |
| 8.5절·표 10 | 후속 탐색(v101–v106: 추적·마스크·마스크 조건 포즈·첫 장 수동 지정) 요약 표와 교훈 3가지. **모두 개발 자료의 탐색적 수치, 사전 기준을 통과한 방법 없음** |
| 부록 E | 후속 탐색의 사전 고정 규칙과 판정 결과(반 쪽) |
| 초록·10장 | 후속 탐색을 한 문장씩만 언급 |
| 2.2·2.4·2.5절 | 겹침 통계(MIPNet), 레슬링·스모·복싱 영상 분석 사례 추가 |
| 6.5·6.6·6.9절 | 좌우 혼동(혼자 달리기), 신뢰도 보정 연구(ICML 2024), 관절 단위 지표의 필요성 연결 |
| 연구윤리 | 공개 영상 연구 윤리 근거 문헌 연결 |
| 1장 | 부상 역학(노기 세계선수권·수련자 설문·프로 선수), IBJJF 2021 규정 변경, 스포츠 영상 포즈 실패 사례(레슬링·스키·OpenPose 두 사람 걸침), 2025 체계적 고찰(그래플링 연구 없음) |
| 2.1·2.3절 | 국내 연구 단락(국내에 주짓수·유도·레슬링 포즈 소유권 측정 논문 없음), OKS-net·PoseTrack21·JTA |
| 4·5장 | 가림 구분 선례, 그룹 단위 구간의 근거(묶음 표준오차, 순위 불안정), 일치도 틀 |
| 7장·그림 10 | 실패의 세 단계(사람 검출 → 선수 연결 → 한 사람 안 다리 섞임) 그림 |
| 참고문헌 | [24]·[28] 서지 보완, [39]–[70] 추가(클라우드 조사 문헌은 원문 대조 전이라 [확인 필요] 표시) |
| 숫자 | **본 결과 숫자는 v96과 같다(38그룹 234장).** |

### v96에서 바뀐 점(이전 판)
""")

    # abstract / conclusion: one sentence each
    s = rep(s, '본 결과는 한 명이 만든 정답에 기반한 탐색적 2D 평가이며, 부상 위험이나 관절 부하를 추정하지 않는다.',
            '영상 추적·마스크로 소유권을 보정하는 후속 탐색에서는 개발 자료에서 일부 개선이 보였으나 사전에 정한 기준을 통과한 방법은 없었다(8장). '
            '본 결과는 한 명이 만든 정답에 기반한 탐색적 2D 평가이며, 부상 위험이나 관절 부하를 추정하지 않는다.')
    s = rep(s, '영상 추적·마스크를 이용한 소유권 보정은 향후 연구로 남긴다.',
            '영상 추적·마스크를 이용한 소유권 보정은 향후 연구로 남긴다. 후속 탐색에서는 첫 장의 선수 지정과 마스크 기반 추적이 실전 영상의 혼입을 줄일 가능성을 보였지만, 개발 자료에서만 본 탐색적 결과다(8.5절).')

    # 2.2 MIPNet overlap statistic
    s = rep(s, '이들 벤치마크의 수치는 BJJ 성능을 대신하지 않는다.',
            'MIPNet은 OCHuman 사람 박스의 약 67%가 다른 사람 박스와 겹친다고 보고했다(COCO는 0.8%)[40]. 이들 벤치마크의 수치는 BJJ 성능을 대신하지 않는다.')
    # 2.5 combat-sport video analysis
    s = rep(s, '격투 종목 영상에서 검출·추적(YOLOv8+DeepSORT)과 포즈(MediaPipe)를 결합한 시도도 있다[36].',
            '격투 종목 영상에서 검출·추적(YOLOv8+DeepSORT)과 포즈(MediaPipe)를 결합한 시도도 있다[36]. '
            '레슬링 경기 분석 시스템은 두 선수의 신원 유지율을 핵심 지표로 보고했고[41], 스모 기술 분류 연구는 밀착으로 인한 심한 가림을 주된 어려움으로 꼽았으며[42], '
            '복싱 다인 추적 연구는 같은 선수의 재식별을 과제로 다뤘다[43]. 즉 밀착 가림과 신원 유지는 격투기 영상 전반의 문제이지만, '
            '이들 연구도 관절이 어느 선수의 것인지를 사람 정답으로 직접 재지는 않았다.')
    # 6.5 left-right confusion
    s = rep(s, '상대 선수가 없는 조건의 오차 규모를 보여 준다.',
            '상대 선수가 없는 조건의 오차 규모를 보여 준다. 혼자 달리는 영상에서도 무릎·발목의 좌우 혼동과 오배정이 보고되었으므로[44], '
            '본 연구의 상대 관절 혼입은 그 위에 더해지는 추가 오류다.')
    # 6.6 calibration
    s = rep(s, '그림 8. 관절 점수 상위 비율별 정확도와 상대 혼입 비율(RTMW).',
            '그림 8. 관절 점수 상위 비율별 정확도와 상대 혼입 비율(RTMW).\n\n'
            '포즈 모델의 관절 신뢰도가 실제 정확도와 잘 맞지 않는다(보정되지 않는다)는 선행 분석[39]과 같은 방향이다. 본 결과는 여기에 더해, '
            '점수가 높아도 **다른 선수의 관절**일 수 있음을 보인다.')
    # 6.9 joint-level metric
    s = rep(s, 'OKS ≥0.75에서도 10–24%였다(38그룹).',
            'OKS ≥0.75에서도 10–24%였다(38그룹). OKS는 사람 단위로 관절 오차를 평균하므로 관절 하나의 오류가 묻히기 쉽고, '
            '다른 분야(어류 형태 측정)에서도 같은 이유로 관절 단위 지표가 따로 제안되었다[45].')
    # ethics
    s = rep(s, '원 게시자의 권리 보유는 별도 확인 사항이다.',
            '원 게시자의 권리 보유는 별도 확인 사항이다. 공개 영상이라도 동의·사생활·투명성·피해 최소화를 따로 따져야 한다는 온라인 영상 연구 윤리[47]에 따라, '
            '미성년자가 보이는 영상은 제외하고 원본 영상은 배포하지 않는다.')

    # 8.5 follow-up summary
    table = """
**8.5 후속 탐색 요약(v101–v106).** 아래는 모두 **이미 여러 번 본 개발 자료**(YouTube 25그룹, 실전 G71–G80, Harmony4D 의사 정답)에서 얻은 탐색적 수치다. 방법마다 결과를 보기 전에 규칙과 합격 기준을 고정했으나(부록 E) **기준을 모두 통과한 방법은 없다**. 따라서 본문 결론의 근거로 쓰지 않는다.

표 10. 후속 탐색 방법별 소유권+위치 정확도(@0.05·s, 엉덩이·무릎·발목)와 실전 제3자 넘어감

| 방법 | 실전 G71–G80 (322) | 개발 25그룹 (1,062) | Harmony4D (1,728) | 실전 제3자 넘어감 (/100) |
| --- | ---: | ---: | ---: | ---: |
| 정답 몸 박스로 연결 (참고, 실사용 불가) | 0.575 | 0.648 | 0.769 | 20 |
| 키프레임 사이 추적(한 번 지정) | 0.450 | 0.638 | 0.572 | 34 |
| 추적+다리 재배정+옷 색+두 선수 단서 (v101 고정) | 0.385 | 0.712 | 0.708 | 26 |
| 마스크 추적(DAM4SAM) → 마스크 조건 포즈(PMPose) | 0.466 | 0.702 | 0.830 | 13 |
| 위 + 관절 프롬프트로 마스크 보정 | 0.472 | 0.701 | 0.829 | 13 |
| 첫 장 수동 지정(정답 박스로 모의) + 마스크 추적 → 포즈 | **0.618** | 0.605 | **0.887** | **6** |

교훈은 세 가지다. 첫째, **마스크 기반 추적은 추적이 심판·관중·다른 짝으로 넘어가는 것을 줄였다**(실전 34 → 13). 이 감소는 방해물 기억이 아니라 마스크 추적 자체의 효과였다(기억을 꺼도 14).
둘째, 추적 마스크를 포즈 인스턴스에 "연결"하면 누락이 늘었지만, **마스크를 조건으로 포즈를 바로 추정하면** 연결 단계가 없어져 세 자료 모두에서 고른 결과를 냈다.
셋째, **첫 장에서 선수를 정확히 지정하는 것이 실전 영상에서 가장 큰 효과**를 냈으나(0.618), 이미 다리가 얽힌 장면에서 박스만으로 시작하면 시작 마스크가 상대를 잡아 개발 자료에서는 오히려 나빠졌다(자기 관절 포함 비율 0.83 → 0.58).
본 논문의 주 결과(혼입의 약 2/3가 선수 연결 단계에서 생김)와 같은 방향이며, 다음 단계는 박스와 클릭 한 번으로 선수를 지정한 뒤 새 독립 자료에서 시험하는 것이다. 사전 고정 외부 시험으로는 Harmony4D 그래플링 16시퀀스에서 v101 고정 방법이 키프레임 추적보다 정확도 +6.1 – +22.1%p 높았다(의사 정답, 1회 채점).
"""
    s = rep(s, '\n## 9. 한계', table + '\n## 9. 한계')

    # references
    s = rep(s, '[28] Huang 외. Reconstructing Close Human Interaction with Appearance and Proxemics Reasoning. CVPR 2025. [저자 확인 필요]',
            '[28] Huang B, Li C, Xu C, Lu D, Chen J, Wang Y, Lee GH. Reconstructing Close Human Interaction with Appearance and Proxemics Reasoning. CVPR 2025:17475–17485.')
    s = rep(s, '[38] FERA: fencing referee assistance (two-fencer pose and action analysis). arXiv:2509.18527, 2025. [제목·저자 확인 필요]',
            '[38] FERA: fencing referee assistance (two-fencer pose and action analysis). arXiv:2509.18527, 2025. [제목·저자 확인 필요]\n'
            '[39] Gu K, Chen R, Yu X, Yao A. On the Calibration of Human Pose Estimation. ICML 2024, PMLR 235. arXiv:2311.17105.\n'
            '[40] Khirodkar R, Chari V, Agrawal A, Tyagi A. Multi-Instance Pose Networks: Rethinking Top-Down Pose Estimation. ICCV 2021. arXiv:2101.11223. [확인 필요]\n'
            '[41] Tassybayev D, Dadabayev O, Savitskii V. Development of a real-time automated wrestling match analysis system based on YOLO26x-Pose and athlete re-identification. 2026. doi:10.62931/2959-6335_2026_1_60. [학술지명 확인 필요]\n'
            '[42] Sumo Action Classification Using Mawashi Keypoints. SciTePress, 2024. [저자 확인 필요]\n'
            '[43] Karthikeyan AS, et al. Towards AI enabled automated tracking of multiple boxers. arXiv:2311.11471, 2023.\n'
            '[44] VideoRun2D Demo: Markerless Body Tracking for Biomechanical Analysis of Running. arXiv:2608.19480, 2026. [저자 확인 필요]\n'
            '[45] Benchmarking Fish Dataset and Evaluation Metric in Keypoint Detection. arXiv:2405.12476, 2024. [저자 확인 필요]\n'
            '[46] Purkrabek M, Matas J. Detection, Pose Estimation and Segmentation for Multiple Bodies: Closing the Virtuous Circle (BBox-Mask-Pose). ICCV 2025. arXiv:2412.01562.\n'
            '[47] Legewie N, Nassauer A. YouTube, Google, Facebook: 21st Century Online Video Research and Research Ethics. Forum Qualitative Sozialforschung (FQS) 2018;19(3):Art. 32. [제목 확인 필요]')
    # cite [46] where mask-conditioned pose is mentioned in 8.5
    s = rep(s, '**마스크를 조건으로 포즈를 바로 추정하면**', '**마스크를 조건으로 포즈를 바로 추정하면**[20][46]')

    # appendix E
    s = s.rstrip('\n') + """

## 부록 E. 후속 탐색의 사전 고정 규칙과 판정

| 판 | 방법 | 사전 고정 문서(저장 시각) | 합격 기준 | 판정 |
| --- | --- | --- | --- | --- |
| v101 | 추적+다리 재배정+옷 색+두 선수 단서 | followup3_protocol_v101 (10/14 20:56) | 외부 시험 A(Harmony4D, 1회): 키프레임 추적 대비 / 외부 시험 B(새 G81–G88, 사람 판정): 구간 하한 > 0 | A: 정확도 +6.1 – +22.1%p(의사 정답) / B: 사용자 판정 대기 |
| v102 | DAM4SAM 추적 → 인스턴스 연결 | (탐색, 연결 규칙만 사전 고정) | — | 넘어감 34 → 13, 정확도 개선 없음 |
| v103 | 마스크 추적 → 마스크 조건 포즈 | followup5_protocol_v103 (10/16 18:18) | 개발 25그룹 하한 > 0, 실전 > 0.450 | 후보 아님(개발 하한 −4.6%p) |
| v105 | + 관절 프롬프트 마스크 보정 | followup6_protocol_v105 (10/17 08:27) | 같음 | 후보 아님(개발 하한 −4.8%p) |
| v106 | 첫 장 수동 지정(정답 박스로 모의) | followup7_protocol_v106 (10/17 08:38) | 실전 > 0.450 및 하한 > 0, 넘어감 ≤ 14, 개발 하한 > 0 | 후보 아님(실전 충족, 개발 하한 −20.0%p) |

각 문서의 SHA-256과 저장 시각은 해당 결과 폴더의 protocol_sha256.txt에 있다. 채점 뒤 규칙을 바꾸지 않았고, G81–G88(사용자 판정 대기)과 새 독립 세트는 어떤 방법 개발에도 쓰지 않았다.
"""
    s = extra(s)
    DST.write_text(s, encoding='utf-8'); print('written', len(s.splitlines()))


if __name__ == '__main__':
    main()
