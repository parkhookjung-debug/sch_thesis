p = 'D:/Assign/JIUJITSU/docs/paper_draft_v82.md'
s = open(p, encoding='utf-8').read()


def rep(a, b):
    global s
    assert a in s, a[:60]
    s = s.replace(a, b, 1)


rep('**작업 원고 v79 — 2026-10-08 / 결과 미입력 / 제출본 아님** (v79:',
    '**작업 원고 v82 — 2026-10-08 / 결과 미입력 / 제출본 아님** (v82: 평가 모델 7종 고정(v80), 관련 연구·한계 보강, 신뢰도 분석 확장. v79:')
rep('- 비교 1: RTMO-L 자체 키포인트(17점)[5]\n- 비교 2: RTMO-L 박스 → DWPose-L(전신 133점, 256×192)[7]\n- 비교 3: YOLO11x-pose(별도 검출기, 17점)[13]',
    '- 같은 RTMO 박스의 포즈 모델 비교: DWPose-L(전신 133점, 256×192)[7], ViTPose-B(COCO-17)[18], PMPose-S(확률적 겹침 대응, 마스크 없음)[19]\n'
    '- 전체 시스템 비교: RTMO-L 자체 키포인트(17점)[5], YOLO11x-pose(별도 검출기)[13], BBoxMaskPose v2(자체 검출기+PMPose-B+SAM-pose2seg 반복, 겹침 특화)[20]\n'
    '- 모델 목록·가중치 해시·설정은 사람 주석 전에 고정하였다(`docs/eval_models_v80.md`).')
rep('### 2.5 보정·선택·분할 연구',
    '''### 2.5 격투기 포즈와 운동학 검증
격투기에서는 복싱 경기에 다시점 입력과 물리 기반 궤적 최적화로 가림·근접 상호작용을 다룬 연구[21], 유도 대회 영상에서 굳히기(바닥)
장면의 검출이 가림에 약하고 미세조정으로 개선된 보고[22]가 있다. 운동 동작 3D 벤치마크 AthletePose3D는 도메인 미세조정으로 관절 오차가
크게 줄어듦을 보였다[23]. 2D 마커리스 보행 검증에서는 카메라 반대쪽(가려진) 무릎·고관절 각도의 오차 한계가 보이는 쪽의 약 2배였다[24].
이들 연구는 자기 가림이나 다시점·입식 상황을 다루며, 단일 카메라 바닥 다리 얽힘에서 **상대 선수에 의한 가림과 관절 소유권 혼입**이
운동학 값에 미치는 영향은 다루지 않았다. 확률적 포즈 추정 ProbPose[19]는 관절 존재·가시성 확률을 따로 예측하며, 본 연구는 이 확률이
실제 가림과 소유권 오류를 가려내는지 검토한다(5장).

### 2.6 보정·선택·분할 연구''')
rep('- RQ4: 관절 점수 문턱별 출력 비율 대비 정확도 곡선.',
    '- RQ4: 관절 점수 문턱별 출력 비율 대비 정확도 곡선. 추가로 RTMW 점수, PMPose·BMPv2의 존재 확률·가시성 확률이 (a) 정답 여부, (b) 상대 혼입 여부, '
    '(c) 정답 L2·L3(상대 가림·판단 불가) 관절을 얼마나 구분하는지 AUROC로 비교하고, 확신도가 높은(≥0.8, 상위 25%) 예측 중 상대 혼입 비율을 보고한다(`eval_v82_conf.py`).')
rep('- **2D 평가**:',
    '- **외부 타당도**: 그룹 대부분이 시연 영상이며 실전 다리 얽힘은 3그룹이다. 공개 주짓수 스파링 자료(ViCoS[14], 비상업 라이선스)의 같은 세션 내 50-50 대 다른 포지션 비교는 보조 확인으로만 계획하였다[결정 대기].\n'
    '- **주석 신뢰도**: 가려진 관절의 사람 정답은 본질적으로 불확실하며, 이를 직접 측정한 선행 연구는 드물다. 2차 주석 하위집합의 일치도를 결과와 함께 보고한다.\n'
    '- **2D 평가**:')
rep('[17] Khirodkar R, Song J-T, Cao J, Luo Z, Kitani K. Harmony4D: A Video Dataset for In-The-Wild Close Human Interactions. NeurIPS 2024 Datasets and Benchmarks. [확인 필요]',
    '''[17] Khirodkar R, Song J-T, Cao J, Luo Z, Kitani K. Harmony4D: A Video Dataset for In-The-Wild Close Human Interactions. NeurIPS 2024 Datasets and Benchmarks. [확인 필요]
[18] Xu Y, Zhang J, Zhang Q, Tao D. ViTPose / ViTPose++: Vision Transformer for Generic Body Pose Estimation. NeurIPS 2022 / TPAMI. [확인 필요]
[19] Purkrabek M, Matas J. ProbPose: A Probabilistic Approach to 2D Human Pose Estimation. CVPR 2025:27124–27133.
[20] Purkrabek M, Kolomiiets C, Matas J. BBoxMaskPose v2. arXiv:2601.15200, 2026. [확인 필요]
[21] Feiz H, et al. Multi-person Physics-based Pose Estimation for Combat Sports. arXiv:2504.08175, 2025. [확인 필요]
[22] Annotation Techniques for Judo Combat Phase Classification from Tournament Footage. arXiv:2412.07155, 2024. [저자 확인 필요]
[23] Yeung C, et al. AthletePose3D: A Benchmark Dataset for 3D Human Pose Estimation and Kinematic Validation in Athletic Movements. CVPR Workshops 2025. [확인 필요]
[24] Examination of 2D frontal and sagittal markerless motion capture: Implications for markerless applications. PLoS ONE 2023. [저자 확인 필요]''')
open(p, 'w', encoding='utf-8').write(s)
print('ok')
