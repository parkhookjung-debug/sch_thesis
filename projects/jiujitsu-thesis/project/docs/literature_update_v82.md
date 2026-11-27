# v82: 추가 문헌 조사 — 논문을 더 발전시킬 수 있는 지점 (2026-10-08)

목적: 현재 설계(기성 포즈 모델 7종, 25그룹·250장, 가림 L0–L3·소유권·2D 무릎각)를 더 단단하게 만들 근거와 방법 찾기.
웹 검색 기반이며, 각 문헌의 수치·서지는 투고 전에 원문으로 다시 확인해야 한다(특히 [확인 필요] 표시).

## 1. 가장 큰 발전 기회 (우선순위)

### A. 공개 주짓수 스파링 자료(ViCoS)로 '통제된 실전' 소집합 추가 — 데이터 공백과 조건 혼재를 동시에 해결
- ViCoS Brazilian Jiu-Jitsu Positions Dataset: 두 선수 스파링 **120,279장**, 스마트폰 3대로 찍은 **스파링 6개 시퀀스**(약 30fps),
  전문가 수작업 **포지션 라벨 10종/18클래스**에 **50-50 guard(다리 얽힘 포함)**, half guard, closed guard, mount 등이 있다.
  포즈(COCO-17)는 자동 검출 후 사람이 고른 것이라 정답이 아니다(저자 명시). 라이선스 CC BY-NC-SA 4.0(비상업·출처·동일조건).
  원 논문: Hudovernik & Skočaj, MMSports'22. 이 논문에서도 두 선수 겹침(IoU>0.5)에서 오류가 집중됐다고 보고한 것으로 확인됨 [원문 재확인 필요].
- 왜 중요한가: 우리 자료의 가장 큰 약점은 (1) 실전 다리 얽힘 3그룹뿐, (2) 다리 얽힘=시연·노기, 비교군=실전·기로 **조건이 섞임**이다.
  ViCoS는 **같은 선수·같은 카메라·같은 스파링 안에서** 50-50(다리 얽힘)과 다른 포지션(비교군)을 함께 제공하므로, 활동 유형·복장을 고정한 비교가 가능하다.
- 프로젝트 상태: 예전 단계에서 일부 이미지만 범위 요청으로 받아 둠(5050_guard 등 소수, `docs/ground_screening_v1.md`). 전체 다운로드는 안 함.
- 제안(정답 작업 소량): 6개 시퀀스를 독립 그룹으로 보고, 시퀀스마다 50-50 5장 + 다른 바닥 포지션 5장을 **포지션 라벨만 보고 균등 추출**(우리 모델 출력은 보지 않음) → 60장 추가 주석(약 3~4시간).
  기존 25그룹과는 별도 표로 보고하고(라이선스가 다름), 주 분석의 '다리 얽힘 대 비교군'을 이 통제된 소집합에서 확인한다.
- 주의: 비상업 학술 이용은 가능하나, 논문 그림에 넣으면 그 그림은 CC BY-NC-SA 조건을 따라야 한다(출판사 조건과 충돌 여부 확인).

### B. 신뢰도 분석(RQ4)을 '보정된 존재·가시성 확률'로 강화 — 추가 주석 없음
- ProbPose(Purkrabek & Matas, CVPR 2025)는 관절마다 **보정된 존재 확률, 이미지 밖 확률, 가시성**을 따로 예측하고, 이미지 밖 관절까지 다루는 Ex-OKS 지표를 제안했다.
  우리가 돌린 PMPose-S·BMPv2가 이 계열이며, 실행 시 `keypoints_probs`(존재)·`keypoints_visible`(가시성)을 이미 저장해 두었다.
- 제안: 일반 점수 대신 이 확률이 (a) 우리 정답의 L2(상대 가림)/L3(판단 불가) 관절을, (b) 소유권 오류를 얼마나 잘 가려내는지 AUROC·보정 곡선으로 비교.
  "모델이 스스로 '안 보인다/모르겠다'를 말할 수 있는가"는 운동학 분석에서 자동 제외 규칙을 만들 근거가 된다. 코드 추가만 필요(반나절).

### C. 2D 무릎각 분석(RQ5)의 위치를 기존 검증 연구에 연결 — 해석 강화
- 2D 마커리스 보행 검증(PLoS ONE 2023)에서 **카메라 반대쪽(가려진) 무릎·고관절 각도의 오차 한계가 보이는 쪽의 약 2배**였고, 발목은 실용 수준에 못 미쳤다.
  가려진 관절은 사람이 찍은 정답에도 추정이 섞인다고 지적했다.
- 우리 RQ5는 이를 **상대 선수에 의한 가림**과 **관절 소유권 혼입**으로 확장한다. 자기 가림만 다룬 기존 연구와의 차이가 기여점이 된다.
- 카메라 각도에 따라 같은 자세의 무릎각이 크게 달라진다는 보고도 있어(스쿼트 연구, 서지 확인 필요), 투영각 한계를 명시하는 근거로 쓴다.

### D. 주석 일치도 자체가 기여 — 가려진 관절의 사람 간 일치 연구는 드묾
- 가려진 키포인트·가시성 표시의 주석자 간 일치를 직접 측정한 공개 연구는 찾기 어려웠다. 가려진 관절의 사람 정답은 신뢰도가 낮다는 지적, 가시성 표시 기준이 주석자마다 다르다는 지적은 있다.
- 우리 2차 주석(4그룹 40장)의 가림 수준 κ·좌표 일치도를 **결과로 보고**하면, "사람도 L2 관절에서는 이 정도 불확실하다"는 상한선이 되어 모델 오류 해석이 단단해진다.

## 2. 관련 연구 보강 (원고 2장에 추가 후보)

| 분야 | 문헌 | 우리와의 관계 |
| --- | --- | --- |
| 주짓수 영상 | Hudovernik & Skočaj, MMSports'22 (ViCoS) | 포지션 인식·채점이 목적. 겹침에서 오류 집중 보고. 관절 소유권·가림 수준 평가는 없음 |
| 격투기 다인 포즈 | Feiz 외, *Multi-person Physics-based Pose Estimation for Combat Sports*, arXiv 2504.08175 (2025) | 복싱, 다시점+물리 기반 궤적 최적화로 가림·근접 상호작용 처리. 우리는 단일 카메라·바닥 다리 얽힘 |
| 유도 | *Annotation Techniques for Judo Combat Phase Classification*, arXiv 2412.07155 | 굳히기(바닥)에서 검출이 가림에 약했고 미세조정으로 개선. 바닥 그래플링의 가림 문제 근거 |
| MMA 데이터 | MMA Fighter Pose Estimation Dataset (Mendeley) | 타격 입식만, 라벨이 YOLO11x-pose 자동 생성 → 자동 라벨을 정답처럼 쓰는 위험의 사례 |
| 운동 포즈 벤치마크 | AthletePose3D (CVPRW 2025) | 운동 동작 3D, 도메인 미세조정으로 MPJPE 214→65mm. 우리 정답이 향후 미세조정 자료가 될 수 있다는 근거 |
| 확률적 포즈 | ProbPose (CVPR 2025), BMPv2 (arXiv 2601.15200) | 존재·가시성 확률, 겹침 특화. 평가 모델로 이미 포함 |
| 영상(시간) 포즈 | TAR-ViTPose (CVPR 2026, 관절별 시간 집계), DCPose (CVPR 2021), OTPose (2022) | 이웃 프레임 정보로 가림 보완. 우리 평가는 단일 프레임 → 시간 모델은 후속 과제 |
| 밀착 상호작용 3D | Hi4D, CHI3D, Harmony4D, AvatarPose | 다시점·3D 정답. 2D 소유권 평가와 바닥 다리 얽힘은 거의 없음 |
| 마커리스 검증 | PLoS ONE 2023 (2D 정면·시상면 마커리스) | 가려진 쪽 관절각 오차 약 2배 |
| 가림 측정 | *When Pose Estimation Fails: Measuring Occlusion for Reliable Multimodal Interaction* (ACM 2025) [확인 필요] | 가림 정도를 측정해 신뢰도 판단 — 우리 L0–L3 설계와 비교 대상 |

## 3. 이번 논문 범위 밖이지만 후속 연구로 쓸 방향

- **도메인 미세조정**: 이번 정답(평가용)과 별도로 학습용 정답을 만들면, AthletePose3D처럼 큰 개선 가능성 — 단, 평가 그룹과 분리 필수.
- **시간 모델**: 키프레임 앞뒤 영상을 함께 쓰는 TAR-ViTPose류 비교(현재 패킷은 원본 영상 경로를 갖고 있어 확장 가능).
- **다시점 촬영**: 직접 촬영 시 카메라 2대면 3D·가림 정답 품질이 크게 오른다(복싱 연구 방식).

## 4. 제안 순서

1. (바로, 사람 작업 없음) **B: 존재·가시성 확률 분석 코드 추가** + 원고 관련 연구·한계 보강(v82 원고).
2. (결정 필요) **A: ViCoS 통제 소집합** — 비상업 라이선스 수용 여부, 60장 추가 주석 가능 여부.
3. 주석 완료 후 D(일치도)를 결과로 보고.

## Sources

- [ViCoS Brazilian Jiu-Jitsu Positions Dataset](https://www.vicos.si/resources/jiujitsu/)
- [Hudovernik & Skočaj, Video-Based Detection of Combat Positions and Automatic Scoring in Jiu-jitsu (academia.edu 사본)](https://www.academia.edu/88847481/Video_Based_Detection_of_Combat_Positions_and_Automatic_Scoring_in_Jiu_jitsu)
- [Multi-person Physics-based Pose Estimation for Combat Sports (arXiv 2504.08175)](https://arxiv.org/pdf/2504.08175)
- [Annotation Techniques for Judo Combat Phase Classification (arXiv 2412.07155)](https://arxiv.org/html/2412.07155)
- [MMA Fighter Pose Estimation Dataset (Mendeley Data)](https://data.mendeley.com/datasets/c456bnk8bm/2)
- [AthletePose3D (CVPRW 2025)](https://mlanthology.org/cvprw/2025/yeung2025cvprw-athletepose3d/)
- [ProbPose (CVPR 2025)](https://openaccess.thecvf.com/content/CVPR2025/html/Purkrabek_ProbPose_A_Probabilistic_Approach_to_2D_Human_Pose_Estimation_CVPR_2025_paper.html)
- [BBoxMaskPose v2 (arXiv 2601.15200)](https://arxiv.org/html/2601.15200)
- [TAR-ViTPose (CVPR 2026 poster)](https://cvpr.thecvf.com/virtual/2026/poster/36309)
- [OTPose (arXiv 2207.09725)](https://arxiv.org/pdf/2207.09725)
- [Examination of 2D frontal and sagittal markerless motion capture (PLoS ONE 2023)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10635560/)
- [AvatarPose (arXiv 2408.02110)](https://arxiv.org/pdf/2408.02110)
- [When Pose Estimation Fails: Measuring Occlusion for Reliable Multimodal Interaction (ACM)](https://dl.acm.org/doi/10.1145/3747327.3763043)
- [Semantic keypoint-based pose estimation (arXiv 2204.05864)](https://arxiv.org/pdf/2204.05864)
- [WheelPose (arXiv 2404.17063)](https://arxiv.org/pdf/2404.17063)
