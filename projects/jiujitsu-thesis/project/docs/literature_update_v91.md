# v91 문헌 조사 — 2025–2026 최신순, 논문 방향 (2026-10-10)

v82 조사(`docs/literature_update_v82.md`) 이후의 최신 문헌을 다시 찾았다. 웹 검색과 공개 초록 기준이며, 일부는 전문을 열지 못했다(표시함).
투고 전 원문 확인 필요. 검색어: 밀착 상호작용 2D 포즈, 주짓수·그래플링·유도·MMA, 포즈 추적·신원 뒤바뀜, 키포인트 소유권 평가, 가림 표시,
확률적 포즈, 시간 모델, 마커리스 검증, 단일 카메라 부상 분석.

## 1. 결론: 우리 논문이 서 있는 자리

1. **빈자리는 여전히 비어 있다.** 2025–2026년에도 주짓수·그래플링·유도 바닥 기술에서 2D 포즈를 사람 정답으로 평가한 논문을 찾지 못했다.
   주짓수 관련은 2022년 ViCoS(포지션 인식·채점)가 마지막 동료심사 논문이고, 이후는 GitHub·블로그 수준이다.
   MMA 공개 자료(2026년 3월 v2)는 서서 하는 장면만, 그것도 모델이 만든 라벨이다.
2. **"상대 관절을 가져오는 오류"를 따로 재는 평가는 없다.** 표준 지표(OKS 기반 AP)는 다른 사람에게 붙은 관절을 거리로만 간접 반영한다.
   겹침 정도는 CrowdIndex(박스 안 타인 관절 수)로 나눌 뿐이다. 2025년 ACM 논문의 "Occlusion Index"도 가시성 라벨에 의존하고,
   OCHuman은 박스가 가장 많이 겹치는 한 쌍만 표시한다고 지적한다. → 우리 **L2(상대 가림) 표시 + 소유권 판정**은 드문 설계다.
3. **최신 방법 연구가 우리 진단과 같은 방향을 가리킨다.** SAM2 기반 추적(SAM2MOT, 2025)은 사람이 겹칠 때 가려진 사람을 가리는 사람에 묶는 신원 오류를 보고했고,
   포즈 유도 분할(SAM-pose2seg, 2026), 확률적 포즈(ProbPose CVPR 2025 → PMPose/BMPv2 2026), 시간 집계(TAR-ViTPose, CVPR 2026)가 나왔다.
   우리 결과(겹침 특화 모델도 혼입을 못 줄임, 시간 추적으로 혼입 절반 감소)는 이 흐름에 **평가 근거**를 준다.
4. **임상 동기는 더 강해졌다.** Piekarski 등(Sports Health, 2026)은 힐훅 노출 시 무릎 부상 위험 12배(95% CI 1.5–96.1, 넓음)를 보고했다.
   마커리스 검증 리뷰(2025)는 무릎 굴곡은 대체로 타당하다고 보지만 **가림, 특히 두 선수 가림은 거의 다루지 않았다.**

## 2. 최신 문헌 (최신순)

| 시기 | 문헌 | 핵심 | 우리와의 관계 |
| --- | --- | --- | --- |
| 2026-08 | Chan, *Detecting Pose Estimation Failures via Keypoint Self-Consistency*, arXiv 2608.03516 | 키포인트 사이 기하 일관성(거리·재투영 등) 특징 + 로지스틱 회귀로 실패 검출, 신뢰도 기반보다 우수(물체 자세, LINEMOD-Occluded) | 우리 "혼입 경고" 후속 아이디어의 직접 선례. 사람·소유권에 적용한 예는 없음 |
| 2026-08 | *Validity of a CV Framework for Detection, Tracking, Scoring of Fighters in Combat Sports*, ISICVA 2025 (Springer) | YOLOv8+DeepSORT+MediaPipe, 단일 카메라 격투기 | 그래플링·관절 정확도 평가는 아님 [전문 미확인] |
| 2026-06 | Ge 외, **IMPose**, arXiv 2606.04480 | 한 프레임 수정이 영상 전체로 전파되는 다인 포즈 주석 도구(관절·인스턴스 2단 추적), PoseTrack21 확장 | 주석을 늘릴 때 쓸 수 있는 방법. 단 모델 보조 주석은 정답 편향 위험 → 평가용엔 별도 표기 필요 |
| 2026-03 | Fang 외, **TAR-ViTPose**, CVPR 2026 | ViT 포즈에 이웃 프레임 관절별 집계(플러그인) | 우리 후속(시간 정보로 가린 관절 위치 보완)의 비교 대상 |
| 2026-03 | *Scalable Injury-Risk Screening in Baseball Pitching From Broadcast Video*, arXiv 2603.04864 | 단일 중계 영상 3D 포즈로 부상 선별, 자기 가림·흔들림 정제 | "단일 카메라로 부상 지표"의 최신 사례. 두 선수 가림은 없음 |
| 2026-03 | MMA Fighter Pose Estimation Dataset v2 (Mendeley) | UFC 서서 하는 장면 5,100장, 라벨은 YOLO11x-pose 자동 생성, 바닥·클린치 제외 | 그래플링 자료 공백과 "자동 라벨=정답" 위험의 예 |
| 2026-01 | Purkrabek 외, **PMPose / BBoxMaskPose v2** | 마스크 조건 + 존재·가시성 확률 | 이미 평가 모델에 포함(우리: 혼입이 RTMW보다 많음, 존재 확률 AUROC 0.555) [PMPose 서지는 2차 요약으로만 확인] |
| 2026-01 | Kolomiiets 외, **SAM-pose2seg** (CVWW 2026) | 관절로 유도한 사람 분할, 껴안은 장면에서 마스크 새는 문제 완화 | BMPv2 내부 구성요소. 다리 소유권 분리의 후보 도구 |
| 2026-01 | Piekarski 외, *Knee Injury in Competitive BJJ*, Sports Health | 힐훅 노출 시 무릎 부상률 26.5 대 2.2/1,000경기, RR 12.0 (1.5–96.1) | 서론 동기 갱신(이미 [2]로 인용) |
| 2025-12 | Song, CMU 석사논문 (Harmony4D 확장) | 다시점 상호작용 4D 재구성 | Harmony4D 후속; 2D 키포인트 미세조정 논문은 찾지 못함 |
| 2025-07 | Huang 외, *Reconstructing Close Human Interaction with Appearance and Proxemics Reasoning*, CVPR 2025 | 실제 영상 두 사람 밀착 3D 재구성; "기존 포즈는 사람 간 가림·모호성으로 실패" | 3D 쪽에서 같은 문제 인식. 2D 소유권 평가는 없음 |
| 2025 | **SAM2MOT**, arXiv 2504.04519 | 분할 기반 다중 객체 추적, 객체 간 상호작용 모듈로 겹침 시 신원 혼동 감소 | 우리 v90 추적 실험의 상위 방법. 다리 단위로 내려간 예는 없음 |
| 2025 | Feiz 외, *Multi-person Physics-based Pose Estimation for Combat Sports*, CVPR 2025 | 복싱, 다시점 + 물리 기반 궤적 최적화 | 다시점이 필요. 단일 카메라 바닥 그래플링은 아님 |
| 2025 | Yoma 외, 마커리스 하지 운동학 체계적 리뷰, J Sports Sci | 53편; 무릎 굴곡·고관절 내전은 타당·신뢰, 무릎 외반은 불확실 | 가림 분석이 빠져 있음 → 우리 RQ5의 위치 |
| 2025 | *Concurrent validity of markerless MoCap in dual-athlete team sports movements*, J Sports Sci | 두 선수 동작에서 무릎 굴곡 RMSD 약 5.5–7.8° | 두 사람 장면 검증의 가장 가까운 예(밀착 그래플링은 아님) [전문 미확인] |
| 2025 | *When Pose Estimation Fails: Measuring Occlusion for Reliable Multimodal Interaction*, ACM | 자기·대인·환경·경계 가림을 포함한 Occlusion Index | 우리 L0–L3와 비교 대상; 대인 가림 라벨 부족을 지적 [전문 미확인] |
| 2025 | BJJ 부상 횡단 연구 881명, BMJ Open SEM | 전 세계 수련자 부상 실태 | 서론 보강 후보 |
| 2025 | *Benchmarking 3D HPE under Occlusions*, arXiv 2504.10350 | 프레임당 관절의 약 34% 가림, 고관절이 가장 자주 가림 | 우리 L3 35%·고관절 κ 최저와 같은 경향 |
| 2025 | WACV 2026 *Visibility-guided Self-Supervised Occlusion-Resilient HPE* | 가시성 기반 자기지도 | 도메인 적응 후속 후보 [전문 미확인] |

## 3. 논문이 나아갈 방향 (추천 순)

### ① 이번 논문: "소유권을 따로 재는 평가"를 핵심 기여로 세운다 (추가 주석 없음)
- 문헌상 OKS/AP는 소유권 오류를 직접 벌하지 않는다. **같은 예측을 표준 지표(OKS 기반)로도 채점해 우리 지표와 나란히 보이는 분석**을 추가하면,
  "표준 지표로는 좋아 보여도 상대 관절이 21% 섞여 있다"를 직접 보여 줄 수 있다. 코드 작업만 필요(반나절).
- 제목·초록에서 "평가 규약(가림 L0–L3 × 소유권 판정)"을 기여로 명시하고, L2 표시가 드문 설계라는 점을 관련 연구에 넣는다(ACM Occlusion Index, OCHuman 한계, CrowdIndex).
- 투고처 후보: 국제 워크숍 **ACM MMSports**(주짓수 ViCoS 논문이 실린 곳), **CVPR CVsports**; 국내는 정보과학회 KCC/KSC, 한국멀티미디어학회.

### ② 후속 연구 1: 시간 정보로 소유권을 바로잡기 (v90 이어서)
- 우리 v90(개발용): 다리 단위 재배정으로 혼입 208 → 104, 정확도 이득은 불확실.
- 최신 도구를 붙일 지점: SAM2MOT식 겹침 인식 추적으로 사람 단위 신원을 지키고, SAM-pose2seg로 다리 영역을 분리,
  TAR-ViTPose식 시간 집계로 가려진 다리의 **위치**를 보완(우리 실험에서 남은 병목).
- 평가는 반드시 방법 설계에 쓰지 않은 프레임으로(새로 표시하거나, 그룹 단위로 개발/시험 분할).

### ③ 후속 연구 2: "이 관절은 상대 것일 수 있다" 경고기
- 2026 self-consistency 실패 검출(물체 자세)과 같은 발상을 사람 두 명에 적용: 두 사람 박스 겹침, 다리 사슬 길이 일관성, 앞뒤 프레임 변화로
  상대 혼입을 예측. 우리 174장 판정 결과가 바로 학습·평가 정답이 된다(그룹 단위 교차 검증 필수).
- 쓰임: 무릎각 분석에서 믿을 수 없는 구간 자동 제외. 신뢰도 점수로는 안 된다는 우리 결과(≥0.8 중 21% 혼입)가 동기.

### ④ 장기: 실전 자료와 임상 연결
- 실전 다리 얽힘 자료 확보(ViCoS 50-50 추가 프레임, 또는 직접 촬영 시 카메라 2대로 3D 기준 확보 — 복싱 CVPR 2025 방식).
- 힐훅 관련 무릎 회전은 2D 투영각으로 잴 수 없다. 임상 질문으로 가려면 다시점 3D가 필요하다는 점을 한계·후속에 명시.

## 4. 원고에 바로 반영할 것
- 2장 관련 연구: SAM2MOT, SAM-pose2seg/PMPose, TAR-ViTPose, Reconstructing Close Human Interaction(CVPR 2025), Occlusion Index(ACM 2025), 마커리스 리뷰(Yoma 2025), 두 선수 검증(2025), 야구 중계 부상 선별(2026).
- 서론: Piekarski 2026 수치(이미 인용) + BJJ 부상 횡단 연구(2025).
- 5장/6장: 표준 OKS 지표와의 비교(①) — 결과가 나오면 추가.

## Sources
- [Detecting Pose Estimation Failures via Keypoint Self-Consistency (arXiv 2608.03516)](https://arxiv.org/pdf/2608.03516)
- [Validity of a CV Framework for Fighters in Combat Sports (Springer)](https://link.springer.com/chapter/10.1007/978-3-032-28206-4_16)
- [IMPose (arXiv 2606.04480)](https://arxiv.org/abs/2606.04480)
- [TAR-ViTPose (CVPR 2026)](https://openaccess.thecvf.com/content/CVPR2026/html/Fang_Beyond_Static_Frames_Temporal_Aggregate-and-Restore_Vision_Transformer_for_Human_Pose_CVPR_2026_paper.html) · [arXiv 2603.05929](https://arxiv.org/pdf/2603.05929)
- [Scalable Injury-Risk Screening in Baseball Pitching From Broadcast Video (arXiv 2603.04864)](https://arxiv.org/pdf/2603.04864)
- [MMA Fighter Pose Estimation Dataset (Mendeley)](https://data.mendeley.com/datasets/c456bnk8bm/2)
- [PMPose summary (Emergent Mind, 2차 자료)](https://www.emergentmind.com/topics/pmpose) · [ProbPose (CVPR 2025)](https://openaccess.thecvf.com/content/CVPR2025/html/Purkrabek_ProbPose_A_Probabilistic_Approach_to_2D_Human_Pose_Estimation_CVPR_2025_paper.html)
- [SAM-pose2seg](https://www.alphaxiv.org/abs/2601.08982)
- [Knee Injury in Competitive BJJ Athletes (Sports Health 2026, PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12815628/)
- [Injury prevalence among BJJ practitioners, 881 participants (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11907054/)
- [Harmony4D (arXiv 2410.20294)](https://arxiv.org/abs/2410.20294) · [Song, CMU MSR thesis 2025](https://publications.ri.cmu.edu/storage/publications/2025/12/Jyun_Ting_MSR_Thesis-Dec1.pdf)
- [Reconstructing Close Human Interaction with Appearance and Proxemics Reasoning (CVPR 2025)](https://openaccess.thecvf.com/content/CVPR2025/papers/Huang_Reconstructing_Close_Human_Interaction_with_Appearance_and_Proxemics_Reasoning_CVPR_2025_paper.pdf)
- [SAM2MOT (arXiv 2504.04519)](https://arxiv.org/html/2504.04519v5)
- [Multi-person Physics-based Pose Estimation for Combat Sports (CVPR 2025)](https://arxiv.org/pdf/2504.08175)
- [Yoma et al., markerless lower-extremity review (J Sports Sci 2025)](https://www.tandfonline.com/doi/full/10.1080/02640414.2025.2518359)
- [Markerless MoCap in dual-athlete team sports movements (J Sports Sci 2025)](https://www.tandfonline.com/doi/full/10.1080/02640414.2025.2497678)
- [When Pose Estimation Fails: Measuring Occlusion (ACM)](https://dl.acm.org/doi/10.1145/3747327.3763043)
- [Benchmarking 3D HPE under Occlusions (arXiv 2504.10350)](https://arxiv.org/html/2504.10350v2)
- [Visibility guided Self-Supervised Occlusion-Resilient HPE (WACV 2026)](https://openaccess.thecvf.com/content/WACV2026/papers/Dutta_Visibility_guided_Self-Supervised_Occlusion-Resilient_Human_Pose_Estimation_WACV_2026_paper.pdf)
- [ViCoS BJJ Positions Dataset](https://www.vicos.si/resources/jiujitsu/) · [Hudovernik & Skočaj, MMSports'22 (ACM)](https://dl.acm.org/doi/10.1145/3552437.3555707)
- [Annotation Techniques for Judo Combat Phase Classification (arXiv 2412.07155)](https://arxiv.org/pdf/2412.07155)
