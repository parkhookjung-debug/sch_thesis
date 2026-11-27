# v96 다음 단계 정리 — 후속 결과(v90–v95) × 최신 문헌 (2026-10-11)

웹 검색과 공개 초록 기준이다. 전문을 읽지 못한 문헌이 많아 투고 전 원문 확인이 필요하다.
이전 조사: `docs/literature_update_v82.md`, `docs/literature_update_v91.md`.

## 지금까지 후속 결과 요약
| 단계 | 결과 | 문서 |
| --- | --- | --- |
| v90 사람·다리 단위 추적 | 상대 혼입 208 → 104, 정확도 향상은 불확실 | track_link_v90.md |
| v92 한 장면 경고 | 실패(AUROC 0.56 < 점수 0.58): 한 장면만으로는 "누가 A인가"를 알 수 없음 | warn_model_v92.md |
| v93 영상 경고(2–6초마다 다시 지정) | AUROC 0.84, 상위 20% 제외 시 상대 관절 19.4% → 8.8% | vidwarn_v93.md |
| v94 긴 추적(한 번 지정) | AUROC 0.77, 지정 후 10초 넘으면 성능 저하 | longtrack_v94.md |
| v95 점수 + 영상 경고 결합 | 틀림 전체 AUROC 0.81, 30% 제외 시 정확도 0.80·상대 관절 11–12% | combo_v95.md |

남은 약점은 네 가지다. ① 모두 같은 자료로 만든 개발용 결과다. ② 긴 추적에서 시간이 지나면 성능이 떨어진다. ③ 한 사람 안에 다리가 섞인 경우는 여전히 못 잡는다(검출 약 37%). ④ 상대에게 가려진 다리는 위치 자체가 틀린다.

## 문헌이 가리키는 방향 (최신순)
| 문헌 | 핵심 | 우리에게 주는 것 |
| --- | --- | --- |
| IMPose (arXiv 2606.04480, 2026.6) | 관절 단위 추적과 사람 단위 추적의 2단 구조. 한 번 고친 점이 영상 전체로 전파된다. 3DPW에서 1,050프레임당 27번 클릭 | 우리 사람·다리 2단 추적과 같은 구조다. "몇 번 다시 지정하면 얼마나 정확한가"를 지표로 삼을 근거가 된다 |
| TAPNext++ (arXiv 2604.10582, 2026.4) | 점 추적의 장기 이탈·재등장 문제를 개선 | 긴 추적에서 생기는 성능 저하(②)의 해결 후보 |
| SocialMirror (arXiv 2604.13581, 2026.4) | 단안 영상, 밀착한 두 사람의 3D 복원. 가려진 부위를 시간·접촉 제약으로 보정 | 가려진 다리의 위치(④) 장기 과제. 그래플링은 아님 |
| SoccerTrack 2025 우승(GTATrack, arXiv 2602.00484) | 유니폼이 같으면 외형 재식별이 어렵다 | 도복·노기가 비슷한 주짓수도 같다. 위치·관절 중심 연결이 맞는 방향이라는 근거 |
| CoTracker3 (arXiv 2410.11831) | 많은 점을 함께 추적해 가려진 점의 위치를 추론. 실제 영상 의사 라벨로 학습 | 우리가 직접 만든 다리 연속성 규칙을 대체할 후보(③·④) |
| Close-interaction 3D (Huang 외 2025; CloseInt, CVPR 2024) | 상대의 자세를 조건으로 가려진 관절을 추론하는 반응 사전지식 | 상대 가림 L2 위치 오류의 원리적 해법 후보 |
| PoseTrack21 지표(keypoint HOTA, 관절별 ID 전환) | 영상 포즈 추적을 관절 단위 연결 정확도로 평가 | 우리 소유권 지표의 영상 버전과 비교할 기준 |
| 선택적 예측·거부(Chow 1970, SelectiveNet 2019, 2026 영상 QA 거부) | 확신이 낮으면 답하지 않는 규칙과 위험–커버리지 | 포즈에 적용한 2025–26 연구를 찾지 못함 → 빈자리 |

찾지 못한 것(빈자리)은 세 가지다. 밀착한 두 사람의 관절 단위 신원 전환을 따로 재는 2026 벤치마크, 포즈 추정에 선택적 예측·보장(예: 컨포멀 위험 제어)을 적용한 2025–26 연구, 주짓수·유도·레슬링 선수 재식별 연구다.

## 추천 방향 (순서대로)

### 1. 독립 확인 — 가장 먼저 (사람 작업 1–1.5시간)
- v93–v95 규칙을 지금 그대로 고정하고, 아직 표시하지 않은 91장으로 다시 잰다.
- 이게 있어야 후속 결과를 "개발용"이 아니라 결과로 쓸 수 있다.

### 2. "다시 지정 횟수 대 소유권 정확도" 곡선 — 실용적 핵심 지표 (추가 표시 없음)
- v94에서 지정 후 10초 안에는 2–6초마다 다시 지정한 것과 거의 같았다.
- 다시 지정 간격을 5·10·20·40초와 "추적 비용이 튀면 요청"으로 바꿔 가며 정확도와 상대 관절 비율을 잰다.
- IMPose처럼 "분당 클릭 수 대비 정확도"로 보고하면 실제 도구 설계 지침이 된다.

### 3. 점 추적기로 다리 연속성 교체 (계산 수 시간, 추가 표시 없음)
- 직접 만든 다리 자리 규칙 대신 CoTracker3(또는 TAPNext++)로 무릎·발목 점을 프레임 사이에 추적해 소유권을 정한다.
- 목표는 섞인 다리(③)와 긴 추적 저하(②)다. 설치·GPU 사용 가능 여부를 먼저 확인해야 한다(현재 ONNX는 CPU 전용).

### 4. 선택적 예측으로 정식화 (코드만)
- v95의 제외 규칙을 "보류율 대비 위험" 곡선과 컨포멀 위험 제어로 정리한다.
- 예: "보류율 25%에서 남은 관절의 상대 관절 비율 ≤ 10%를 90% 확률로 보장".
- 포즈 분야에서 찾지 못한 빈자리라 방법론 기여가 된다. 그룹 단위 보정 집합이 필요하다.

### 5. 장기: 가려진 다리의 위치
- 상대 자세 조건부 추론(CloseInt류)이나 단안 3D 상호작용 복원(SocialMirror류)을 쓴다.
- 데이터와 계산이 많이 들고, 그래플링 바닥 자세에서는 검증된 적이 없다.

## 두 번째 논문 구상
- **제목 후보**: "단일 카메라 그래플링에서 관절 소유권의 시간적 검증: 경고, 보류, 최소한의 재지정"
- **구성**: 한 장면 단서로는 불가능함(v92) → 시간 단서로 가능(v93–94) → 점수와 결합한 보류 규칙(v95) → 재지정 횟수–정확도 곡선(방향 2) → 독립 확인(방향 1)

## Sources
- [IMPose (arXiv 2606.04480)](https://arxiv.org/abs/2606.04480)
- [TAPNext++ (arXiv 2604.10582)](https://arxiv.org/pdf/2604.10582)
- [CoTracker3 (arXiv 2410.11831)](https://arxiv.org/html/2410.11831v1)
- [SocialMirror (arXiv 2604.13581)](https://arxiv.org/html/2604.13581v1)
- [Reconstructing Close Human Interaction with Appearance and Proxemics Reasoning (arXiv 2507.02565)](https://arxiv.org/pdf/2507.02565)
- [Capturing Closely Interacted Two-Person Motions with Reaction Priors (CVPR 2024)](https://cvpr.thecvf.com/virtual/2024/poster/29317)
- [GTATrack, SoccerTrack 2025 (arXiv 2602.00484)](https://arxiv.org/pdf/2602.00484)
- [Towards AI enabled automated tracking of multiple boxers (arXiv 2311.11471)](https://arxiv.org/pdf/2311.11471)
- [Self-supervised Keypoint Correspondences for Multi-Person Pose Tracking (arXiv 2004.12652)](https://arxiv.org/pdf/2004.12652)
- [Explicit Abstention Knobs for Video QA (arXiv 2601.00138)](https://arxiv.org/pdf/2601.00138)
- [POOF: Efficient Goalie Pose Annotation using Optical Flow (2021)](https://scitepress.org/PublishedPapers/2021/106570)
