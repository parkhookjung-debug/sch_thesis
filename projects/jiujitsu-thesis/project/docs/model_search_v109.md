# 모델 탐색 v109 — 2D 기준, 우리 연구(밀착 두 사람·소유권)와 가장 가까운 평가 찾기 (2026-10-24)

- **기준**: 2D 하체 관절을 선수별로 맞히는가(밀착·겹침)다. 우리 문제와 가장 가까운 공개 벤치마크는 OCHuman / OCHuman-Pose(심하게 겹친 사람들)다.
- **아직 내려받거나 실행한 것은 없다.**

## 1. 겹친 사람 2D 포즈의 최신 순위 (BBoxMaskPose v2 논문 표 3, AP, RTMDet-l 박스)

| 방법 | OCHuman 시험 | OCHuman-Pose 시험 | COCO val | 우리 평가에서 |
| --- | ---: | ---: | ---: | --- |
| BMPv2+ 2×(반복, 마스크) | **55.8** | **86.8** | 78.1 | BMPv2 0.519(7개 중 4위) |
| BMPv2 2× | 51.5 | 83.4 | 78.8 | 위와 같음 |
| PMPose-B(한 번 추론 최고) | 48.2 | 80.0 | 76.9 | PMPose-S 0.560 / L 0.611 / H 0.617 |
| BUCTD(검출기 없음) | 47.4 | — | 74.8 | 안 함 |
| MaskPose-B | 46.6 | 78.0 | 76.8 | 안 함 |
| ViTPose*-B(CrowdPose 포함 학습) | 44.1 | 76.1 | 77.3 | 안 함(ViTPose-B 0.562, ViTPose++-H 0.651) |
| ViTPose-B | 37.5 | 67.8 | 76.4 | 0.562 |
| Sapiens 0.3B | 41.3 | 70.5 | 66.1 | 안 함 |

- **요점 1: 겹침 벤치마크 1위는 BMPv2 계열이다.** 우리는 이미 BMPv2를 평가했고, 우리 자료에서는 소유권 오류 때문에 4위였다. "표준 벤치마크 1위가 밀착 하체 소유권에서는 1위가 아니다"는 논문 6.9절의 주장과 맞는다.
- **요점 2: CrowdPose를 함께 학습한 ViTPose*가 OCHuman에서 크게 오른다(B: 37.5 → 44.1).** 그래서 ViTPose-H*(CrowdPose판)는 시험해 볼 가치가 있다. 다만 공식 링크가 OneDrive뿐이어서, 사용자가 직접 받아야 한다.
- **요점 3: 큰 기반 모델(Sapiens)이 겹침에 강하지는 않았다(0.3B, 41.3).** Sapiens2는 정답 박스·단일 인물 시험 수치만 있다.

## 2. SAM 계열에 대해

- **SAM, SAM 2, SAM 3**: 분할(마스크) 모델이고 포즈 모델이 아니다. 우리 연구에서는 마스크 추적(v102–v106)에 썼고, 사전 기준을 통과하지 못했다.
- **SAM 3D Body**(CVPR 2026, 승인 필요): 사람 한 명의 3D 메시를 복원하는 모델이다. 2D 관절은 투영해서 얻는다.
  - 공개된 2D 수치는 COCO·LSPET의 단일 인물 PCK이며, 다인·겹침 평가는 찾지 못했다.
  - 2D 소유권 문제에 가장 좋은 모델이라는 근거는 없다.
  - 3D·관절각 쪽 향후 연구 후보로는 의미가 있다.
- **밀착 상호작용 3D 연구(CVPR 2025 등)**: ViTPose++ 같은 최신 2D 검출기도 밀착 장면에서 사람을 구분하지 못한다고 명시한다. 우리 결과와 같은 방향이다.

## 3. 추천 다음 단계 (2D, 우리 결과와 비교 가능한 것)

1. **ViTPose-H*(CrowdPose판)**: 사용자가 OneDrive에서 받아 `data\derived\two_athlete\models\v108`에 넣으면 같은 규칙으로 돌린다.
2. **BMPv2+ 설정 확인**: 우리가 돌린 BMPv2가 논문의 "+"(최고) 설정인지 확인한다. 아니면 같은 공개 가중치로 "+" 설정을 사후 비교한다.
3. **BUCTD(검출기 없는 겹침 특화)**: 박스 연결 없이 사람을 나누는 방식이라 "연결 문제" 질문에 직접 답할 수 있다. 코드·가중치 공개 여부를 확인해야 한다.
4. SAM 3D Body는 승인이 나면 3D 쪽 후속으로만 둔다.

## 출처
- BBoxMaskPose v2 / OCHuman-Pose: https://arxiv.org/html/2601.15200 , https://huggingface.co/datasets/vrg-prague/OCHuman-Pose
- SAM 3D Body: https://arxiv.org/abs/2602.15989 , https://openaccess.thecvf.com/content/CVPR2026/supplemental/Yang_SAM_3D_Body_CVPR_2026_supplemental.pdf
- 밀착 상호작용 복원(CVPR 2025): https://openaccess.thecvf.com/content/CVPR2025/papers/Huang_Reconstructing_Close_Human_Interaction_with_Appearance_and_Proxemics_Reasoning_CVPR_2025_paper.pdf
- Sapiens: https://arxiv.org/html/2408.12569v3 · ViTPose: https://github.com/ViTAE-Transformer/ViTPose
- 주짓수 추적(MMSports'22): https://dl.acm.org/doi/10.1145/3552437.3555707
