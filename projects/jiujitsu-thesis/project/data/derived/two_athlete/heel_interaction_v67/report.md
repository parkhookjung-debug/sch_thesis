# 상체-하체 상호작용 보조 신호 v67

원래 단일 카메라 하체 관절기 연구의 동작 인식 단계다. 실제 관절 소유자 추적, 회전 토크, 부상 확률 또는 예방 효과의 검증이 아니다.
기존 포즈 재사용, 전체 566창 중 두 인물/몸통 관계 가용 278, 기존 로짓 그대로 유지 288.

## 방법

- 전신 몸통 기준으로 두 후보의 손목-발목/팔꿈치-발목/손목-무릎/무릎-무릎/발목-발목 상대 거리와 2D 굴곡 형태를 요약한다.
- 후보 순서 교환에 불변인 관계 요약을 쓰지만 선수 ID와 좌우 소유자를 해결한 것은 아니다. 실제 관절 각속도 대신 세 anchor의 집합 요약 변화만 사용한다.
- 기존 VideoMAE 전체/접촉 후보 인코더와 분류기를 고정하고 0 초기화된 204파라미터 보정기만 학습한다. 원래 모델의 logits margin 변화는 +/-0.5 이내다.
- 포즈가 불충분한 창은 기존 logits와 예측을 정확히 유지한다. 기존 margin 절댓값이 0.5를 넘는 창의 분류도 유지한다. 잘못된 기존 판단 역시 유지될 수 있다.
- quality_only 대조는 같은 용량, observation masks, 관측 비율을 사용하되 공간 거리와 굴곡 형태 값은 0이다. 가용성 패턴 자체가 신호일 수 있어 이를 분리해 비교한다.
- 정규화 평균/표준편차는 해당 학습 출처의 관측값만 사용한다. 평가 답지/평균을 학습·설정 선택에 쓰지 않는다.
- 같은 8개 출처 전체 제외, 답지, 시드 3개, 100회 업데이트다. 분류기 continuation, 다른 답지, 새 영상/포즈/인코더 추론은 없다. 미래 문맥이 포함된 오프라인 비교다.

## 시드 3개 평균

| 범위 | 기준 | 보조 입력 | 균형 정확도 | 출처 평균 | 파지 재현율 | 비파지 특이도 | 단일 출력 출처 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| all566 | global_baseline | teacher | 64.75% | 58.82% | 57.08% | 72.43% | 0.00 |
| all566 | global_baseline | quality_only | 58.10% | 53.81% | 48.86% | 67.34% | 0.00 |
| all566 | global_baseline | interaction | 62.74% | 58.16% | 53.42% | 72.05% | 0.00 |
| all566 | contact_roi | teacher | 64.85% | 61.65% | 58.14% | 71.57% | 0.00 |
| all566 | contact_roi | quality_only | 59.86% | 58.03% | 49.01% | 70.70% | 0.00 |
| all566 | contact_roi | interaction | 62.78% | 60.98% | 53.12% | 72.43% | 0.00 |
| new350 | global_baseline | teacher | 52.54% | 50.58% | 28.92% | 76.15% | 0.00 |
| new350 | global_baseline | quality_only | 48.25% | 46.06% | 27.71% | 68.79% | 0.00 |
| new350 | global_baseline | interaction | 51.27% | 50.89% | 26.51% | 76.03% | 0.00 |
| new350 | contact_roi | teacher | 56.09% | 55.08% | 36.14% | 76.03% | 0.00 |
| new350 | contact_roi | quality_only | 54.32% | 53.40% | 33.73% | 74.91% | 0.00 |
| new350 | contact_roi | interaction | 55.63% | 56.65% | 33.73% | 77.53% | 0.00 |
| old216 | global_baseline | teacher | 67.13% | 69.80% | 74.26% | 60.00% | 0.00 |
| old216 | global_baseline | quality_only | 62.13% | 64.15% | 61.76% | 62.50% | 0.00 |
| old216 | global_baseline | interaction | 64.30% | 67.85% | 69.85% | 58.75% | 0.00 |
| old216 | contact_roi | teacher | 64.12% | 70.42% | 71.57% | 56.67% | 0.00 |
| old216 | contact_roi | quality_only | 57.50% | 64.19% | 58.33% | 56.67% | 0.00 |
| old216 | contact_roi | interaction | 60.18% | 66.75% | 64.95% | 55.42% | 0.00 |

## 기존 판단 대비 변화: 시드 2701

| 기준 | 입력 | 수정 후 맞음 | 새 오류 | 양성 회복 | 양성 손실 | 오탐 감소 | 오탐 추가 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| global_baseline | teacher | 0 | 0 | 0 | 0 | 0 | 0 |
| global_baseline | quality_only | 7 | 43 | 2 | 20 | 5 | 23 |
| global_baseline | interaction | 16 | 25 | 5 | 13 | 11 | 12 |
| contact_roi | teacher | 0 | 0 | 0 | 0 | 0 | 0 |
| contact_roi | quality_only | 11 | 34 | 1 | 21 | 10 | 13 |
| contact_roi | interaction | 21 | 29 | 6 | 17 | 15 | 12 |

## 해석 / Interpretation

Interaction superiority requires actual comparison to its own teacher AND the availability-only control. A higher isolated metric or training fit is not proof of better risk detection.
Source macro can be sensitive to the Battle source with only one negative center. All sources remain in the primary evaluation.
These are repeatedly used development videos with overlapping windows and one AI-assisted reviewer. Neither folds nor seeds establish independent sessions or expert consensus.
The two-person relation idea references [2P-GCN](https://arxiv.org/abs/2208.06174); RGB/pose complementarity references [PoseC3D](https://openaccess.thecvf.com/content/CVPR2022/html/Duan_Revisiting_Skeleton-Based_Action_Recognition_CVPR_2022_paper.html).
This is a small explicit geometric auxiliary, NOT a GNN, heatmap-volume network, pretrained PoseC3D, or reproduction of those papers.
No automatic label correction, model promotion, physical owner truth, true axial rotation/torque, injury probability, tap-release latency or real-time safety claim.
