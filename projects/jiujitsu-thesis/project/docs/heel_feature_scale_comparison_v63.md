# 학습 전용 특징 좌표·스케일 비교 v63

같은 개발 자료의 원본 전체 제외 비교다. 접촉 위치 추출, 새 인코더 학습 또는 독립 검증을 실행한 것이 아니다.

## 방법

- v62에서 확인한 낮은 학습 자료 내 상태 구분을 바탕으로 분류 학습 조건의 민감도를 점검한다.
- 같은 고정 VideoMAE 및 DINO 공간 평균 특징에 원본 입력, sqrt(768) 배율, 학습 평균 제거, 둘의 결합을 적용한다. 이후 L2 재정규화는 하지 않는다.
- 평균은 알려진 학습 행에서만 float64로 구하고 float32로 저장한다. 평가 원본의 정답·평균·분산을 쓰지 않으며, 원본별 중심화나 전체 시험 클립을 미리 보는 방식이 아니다.
- 변환은 가역적인 고정 affine 좌표 변경이다. 가린 관절 복원, 손/발 위치 검출 또는 새 의미 정보 생성이 아니다.
- 같은 시드의 초기 선형 가중치, 클래스 가중 CE, Adam LR .01/weight decay .01/100회 업데이트를 유지한다. 좌표가 바뀌면 초기 함수, gradient 및 유효 정규화 조건도 달라져 순수한 배율 한 요인의 인과 효과로 해석하지 않는다.
- [PyTorch 2.1 Adam 문서](https://docs.pytorch.org/docs/2.1/generated/torch.optim.Adam.html)의 L2 penalty 구현을 현지 코드에서도 확인했다. 해당 문서는 우리 스케일 설정이나 BJJ 성능을 보장하지 않는다.
- 새 분류기 144개/14400회 업데이트, 기존 48개 재사용, 채점 192작업이다. 새 encoder 추론·encoder 학습·답지 수정은 0회다.
- 계수·모드·분할은 실행 전에 고정했다. 임계값 조정, 성능이 낮은 원본 제외, 테스트 점수에 따른 모델 선택 또는 운영 교체는 없다.

## 시드 3개 평균

| 범위 | 특징 | 조건 | 균형 정확도 | 원본 평균 | 파지 재현율 | 비파지 특이도 | 원본 평균 AUC | 단일 출력 원본 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| old216 | video_baseline | baseline | 67.13% | 69.80% | 74.26% | 60.00% | 68.53% | 0.00/3 |
| old216 | video_baseline | scale_sqrt_d | 53.75% | 57.66% | 45.83% | 61.67% | 62.72% | 0.00/3 |
| old216 | video_baseline | train_center | 67.13% | 69.80% | 74.26% | 60.00% | 68.46% | 0.00/3 |
| old216 | video_baseline | train_center_scale | 53.09% | 55.83% | 41.18% | 65.00% | 68.25% | 0.00/3 |
| old216 | dino_patch_mean | baseline | 75.37% | 50.00% | 88.24% | 62.50% | 60.91% | 3.00/3 |
| old216 | dino_patch_mean | scale_sqrt_d | 74.02% | 48.78% | 85.54% | 62.50% | 53.09% | 2.33/3 |
| old216 | dino_patch_mean | train_center | 75.37% | 50.00% | 88.24% | 62.50% | 60.91% | 3.00/3 |
| old216 | dino_patch_mean | train_center_scale | 68.75% | 44.00% | 75.00% | 62.50% | 47.28% | 2.00/3 |
| new350 | video_baseline | baseline | 52.54% | 50.58% | 28.92% | 76.15% | 40.27% | 0.00/4 |
| new350 | video_baseline | scale_sqrt_d | 47.55% | 47.30% | 21.69% | 73.41% | 38.51% | 0.00/4 |
| new350 | video_baseline | train_center | 52.51% | 50.64% | 30.12% | 74.91% | 40.40% | 0.00/4 |
| new350 | video_baseline | train_center_scale | 47.92% | 46.08% | 25.30% | 70.54% | 39.67% | 0.00/4 |
| new350 | dino_patch_mean | baseline | 64.41% | 54.51% | 38.55% | 90.26% | 53.84% | 2.00/4 |
| new350 | dino_patch_mean | scale_sqrt_d | 36.07% | 50.56% | 5.22% | 66.92% | 48.23% | 3.00/4 |
| new350 | dino_patch_mean | train_center | 64.41% | 54.51% | 38.55% | 90.26% | 53.71% | 2.00/4 |
| new350 | dino_patch_mean | train_center_scale | 34.27% | 46.98% | 0.00% | 68.54% | 46.80% | 3.00/4 |
| all566 | video_baseline | baseline | 64.75% | 58.82% | 57.08% | 72.43% | 52.38% | 0.00/7 |
| all566 | video_baseline | scale_sqrt_d | 53.69% | 51.74% | 36.68% | 70.70% | 48.88% | 0.00/7 |
| all566 | video_baseline | train_center | 64.50% | 58.85% | 57.53% | 71.47% | 52.42% | 0.00/7 |
| all566 | video_baseline | train_center_scale | 52.21% | 50.26% | 35.16% | 69.26% | 51.92% | 0.00/7 |
| all566 | dino_patch_mean | baseline | 76.63% | 52.58% | 69.41% | 83.86% | 56.87% | 5.00/7 |
| all566 | dino_patch_mean | scale_sqrt_d | 60.50% | 49.80% | 55.10% | 65.90% | 50.32% | 5.33/7 |
| all566 | dino_patch_mean | train_center | 76.63% | 52.58% | 69.41% | 83.86% | 56.79% | 5.00/7 |
| all566 | dino_patch_mean | train_center_scale | 56.86% | 45.70% | 46.58% | 67.15% | 47.01% | 5.00/7 |

원본별 평균과 AUC 분모는 양·음성 있는 전체 7개/신규 4개/기존 3개다. 음성 전용 1개는 특이도 평가에 포함한다. 운영상 그룹의 독립 촬영 세션은 미확정이다.

## 학습 자료 재채점

| 특징 | 조건 | 학습 fold 내 원본 평균 | 학습 fold 내 단일 출력 원본 평균 |
| --- | --- | ---: | ---: |
| video_baseline | baseline | 64.87% | 0.625 |
| video_baseline | scale_sqrt_d | 99.81% | 0.000 |
| video_baseline | train_center | 64.86% | 0.625 |
| video_baseline | train_center_scale | 100.00% | 0.000 |
| dino_patch_mean | baseline | 51.68% | 5.125 |
| dino_patch_mean | scale_sqrt_d | 84.19% | 0.875 |
| dino_patch_mean | train_center | 51.80% | 5.000 |
| dino_patch_mean | train_center_scale | 89.54% | 0.875 |

학습 점수는 학습에 사용한 행과 답지를 다시 채점한 resubstitution으로, 검증 성능이 아니다. 같은 원본과 겹치는 창은 여러 fold에 반복 등장한다.

## 한계

VideoMAE 공개 표현의 응용이며 [원 논문](https://arxiv.org/abs/2203.12602)의 BJJ 연구 재현이 아니다. 같은 단일 검토자 AI 보조 답지의 반복 비교이고 신규 기술 의미·권리·세션 중복은 미확정이다.
검토자 수의 인과 영향, 실제 관절 소유자, 회전 토크, 부상 확률, 실시간 예방 또는 탭-해제 지연을 검증하지 않는다. 구간 탐지 세부 지표는 comparison.json에 함께 저장했다.
