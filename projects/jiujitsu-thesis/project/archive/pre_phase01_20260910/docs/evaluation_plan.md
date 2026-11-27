# Evaluation Plan

## 1. Evaluation Overview

본 연구는 단순 pose estimation 성능만 평가하지 않고, 단일 카메라 주짓수 영상에서 선수별 ID 유지, 하체 keypoint 추적 안정성, 시간적 motion feature 품질, 위험 proxy 분류 성능을 함께 평가한다.

## 2. Tracking Evaluation

Multi-person tracking의 핵심 평가는 두 선수의 ID 유지 성능이다.

후보 지표는 다음과 같다.

- IDF1
- ID switch count
- MOTA
- MOTP
- Track fragmentation
- Athlete ID continuity rate

## 3. Pose Estimation Evaluation

하체 keypoint 중심으로 평가한다.

후보 지표는 다음과 같다.

- PCK for knee and ankle
- OKS-based keypoint accuracy
- Mean keypoint confidence
- Missing keypoint ratio
- Occluded keypoint recovery rate
- Limb length consistency error

## 4. Temporal Stability Evaluation

프레임 단위 정확도뿐 아니라 시간적 안정성을 평가한다.

후보 지표는 다음과 같다.

- Keypoint jitter
- Angle jitter
- Trajectory smoothness
- Short-gap interpolation error
- Temporal consistency score
- Before-and-after smoothing comparison

## 5. Motion Feature Evaluation

산출된 운동학 feature가 phase와 risk proxy를 설명할 수 있는지 평가한다.

분석 방법은 다음과 같다.

- Phase별 angle and angular velocity distribution 비교
- Normal segment와 risk-proxy segment의 feature 차이 비교
- Tap or release event 주변 time-series 분석
- Expert annotation과 feature peak timing 비교

## 6. Classification Evaluation

위험 proxy 분류 모델은 expert annotation을 기준으로 평가한다.

후보 지표는 다음과 같다.

- Accuracy
- Precision
- Recall or sensitivity
- Specificity
- F1-score
- ROC-AUC
- PR-AUC
- Confusion matrix

위험 proxy 탐지에서는 false negative를 줄이는 것이 중요하므로 recall과 F1-score를 핵심 지표로 둔다.

## 7. Baseline Comparison

최소 비교 실험은 다음과 같이 구성한다.

- Single-frame pose estimation only
- Pose estimation with temporal smoothing
- Pose estimation plus multi-person tracking
- Pose estimation plus tracking plus occlusion correction
- Rule-based proxy detector
- Machine-learning based proxy classifier

## 8. Validation Strategy

데이터 수가 제한적인 초기 단계에서는 다음 전략을 사용한다.

- Clip-level train/test split
- Athlete-level split if possible
- Technique phase balanced sampling
- Cross-validation for traditional ML models
- Expert review of detected high-risk intervals

