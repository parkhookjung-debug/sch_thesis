# Project Roadmap

## Phase 1. Research Design

목표는 연구 범위와 정의를 고정하는 것이다.

- 단일 카메라 RGB 영상 기반 연구로 범위 확정
- Heel Hook을 1차 대상 기술로 설정
- Injury-risk를 직접 부상 예측이 아닌 motion risk proxy로 정의
- 연구 질문, 가설, 평가 지표 정리
- Annotation guideline 초안 작성

## Phase 2. Dataset Construction

목표는 분석 가능한 영상 클립과 annotation을 확보하는 것이다.

- Heel Hook 영상 클립 수집
- Clip trimming
- Athlete ID 정의
- Technique phase annotation
- Target limb annotation
- Visibility and occlusion annotation
- Risk-proxy segment annotation

## Phase 3. Baseline Vision Pipeline

목표는 영상에서 선수별 하체 keypoint를 추출하는 baseline을 구축하는 것이다.

- Person detection
- Multi-person tracking
- Pose estimation
- Knee and ankle keypoint extraction
- Keypoint confidence filtering
- Skeleton overlay visualization

## Phase 4. Temporal Correction

목표는 주짓수 영상 특유의 ID switch와 occlusion 문제를 완화하는 것이다.

- Short-gap interpolation
- Temporal smoothing
- Limb length consistency check
- ID switch correction rule
- Manual correction interface or correction file format

## Phase 5. Kinematic Feature Extraction

목표는 분석 가능한 운동학 feature table을 만드는 것이다.

- Knee angle proxy
- Ankle angle proxy
- Foot orientation
- Angular velocity
- Range of motion
- Occlusion ratio
- Phase-wise summary statistics

## Phase 6. Risk-Proxy Modeling

목표는 위험 가능성이 높은 동작 구간을 분류하는 baseline model을 구축하는 것이다.

- Rule-based detector
- Random Forest baseline
- XGBoost or SVM comparison
- Feature importance analysis
- Error case review

## Phase 7. System Output

목표는 결과를 연구와 실용 도구 양쪽에서 쓸 수 있게 만드는 것이다.

- Overlay video generation
- Risk score timeline
- Detected segment export
- CSV feature table export
- Research result figures
- Model evaluation report

## Phase 8. Extension

후속 연구에서는 다음으로 확장할 수 있다.

- Straight Ankle Lock
- Knee Bar
- Toe Hold
- Multi-view video
- 3D pose estimation
- Mat-side coaching feedback tool

