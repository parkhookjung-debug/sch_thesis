# Methodology for Single-Camera RGB Video

## 1. Data Source

분석 대상은 단일 카메라로 촬영된 Brazilian Jiu-Jitsu 경기 또는 훈련 영상이다.

권장 조건은 다음과 같다.

- 카메라: 고정된 단일 카메라
- 프레임레이트: 30 fps 이상 권장
- 해상도: 1080p 이상 권장
- 촬영 각도: 두 선수의 하체가 가능한 한 지속적으로 보이는 측면 또는 사선 측면
- 영상 유형: Heel Hook entry부터 release 또는 tap까지 포함된 클립

## 2. Analysis Unit

기본 분석 단위는 technique clip이다. 각 clip은 Heel Hook 수행 과정을 포함하며, 가능하면 다음 phase로 분할한다.

- Entry
- Leg entanglement
- Heel exposure or grip establishment
- Rotational finishing motion
- Tap, escape, or release

## 3. Annotation Plan

머신러닝 학습 및 평가를 위해 expert annotation을 구성한다.

권장 annotation 항목은 다음과 같다.

- Attacking athlete ID
- Defending athlete ID
- Target limb
- Technique phase
- Visible / partially occluded / fully occluded joint status
- Normal motion / potential risk-proxy motion / uncertain
- Tap or referee stoppage event

가능하면 BJJ 지도자, 상급 수련자, 스포츠의학 또는 운동역학 전문가의 복수 annotation을 사용하고, annotator 간 일치도를 산출한다.

## 4. Detection and Tracking

두 선수의 위치를 프레임별로 검출하고, multi-person tracking을 통해 athlete ID를 유지한다.

후보 기술은 다음과 같다.

- Person detector: YOLO 계열 또는 RT-DETR 계열
- Multi-object tracking: ByteTrack, BoT-SORT, DeepSORT
- Pose estimation: YOLO-Pose, MediaPipe Pose, OpenPose, HRNet, ViTPose, MMPose 계열

핵심 평가 대상은 단순 검출 정확도가 아니라 ID 유지와 하체 keypoint의 시간적 안정성이다.

## 5. Pose Estimation and Keypoint Selection

주요 keypoint는 다음과 같다.

- Hip
- Knee
- Ankle
- Heel
- Foot index or toe

무릎과 발목 분석을 위해 hip-knee-ankle, knee-ankle-foot segment를 중심으로 feature를 산출한다.

## 6. Occlusion and ID Correction

주짓수 영상에서는 선수 간 신체 겹침이 빈번하기 때문에 다음 보정 절차를 고려한다.

- Keypoint confidence thresholding
- Temporal interpolation for short missing intervals
- Kalman filter or One Euro Filter based smoothing
- Limb length consistency check
- Athlete ID continuity using bounding box, pose embedding, uniform color, spatial trajectory
- Manual correction layer for validation dataset

## 7. Kinematic Feature Extraction

단일 카메라 기반 feature는 2D image-plane 좌표를 기준으로 산출한다. 분석 변수는 실제 3D 생체역학량이 아니라 영상 기반 운동학 proxy로 해석한다.

주요 feature는 다음과 같다.

- Knee flexion-extension angle proxy
- Ankle angle proxy
- Foot orientation
- Shank-foot relative orientation
- Joint angular velocity
- Range of motion
- Rapid angle change event
- Left-right asymmetry
- Keypoint confidence and occlusion ratio

## 8. Modeling Strategy

초기 모델은 해석 가능성과 기준 성능 확보를 위해 전통적인 머신러닝 모델을 사용한다.

- Random Forest
- XGBoost
- SVM
- Logistic regression baseline

후속 확장 모델은 skeleton sequence 기반 deep learning을 고려한다.

- LSTM
- Temporal convolutional network
- Transformer encoder
- ST-GCN

## 9. Output

최종 시스템은 영상 구간별로 다음 결과를 제공하는 것을 목표로 한다.

- Athlete ID별 무릎 및 발목 trajectory
- Heel Hook phase 추정
- 운동학 feature time-series
- 위험 proxy score
- 위험 가능성이 높은 frame interval
- 시각화 overlay 영상

