# Variables and Injury-Risk Proxy Definitions

## 1. Important Framing

본 연구의 injury-risk detection은 실제 부상 발생이나 의학적 손상 진단을 의미하지 않는다. 단일 카메라 RGB 영상에서 추출 가능한 무릎 및 발목 운동학적 특징을 이용하여, 전문가가 위험 가능성이 높다고 판단할 수 있는 움직임 패턴을 proxy로 탐지하는 것이다.

## 2. Coordinate Basis

모든 좌표는 기본적으로 image-plane 2D 좌표를 사용한다.

- 원본 좌표: pixel coordinate
- 정규화 좌표: bounding box 또는 신장 proxy 기준 normalized coordinate
- 시간 축: frame index 또는 seconds

카메라 calibration 정보가 확보되는 경우, homography 또는 scale normalization을 적용할 수 있다.

## 3. Knee Variables

무릎 관련 변수는 hip-knee-ankle keypoint를 중심으로 산출한다.

- Knee angle proxy
- Knee angle change
- Knee angular velocity
- Knee angular acceleration
- Knee range of motion
- Rapid flexion-extension change event
- Left-right knee movement asymmetry
- Keypoint confidence score
- Occlusion duration

## 4. Ankle and Foot Variables

발목 관련 변수는 knee-ankle-foot 또는 knee-ankle-heel/toe segment를 중심으로 산출한다.

- Ankle angle proxy
- Foot orientation
- Shank-foot relative orientation
- Ankle angular velocity
- Ankle range of motion
- Foot rotation direction proxy
- Abrupt foot orientation change
- Keypoint confidence score
- Occlusion duration

## 5. Heel Hook Specific Proxy Features

Heel Hook의 특성을 반영하여 다음 feature를 우선 고려한다.

- Target leg identification
- Knee-ankle relative orientation change
- Foot rotation relative to shank
- Rapid rotational finishing motion proxy
- Sustained immobilization of the knee with changing foot orientation
- Sudden increase in angular velocity near finishing phase
- Motion pattern before tap or release

## 6. Candidate Risk-Proxy Rules

초기 연구 단계에서는 expert annotation과 함께 규칙 기반 proxy를 함께 사용해 baseline을 구성한다.

위험 proxy 후보는 다음과 같다.

- 짧은 시간 내 knee angle proxy 변화량이 threshold를 초과하는 구간
- ankle or foot orientation 변화 속도가 threshold를 초과하는 구간
- knee keypoint 이동은 작지만 foot orientation 변화가 큰 구간
- target limb이 상대 선수의 다리 사이에 고정된 상태에서 foot rotation이 지속되는 구간
- finishing phase 직전 또는 tap 직전 급격한 각속도 증가가 나타나는 구간

threshold는 고정값으로 단정하지 않고, 데이터 분포, 전문가 annotation, percentile 기반 기준을 통해 설정한다.

## 7. Label Classes

초기 label은 다음처럼 단순하게 시작한다.

- Class 0: non-risk or normal grappling motion
- Class 1: potential injury-risk proxy motion
- Class 2: uncertain or low-visibility segment

분석이 안정화되면 phase classification과 risk-proxy classification을 분리한다.

## 8. Interpretation Guide

결과 해석 시 다음 표현을 권장한다.

- "injury-risk proxy"
- "potentially risky motion pattern"
- "video-based kinematic indicator"
- "expert-annotated risk-like motion segment"

다음 표현은 피한다.

- "actual injury prediction"
- "ligament damage estimation"
- "joint torque measurement"
- "medical diagnosis"

