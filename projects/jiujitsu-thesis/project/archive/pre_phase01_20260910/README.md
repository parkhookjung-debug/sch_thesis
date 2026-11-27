# BJJ Lower-Limb Joint Lock Motion Analysis

## Project Title

주짓수 하체 관절기 기반 단일 카메라 영상 모션 분석 및 부상 위험 동작 탐지 연구

## Core Idea

본 프로젝트는 브라질리언 주짓수(Brazilian Jiu-Jitsu, BJJ)의 하체 관절기, 특히 Heel Hook 수행 과정에서 나타나는 무릎과 발목의 움직임을 단일 카메라 RGB 영상으로부터 추적하고 분석하는 것을 목표로 한다.

본 연구에서 "단일 영상"은 하나의 영상 파일만을 의미하는 것이 아니라, 하나의 카메라 시점에서 촬영된 single-camera RGB video를 의미한다. 따라서 실제 관절 토크, 인대 장력, 조직 손상 여부를 직접 측정하는 것이 아니라, 영상에서 추출 가능한 운동학적 대리 지표(proxy)를 기반으로 위험 가능성이 높은 움직임 패턴을 탐지한다.

## Final Goal

단일 카메라 주짓수 하체 관절기 영상에서 선수별 무릎과 발목의 움직임을 AI로 추적 및 분석하고, 운동학적 proxy를 기반으로 부상 위험 가능성이 높은 동작을 탐지하는 영상 분석 시스템을 개발한다.

## Primary Technique

- Sport: Brazilian Jiu-Jitsu
- Technique family: Lower-limb joint locks
- Primary target technique: Heel Hook
- Main joints: Knee, ankle
- Input modality: Single-camera RGB video

## Research Direction

본 연구는 단순한 주짓수 부상 발생률 연구가 아니라 다음 분야를 연결하는 융합 연구로 진행한다.

- Sports science
- Biomechanics
- Computer vision
- Human pose estimation
- Multi-person tracking
- Human motion analysis
- Machine learning
- Injury-risk motion pattern detection

## Expected System Pipeline

```text
BJJ single-camera RGB video
        |
        v
Athlete detection
        |
        v
Multi-person tracking
        |
        v
Human pose estimation
        |
        v
Lower-limb keypoint extraction
        |
        v
Occlusion and ID-switch correction
        |
        v
Temporal smoothing and motion analysis
        |
        v
Knee and ankle kinematic feature extraction
        |
        v
Motion phase and risk-proxy classification
        |
        v
Injury-risk motion pattern detection
```

## Project Documents

- `docs/research_framework.md`: 연구 배경, 목적, 연구 질문, 가설
- `docs/methodology_single_camera.md`: 단일 카메라 기반 연구 방법론
- `docs/variables_and_risk_proxy.md`: 분석 변수 및 위험 동작 proxy 정의
- `docs/evaluation_plan.md`: 추적, 자세 추정, 동작 분류 평가 계획
- `docs/project_roadmap.md`: 프로젝트 단계별 진행 계획

