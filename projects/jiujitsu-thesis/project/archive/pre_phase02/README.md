# BJJ Single-Camera Motion Analysis

## 연구 제목

**단일 카메라 주짓수 Heel Hook 영상에서 선수별 하지 추적과 전문가 주석 기반 주의 동작 구간 탐지**

English: Athlete-Specific Lower-Limb Tracking and Expert-Annotated Concerning Motion Detection in Single-Camera BJJ Heel Hook Videos

단일 카메라는 각 분석 구간이 하나의 RGB 카메라 시점에서 관측된다는 뜻이다. 여러 선수, 경기, 세션, 영상 파일을 사용할 수 있다.

## 연구의 중심

1. **1차 목표:** 밀착 및 가림 환경에서 선수 ID와 하지 keypoint 추적의 정확도, 관측 가능 비율, 시간적 안정성을 검증한다.
2. **2차 목표:** 영상 평면의 운동학적 특징으로 전문가가 주의가 필요하다고 주석한 구간을 탐지한다.
3. **해석 범위:** 출력은 전문가 주석에 대한 모델 점수다. 실제 부상 확률, 관절 토크, 인대 손상 또는 실제 3D 회전각으로 해석하지 않는다.

## 현재 상태

- Phase 1: 연구 설계 v0.2 작성 및 파일 검증 완료.
- Phase 2: 사용자 진행 지시 대기.
- 실제 영상 확보, 전문가 검토, 모델 설치 및 학습, 성능 검증: 아직 수행하지 않음.
- 문서의 수치 기준은 파일럿 운영 제안이며 실험 결과나 임상 기준이 아님.

## 읽는 순서

| 문서 | 내용 |
| --- | --- |
| [연구 프레임워크](docs/research_framework.md) | 연구 목적, 질문, 가설, 논문 주장 범위 |
| [단일 카메라 방법론](docs/methodology_single_camera.md) | 입력 조건, 관측 한계, 파이프라인 |
| [변수 정의](docs/variables_and_risk_proxy.md) | keypoint, 좌표, 각도 및 시간 특징 계산 |
| [주석 지침](docs/annotation_guideline_v0.md) | 선수 ID, 기술 단계, 주의 구간, 판정 불가 |
| [평가 계획](docs/evaluation_plan.md) | 분할, 비교 실험, 지표, 누수 방지 |
| [파일럿 계획](docs/pilot_plan.md) | 데이터 확보와 주석 가능성 확인 절차 |
| [근거와 출처](docs/evidence_register.md) | 확인한 1차 자료와 주장 범위 |
| [로드맵](docs/project_roadmap.md) | Phase별 산출물과 완료 조건 |
| [Phase 1 결정 기록](docs/phase_01_decisions.md) | 변경 이유, 미확정 사항, 다음 단계 |
| [프로토콜 설정](config/research_protocol.json) | 동일한 용어와 기본값을 위한 데이터 계약 초안 |

## 예상 시스템

```text
Single-camera RGB + timestamps
  -> Shot / quality screening
  -> Person detection + foot-capable pose estimation
  -> Athlete and limb association across time
  -> Observability gate + short-gap correction
  -> Projected kinematics + missingness masks
  -> Expert-label segment classifier
  -> Overlay + feature timeline + score / abstention + evaluation
```

초기 시스템은 오프라인 영상 분석으로 개발한다. 자동 결과와 사람이 수정한 결과를 별도로 평가한다. 기존 설계는 [수정 전 백업](archive/pre_phase01_20260910/README.md)에 보존한다.
