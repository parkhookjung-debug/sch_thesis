# 단일 카메라 BJJ 인식을 위한 방법 탐색 v1

조사·실행일: 2026-09-18. 프로젝트: `D:\Assign\JIUJITSU`.

## 결론과 현재 판단

**최고 정확도의 모델을 확정한 단계가 아니다.** 이전 비교는 주로 단일 프레임의 사람별 crop, 마스크, 회전, 점 전파에 집중됐다. 이번에는 공동 다인 포즈, 비디오 포즈, 상호작용 3D 복원, 접촉 종목 도메인 적응까지 범위를 넓혔다. 아래 우선순위는 논문과 현재 실패 양상에 따른 연구자의 판단이며 BJJ 성능 순위가 아니다.

현재 가장 타당한 연구 방향은 **두 사람을 함께 보는 비디오 포즈 + 별도의 선수 ID 연결 + 검토된 접촉 동작 데이터로 도메인 적응**이다. 관측 불가능한 관절은 추정과 관측을 구분하고, 자동 연결이 모호하면 보류·재지정을 허용한다. 보류 장치 자체를 인식 개선이라고 주장하지 않는다.

이번 실제 추가 실험은 RTMO-L 9장면 × 전체/공동 영역 = 18회다. 일부 장면에서 배경이나 중복 후보는 줄지만 심한 얽힘에서 두 사람의 하체 분리는 해결되지 않았다. 정확도는 미측정이다. [실험 기록](rtmo_v1.md).

SAM 3D Body는 사용자가 승인 계정이나 로컬 모델이 없다고 확인했다. 승인 대기 후보로 두며 우회 배포본으로 대체하지 않는다. 이 조건 때문에 전체 연구를 중단할 필요는 없다.

## 조사 범위와 선택 기준

웹 검색과 저자 논문·공식 코드의 연결 자료를 확인한 **표적 탐색**이다. 모든 논문을 망라한 체계적 문헌고찰이나 모든 방법을 실행한 비교가 아니다. 비공식 블로그·포크·홍보 영상은 성능 근거로 쓰지 않았다.

선정 기준: 단일 카메라 입력 적합성, 밀착/가림 대응 구조, 두 사람의 소유권·시간 정보, 공식 코드/가중치, 기존 Windows/RTX 5070 Laptop 8GB 환경과 분리 설치 가능성, 재현성, 관측과 생성 추정의 구분. 공개 일반 벤치마크 점수를 BJJ 정확도로 옮겨 적지 않는다.

## 후보 비교

| 방법 및 1차 출처 | 주제와 연결되는 점 | 이번까지의 실제 상태와 제한 |
| --- | --- | --- |
| [RTMO, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Lu_RTMO_Towards_High-Performance_One-Stage_Real-Time_Multi-Person_Pose_Estimation_CVPR_2024_paper.html), [공식 코드](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmo) | 별도 사람별 top-down 추론과 다른 one-stage 다인 구조 | **이번 실행 완료**. 3영상 9장, 18회. deep overlap 해결 미입증. 공식 ONNX 안에도 NMS가 있어 NMS-free가 아님. |
| [PAVE-Net, AAAI 2026 논문](https://ojs.aaai.org/index.php/AAAI/article/download/38210/42172), [공식 코드](https://github.com/zgspose/PAVENet) | 여러 프레임의 pose-aware attention으로 다인 포즈 추정 | **다음 구조적 실험 1순위, 미실행**. 논문이 temporal pose tracking은 범위 밖이라고 명시한다. persistent A/B는 별도 평가 필요. 15점 형식, 구버전 MMCV API, 공개 checkpoint와 분리 환경 검증 필요. |
| [DETRPose 공식 코드](https://github.com/SebastianJanampa/DETRPose), [논문](https://arxiv.org/abs/2506.13027) | 공동 Transformer pose query 기반 단일 프레임 비교 후보 | **미실행**. 저자 저장소는 ECCV 2026 채택과 inference_only branch/공개 HF 모델을 공지. 기존 환경 호환 및 출력 joint mapping은 미검증. PAVE 환경 준비가 막힐 때 제한된 구조 대조 후보이지 시간 추적 대체재가 아님. |
| [GroupPose, ICCV 2023](https://arxiv.org/abs/2308.07313), [공식 코드](https://github.com/Michel-liu/GroupPose) | instance와 keypoint query를 함께 다루는 다인 포즈 | **미실행**. 공식 안내는 오래된 Torch/CUDA와 custom operator를 사용. 호환 비용 대비 먼저 PAVE/DETRPose를 검토. |
| [CloseApp, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Huang_Reconstructing_Close_Human_Interaction_with_Appearance_and_Proxemics_Reasoning_CVPR_2025_paper.html), [공식 코드](https://github.com/boycehbz/CloseApp) | 단안 영상에서 외형·두 사람의 관계를 이용한 밀착 상호작용 3D 복원 | **과제 적합성이 높은 별도 연구 후보, 미실행**. SMPL 자산, CUDA 확장 및 별도 환경 필요. 논문은 외형 확보에 접촉이 적은 프레임이 필요하다는 한계를 논의. 짧은 밀착 Shorts에 항상 맞지 않음. |
| [CloseInt 공식 코드, CVPR 2024](https://github.com/boycehbz/HumanInteraction) | 상호작용·물리 prior를 통한 다인 복원 | **미실행**. SMPL 자산과 CUDA 연산 의존. 3D 모양의 그럴듯함과 실제 관절 위치 정확도를 분리해야 함. |
| [BUDDI 공식 코드](https://github.com/muelea/buddi) | 서로 접촉하는 사람의 joint 3D prior | **개념/저장소 조사만 수행**. BJJ의 깊은 하지 얽힘에서 유효성 미확인. 당장 구현 우선순위에는 넣지 않음. |
| [SAM 3D Body 공식 코드·설치](https://github.com/facebookresearch/sam-3d-body/blob/main/INSTALL.md) | mask/keypoint 보조 입력과 전신 3D 복원 후보 | **접근 승인 대기, 미실행**. 사용자가 승인/로컬 가중치 없음을 확인. 승인 후에도 영상 선수 ID 추적을 자동 해결한다고 가정하지 않음. |
| [SAM-Body4D 사전공개 논문](https://arxiv.org/abs/2512.08406), [공식 코드](https://github.com/gaomingqi/sam-body4d), [자원 기록](https://github.com/gaomingqi/sam-body4d/blob/master/assets/doc/resources.md) | SAM masklet, 가림 완성, 시간적 mesh 복원 | **미실행, 후순위**. 기반 모델 승인과 다수 의존성 필요. 공개 실행 예의 메모리가 현재 8GB보다 크지만 이를 모든 설정의 최소 요구량으로 단정하지 않음. 생성한 가려진 신체는 관측된 관절 정답이 아님. |
| [Harmony4D, NeurIPS 2024](https://arxiv.org/abs/2410.20294), [공식 자료](https://github.com/jyuntins/harmony4d) | 레슬링/MMA 등 밀착 동작 데이터로 도메인 적응 | **우선 데이터 검토 대상**. 이전 단계에서 목록 확인만 완료, 대형 archive·학습 미실행. 다중 카메라로 만든 학습 라벨을 단안 모델 훈련에 쓰는 것은 단일 카메라 추론 조건과 모순되지 않음. 이용 조건과 사람/세션/동기화 카메라 분할 필요. |
| [BBoxMaskPose v2 사전공개 논문](https://arxiv.org/abs/2601.15200), [공식 코드](https://github.com/MiraPurkrabek/BBoxMaskPose) | 포즈와 마스크를 반복 보완하는 기존 연구 방향 | **구성요소만 이전 실행**. PMPose-S 및 SAM-pose2seg 1회 재분석은 full BMPv2 재현이 아님. 큰 모델·배타 마스크·재검출을 포함한 전체 비교는 미실행. |
| [Hi4D, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Yin_Hi4D_4D_Instance_Segmentation_of_Close_Human_Interaction_CVPR_2023_paper.pdf), [Combat Sports 다중 시점 추적, SCA 2024](https://diglib.eg.org/bitstream/handle/10.2312/sca20241162/sca20241162.pdf) | 접촉 장면 자료/다중 시점 비교 연구 | **단안 파이프라인 직접 채택 제외**. 추론에 여러 카메라가 필요한 구성을 단안 성과로 제시하지 않음. 데이터/평가 설계 참고는 가능. |

## 다음 단계의 실행 순서

1. **PAVE-Net 환경·가중치·관절 형식 검증과 짧은 비디오 실험.** 별도 환경에 공식 코드를 고정한다. 기존 9개 개발 시점 주변의 연속 프레임을 추출하고 원본 PTS/카메라 전환을 확인한다. center frame과 미래 프레임을 사용하는 offline 조건을 기록한다. 장면/stride/입력 크기/출력 기준을 결과 확인 전에 고정하고, 대표 짧은 구간부터 재개 가능한 방식으로 실행한다. 지속 ID가 없으면 무리하게 A/B를 붙이지 않는다.
2. **환경 문제로 실행이 불가능하면 그 증거를 기록하고 DETRPose 제한 비교로 전환.** 현재 PAVE는 설치 실패한 것이 아니라 아직 설치 전이다. 정상 작동하는 기존 가상환경을 다운그레이드하지 않는다. 같은 영상에서 모델만 계속 늘리는 비교는 이 두 구조 후보를 확인한 뒤 중단하고 데이터 적응 단계로 넘어간다.
3. **검토된 접촉 동작 데이터로 적응.** 독립 전문가 주석을 확보하는 동안 공개 접촉 데이터의 사용 조건·공식 라벨·joint mapping·학습 분할을 준비한다. 기존 ViCoS 자동 후보를 정답으로 승격하지 않는다. 현재 trainer는 MaskPose head-only로, PAVE/DETRPose 훈련기가 이미 구현된 것은 아니다.
4. **선수 ID와 포즈를 따로 평가하고 결합.** 영상 단위로 고정한 초기 선수와 가시적인 외형·포즈를 이용한 연결을 실험하되, 정답 ID로 매 프레임 자동 재매칭해 오류를 숨기지 않는다. 자동 조건과 수동 재지정 조건은 별도 실험으로 보고한다.
5. **CloseApp은 별도 자산·환경 확보 후 후속 비교.** 단일 카메라 밀착 복원이라는 관련성이 높지만, 현재 장비 실행 여부와 초기 외형 프레임 조건을 확인하기 전 핵심 시스템으로 채택하지 않는다. 승인 없는 SAM 후보를 기다리는 것보다 먼저 할 일이 있다.

## '더 낫다'의 판정 규칙

- 현재 9개 장면은 이미 모델·설정 확인에 사용한 **개발 자료**다. 새 평가 자료는 다른 경기/선수/원본 그룹으로 분리하고 리플레이·잘린 재업로드·동기화 시점의 누수도 막는다.
- 우선순위: 실제 두 선수 recall 및 중복/관중 오검출, 고관절·무릎·발목의 선수별 오차·누락, 잘못된 상대 선수 관절 연결, 이후 연속 주석 기반 ID switch/IDF1 또는 HOTA, 관측 가능한 구간 비율. body 모델로 발가락/뒤꿈치 정확도를 평가하지 않는다.
- 정답이 있는 가시 관절에서 오차와 누락을 함께 보고, 가림/불확실 표본은 분리한다. 화면 내 점 개수·confidence·매끄러움·마스크 간 IoU만으로 정확도를 정하지 않는다.
- crop은 크기와 문맥을 동시에 바꾸므로 배경 제거만의 효과로 해석하지 않는다. 모델별 score 값의 공통 임계값으로 공정성을 주장하지 않는다.
- 독립 라벨 없는 현재 단계에서는 성능 수치를 만들지 않는다. 단, 새 모델 실행·코드 검증·공개 데이터 준비까지 모두 라벨을 기다려야 하는 것은 아니다.
- 관측된 2D, 시간 보간, 모델 prior로 예측한 3D, 생성형 완성 좌표를 따로 저장한다. 해당 결과를 실제 경골 회전·관절 하중·부상 확률로 해석하지 않는다.

## 실제 검색어 기록

검색일 2026-09-18. 아래 검색 뒤 공식 논문/저자 코드의 링크를 추가 확인했다. 검색 결과 수·배제 논문 수를 체계적으로 세지 않았으므로 PRISMA 통계는 제시하지 않는다.

1. `multi person pose estimation close interaction grappling occlusion BJJ pose 2025 2026`
2. `BBoxMaskPose v2 multi person pose segmentation iterative inference github`
3. `jujitsu pose estimation tracking close interaction dataset fine tuning`
4. `SAM 3D Body github inference memory keypoint prompts occlusion`
5. `monocular close human interaction pose estimation Harmony4D BUDDI InterHuman contact github 2025 2026`
6. `RTMO one stage pose estimation crowded scenes CVPR 2024 official`
7. `Brazilian Jiu Jitsu pose tracking sports Sparring dataset SCA 2024`
8. `"Reconstructing Close Human Interaction" github CVPR 2025`
9. `"CloseInt" human interaction pose github`
10. `"GroupPose" official github pose estimation`
11. `"Tracking" "Brazilian Jiu-Jitsu" pose estimation 2024 2025 paper`
12. `DETRPose real time end to end transformer multi person pose Sebastian Janampa official github ONNX`
13. `PAVENet AAAI 2026 pose aware video transformer mmcv mmdet requirements`

DETRPose의 inference_only raw README/requirements는 웹 도구 cache miss로 본문을 확보하지 못했다. main README의 안내만 확인했으므로 해당 branch의 의존성 검사를 완료했다고 기록하지 않는다. PAVE 공식 논문 2쪽은 비디오 포즈 추정과 temporal tracking의 범위를 명확히 구분한다.
