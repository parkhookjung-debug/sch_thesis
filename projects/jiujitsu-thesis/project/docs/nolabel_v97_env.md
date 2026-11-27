# v97 정답 추가 없는 후속 연구 — 실행 환경 점검 (2026-10-13)

## 계산 자원
| 항목 | 상태 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5070 Laptop, VRAM 8 GB (사용 중 0.45 GB), 드라이버 610.74 |
| CUDA 사용 가능한 가상환경 | `.venv-tracking`, `.venv-vitpose` (torch 2.11.0+cu128, CUDA 12.8 사용 가능) |
| CPU 전용 | `.venv-topdown`(onnxruntime CPU — RTMO/RTMW), `.venv-maskpose`·`.venv-bmp`(torch 2.1.2 cpu, mmpose 계열) |
| 디스크 | D: 여유 약 618 GB |
| SAM 2 | 별도 `sam2` 패키지는 없음. `.venv-tracking`의 ultralytics 8.4.147에 SAM2 비디오 추적기(`SAM2VideoPredictor`)가 있고, 가중치 `sam2.1_*.pt`는 ultralytics 공식 배포처에서 받는다. |

## Harmony4D 자료 (PC 보유분)
- v82 외부 벤치마크: 공식 **test** 분할 `03_grappling2`(16시퀀스)·`16_mma5`(9시퀀스), 카메라 cam01, 시퀀스당 키프레임 10장 = **250장**.
  정답은 출판사 2D(다시점 SMPL 맞춤을 투영한 SMPL-45) = **참고용 의사 정답(사람 표시 아님)**, 관절별 가림 정보 없음.
- PC에는 키프레임 250장만 있고 **연속 프레임(영상)은 없다.** 압축 파일 색인(`data/external/harmony4d_v82/*/index.json`)에는
  cam01 전체 프레임(시퀀스당 28–640장)과 프레임별 2D 정답·박스가 있으므로, v82와 같은 방식(HTTP 부분 읽기, 로그인 없음, MIT)으로
  첫 키프레임–마지막 키프레임 사이 cam01 프레임을 받을 수 있다(약 5,300장, 장당 약 0.16 MB).
- **분할 마스크는 Harmony4D 배포본에 없다**(색인에 mask/segmentation 항목 0개). 그래서 마스크 방법(A)의 정답 마스크 비교는 못 하고, 관절 정답으로만 평가한다.
- train 분할: `02_grappling`(44 GB), `03_grappling2`(17 GB), `12_mma`–`15_mma4` 등. 필요한 프레임만 부분 읽기로 받을 수 있다 → 미세조정(D)에 사용 가능(test 분할·우리 250장과 겹치지 않음).

## 우리 자료
- 개발 평가: v88 병합 정답 174장(28그룹). 촘촘한 영상 출력(RTMO 약 10fps + RTMW 다리)은 YouTube 25그룹(5,865프레임)에만 있다(`track_v90/dense`, `dense_rtmw`). ViCoS 3그룹(V01–V03)은 원본 영상 연속 출력이 없어 영상 기반 방법에서 빠진다.
- 추적 기반 방법의 평가 프레임 = 25그룹의 키프레임 중 각 그룹 첫 장을 뺀 것(관절 판정 1,062개; v90과 동일).

## 할 수 없는 / 대체한 항목
| 항목 | 판단 | 이유 |
| --- | --- | --- |
| SmoothNet(ECCV 2022) 공식 가중치 | 건너뜀 → 중앙값·One-Euro 필터로 대체 | 가중치가 Google Drive에만 있고(자동 받기 불가 확인창), 3D 위치로만 학습된 모델이며 창 크기(8–64프레임)가 원 영상 fps 기준이라 우리 약 10fps 추적 궤적에 그대로 맞지 않는다. 같은 "시간 방향 다듬기" 효과는 고전 필터로 확인한다. |
| PMPose/BMPv2에 SAM2 마스크를 직접 넣기 | 축소 | 두 모델 환경은 CPU 전용 mmpose(torch 2.1 cpu)이고 마스크 입력 경로가 모델별로 달라 이번에는 RTMW에 "상대 마스크를 가린 입력"을 주는 방식(마스크 조건 입력)과 마스크로 관절 주인을 다시 정하는 방식으로 시험한다. |
| Harmony4D 마스크 기준 평가 | 불가 | 배포본에 마스크가 없다. |
