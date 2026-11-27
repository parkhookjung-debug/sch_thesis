# v80: 평가 모델 목록 고정 (2026-10-08)

**고정 시점**: 2026-10-08, 사람 주석 0건(`data/annotations/eval_v79`에는 실행기 시험으로 만든 G01 빈 초기본만 있음).
이 목록·설정은 결과를 보기 전에 정했으며, 결과를 본 뒤 모델을 추가·제거하지 않는다. 변경이 필요하면 새 버전 문서로 남기고 이유를 적는다.

## 1. 공통 조건

- 입력: v79 패킷 25그룹 250장(원본 해상도 PNG). 모든 모델은 공개 가중치 그대로(학습·미세조정·문턱 탐색 없음).
- 정답 박스·정답 관절은 예측에 사용하지 않는다(오라클 진단 제외).
- 사람 수를 두 명으로 강제하지 않는다. 예측 인스턴스는 모두 저장하고 평가에서 정답 선수와 박스 IoU로 일대일 대응(IoU<0.1 미대응).
- 관절 점수 0.3 미만 = 누락(모든 모델 공통 사전 고정). 점수의 의미는 모델마다 다르므로(아래 표) 신뢰도 곡선은 모델별로 따로 보고한다.
- 평가 관절: 고관절·무릎·발목(COCO 인덱스 11–16; WholeBody-133·body23도 같은 인덱스). 평가 코드: `tools/two_athlete/eval_v80.py`(→ eval_v79).

## 2. 고정 모델 (7개 + 오라클 2개)

| 이름 | 역할 | 사람 박스 | 포즈 모델 | 가중치 SHA-256(앞 16자) | 점수 의미 | 실행 환경 | 예측 폴더 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rtmo_rtmw | **주 모델** | RTMO-L(body7, 640) + 상체 중복 제거 | RTMW-x 133점 384×288 | RTMO 090096ca90f29163 / RTMW bd033156e5104c4f | heatmap/SimCC 점수 | .venv-topdown(ONNX, CPU) | eval_inference_v77 |
| rtmo_l | 일단계 비교 | (자체) | RTMO-L 17점 | 090096ca90f29163 | RTMO 키포인트 점수 | .venv-topdown | eval_inference_v77 |
| rtmo_dwpose | 하향식 비교(증류 전신) | RTMO-L 박스 | DWPose-L 133점 256×192 | 370c6d5777f4b496 | SimCC 점수 | .venv-topdown | eval_inference_v77 |
| vitpose_b | 하향식 기준선(트랜스포머) | RTMO-L 박스 | ViTPose-B simple(COCO-17), HF `usyd-community/vitpose-base-simple` rev a93ac0c6 | 85375373893ddd36 | heatmap 최대값 | .venv-vitpose(transformers 4.57.6, GPU) | eval_inference_v80 |
| pmpose_s | 겹침 대응 하향식 | RTMO-L 박스 | PMPose-S(BBoxMaskPose 2.0.0, body23), 마스크 없음(MaskBackground 제거) | 7255986ab80a4e2c | 예측 OKS(keypoint_scores) | .venv-maskpose(CPU) | eval_inference_v80 |
| yolo11x_pose | 별도 검출기 계열 | (자체, conf≥0.25, 960) | YOLO11x-pose 17점 | 013c43543b0751b8 | 키포인트 신뢰도 | .venv-tracking | eval_inference_v77 |
| bmp_v2 | **겹침 특화 전체 시스템 참고** | 자체 RTMDet-ins-L(BMP 미세조정) | BMPv2 2D 루프: PMPose-B + SAM-pose2seg, 2회 반복(config bmp_v2) | RTMDet a45ed8d217dc12dc / PMPose-B 23b0c1896a3ba5fd / SAM-pose2seg c89ee52fdc323f61 | BMP 키포인트 점수 | .venv-bmp(= .venv-maskpose 패키지 재사용 + hydra/iopath, CPU) | eval_inference_v80 |
| rtmw_gtbox | 오라클(검출 제거) | 사람이 그린 몸 영역 박스 | RTMW-x | 위와 같음 | — | .venv-topdown | 주석 후 생성 |
| dwpose_gtbox | 오라클(검출 제거) | 사람이 그린 몸 영역 박스 | DWPose-L | 위와 같음 | — | .venv-topdown | 주석 후 생성 |

추가 진단: 모든 모델에 `oracle_assignment`(정답 선수 대응을 사후 부여) 모드를 함께 보고한다.
비교 해석: rtmo_rtmw·rtmo_dwpose·vitpose_b·pmpose_s는 **같은 RTMO 박스**를 쓰므로 포즈 단계만의 차이, rtmo_l·yolo11x_pose·bmp_v2는 검출부터 다른 전체 시스템 비교다.

실행 기록: PMPose-S 250장(CPU), ViTPose-B 250장(GPU), BMPv2 250장(CPU, 장당 약 3.5–6초) 모두 완료.
같은 RTMO 박스를 쓰는 모델의 무릎·발목 위치는 RTMW와의 중앙 차이가 박스 대각선의 2.5–5.3%로, 키포인트 순서 대응 오류는 없었다(정확도 비교 아님).
가짜 주석으로 7개 모델 모두 평가 경로가 끝까지 실행됨을 확인했다(`eval_v79_SYNTHETIC_smoke/v80_results_SYNTHETIC`, 결과 아님).

## 3. 검토했지만 넣지 않은 모델

| 후보 | 제외 이유 |
| --- | --- |
| BMPv2+ | 공개 2.0.0 릴리스에 별도 설정·가중치 없음 |
| BMPv2 3D(SAM-3D-Body) | 2D 평가 범위 밖, 가중치 접근 승인 필요 |
| Sapiens / Sapiens2(Meta) | 대형(0.3–5B) 모델, 겹친 사람 평가 결과 미보고, 라이선스(비상업 표기) 확인 필요 |
| BUCTD, CID/SimpleCID, MIPNet 등 겹침 전용 상향·하향식 | 공개 가중치·Windows 실행 경로가 불안정. 프로젝트 이전 단계의 동결 BUCTD 구성요소 실험도 실패. 겹침 특화 대표로 최신 BMPv2(OCHuman 최고 보고)를 선택 |
| MaskPose | 같은 계열의 후속인 PMPose로 대체 |
| ViTPose-H/++ | 같은 계열의 기준선으로 B를 고정(계산량). 대형 변형은 결과를 본 뒤 추가하지 않는다 |
| DETRPose, PAVE-Net | 이전 단계에서 실행·환경 문제(v1 기록), 이번 범위에서 제외 |
| 3D·메시 복원 모델 | 2D 소유권 평가와 목적이 다름 |

## 4. 근거 문헌(투고 전 서지 확인)

- BBoxMaskPose v2(Purkrabek, Kolomiiets, Matas; arXiv 2601.15200): PMPose·SAM 기반 마스크 개선을 통합, OCHuman에서 50 AP를 넘었다고 보고.
- ProbPose/PMPose(CVPR 2025), BMPv1(ICCV 2025), SAM-pose2seg(CVWW 2026): BMPv2가 통합한 선행 구성요소.
- ViTPose/ViTPose++(Xu et al.): 널리 쓰이는 하향식 기준선. OCHuman 수치는 정답 박스 조건이므로 우리 자동 박스 조건과 직접 비교하지 않는다.
- BUCTD(Zhou et al., ICCV 2023): 겹침 장면 상향+하향 결합, OCHuman 48.5 AP 보고.

Sources: [BBoxMaskPose GitHub](https://github.com/MiraPurkrabek/BBoxMaskPose), [BMPv2 arXiv 2601.15200](https://arxiv.org/html/2601.15200),
[ViTPose++ arXiv 2212.04246](https://arxiv.org/pdf/2212.04246), [BUCTD arXiv 2306.07879](https://arxiv.org/pdf/2306.07879),
[ViTPose HF model](https://huggingface.co/usyd-community/vitpose-plus-small), [Sapiens arXiv 2408.12569](https://www.arxiv.org/pdf/2408.12569),
[SimpleCID](https://link.springer.com/article/10.1186/s13634-026-01347-7)

## 5. 주석 후 실행

```powershell
& '.venv-topdown\Scripts\python.exe' -B tools\two_athlete\eval_infer_v77.py --action gtbox --annotations data\annotations\eval_v79
& '.venv\Scripts\python.exe' -B tools\two_athlete\eval_v80.py --output data\derived\two_athlete\eval_v80_results
```
