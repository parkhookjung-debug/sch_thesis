# PAVE-Net 실행 조건 확인 및 DETRPose 비교

실행일: 2026-09-19. 프로젝트: `D:\Assign\JIUJITSU`.

## 이번 단계의 결론

**PAVE-Net 추론은 실행하지 못했다.** 공식 코드와 기존 환경/저자 vendored 의존성 경로의 import를 각각 검사하고 실패 근거를 저장했다. 환경 이식·컴파일 전체를 시도하거나 Windows 실행 불가능을 입증한 것은 아니다. 사전 계획에 따라 DETRPose-L로 제한된 구조 비교를 실행했다.

**DETRPose-L은 3영상9장면 × 전체/공동 영역 = 18회 비교를 완료했다.** 덜 겹친 장면에서는 두 선수 몸통에 대응하는 후보가 보이지만, 깊은 밀착의 선수 소유권·하지 분리는 해결되지 않았다. 정확도/ID 추적 향상은 미입증이다. 비교 전에 어댑터 계약 오류로 중단한 초기 forward 1회는 별도 기록이며, 이번 단계의 실제 model forward 총수는 19회다. 완료된 비교 자료는 18회다.

PAVE-Net 비디오 실험 완료, 시간 추적 검증, BJJ 학습 완료라고 해석하지 않는다. SAM 3D Body 접근 승인은 여전히 없음.

## PAVE-Net에서 확인한 사항

출처: [공식 저장소](https://github.com/zgspose/PAVENet), [AAAI 2026 논문](https://ojs.aaai.org/index.php/AAAI/article/download/38210/42172).

- 코드: `data/derived/two_athlete/vendor/PAVENet`, commit `3e55cd8560809cd0a0281f168710280dbd898e2f`. 원본 코드 수정 없음.
- 첫 시도: 기존 `.venv-maskpose`에서 공식 `demo/video_inference.py --help`. `ModuleNotFoundError: No module named 'mmcv.runner'`.
- 두 번째 시도: 이 프로세스에만 저자 `third_party/mmcv`, `third_party/mmdetection`, repo root를 PYTHONPATH로 지정. `ModuleNotFoundError: No module named 'mmcv._ext'`.
- 저자 코드에는 `MulFramesMultiScaleDeformableAttentionNumFrames3`, 다중 프레임 loader 등 수정된 연산/파이프라인이 포함되어 있다. 일반 MMCV 패키지 설치만으로 동일 구현이 된다고 가정할 수 없다. vendored mmdetection의 MMCV 범위는 1.3.17~1.6.0이다.
- 현재 프로세스 PATH에서 `cl`, `nvcc`를 찾지 못했다. 다른 위치의 설치까지 없다고 단정하지 않는다. 새 컴파일러/WSL/구버전 Torch를 설치하거나 정상 환경을 다운그레이드하지 않았다.
- 제공 ResNet50 설정의 `_base_` 두 경로는 `../../_base_`로 선언돼 실제 존재하지 않는 repo-root `_base_`를 가리킨다. 실제 파일은 `configs/_base_`에 있다. 이것은 정적 경로 검사 결과이며 import 단계에서 별도로 발견된 재현 전 수정 필요 사항이다.
- 공식 demo는 `--config`를 받는다. README 예시의 `--cfg`와 다르다. 출력은 중심 프레임 pose이고 persistent A/B ID가 아니다.
- 15점 형식이며 COCO17과 그대로 대응하지 않는다. 가중치 다운로드·모델 생성·joint mapping 확정·연속 프레임 추론은 미수행. Drive 링크를 웹 도구가 읽지 못한 사실을 공개 가중치가 없다는 근거로 쓰지 않는다.

실제 두 import 실패의 command/returncode/stdout/stderr 및 정적 경로 기록: `data/derived/two_athlete/pave_preflight_v1/audit.json`. 재현 기록기: `tools/two_athlete/pave_preflight.py`. 같은 audit 파일을 덮어쓰지 않도록 했다.

## DETRPose 실행 조건

출처: [저자 inference_only 코드](https://github.com/SebastianJanampa/DETRPose/tree/inference_only), [공식 가중치](https://huggingface.co/SebasJanampa/DETRPose_L_COCO).

- 코드: `vendor/DETRPose`, commit `da12e0cd29864b1d3a289c562c34d423371a4157` 고정, vendor 수정 없음.
- 모델: DETRPose-L COCO, 공식 HF revision `650309c6ecd23c495be4461ce2d2cebfae27220a`, gated=false 확인.
- safetensors 133,800,348 bytes. 공식 LFS SHA256과 다운로드 파일이 일치: `b5c2acd3dde633114ae6fbc9b2e7ef16e01735d0d34928c55e87cefc0566432c`.
- 내려받은 config SHA256: `fcf2edf6ef0d092aa03d80fb8b674345b2f2b73a887281ec66c744c9748ef749`. 실제 모델 생성에는 검토한 로컬 코드의 config/class를 사용하고 `strict=True`, `local_files_only=True`로 가중치를 로드했다. 누락/추가 weight를 묵인하지 않는다.
- 기존 `.venv-tracking` Torch2.11.0+cu128/torchvision0.26.0+cu128, RTX5070 Laptop GPU, float32 사용. 기존 가상환경 패키지 변경 없음.
- 부족한 의존성은 `runtime/detrpose_v1`에 `pip --target --no-deps`로 격리: omegaconf2.3.0, antlr4-python3-runtime4.9.3, loguru0.7.3, iopath0.1.10, portalocker3.2.0, huggingface-hub0.36.0, safetensors0.6.2, scipy1.17.1, tqdm4.67.1, win32-setctime1.2.0, pywin32 311. Windows 모듈 경로는 해당 프로세스에만 추가했다.
- 입력은 공식 inference 경로와 동일한 PIL RGB -> 640x640 bilinear resize -> ToTensor(RGB/255). RTMO처럼 종횡비 유지/padding하는 것이 아니라 정사각형으로 늘린다. 원본 너비/높이를 공식 postprocessor에 전달해 복원한다.
- 공식 `num_select=60`, 17개 body 관절. 실제 postprocessor는 top-k이며 이 실행 경로에 NMS는 없다. 공식 wrapper와 같이 pose score > .5만 선택하고 label 필터를 추가하지 않는다. class_label은 원시 값으로 저장한다.
- **개별 관절 confidence/visibility가 없다.** 좌표만 출력하는 모델에 임의 confidence=1을 채우지 않고 null로 보존한다. preview는 선택한 포즈의 화면 내 모든 관절을 표시하므로 RTMO의 관절 score 필터 그림과 점 개수로 비교하면 안 된다.
- 관절 좌표를 두 개 선수 ID로 강제 배정하지 않는다. athlete_id=null, identity_verified=false, joint_measurements=null. 발가락/뒤꿈치가 없으므로 foot 분석 모델이 아니다.
- 장면/ROI는 RTMO의 고정9개와 같고 기존 개발 박스 합집합+30px을 재사용했다. 자동 ROI가 아니며 개발 자료이지 held-out test가 아니다.

## 결과

후보 수는 관중/중복을 포함할 수 있다. 아래 수치는 정확도나 두 선수 recall이 아니다. 시각 관찰은 AI 개발자의 비블라인드 기록이며 독립 전문가 정답이 아니다.

| 영상/원본 프레임 | full / pair ROI 후보 | 개발 관찰 |
| --- | --- | --- |
| hC6CdluNUy8 /30 | 12 /11 | 두 선수 몸통 후보와 관중 다수가 함께 남음. |
| hC6CdluNUy8 /120 | 13 /8 | 몸이 겹치는 앞쪽 선수와 하지가 명확히 분리되지 않음. ROI에서도 배경 후보 다수. |
| hC6CdluNUy8 /180 | 11 /11 | 선수가 각각 포즈 후보로 나타나지만 관중과 복잡한 하지 배치가 남음. |
| msa-iDEgKUs /51 | 5 /3 | 몸통 두 개에 대응하고 ROI에서 앉은 선수 다리 후보가 이동. 정답 오차는 미측정. |
| msa-iDEgKUs /204 | 6 /2 | 두 몸통 위치의 후보, 깊이 접힌 다리/손 주변 연결의 모호함 지속. |
| msa-iDEgKUs /434 | 6 /3 | 전체에서는 붉은 선수 후보가 누락된 것으로 보임. ROI는 후보가 생기지만 상대 하지까지 연결되는 의심 사례. |
| goucySLD3Os /42 | 3 /2 | ROI의 두 후보 중 하나가 위쪽 배경에 대응. 후보2개를 두 선수 인식 성공으로 셀 수 없음. |
| goucySLD3Os /169 | 2 /2 | 위/아래 선수 몸통 후보는 있으나 양 조건의 하지 배치가 크게 다름. |
| goucySLD3Os /359 | 1 /0 | 전체도 한 후보, ROI는 score>.5 후보 없음. 심한 밀착에서 두 선수 확보 실패. |

9개 미리보기를 모두 확인했다. 결과를 본 뒤 임계값을 낮추거나 ROI를 조절해 성공 사례로 바꾸지 않았다. 마지막 ROI의 0개는 해당 threshold의 결과이지 모델 내부에 후보가 전혀 없다는 뜻은 아니다. raw top-k 배열을 남겼다.

## 초기 중단과 완료 폴더 구분

`detrpose_v1`은 초기 중단 결과다. 어댑터가 labels=0 하나만 허용했으나 공식 config는 num_classes=2였기 때문에 첫 full-frame forward 뒤 검사가 거부했다. 이 오류는 개발자 어댑터의 가정 오류이지 모델 설치/추론 실패가 아니다. 해당 시도는 완료 프레임0개이며 input PNG/코드/checkpoint를 보존했다. 원시 예측은 파일로 확정되기 전 중단돼 보존되지 않았다. 이 시도를 재개하지 않는다.

공식 wrapper와 일치하게 두 logit의 raw label을 보존하도록 수정하고 테스트를 추가한 뒤, 새 `detrpose_v2`에서 3+3+3 프레임 실행으로 **9/9 완료**했다. 모델/임계값/ROI는 변경하지 않았다. 성공 결과를 초기 시도와 합쳐 표본 수를 부풀리지 않는다.

각 장면의 원시 logits/keypoints 및 공식 후처리 scores/labels/xy `.npz`, 원본 좌표 JSON, 실제 입력 PNG, 미리보기 JPG, 코드 스냅샷, 원본/모델/코드/결과 해시가 저장됐다. 프레임마다 atomic checkpoint와 배타 lock 사용.

완료 스냅샷 무추론 검증:

```powershell
Set-Location 'D:\Assign\JIUJITSU'
& .\.venv-tracking\Scripts\python.exe -B data\derived\two_athlete\detrpose_v2\detrpose_probe.py --max-samples 3
```

실제 출력: `Complete DETRPose probe verified without inference.`

이 실행의 per-image forward/postprocess/raw-copy 측정은 0.034~0.502초, 18회 합계 약2.00초다. 모델 로드·파일 저장 제외, warmup 분리 없이 CPU copy까지 포함했으므로 정식 속도 benchmark나 RTMO와의 속도 비교가 아니다. PyTorch peak allocated 최고264,278,528 bytes 역시 전체 GPU 사용량/최소 VRAM 요구량이 아니다.

신규 decode 테스트10개 포함 도구250개 + 기본53개 = **303테스트 통과**. 빈 후보, threshold 경계, offset/배열 불변, class1 보존, 잘못된 shape·label·비유한 값, confidence/ID 미생성을 검증했다. 코드 검증 수치이며 연구 정확도가 아니다. 두 전문가 head 파일 SHA256은 이전과 동일하다.

## 다음 단계

이번에 계획했던 PAVE 실행 조건 확인과 DETRPose 제한 대조는 마쳤다. 단일 프레임 범용 모델을 계속 추가하는 단계는 일단 종료한다. **다음 우선순위는 실제 접촉 데이터로 도메인 적응을 준비하는 것**이다. 독립 주석이 없는 상태로 즉시 BJJ 학습을 시작하거나 자동 후보를 GT로 바꾸지 않는다.

사용자 다음 단계 승인 후 Harmony4D의 공식 라벨·이용조건·최소 공개 학습 단위부터 확인하고, 작은 접촉 동작 묶음의 입력/관절/분할 대응을 검증한다. 이미 있는 BJJ 전문가 주석 경로는 병행한다. 대형 archive 전체 다운로드나 새 유료 GPU 사용은 자동으로 진행하지 않는다.

PAVE는 별도 legacy 환경 구축 과제로 남는다. 저자 vendored 연산 빌드, 설정 경로, 15점 mapping, checkpoint 로딩을 검증한 뒤에만 비디오 모델로 비교한다. 이번 DETRPose 실행은 PAVE 또는 시간 정보를 이용한 모델의 대체 검증이 아니다. 기존 시스템의 자동 두 선수 추적·관절각·위험 점수는 여전히 미완료다.
