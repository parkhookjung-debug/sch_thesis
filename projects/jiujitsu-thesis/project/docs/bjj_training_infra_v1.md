# BJJ 학습 경로 및 체크포인트 재개 v1

완료: 2026-09-18. 프로젝트: `D:\Assign\JIUJITSU`.

## 이번에 완료한 것

검토 데이터 입력 검사, 실제 MaskPose 관절 예측부 학습, optimizer/난수 상태 저장 및 재개 기능을 구현했다. **공식 모델에서 실제 역전파와 가중치 갱신을 수행했지만, 사용한 데이터는 절차적으로 만든 합성 점 영상뿐이다. BJJ 영상 학습은 0스텝이다.**

- 합성 학습 2스텝을 실행하고 종료한 뒤 2스텝을 재개했다.
- 같은 초기 조건으로 별도 폴더에서 4스텝을 연속 실행했다.
- 최종 head 가중치, optimizer 상태, Python/NumPy/Torch 난수 상태, 전체 손실 이력, step 및 provenance가 정확히 일치했다.
- 특징 추출부 가중치는 변하지 않았고, 관절 예측부 가중치는 실제로 변했다.
- 완료 스냅샷 재실행 시 추가 학습 없이 무결성 확인 후 종료했다.
- 실제 공개 BJJ 후보 파일을 reviewed 경로에 넣었을 때 모델 생성/학습 전에 거부했다. 거부 실행 폴더는 비어 있으며 checkpoint는 생기지 않았다.
- 전체 **232테스트 통과**: 추적/포즈/학습179, 데이터53. 신규 데이터/재개 검사25개, 상태 비교5개 포함.

이것은 학습 인프라 검증이다. 주짓수 관절 정확도, A/B 추적 성능, 임상 위험 탐지 성능 개선을 측정한 결과가 아니다.

## 모델 범위

기존 `adaptation_draft_v1.json`의 MaskPose 기준 모델을 연결했다. PMPose 확률 head 전체나 영상 추적기를 학습한 것은 아니다. MaskPose의 공식 UDPHeatmap codec, affine 변환, HeatmapHead 및 KeypointMSELoss를 재사용했다. 별도 손실/포즈 엔진을 새로 만들지 않았다.

| 설정 | 값 |
| --- | --- |
| 기반 모델 | MaskPose-s-1.1.0 공식 가중치, 기존 SHA256 검증 |
| 학습 대상 | head 2,628,375개 파라미터만 |
| 특징 추출부 | 고정, eval mode, 특징 캐시 |
| BatchNorm | running statistics 고정, 학습 가능한 head 파라미터에는 gradient 허용 |
| 입력 | 192x256, 선수별 박스, RGB 정규화는 공식 전처리 |
| 목표 | 보이는 COCO17 관절만, body23 추가6점은 가중치0 |
| 마스크/증강 | 없음. mask-conditioned 학습 및 확률적 증강 미구현 |
| optimizer | AdamW, lr=1e-5, weight_decay=0, grad clip=1.0 |
| 배치/순서 | 1, train 행 순환, validation은 각 step 후 loss만 계산 |
| 실행 | 전용 `.venv-maskpose` CPU, threads4, seed719, 결정론적 연산 |
| 제한 | 총1~100스텝의 제한된 경로, 기본4스텝/한 번에2스텝 |

추가6점의 출력 채널 gradient가 0인지 실제 실행에서 확인했다. 공유 head 특징이 바뀌므로 라벨 없는 출력까지 학습/검증됐다는 뜻은 아니다. 뒤꿈치/발가락 출력은 여전히 없다.

이번 코드는 전체 학술 실험용 trainer 완성본이 아니다. full-backbone fine-tuning, PMPose adaptation, mask-conditioned learning, GPU 학습, 대규모 batch/dataloader, augmentation, scheduler, early stopping, best-model 선택, 독립 PCK/OKS 및 선수 소유권 평가는 아직 없다. 현재 CPU 방식은 작은 검토 데이터로 첫 학습 동작을 확인하는 기준 경로다.

## 데이터 승인 검사

기존 `training_readiness.py`의 검토 및 그룹 누수 검사를 재사용하고 다음을 추가했다.

- `dataset_kind=reviewed_bjj`, `schema_version=1`, 비어 있지 않은 train/validation 행이 필요하다.
- `usage_cleared`, `image_verified`, `labels_reviewed`, `group_verified`는 실제 boolean true여야 한다. 문자열 "true"는 거부한다.
- `task=body_pose_no_mask`, `label_origin=human_reviewed`만 지원한다. 자동 후보/합성 fixture를 reviewed 데이터로 직접 넣을 수 없다.
- `athlete_id`, 검토자 ID, 검토 근거, 이용 근거, 그룹 ID 목록을 요구한다.
- 동일 group/athlete ID 또는 동일 이미지 SHA256이 split을 넘으면 거부한다. 선수 둘이 같은 train 이미지에 있는 것은 허용한다.
- 이미지 경로는 지정 data root 내부 상대 경로여야 한다. SHA256, 실제 decode 크기, 박스 범위, 관절 좌표 유한값/범위를 확인한다.
- 가려진 점/화면 밖 점/미주석 점은 xy=null과 가중치0. 모델 score를 visibility나 정답 좌표로 사용하지 않는다.
- test 행은 데이터 계약/파일 무결성 검사만 하며 모델 입력이나 손실 계산에 사용하지 않는다.

이 검사는 메타데이터와 입력 계약 검사다. reviewer ID나 true 플래그만으로 실제 전문가 검토, 저작권 승인, 올바른 해부학적 정답을 증명하지 않는다. 동일 선수의 다른 ID, 유사 프레임/리플레이, 동기화 카메라 누수는 올바른 그룹 등록과 사람 검토가 필요하다.

## 현재 실제 자료 상태

`data/external/vicos_bjj_v1/subset_v1/candidates.json`을 감사한 결과 이미지12개 중 기존 readiness 통과는 **0개**다. 이용 승인, 관절/소유권 검토, 그룹 확인, split 지정 등이 남아 있다. 기존 task가 mask-conditioned이므로 mask 검토 누락도 표시되지만, 이번 no-mask trainer로 전환하더라도 나머지 검토가 자동 면제되지는 않는다.

원래 candidates 파일, 기존 전문가 작업 파일, source 목록 및 가상환경은 변경하지 않았다. 실제 영상의 관절을 AI가 임의로 정답으로 채워 학습하지 않았다. reviewed 경로의 실제 BJJ end-to-end 학습은 미실행이다.

## 입력 형식

빈 양식은 `config/bjj_head_manifest_template_v1.json`이다. 의도적으로 `rows=[]`이며 그대로 학습하면 거부된다. 행마다 **원본 프레임의 한 선수**를 나타낸다.

| 필드 | 내용 |
| --- | --- |
| `sample_id`, `athlete_id` | 고유 표본 ID, split을 넘겨 재사용하지 않는 실제 선수 ID |
| `image_file`, `image_sha256`, `width`, `height` | data root 내부 상대 경로와 원본 검증값 |
| `bbox_xyxy` | 원본 픽셀 좌표의 `[x1,y1,x2,y2]`, 영상 안의 양수 면적 |
| `split` | train / validation / test |
| `group_ids` | 경기/선수/동기화 뷰/리플레이 등 공유 그룹 ID 목록 |
| `task`, `label_origin` | `body_pose_no_mask`, `human_reviewed` |
| `usage_cleared`, `image_verified`, `labels_reviewed`, `group_verified` | 검토가 끝난 경우에만 true |
| `reviewer_ids`, `review_reference`, `usage_reference` | 검토자 ID 목록, 주석 이력/이용 확인의 추적 가능한 참조 |
| `keypoints` | COCO17 순서의 정확히17개 항목, 각 항목 `{visibility, xy}` |

`visibility`는 visible / occluded / out_of_frame / unlabeled 중 하나다. visible만 원본 픽셀의 `[x,y]`를 가지며 나머지는 null이다. 가시 관절이 하나도 없는 표본은 거부한다. COCO 순서는 코, 왼눈/오른눈, 왼귀/오른귀, 왼어깨/오른어깨, 왼팔꿈치/오른팔꿈치, 왼손목/오른손목, 왼엉덩이/오른엉덩이, 왼무릎/오른무릎, 왼발목/오른발목이다. 좌우는 해부학적 좌우다.

기존 검토 UI에서 이 manifest로 자동 export하는 연결은 아직 없다. 검토 완료 기록을 변환하는 adapter를 후속 단계에서 추가할 수 있다. 검토되지 않은 관절은 빈 항목으로 유지해야 한다.

## 코드 및 실행

- `tools/two_athlete/bjj_training_data.py`: reviewed manifest/visible-only targets/합성 fixture/기존 후보 readiness 감사.
- `tools/two_athlete/bjj_head_train.py`: 공식 모델 head 학습과 원자적 optimizer checkpoint/resume.
- `tools/two_athlete/bjj_training_audit.py`: 합성 대조의 정확한 상태 비교와 후보 준비 상태 감사.
- `test_bjj_training.py`, `test_bjj_training_audit.py`: 신규 테스트30개.

이미 완료한 합성 실행은 다음 명령으로 **추가 optimization 없이** 검증한다. 프로젝트 루트 PowerShell 기준:

```powershell
& .\.venv-maskpose\Scripts\python.exe -B data\derived\two_athlete\training_smoke_v1\bjj_head_train.py --mode smoke --steps 4 --output data\derived\two_athlete\training_smoke_v1
& .\.venv-maskpose\Scripts\python.exe -B data\derived\two_athlete\training_smoke_direct_v1\bjj_head_train.py --mode smoke --steps 4 --output data\derived\two_athlete\training_smoke_direct_v1
& .\.venv-maskpose\Scripts\python.exe -B tools\two_athlete\bjj_training_audit.py
```

새 reviewed 실행의 CLI 형식은 `--mode reviewed --manifest <검토된 JSON> --data-root <원본 루트> --steps <1~100> --max-steps-per-run 2 --output <새 폴더>`다. 이 문서의 형식은 실행 완료 기록이 아니며, 현재 검토된 JSON은 없다. 같은 output/코드/데이터/전체 step 설정으로 다시 호출하면 남은 스텝만 처리한다. 설정이 바뀌면 새 output을 사용한다.

## 저장과 실험 결과

`training_smoke_v1`: 합성2+2, `training_smoke_direct_v1`: 합성4 연속. 각각4스텝이므로 이번 인프라 검증에서 실제 optimizer 호출은 합계8회지만 **BJJ optimizer 호출은0회**다. 각 폴더의 `step_00001.pt`~`step_00004.pt`는 head/optimizer/RNG/history를 포함한다. 고정 backbone은 base 모델 해시로 참조하며, 저장 파일은 standalone 전체 모델이 아니다. 합성으로 갱신된 head를 BJJ 추론 기본 모델에 적용하지 않았다.

| 항목 | 결과 |
| --- | --- |
| 특징 추출부 | 변경 없음 |
| 초기 head fingerprint | `d3ff0d790e1568fc57e15870c1adc560df4c43ac8f2bab660eecef5da65ff143` |
| 두 실행 최종 head fingerprint | `c0ac2ff3f838e90d68c85b88fe29102658ed063a0870f1ee5eebbdf3d29917b1` |
| 첫/넷째 step의 train loss | 0.00253335 / 0.00250153 (서로 다른 합성 train 표본) |
| 2+2 대 4 비교 | head/optimizer/RNG/history/step/provenance 전부 일치 |
| 실제 포즈 정확도 | 미측정 |

합성 heatmap loss 변화는 사람 포즈 학습이나 일반화의 증거가 아니다. head 가중치 갱신과 재개 코드가 동작한다는 것만 확인한다. CPU/고정 환경에서의 정확한 일치이며 다른 장비/패키지에서도 bit-exact를 보장하지 않는다. Torch의 TypedStorage deprecated 경고는 발생했지만 실행/검증은 성공했다.

SHA256:

- 재개 progress: `7bf5a6ee7292e174ecc86ece2fcf9d4941af92166f0cb6fba3249a8b98e74c4f`
- 연속 progress: `14f293a8caf2d8aa7d71de86d6eaa2689f06efcae01d0d439ae1d8e3755f497a`
- `training_infra_audit_v1/audit.json`: `6df6b951a8a43ea276c1564117222fb1dcd1d50d0cad417b2e35a3858e8b69e0`

checkpoint는 임시 파일+fsync+replace 후 최신 progress를 원자적으로 갱신한다. 재개 시 최신 state 해시를 확인한 뒤 `weights_only=True`로 읽는다. 코드/패키지/데이터/모델/설정 불일치, 손상 파일 또는 남아 있는 run lock은 자동 우회하지 않는다. 중단으로 commit되지 않은 다음 step 파일이 남으면 마지막 committed progress에서 해당 step을 다시 계산할 수 있다. 실제 강제 전원 종료 테스트까지 수행한 것은 아니다.

## 다음 단계

이번 인프라 단계는 완료했다. 다음은 **검토 완료 주석을 위 manifest로 내보내는 adapter와 별도 경기/선수 validation 분할**을 연결하는 단계다. 실제 사용 승인과 관절 소유권/가시성 검토는 사람이 수행해야 한다. 검토를 기다리는 동안 변환·누수·누락 처리 코드는 준비할 수 있으나, 자동 후보의 true 플래그를 일괄 올려 실제 학습을 시작하지 않는다.

현재 자동 두 선수 인식, 가림 복구, 시간 추적 문제는 해결되지 않았다. 관절각 및 부상 위험 계산도 보류한다. 이번 산출물은 그 문제를 학습으로 개선할 수 있는 실행 경로이지, 개선된 BJJ 모델이 아니다.
