# 공개 약한 라벨 학습 및 캐시 실험 v1

기록일: 2026-09-21. 프로젝트: `D:\Assign\JIUJITSU`.

## 사용자 우선순위

논문, 포스터, PPT 작성은 보류한다. 단일 카메라 영상에서 두 선수와 하지의 인식 성능 및 계산 효율을 먼저 개선한다. 사용자에게 매번 관절 정답을 작성하게 하는 것을 학습 실행의 필수 조건으로 두지 않는다. 다만 사용자 답지 없이 학습할 수 있다는 것과 독립 정답 없이 정확도 향상을 증명할 수 있다는 것은 다르다.

## 이번에 실제로 실행한 것

- 기존 ViCoS 바닥 BJJ 이미지 5장, 인물 표본 10개를 재사용했다. 새 데이터/모델 다운로드는 없다.
- `config/weak_crop_review_v1.json`에 개발자가 지정한 선수 crop과 채택/보류 점을 기록했다. 비블라인드 개발 검토이며 전문가 정답이나 소유권 검증이 아니다.
- 공개 좌표 170개 중 약한 감독에 96개를 선택했다. 하지 좌표는 60개 중 16개다. 50/50 표본의 하지 12개는 소유권 불확실성 때문에 모두 보류했다.
- 원본 및 좌우 반전으로 20개 입력을 만들고 공식 MMPose 전처리/UDP target 및 loss에 연결했다. 모델의 추가 6개 채널은 공개 라벨로 감독하지 않는다.
- 기본 MaskPose-s-1.1.0의 backbone과 BatchNorm 통계를 고정하고 head를 **40회 실제 업데이트**했다. 10회 실행 후 체크포인트에서 30회를 이어 실행했다.
- 학습 입력 20개의 backbone 특징과 기본 모델 heatmap을 캐시에 저장했다. 이후 업데이트에서는 backbone 특징을 다시 계산하지 않는다.
- 기존 사용자 영상 2개, 고정 개발 장면 6개의 원본 예측을 재사용하고 학습 모델로 12개 포즈를 새로 추론했다. 여섯 비교 그림을 모두 시각 점검했다.

## 학습 경로와 보호 조건

`tools/two_athlete/publisher_weak_data.py`, `weak_loader_probe.py`, `weak_loader_audit.py`가 약한 데이터 경로다. `weak_adaptation.py`가 캐시 학습과 고정 장면 비교를 수행한다.

`config/weak_training_scope_v1.json`은 별도 `local_publisher_weak_experiment` 경로를 정의한다. ViCoS의 CC BY-NC-SA 4.0 조건과 출처를 기록하고 지역 비상업 연구 실험으로 제한한다. 외부 배포/상업적 이용에 대한 포괄적 허가를 뜻하지 않는다. 기존 공개 후보를 승인된 전문가 정답으로 변경하지 않고 `reviewed_bjj` 학습 gate도 변경하지 않았다.

학습 데이터는 `ViCoS_BJJ:unresolved_subject_pool` 하나로 취급한다. 선수/경기 독립 분할이 확정되지 않아 validation/test로 사용하지 않는다. 공개 score는 확률이 아니므로 1보다 큰 유한값도 원값을 보존한다. visibility와 전역 선수 ID는 미확정 상태를 유지한다.

선택 채널에는 공식 KeypointMSE를, 미선택 COCO17 채널에는 기본 모델 heatmap 보존 loss를 가중치 0.1로 적용했다. 후자는 약한 공개 좌표 감독이 아니라 출력 보존 정규화다. 따라서 미선택 COCO17 채널의 gradient가 전부 0이라고 주장하지 않는다. 추가 6개 출력 채널은 두 loss에서 모두 제외하고 gradient가 0인지 검사했다. 공유 head 특징이 변하므로 추가 채널의 예측값까지 불변임을 뜻하지는 않는다.

고정 설정: CPU 4 threads, seed 921, batch 1, AdamW lr 1e-5, weight decay 0, gradient clip 1, checkpoint 간격 10. 20입력씩 섞은 순회를 두 번 수행했다.

## 측정 결과

| 항목 | 실제 결과 | 해석 |
| --- | ---: | --- |
| 동일 학습 풀 weak loss, 전 | 0.00078484236 | 독립 평가가 아님 |
| 동일 학습 풀 weak loss, 후 | 0.00075046517 | 약 4.38% 감소, 정확도 개선율이 아님 |
| 특징 및 teacher 계산 합계 | 1.394초 | 파일 I/O, 로딩, 검증 시간 제외 |
| 40회 head update 계산 합계 | 1.681초 | 전체 실행 시간 또는 실시간 FPS가 아님 |
| update 계산 시간 중앙값 | 0.0413초 | 캐시된 20입력에 한정 |
| 기존 대비 하지 좌표 변화 중앙값 | 0.0631px | 위치 변화량이지 오차 감소가 아님 |
| 기존 대비 하지 좌표 변화 최대 | 131.371px | 아래 이상 사례 참고 |
| 독립 정확도 / ID 추적 성능 | 미측정 | 정답 및 자동 ID 평가 없음 |

비교 대상은 `msa-iDEgKUs`의 51/204/434 프레임, `goucySLD3Os`의 42/169/359 프레임이다. 기존 개발자 crop을 고정했고 `no_mask`, flip-test 조건으로 비교했다. 이 결과는 자동 선수 검출이나 지속 ID 유지 성능이 아니다.

모든 그림의 비블라인드 개발 점검에서 기존 선수 간 관절 혼동과 가림 불확실성이 남았다. 10px보다 크게 변한 하지 후보는 `goucySLD3Os`, frame 359, 입력 A의 COCO15(왼발목) 하나였다. 좌표가 (322.8819, 813.1532)에서 (437.3443, 877.6257)로 이동했고 두 발목 후보가 가까워졌다. 소유권/해부학적 좌우 정답이 없어 이것을 개선이나 확정된 악화로 판정하지 않는다.

**결론: 학습 경로와 캐시 재사용은 작동했다. 현재 5장/40회 실험으로 두 선수 인식 개선은 입증하지 못했다. 새 head를 기본 추론에 적용하지 않는다.** 캐시 없는 동일 작업의 end-to-end 대조 실행은 없으므로 전체 속도 개선 배수도 보고하지 않는다.

## 전처리 감사

`weak_loader_v1`과 `weak_loader_audit_v1`에 입력/target/weight/그림을 보존했다. 20변형 입력을 모두 시각 점검했다. 선수 crop 간 IoU는 0.6075~0.7312여서 crop만으로 상대 선수를 제거하지 못한다.

반전된 선택 target heatmap의 최대 절대차는 4.95e-6, 정규화 RGB 입력의 최대 절대차는 0.087535였다. 마스크 인덱스 교환은 정확히 일치했지만 resampling된 입력이 bitwise 동일한 것은 아니다. 전처리 단계의 dummy heatmap gradient 검사는 실제 모델 학습 횟수에 포함하지 않는다.

초기 loader preflight는 vendored `mmpose`를 설치 배포판으로 조회해 실패했다. 모델 업데이트나 진행 상태 생성 전에 실패했고 수정 후 완료했다. 모델 코드의 vendor commit으로 버전을 확인한다.

## 검증 및 보존

- 전체 **361개 테스트 통과**: 추적 도구 308개, 기본 도구 53개. 학술 정확도 수치가 아니다.
- 이번 경로에 loader 18개, adaptation 7개 테스트를 추가했다.
- 합성 작은 head의 2+2 재개 대 4연속 결과 일치를 검사했다. 실제 MaskPose는 10+30 재개 완료이며 실제 모델 40연속과의 bitwise 대조까지 수행한 것은 아니다.
- 완료된 학습 snapshot을 다시 실행해 모델 로딩/추론/추가 optimizer 없이 파일 무결성을 검증했다.
- 기본 모델 파일 및 두 전문가 `head.json`의 해시는 이전과 일치했다. 원본 이미지와 전문가 정답을 대필/수정하지 않았다.
- 원래 모델 SHA256: `2ace4a217ca9182d88278c5e5dbd4e66688cac0c6a28030c0e2c9fd1ba804100`.
- BBoxMaskPose vendor commit: `49a070a6f8396147323b1c4959474077dbe2ce8e`.

결과 폴더: `data/derived/two_athlete/weak_adaptation_v1`. 핵심 파일은 `summary.json`, `progress.json`, `features.pt`, `step_00040.pt`, `comparison_00..05.json/.jpg`다. 코드 및 설정 snapshot과 각 결과 해시를 보존했다. 완료 폴더에 다른 설정의 실험을 섞거나 기존 결과를 덮어쓰지 않는다.

완료 상태의 무최적화 검증:

```powershell
Set-Location 'D:\Assign\JIUJITSU'
& .\.venv-maskpose\Scripts\python.exe -B data\derived\two_athlete\weak_adaptation_v1\weak_adaptation.py --max-steps 1
```

## 다음 성능 실험

같은 5장에 반복 횟수만 늘리는 것을 우선하지 않는다. 약한 하지 감독이 16점뿐이고 겹치는 crop 안에서 선수 소유권을 구분하는 신호가 부족하다. 다음 단계는 공개 접촉 데이터에서 선수별 소유권 근거가 있는 표본을 확대하고, 출처의 라벨 생성 방식 및 선수/경기 그룹을 보존한 별도 실험 묶음을 만드는 것이다. 합성 상대 가림/배경 억제 같은 증강도 근거 있는 소유권 표본을 확보한 다음 대조한다. 이는 다음 제안이며 이번에 실행한 방법으로 세지 않는다.

자동 제안으로 개발 부담을 줄일 수 있지만 자동 포즈의 confidence만으로 자신의 오답을 정답화하지 않는다. 개발용 자동 선별과 최종 독립 평가를 분리한다. 기존 CoTracker3 6초, 광류, 마스크 강도 및 포즈-마스크 재분석 실험의 실패를 읽고 같은 조건을 새로운 방법처럼 반복하지 않는다. 전문가 검토는 정확도 측정의 별도 트랙으로 병행하되 모든 개선 작업을 주석 완료까지 멈추지 않는다.

## 근거

- [ViCoS BJJ 공식 자료](https://www2.vicos.si/resources/jiujitsu/): 데이터 구성, 자동 포즈와 이용 조건. Hudovernik and Skocaj, Video-Based Detection of Combat Positions and Automatic Scoring in Jiu-jitsu, MMSports 2022.
- [BBox-Mask-Pose 논문](https://arxiv.org/abs/2412.01562): 사용 모델 계열. 이번 head-only 약한 학습을 논문 전체 방법 재현으로 해석하지 않는다.
- [Harmony4D 논문](https://arxiv.org/abs/2410.20294): 접촉 데이터 적응의 관련 근거. 이 보고서의 40회 학습에 Harmony 표본을 사용하지 않았다.

논문의 성능 수치를 이 프로젝트의 결과로 가져오지 않는다. 임상 부상 확률, 인대 변형률, 토크 및 실제 3D 관절 회전은 산출하지 않았다.
