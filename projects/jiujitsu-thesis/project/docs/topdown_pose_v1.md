# 선수별 박스 보조 Whole-Body 포즈 실험 v1

작성: 2026-09-14. 단일 카메라 개발용 영상의 3개 장면, 선수별 입력 박스 6개에 한정한 가능성 점검.

## 결론

검출기를 건너뛰고 지정한 선수 영역을 직접 입력해 무릎·발목·뒤꿈치·발가락 후보를 얻는 실행 경로를 마련했다. 그러나 박스를 제공해도 몸이 겹쳐 구르는 장면의 선수별 하지 추정은 불안정했다. 사람이 영역을 알려주는 것만으로 해결된다고 볼 수 없다.

이번 박스는 **AI 보조자가 원본을 보고 지정한 개발용 근사 박스**다. 인간 전문가 주석이나 정확한 선수 영역 정답이 아니다. 박스 안에 상대 선수와 관중이 포함되고, 라이브러리의 1.25배 padding 및 종횡비 보정으로 문맥이 더 넓어진다. 보조 조건을 자동 검출/추적 성공으로 표현하지 않는다.

이전 YOLO와 모델도 다르므로 검출기 제거만의 인과 효과나 성능 향상률을 계산할 수 없다. 다음 판단은 이 조건에서 나타난 실패 관찰에 한정한다.

## 모델과 환경

- 모델: DWPose/RTMPose-l, COCO-WholeBody+UBody, ONNX, 입력 192x256, 출력 133점. 공식 [rtmlib 모델 목록](https://github.com/Tau-J/rtmlib)과 [DWPose 연구](https://arxiv.org/abs/2307.15880)를 참고했다. 이들 자료의 일반 벤치마크 성능을 BJJ 성능으로 옮겨 쓰지 않는다.
- 검출기를 호출하지 않고 고정 커밋의 [RTMPose bbox 입력 API](https://github.com/Tau-J/rtmlib/blob/03a1693e59e4f7cd84582c0fb30459b3bf18ad42/rtmlib/tools/pose_estimation/rtmpose.py)에 박스 A/B를 제공했다. 각 박스에 포즈 하나를 반환하는 구조이므로 출력 두 개가 실제 두 선수 인식 성공을 의미하지 않는다.
- rtmlib commit: `03a1693e59e4f7cd84582c0fb30459b3bf18ad42`. 소스는 vendor에 고정하고 수정하지 않았다.
- ONNX SHA256: `370c6d5777f4b496f718468ef718fe7d4d0f9acbeb7bc6757e0ba80dd692b2d1`.
- 공식 제작자 [모델 보관소의 고정 revision](https://huggingface.co/Tau-J/RTMPose/tree/cd4d7095f5cfc9cfc4f46289bee91ea4a1e1d9fd)에서 약 125MB 압축 파일을 받았고 원격 LFS SHA256과 대조했다. 상세 출처는 `data/derived/two_athlete/topdown_setup.json`에 보존했다.
- `.venv-topdown`을 새로 만들어 CPU ONNXRuntime을 사용했다. 기존 `.venv-tracking`의 패키지는 변경하지 않았다. 재현용 버전은 `tools/two_athlete/requirements-topdown.txt`에 고정했다. pip check 통과.
- 코드 라이선스는 vendor LICENSE에 보존했다. 코드 라이선스만으로 모델/학습 데이터/영상의 상업 이용이나 재배포 권한까지 확보됐다고 해석하지 않는다. 현재 범위는 로컬 탐색 연구다.

## 전처리 및 출력 계약

모델 압축 파일의 pipeline.json에 `to_rgb=true`, padding 1.25, 입력 192x256이 명시돼 있다. 고정 rtmlib 코드는 정규화 과정에서 채널을 바꾸지 않으므로 원본 OpenCV BGR을 RGB로 변환한 후 입력했다. 모델 입력 tensor 차원이 `[batch, 3, 256, 192]`인지 확인했다.

실제 affine 입력 이미지, center/scale을 함께 저장해 사람이 지정한 박스와 모델이 실제로 보는 영역을 구분했다. 검은 여백은 프레임 밖 padding이며 가려진 신체 복원이 아니다. 좌표는 라이브러리가 원본 픽셀로 복원한 값을 그대로 보존하고 추가 박스 offset을 적용하지 않았다.

[COCO-WholeBody 정의](https://github.com/open-mmlab/mmpose/blob/main/configs/_base_/datasets/coco_wholebody.py)에 따라 좌우 hip/knee/ankle 및 big_toe/small_toe/heel의 12개 후보를 별도로 추출했다. OpenPose 순서 변환은 끄고 사용했다.

- `target_athlete_id`: 입력 박스가 겨냥한 선수. 출력 소유권 검증과 다름.
- `athlete_id=null`, `identity_verified=false`, `association_decision=abstain` 유지.
- `raw_xy`와 원시 model_score 보존. 화면 밖 좌표나 score<=0은 candidate_xy=null이며 가장자리로 강제 보정하지 않음.
- 모든 점의 `visibility=unverified`, `owner_verified=false`, `measurement_eligible=false` 유지.
- model_score는 SimCC 출력 점수이지 실제 가시성/신원/정확성의 보정된 확률이 아니다. 범위를 임의로 0~1로 자르지 않았다.
- 그림의 score>=0.3은 표시 기준일 뿐 관절 측정 승인 조건이 아니다. YOLO confidence나 CoTracker visibility와 직접 비교하지 않는다.
- 정답/관절각/발 방향/위험 점수는 생성하지 않았다.

## 결과

| 프레임 | 장면 선택 이유 | A 표시 후보/12 | B 표시 후보/12 | 두 박스 추론 시간 |
| --- | --- | --- | --- | --- |
| 30 | 상대적으로 분리된 1.001초 | 12 | 12 | 약 0.127초 |
| 120 | 구르며 겹치는 4.004초 | 11 | 2 | 약 0.126초 |
| 180 | 다시 펼쳐지는 6.006초 | 9 | 12 | 약 0.092초 |

CPU 호출 시간은 모델 로딩, 파일 처리와 렌더링을 제외한다. 실시간 전체 파이프라인 성능이 아니다. 표시 후보 수는 실제로 보이거나 정확한 점 수가 아니다.

개발용 시각 검토에서는 프레임 30에서 두 입력이 서로 다른 하지 후보 집합을 산출했다. 프레임 120의 실제 affine 입력에는 두 선수가 함께 들어가며, A 대상 하지 후보가 전경 상체 영역과 겹치는 등 소유권 및 해부학적 위치를 확립하지 못했다. 프레임 180에서는 A의 왼발 후보가 손/전완 부근에 놓이는 의심 사례가 있어 전문가 확인 대상으로 기록했다. 이 관찰은 독립 정답이나 확정된 해부학적 오류 통계가 아니다.

두 입력의 같은 이름 후보 간 거리도 진단용으로 저장했다. 20px 이내 후보 수는 접촉, 예측 중복, 오차 모두의 영향을 받을 수 있으므로 ID 판정이나 정확도 계산에 사용하지 않는다.

## 검증과 재개

새 테스트 6개를 추가했다. 추적 도구 60개, 데이터 도구 53개로 총 113개 통과. 새 환경에서도 새 6개 테스트와 의존성 검사를 통과했다. 독립 전문가 정답은 0개다.

한 장면씩 1+1+1로 실행해 체크포인트를 저장했다. 원본 이미지, 모델, 개발 박스, 참조 manifest, 코드 및 결과 파일 해시를 검증한다. 마지막에 보존된 runner_snapshot.py로 재실행하여 모델 로딩/추론 없이 완료 결과 검증 후 종료함을 확인했다. 코드/입력 변경 시 새 출력 폴더를 사용한다. 기존 전문가 작업 파일과 이전 결과는 변경하지 않았다.

```powershell
Set-Location 'D:\Assign\JIUJITSU'
& '.\.venv-topdown\Scripts\python.exe' -B 'tools\two_athlete\topdown_pose_probe.py' --source 'data\derived\youtube_smoke\hC6CdluNUy8\source.mp4' --packet 'data\derived\two_athlete\pose_reacquisition_v1\raw_review' --boxes 'tools\two_athlete\topdown_boxes_v1.json' --model 'data\derived\two_athlete\models\rtmpose_dw_l_256x192\end2end.onnx' --vendor 'data\derived\two_athlete\vendor\rtmlib' --output 'data\derived\two_athlete\topdown_pose_v1' --max-samples 1
```

코드 변경 후 과거 실험 확인에는 위 runner 경로를 결과 폴더의 runner_snapshot.py로 바꾸고 함께 보존한 recovery_probe.py를 유지한다. 출력 폴더에 이미 complete 결과가 있으므로 위 명령을 다시 실행해도 재추론하지 않는다.

## 다음 단계

모델을 바꿔 가며 표시 점 수만 비교하는 대신, 소규모 독립 검토로 선수 소유권·해부학적 좌우·관측 가능성을 먼저 확정할 필요가 있다. 준비된 원본 주석을 입력/검수할 도구와 소수의 합의된 랜드마크를 마련한 후, 같은 모델에서 전문가 영역 입력과 자동 영역 입력을 비교해야 원인을 더 명확히 분리할 수 있다.

관절각 산출은 검증된 동일 선수/동일 다리의 관측점이 확보된 구간에만 연결한다. 밀착·가림 구간은 추측 좌표를 측정값으로 채우지 않고 보류한다. 이번 단계만으로 자동 두 선수 추적이나 위험 동작 탐지를 완료했다고 주장하지 않는다.
