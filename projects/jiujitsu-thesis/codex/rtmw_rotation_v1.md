# 논문 기반 인식 개선 및 RTMW 회전 실험 v1

2026-09-15. 프로젝트: `D:\Assign\JIUJITSU`.

## 결론

**RTMW를 실제 실행했지만, 현재 세 표본에서 선수별 하지 인식이 개선됐다고 입증하지 못했다.** 밀착 장면의 소유권 혼동과 손/팔을 하지로 해석하는 문제가 남았다. 다음 우선순위는 **선수 마스크를 조건으로 학습된 포즈 모델의 분리 성능 검증**이다. 해당 모델을 이번에 설치/실행했다는 뜻은 아니다.

## 논문과 공개 구현

| 자료 | 확인한 근거 | 적용 방향과 한계 |
| --- | --- | --- |
| [RTMW, 2024](https://arxiv.org/abs/2407.08634) | 다양한 크기의 신체 부위를 위한 다중 스케일 구조와 증류 기반 Whole-Body 모델 | 공개 2D 모델을 이번에 실행. 일반 벤치마크 성능을 BJJ 정확도로 해석하지 않음. |
| [BBox-Mask-Pose / MaskPose](https://arxiv.org/abs/2412.01562) | 겹친 사람의 박스·마스크·포즈를 상호 조건화해 일관성을 개선 | 상대 팔다리가 섞이는 현재 실패에 관련됨. 마스크를 입력받도록 학습된 모델이 필요하며 일반 모델에 검은 배경만 씌우는 것과 다름. |
| [Video-Based Detection of Combat Positions and Automatic Scoring in Jiu-jitsu, 2022](https://www2.vicos.si/resources/jiujitsu/) | BJJ 동작/추적 자료. 공개 자동 추정 포즈는 사람이 선택했어도 정확성이 보장되지 않음 | 도메인 적응 후보. COCO-17에는 발가락·뒤꿈치가 없고 Heel Hook 부상 정답 자료도 아님. CC BY-NC-SA 4.0 조건 확인. |
| [Harmony4D, 2024](https://jyuntins.github.io/harmony4d/) | 밀착 상호작용을 동기화 카메라로 수집한 데이터 및 포즈/형상 자료 | 개별 영상을 단안 학습 입력으로 쓰는 방안을 검토. 우리 추론 조건은 단일 카메라 유지. 사이트 라이선스를 데이터 이용 허가로 대체하지 않고 별도 확인. |

공개 코드의 준비 상태:

- [MaskPose API 고정 commit](https://github.com/MiraPurkrabek/BBoxMaskPose/blob/49a070a6f8396147323b1c4959474077dbe2ce8e/pmpose/api.py): 마스크 입력과 body 가중치는 있지만 Whole-Body 가중치 URL은 `TBD`. 현재 발 포함 출력과 바로 교체할 수 있다고 가정하지 않는다. presence/visibility가 없는 경우 keypoint score로 대체하는 코드도 있으므로 실제 가시성으로 승인하면 안 된다.
- [BJJ 논문 재구현](https://github.com/ValterH/automatic-positions-detection-and-scoring-in-jiu-jitsu): ViTPose 기반 추적 코드가 있지만 README에 재현용 가중치/데이터 업로드 TODO가 남아 있다. 곧바로 쓸 BJJ 전용 학습 가중치를 확보했다고 보고하지 않는다.
- 이번에는 RTMW 공식 export와 고정 rtmlib만 실행했다. MaskPose 및 BJJ/Harmony4D 학습은 미실행. 아래 회전 입력은 우리 진단 설계이지 위 논문 방법의 재현 주장이 아니다.

## 실행 조건

- 원본: `data/derived/youtube_smoke/hC6CdluNUy8/source.mp4`, 1280x720. 개발용 영상이며 연구 이용 허가 확인 및 독립 test 지정은 미완료.
- 프레임: 30, 120, 180(1.001, 4.004, 6.006초). 이전 실패를 본 개발 표본을 재사용.
- 입력: `tools/two_athlete/topdown_boxes_v1.json`의 기존 A/B 박스 6개. AI 개발자가 정한 영역이며 전문가 정답이 아님.
- 기준: 기존 `topdown_pose_v1` DWPose/RTMPose-l 256x192. 원본/박스/manifest/결과 해시를 확인한 뒤 읽기만 함.
- 새 모델: RTMW 384x288, 공식 `rtmw-dw-x-l` export. 모델명만으로 RTMW-x 최대 모델이라 부르지 않음.
- RGB를 반시계 방향 0/90/180/270도로 회전하고 박스도 변환. 예측 좌표는 원본으로 복원하되 해부학적 좌우 이름은 바꾸지 않음.
- COCO-WholeBody 133점 중 hip/knee/ankle, big toe/small toe/heel 12점 진단. 3프레임 x 2박스 x 4방향 = 24포즈.
- 기존 `.venv-topdown`, CPU ONNXRuntime 사용. 모델/학습 데이터/해상도가 함께 달라 순수 구조 변경 ablation이 아님.
- 모든 출력 `athlete_id=null`, `identity_verified=false`, `joint_measurements=null`. 최대 점수 방향 선택, 후보 평균, 자동 A/B 연결 없음.

배포 메타데이터 불일치: archive의 affine 및 일부 input_shape 필드는 192x256이지만, 실제 ONNX 입력은 `[batch,3,384,288]`, SimCC x/y 길이는 576/768, postprocess 입력은 288x384다. **실제 graph 검사에 따라 width=288, height=384로 실행**했다. 원본 metadata는 수정하지 않았다. RGB 변환 후 라이브러리 mean/std 정규화를 사용했다.

## 결과

**0.3은 그림 표시용이며 두 모델의 공통 정확도/가시성 기준이 아니다.** RTMW raw score가 0.522~6.778이어서 모든 하지 후보가 표시됐다. 확률로 자르거나 표시점 증가를 성능 향상률로 계산하지 않는다.

| 프레임 | 기존 DWPose 표시점 A/B | RTMW 표시점 A/B, 모든 회전 | 회전 간 같은 이름 좌표 차이 중앙값 / 최대 |
| --- | --- | --- | --- |
| 30 | 12 / 12 | 12 / 12 | 5.02 / 32.23 px |
| 120 | 11 / 2 | 12 / 12 | 59.45 / 362.05 px |
| 180 | 9 / 12 | 12 / 12 | 11.65 / 120.87 px |

원본 좌표계에서 네 회전의 여섯 쌍을 비교했다. 프레임당 6쌍 x 2대상 x 12점 = 144개 거리, 점수로 제외하지 않음. **정답 대비 오차나 시간 추적 성능이 아닌 회전 입력 민감도**다. 신체 길이 정규화도 하지 않았다. 안정적 오인식은 값이 작아도 가능하다.

개발자 시각 검토(독립 전문가 정답 아님):

- 30: A의 펼쳐진 다리 후보가 대체로 비슷한 위치에 모인다. B 영역에는 A 다리도 포함되어 출력 12개로 소유권을 승인할 수 없다.
- 120: 회전에 따라 발 후보가 매트나 서로 다른 신체 위치로 이동한다. 두 선수 하지를 올바르게 분리했다고 보기 어렵다.
- 180: A의 hip 후보가 어깨/상체 쪽, ankle/foot 후보가 바닥을 짚은 팔/손 주변에 잡히는 양상이 남는다. 회전만으로 해결되지 않는다.

24포즈 추론 시간 합계 약 1.91초(CPU, 모델 로딩/이미지 처리 제외). 전체 처리 시간 또는 실시간 추적 속도가 아니다.

## 결과 파일과 재개

`data/derived/two_athlete/rtmw_rotation_v1`:

- `frame_00030.jpg`, `frame_00120.jpg`, `frame_00180.jpg`: 위에서부터 기존 DWPose, RTMW 0/90/180/270도. 왼쪽 입력 A/오른쪽 입력 B는 출력 소유권을 뜻하지 않음.
- `rotation_00180_000.jpg` 등: 회전별 개별 원본 좌표 오버레이.
- `frame_*.npz`: 회전 좌표, 복원된 133점, raw score. `xy`=(4,2,133,2), `scores`=(4,2,133).
- `frame_*.json`: 하지 후보, 입력 박스, 파일 해시, 추론 시간.
- `checkpoint.json`, `summary.json`, `runner_snapshot.py` 및 두 helper: 중간 재개와 코드 보존.
- 모델 출처/해시: `data/derived/two_athlete/rtmw_setup.json`.

1+1+1프레임 실행 및 완료 스냅샷 재실행 시 무추론 무결성 검사 종료를 확인했다. 새 테스트 10개 포함 전체 129개(추적/주석 76, 데이터 53) 통과. 테스트 수치는 모델 정확도가 아니다.

```powershell
Set-Location D:\Assign\JIUJITSU
& .\.venv-topdown\Scripts\python.exe -B data\derived\two_athlete\rtmw_rotation_v1\runner_snapshot.py `
  --source data\derived\youtube_smoke\hC6CdluNUy8\source.mp4 `
  --packet data\derived\two_athlete\pose_reacquisition_v1\raw_review `
  --boxes tools\two_athlete\topdown_boxes_v1.json `
  --model data\derived\two_athlete\models\rtmw_dw_x_l_384x288\end2end.onnx `
  --vendor data\derived\two_athlete\vendor\rtmlib `
  --baseline data\derived\two_athlete\topdown_pose_v1 `
  --output data\derived\two_athlete\rtmw_rotation_v1 --max-samples 1
```

## 다음 단계

1. **마스크 조건부 body pose 실행 및 세 장면 비교.** 별도 환경을 사용한다. 개발용 선수별 마스크/자동 마스크/박스만 입력한 조건을 나눠 영역 분리와 포즈 모델 문제를 구분한다. 개발자가 지정한 마스크는 보조 입력이지 전문가 정답/자동화 성과가 아니다.
2. **발은 별도 검증.** MaskPose body에 발가락/뒤꿈치 출력이 없으면 지어내지 않는다. 소유권이 확인된 발 영역의 Whole-Body/foot head 연결이나 추가 학습은 별도 과제로 둔다.
3. **독립 전문가 정답으로 비교.** 현재 UI에서 우선 30/120/180, 선수당 12점, 검토자당 72항목을 검토할 수 있다. 보이지 않으면 가림/판단 불가로 두고 추측 좌표를 채우지 않는다. 관측점 오차, 소유권/좌우 혼동 및 보류율을 함께 평가한다.
4. **도메인 적응 자료 검토.** BJJ/Harmony4D의 이용 조건, 주석 품질, 관절 정의를 확인한다. 같은 경기/선수/동기화 시점은 학습과 평가에 나눠 넣지 않는 그룹 분할을 설계한다. 이 분할은 우리 제안이다.
5. **단일 프레임 소유권 확보 후 짧은 영상 연결 평가.** ID 유지와 관절 오차/보류율을 동시에 본다. 잘못된 점을 매끄럽게 만드는 것은 개선이 아니다.

이번 단계는 논문 확인, RTMW 실제 비교, 실패 분석까지 완료했다. 자동 두 선수 추적 성공, 전문가 주석 완료, 관절각 산출 및 주의 동작 분류 완료가 아니다.
