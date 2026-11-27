# 선수별 포즈 재검출 기준 실험 v1

작성: 2026-09-14. 범위: 첫 6초의 7개 표본에서 기존 포즈 모델의 재검출 가능성 점검 및 독립 랜드마크 검토 준비.

## 결론

전체 화면 검출을 두 선수 주변의 고정 관심영역으로 바꾸는 것만으로는 두 선수를 안정적으로 분리하지 못했다. 관중 검출이 남고, 몸이 겹쳐 구르는 프레임 120에서 각각의 선수 포즈를 확보하지 못하는 문제가 관찰됐다. 따라서 검출 수나 상위 두 검출을 선수 A/B로 간주하는 자동 재연결은 구현하지 않았다.

이는 새로운 추적 성능 향상을 확인한 단계가 아니라, 재검출 방식의 기준 성능과 실패 원인을 확인한 단계다. 전문가 정답은 아직 없으며 정확도, IDF1/HOTA, 관절각, 부상 위험 점수를 산출하지 않았다.

## 실험 조건

- 원본은 기존 개발용 `hC6CdluNUy8/source.mp4`로 동일하다. 1280x720 원본을 순서대로 디코딩했다.
- 프레임 0, 30, 60, 90, 120, 150, 180을 고정 선택했다. 시각은 동일 원본 해시가 확인된 기존 실행의 decoded PTS를 사용했다. 무작위/독립 테스트 표본이 아니다.
- 기존 로컬 `yolo11x-pose.pt`를 사용했다. 추가 모델/패키지 다운로드 없음. 입력 크기 960, 검출 confidence 0.20, NMS IoU 0.60, FP32, GPU 0, max_det 30을 고정했다.
- 조건 1: 전체 화면 `[0, 0, 1280, 720]`.
- 조건 2: 개발자가 이미 본 영상에서 정한 고정 pair ROI `[240, 0, 1180, 720]`. 두 선수를 함께 포함하려는 영역이며 선수별 자동 ROI가 아니다. 배경뿐 아니라 모델의 유효 확대율과 문맥도 변한다.
- 매 표본/조건은 독립적인 포즈 검출이다. 시간 추적, ReID, 재초기화, CoTracker/SAM 결과 주입 없음.
- 원본/모델/코드/참조 시각 파일 해시, 패키지 버전, 조건은 결과의 checkpoint.json에 보존했다.

## 결과

| 프레임 | 시각(초) | 전체 화면 검출 | pair ROI 검출 |
| --- | --- | --- | --- |
| 0 | 0.000 | 15 | 13 |
| 30 | 1.001 | 13 | 10 |
| 60 | 2.002 | 14 | 12 |
| 90 | 3.003 | 12 | 13 |
| 120 | 4.004 | 13 | 17 |
| 150 | 5.005 | 14 | 12 |
| 180 | 6.006 | 14 | 10 |

이 숫자는 관중을 포함한 검출 수이며 선수 재현율/정확도가 아니다. 후보 ID는 프레임과 조건 안에서만 유효하고 선수 ID가 아니다. 모든 후보의 athlete_id는 null, identity_verified는 false, association_decision은 abstain으로 남겼다.

개발자 시각 검토에서 프레임 30의 두 주경기 선수는 박스로 포착됐지만 배경 사람도 다수 검출됐다. 프레임 120의 전체 화면 결과는 주경기 선수 둘을 각각 포착하지 못했고, ROI 결과도 중첩/부분 박스로 두 선수의 올바른 포즈를 확립하지 못했다. 원본은 흐림과 가림을 포함한다. 이 관찰은 특정 장면 개발자 점검이며 독립 정답이나 전체 구간 성능 평가가 아니다.

## 랜드마크와 해석 제한

COCO-17 모델의 좌우 hip/knee/ankle 후보 6개를 원본 픽셀 좌표로 복원했다. 영상 밖/ROI 밖 좌표와 confidence 0인 점은 유효 후보 좌표로 인정하지 않았고, 경계로 강제로 잘라 붙이지 않았다. 원시 COCO-17 출력은 별도로 보존했다.

비교 그림은 confidence >=0.5인 하지 후보만 표시한다. 이 값은 그림을 읽기 위한 표시 기준으로, 실제 가시성이나 해부학적 정확성 검증이 아니다. 후보 좌표의 measurement_eligible은 모두 false이고 joint_measurements는 null이다.

이 모델은 heel/big_toe/small_toe를 출력하지 않는다. foot_landmarks를 null로 두었고 발목 하나로 발 방향을 만들어내지 않았다. 관절 측정 단계에서는 해당 점을 지원하는 모델과 별도의 관측 가능성 검증이 필요하다.

## 독립 검토 자료

결과 하위 `raw_review/`는 무오버레이 원본 PNG 7개, manifest, 빈 reviewer_1.json/reviewer_2.json과 기준 template을 포함한다. 기존 120프레임 패킷과 공식 주석 파일은 변경하지 않았다.

- A는 분홍 하의, B는 어두운 하의의 같은 선수다. 화면 좌우를 선수 ID로 사용하지 않는다.
- 좌우 각각 hip, knee, ankle, heel, big_toe, small_toe의 12개 점을 포함한다. 기존 검토 양식에서 빠졌던 small_toe를 새 양식에 추가했다. 검토자 한 명당 7프레임 x 2선수 x 12점 = 168개 항목이며 현재 전부 unreviewed다.
- 전문가 두 명은 모델 그림이나 서로의 답안 없이 원본 및 앞뒤 원본 영상 맥락을 먼저 본다. 신체 기준 좌우와 랜드마크 정의를 먼저 합의해야 하며, BJJ 기술 판정과 해부학적 영상 주석 역량은 구분한다.
- 선수 소유권이 identifiable이고 점이 visible일 때만 원본 픽셀 xy를 입력한다. 가림/화면 밖/불확실/미검토는 xy=null이다. 보이지 않는 신체를 추정해서 채우지 않는다.
- 프레임 complete는 검토자 ID, 전환 여부, 선수별 소유권 및 모든 점의 검토 결정을 요구한다. 판정 불가는 uncertain으로 기록할 수 있다. 검토 완료와 정답 합의 완료는 다르다.
- 검증 도구는 입력 계약만 검사한다. not_ground_truth를 해제하거나 정답 승인을 하지 않는다. 두 독립 파일과 추후 합의 파일을 분리한다.
- mask 필드는 기존 양식과 호환을 위해 남았지만 이번 검증 CLI는 마스크 품질을 평가하지 않는다.

모델 후보 검토용 `candidate_review_template.json`은 raw_review와 분리했다. 모델을 본 검토는 독립 원본 주석이 아니며, 후보 역할 A/B/background/mixed/uncertain 및 해부학적 연결 확인을 별도로 기록하는 용도다. 이 파일도 현재 미작성이다.

## 실행과 재개

프로젝트 루트 `D:\Assign\JIUJITSU`에서 실행한다.

```powershell
$env:YOLO_CONFIG_DIR = 'D:\Assign\JIUJITSU\data\derived\two_athlete\ultralytics_settings'
& '.\.venv-tracking\Scripts\python.exe' -B 'tools\two_athlete\pose_reacquisition_probe.py' --source 'data\derived\youtube_smoke\hC6CdluNUy8\source.mp4' --model 'data\derived\two_athlete\models\yolo11x-pose.pt' --reference 'data\derived\two_athlete\sam2_assisted' --output 'data\derived\two_athlete\pose_reacquisition_v1' --max-samples 2

& '.\.venv-tracking\Scripts\python.exe' -B 'tools\two_athlete\landmark_review.py' --review 'data\derived\two_athlete\pose_reacquisition_v1\raw_review\reviewer_1.json' --manifest 'data\derived\two_athlete\pose_reacquisition_v1\raw_review\manifest.json'
```

2+2+2+1개 표본으로 실제 분할 실행했다. 프레임 결과/원본/비교 그림 해시를 저장하고 완료 결과는 건너뛴다. 마지막에 비교 sheet와 검토 템플릿을 생성한다. 독립 검토자 작업 파일은 재개 시 덮어쓰지 않는다. 강제 종료 시 남은 lock은 실행 프로세스 종료를 확인한 뒤 해당 파일만 정리한다.

완료 스냅샷 runner_snapshot.py로 재실행하여 GPU 추론 없이 전체 결과 검증 후 종료하는 것도 확인했다. 코드 변경 후에는 결과 폴더의 스냅샷과 함께 보존한 세 helper를 사용한다. 입력/설정 변경 시 새 폴더를 사용한다. checkpoint 이후 외부에서 결과를 수정하면 재개를 거부한다.

## 검증과 다음 단계

새 테스트 12개 포함, 추적 도구 54개와 데이터 도구 53개, 총 107개 테스트 통과. 두 독립 검토 파일은 7프레임/168점 미검토 상태로 계약 검사에 통과했다. 단위 테스트와 체크포인트 검증은 연구 성능을 의미하지 않는다. Ultralytics의 half 옵션 폐기 예정 경고가 있었지만 실행 오류는 아니며, 이번 비교 중 설정/버전은 변경하지 않았다.

다음에는 실패한 짧은 구간에서 사람이 확인한 선수별 영역을 제공하는 보조 조건으로 검출 문제와 포즈 추정 문제를 분리한다. 관측 가능한 랜드마크만 독립 검토하고, 자동 선수 선택/연결은 그 기준과 비교한다. 실제 발 방향 분석에 들어가기 전에 발 랜드마크 지원 모델이 필요하다. 동일 모델의 pair ROI나 임계값만 바꾸며 성공을 주장하지 않는다.

영상 연구 이용 권한과 독립 전문가 정답은 여전히 미확보다. 이 개발 영상은 학습/설정 검토에 노출됐으므로 held-out test로 사용하지 않는다.
