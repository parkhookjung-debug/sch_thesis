# 두 선수 추적 개발용 주석 패킷 v1

## 목적과 현재 상태

이 패킷은 선수 영역 누락, 선수 간 영역 혼동, 무릎/발목의 관측 가능성을 확인하기 위한 **개발용 원본 프레임과 빈 작업 파일**이다. 정답 주석이 완료된 데이터셋이 아니다. 기존 기술 단계/위험 움직임 전문가 주석과도 별개이며 부상 여부를 기록하지 않는다.

- 위치: `data/derived/two_athlete/reference_packet_v1`
- 원본: hC6CdluNUy8, 1280 x 720, A = 분홍 하의, B = 어두운 하의.
- 4개 연속 블록: 프레임 165~194, 644~673, 1304~1333, 2263~2292. 각 30프레임, 총 120프레임.
- 이전에 살펴본 약 6/22/44/76초 주변을 골랐다. 실패 확인 목적의 선택 표본이지 무작위 표본이 아니다.
- 이미 모델 설정에 사용한 동일 영상이다. 별도 경기의 독립 테스트셋이 필요하다.
- 연구 이용 허가 미확인: 로컬 탐색 자료이며 외부 배포/공식 연구 데이터 편입을 보류한다.

## 구성

`frames/`는 영상 순서대로 디코딩한 무오버레이 PNG다. `manifest.json`은 원본/개별 이미지 해시, 원본 프레임 번호, 선택 기준을 보존한다. timestamp는 동일 원본 해시가 확인된 추적 실행의 decoded PTS를 사용한다. 모델 마스크/관절 좌표는 주석 파일에 넣지 않았다.

`reviewer_1.json`, `reviewer_2.json`은 서로 독립적인 빈 작업 파일이다. `not_ground_truth: true`와 검토 대기 상태가 기본값이다. 파일을 채우는 것만으로 자동 승인되지 않으며, 주석 입력 UI나 완성 주석 검증 CLI는 이번 패킷에 포함되지 않는다.

## 독립 검토 순서

1. 두 검토자는 같은 원본과 이 지침을 보고 각자의 파일에 익명 reviewer_id를 기록한다. 서로의 답안 및 모델 오버레이는 독립 검토가 끝날 때까지 보지 않는다.
2. 각 블록 앞뒤 원본 맥락을 확인한다. A/B는 화면 좌우가 아니라 같은 선수를 뜻한다. 동일 선수가 확실한지 먼저 기록하고 판단 불가를 허용한다.
3. 신체의 좌/우 기준으로 hip, knee, ankle, heel, big_toe를 표시한다. 좌우 또는 점 위치를 확신할 수 없으면 추측하지 않는다. 자세 정의 예시를 전문가와 먼저 합의한 뒤 본 주석을 시작한다.
4. 관절 좌표는 원본 픽셀 좌표 `[x, y]`이며 좌상단이 원점이다. 보이는 관절만 찍고, 가려진 관절의 위치를 모델이나 반대쪽 다리에서 복사하지 않는다.
5. 선수별 보이는 신체 영역의 binary PNG를 따로 그릴 경우 원본과 같은 1280 x 720 크기, 배경 0/선수 255로 저장한다. 옷을 포함하고 가려진 신체를 상상해서 채우지 않는다. 경계/소유권이 불명확하면 notes에 기록하고 미완료로 남긴다.
6. 독립 파일을 보존한 뒤 불일치 프레임을 함께 검토해 별도 `consensus.json`과 합의 이력을 만든다. 원래 답안을 덮어쓰지 않는다. 관절 위치 정의에는 BJJ 전문가 외에 영상 주석/생체역학 검토 지원이 필요할 수 있다.

## 값의 의미

- `identity_visibility`: `unreviewed`, `identifiable`, `uncertain`, `not_visible`.
- 각 관절의 `visibility`: `unreviewed`, `visible`, `occluded`, `out_of_frame`, `uncertain`.
- `visible`일 때만 `xy`를 입력한다. 나머지는 `null`이며, `unreviewed`는 실제 가림과 다르다.
- 좌표 범위: `0 <= x < 1280`, `0 <= y < 720`. 해부학적 좌우를 모르면 해당 관절은 `uncertain`으로 둔다.
- `visible_mask_path`: 패킷 기준 상대 경로. 미작성은 `null`. `mask_review_status`는 `pending`, `complete`, `unresolvable` 중 하나다.
- `shot_or_replay_transition`: 검토 전 `null`, 검토 후 전환이 보이면 `true`, 보이지 않으면 `false`. `false`는 원속도 확인을 의미하지 않는다.
- 프레임 `review_status`: `pending`, `complete`, `needs_adjudication`. 미검토와 판정 불가를 구분한다.

## 이후 평가

사람이 확인한 영역/가시점만 평가 대상에 넣고 판정 불가 비율도 함께 보고한다. 모델 결과를 보고 정답을 고치는 방식은 사용하지 않는다. 저장된 추적 마스크는 기본 6프레임 간격이므로 120프레임 전부에 이미 마스크가 있다고 가정하지 않는다. dense mask 평가가 필요하면 프롬프트와 설정을 고정해 전 프레임 마스크 저장 실행을 별도로 수행한다.

이번 패킷만으로 경기 전체 정확도, IDF1/HOTA, 임상 위험 예측 성능을 보고하지 않는다. 먼저 주석 합의와 평가 가능 표본 수를 확인하고, 보이는 신체 영역 누락과 선수 소유권 오류를 분리해 측정한다.

## 재생성

```powershell
& '.\.venv-tracking\Scripts\python.exe' -B 'tools\two_athlete\tracking_review.py' packet --source 'data\derived\youtube_smoke\hC6CdluNUy8\source.mp4' --run 'data\derived\two_athlete\sam2_assisted' --output 'data\derived\two_athlete\reference_packet_v2'
```

출력 폴더가 이미 존재하면 중단한다. 실패로 일부 파일만 생성된 경우에도 기존 폴더를 재사용하지 않고 새로운 이름으로 실행한다.
