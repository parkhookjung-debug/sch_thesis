# 선수 소유권 검사와 판단 보류 v1

## 이번 단계의 목적

기존 마스크 면적/겹침 경고만으로는 배경 인물로의 이탈이나 두 선수 합쳐짐을 발견하지 못했다. 이번에는 최초 프레임의 외형 단서와 현재 마스크의 모순을 검사하는 선택형 `--ownership-gate`를 추가했다.

**이 단계는 추적 복구가 아니라 결과 사용의 보류다.** SAM 마스크를 수정하거나 A/B를 다시 지정하지 않는다. 검사를 통과해도 실제 신원이나 관절 소유권이 검증된 것은 아니다. 독립 전문가 주석은 아직 0개다.

## 구현

- `tools/two_athlete/ownership_gate.py`: 고정 외형 단서 추출, 모순 검사, 보류 상태 결정.
- `tools/two_athlete/two_athlete_track.py`: 전체 프레임 검사와 별도 JSON 기록, 보류 마스크를 회색 `HOLD`로 표시.
- `tools/two_athlete/ownership_gate_report.py`: 출력 계약 검사, 이전 실행과 프레임/마스크 비교, 전후 화면과 사례 기록.
- 원래 `athletes`의 상태, 좌표계, A/B 슬롯, 마스크는 그대로 남긴다. 새 판단은 `ownership_gate` 필드다. 기존 상태만 읽는 프로그램은 새 검사를 사용하지 않는다는 점에 주의한다.

### 고정 참조

프레임 0의 두 추정 마스크와 배경을 비교한다. 채도가 충분한 HSV hue bin 중 특정 선수 마스크에서 상대 선수/배경보다 밀도가 높은 bin만 선택한다. 참조 마스크도 모델 추정이지 사람이 독립 주석한 정답이 아니다.

기본값은 hue bin 폭 6(OpenCV의 0~179 범위), saturation 90 이상, value 50 이상이다. 참조 bin은 선수 마스크 안에서 150픽셀 및 면적 비율 1% 이상, 상대/배경보다 밀도 6배 이상이어야 한다. 관측 프레임의 최소 지지량은 `max(80픽셀, 해당 마스크 면적의 1%)`이다. 경고 없이 3프레임 연속으로 조건을 충족해야 외형 일치 상태를 표시한다.

이 값들은 개발용 휴리스틱이며 학습/검증된 최적값이나 생체역학 기준이 아니다. 전체 실행 도중에는 변경하지 않는다. 참조를 업데이트하지 않으므로 추적이 다른 사람으로 이동했다고 그 사람을 새 정답 외형으로 학습하지 않는다. 수동 재지정이 있어도 참조는 프레임 0으로 유지한다.

### 출력 의미

| 사유 | 의미 | 단정하면 안 되는 것 |
| --- | --- | --- |
| appearance_reference_unavailable | 최초 프레임에서 충분히 구별되는 색 단서가 없음 | 실제 선수가 사라졌다는 뜻이 아님 |
| own_anchor_outside_mask | 영상에는 참조색이 있지만 해당 마스크 내부 지지가 부족함 | 영상의 같은 색이 반드시 그 선수라는 보장은 없음 |
| own_anchor_not_observable | 영상 전체에서도 참조색 지지가 부족함 | 가림/조명 변화와 실제 ID 오류를 구별하지 못함 |
| rival_anchor_inside_mask | 상대 선수의 참조색이 해당 마스크 내부에 충분히 포함됨 | 색 우연 일치나 경계 오차도 가능함 |
| consistency_warmup | 연속 조건 충족 프레임이 아직 부족함 | 추적 실패 정답 라벨이 아님 |
| legacy:* | 기존 면적/겹침 경고를 그대로 반영 | 기존 경고의 정확도를 보장하지 않음 |

하나라도 사유가 있으면 즉시 `abstain`이다. 이유가 사라져도 연속 3프레임 확인 전에는 보류한다. 이유가 없으면 `appearance_consistent_unverified`이지 verified/tracked-success가 아니다.

`identity_verified`와 `usable_for_kinematics`는 모두 false다. 이 버전에는 검증된 신원/관절이 없으므로 모든 출력에서 관절각 계산을 승인하지 않는다. 이 고정 차단 자체를 경고 검출 성능으로 계산하지 않는다.

## 전체 영상 실행 결과

2026-09-13, `sam2_ownership_gate_v1`에서 전체 2,418프레임을 검사했다. 같은 첫 프레임 지정, SAM 2.1 Base, FP16, 메모리 중복 억제 ON이며 추가 수동 보정은 없다.

| 상태 | A | B |
| --- | ---: | ---: |
| 보류 | 2,052 | 2,418 |
| 외형 일치, 신원 미검증 | 366 | 0 |

B의 고정 참조 hue bin이 비어 있어 모든 프레임에 단서 부족 사유가 있다. 따라서 두 선수 쌍으로는 전체가 보류다. 이는 성공이 아니라 이 검사만으로 두 선수 인식을 승인할 수 없다는 실용적 한계다. A의 366프레임도 정확한 추적이라고 검증된 것이 아니다.

기존에 확인했던 프레임 599(약 20초), 1199(약 40초), 2098(약 70초)의 A 이탈은 `own_anchor_outside_mask`로 보류했다. 프레임 599/1199의 B에는 `rival_anchor_inside_mask`도 기록됐다. 프레임 180(약 6초)은 `consistency_warmup`으로 보류됐으므로 이 한 화면을 신체 영역 누락의 직접 검출 성공이라고 부르지 않는다. 이미 본 개발 사례들이며 독립 검출 성능 검증은 아니다.

전체 영상 decode, 프레임 순서/PTS, 저장 마스크 410개 무결성을 확인했다. 이전 실행과 원래 추적 기록 2,418개가 모두 동일했고 저장 마스크 410개도 픽셀 단위로 동일했다. **마스크 자체가 개선된 것이 아니라 판단 보류가 추가된 결과**다. 미저장 프레임의 전체 픽셀 마스크 비교까지 했다는 뜻은 아니다.

기존 데이터 테스트 53개와 추적/보류 관련 테스트 26개, 총 79개가 통과했다. 실행 코드·프롬프트·보류 코드의 snapshot과 해시도 보존/검증했다. 코드 테스트를 연구 성능으로 해석하지 않는다.

- [보류 표시 영상](../data/derived/two_athlete/sam2_ownership_gate_v1/athlete_tracking.mp4)
- [같은 네 시점의 전후 비교](../data/derived/two_athlete/sam2_ownership_gate_v1/gate_before_after.jpg)
- [보류 검증과 집계](../data/derived/two_athlete/sam2_ownership_gate_v1/gate_verification.json)
- [실행 설정과 고정 참조](../data/derived/two_athlete/sam2_ownership_gate_v1/summary.json)

## 독립 평가 계획

모델 출력을 보지 않은 독립 검토자가 원본 프레임의 A/B와 보이는 영역을 먼저 주석한다. 그 다음 예측 마스크의 소유자를 A/B/혼합/배경/판정 불가로 평가하고, 보이는 신체 영역 누락도 별도로 비교한다. 머리만 남은 마스크와 다른 사람에게 붙은 마스크를 같은 오류로 합치지 않는다.

평가 가능한 정답 표본에서만 오류를 보류한 비율, 정상인데 보류한 비율, 보류 없이 남은 오류를 각각 계산한다. 반드시 평가 가능/판정 불가 표본 수와 보류 비율도 함께 보고한다. 현재는 개발용 사례 재점검만 가능하고 위 지표를 산출할 정답이 없다.

기존 120프레임 패킷은 개발용이다. 같은 영상을 보고 설정을 정했으므로 독립 테스트셋이 아니다. 보류하지 않은 결과의 정확도를 검증하지 않고 단순히 보류율이 높다는 이유로 성공이라 평가하지 않는다.

## 재실행

프로젝트 루트: `D:\Assign\JIUJITSU`. 출력 디렉터리는 새 이름을 사용한다.

```powershell
$env:YOLO_CONFIG_DIR = 'D:\Assign\JIUJITSU\data\derived\two_athlete\ultralytics_settings'
& '.\.venv-tracking\Scripts\python.exe' -B 'tools\two_athlete\two_athlete_track.py' --source 'data\derived\youtube_smoke\hC6CdluNUy8\source.mp4' --model 'data\derived\two_athlete\models\sam2.1_b.pt' --prompts 'tools\two_athlete\athlete_prompts.json' --ffprobe 'tools\ffmpeg\bin\ffprobe.exe' --ffmpeg 'tools\ffmpeg\bin\ffmpeg.exe' --output 'data\derived\two_athlete\sam2_ownership_gate_repeat' --precision 16 --memory-nonoverlap --ownership-gate
```

완료 시점의 실행 코드와 최초 프롬프트를 각각 `runner_snapshot.py`, `prompts_snapshot.json`으로 보존한 뒤 기존 `verify_tracking.py`를 실행한다. 이후 `ownership_gate_report.py --run <새 실행 폴더> --baseline data/derived/two_athlete/sam2_nonoverlap_only`로 비교한다. 보고 도구는 현재 개발 영상의 기존 검토 시점/저장 마스크를 전제로 하며 일반 영상 평가 CLI가 아니다.

## 남은 문제와 다음 결정

색만으로 어두운 복장 두 사람이나 비슷한 색의 배경을 구별할 수 없다. 색 검사는 신원 확인을 대체하지 못하며, 심한 가림이나 조명 변화에서는 정상 마스크도 보류할 수 있다. 장면 전환 검출, 신체 부위 기반 재연결, 재식별, 자동 재초기화는 구현하지 않았다.

다음 추적 복구 실험은 색상 기반 보류와 분리해 평가해야 한다. 우선 두 선수의 신체 부위/복장 패턴을 함께 비교할 참조와 독립 정답을 확보하고, 실패 시점에서 재탐색 후보를 만든 뒤 잘못된 재연결 비율까지 측정한다. 단순히 같은 분홍색을 찾아 A를 강제로 복구하는 방식은 이번 단계에 넣지 않았다.

공식 연구 데이터 등록, 전문가 주석 완료, 관절 측정과 위험 동작 모델 학습 단계는 여전히 대기 중이다. YouTube 원본의 연구 이용 허가도 미확인으로 유지한다.
