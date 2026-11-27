# 독립 주석에서 학습 데이터로 연결 v1

완료: 2026-09-18. 프로젝트: `D:\Assign\JIUJITSU`.

## 이번 발전

기존 검토 UI의 저장본을 학습기가 읽는 `reviewed_bjj` manifest로 변환하는 `tools/two_athlete/bjj_review_export.py`를 추가했다. **주석 연결 기능의 완성이며, 인식 모델 개선을 측정한 결과는 아니다.** 모델 추론/학습은 이번 단계에서 실행하지 않았다.

- 두 검토자의 저장 revision 및 원본 이미지 해시를 확인한다. 주석이 바뀌면 이전 승인 결정을 그대로 재사용하지 않는다.
- 선수 A/B별 12개 하지 점의 가시성 차이와, 둘 다 보인다고 표시한 점의 픽셀 거리를 보고한다. 미검토끼리 같다고 일치로 세지 않는다. 거리는 검토자 간 차이이며 모델 정확도가 아니다.
- 사람이 명시적으로 선택한 검토자 한 명의 좌표를 사용한다. 자동 평균, 전문가 답안 대필, 가림 좌표 보간은 하지 않는다. 둘 다 틀렸다면 내보내지 않고 원래 주석을 수정한 뒤 새 계획을 준비한다.
- 고관절/무릎/발목 6점만 COCO17 채널 11~16으로 옮긴다. 나머지 몸통/상지 11점은 미주석으로 유지한다. 기존 학습기의 추가6점도 가중치0이다. 뒤꿈치/발가락6점은 비교 기록에는 남지만 이 body 모델의 학습에는 사용하지 않는다.
- 가려진 점과 화면 밖 점은 null, uncertain은 unlabeled/null이다. 보이는 학습 대상이 전혀 없으면 거부한다.
- A/B를 서로 다른 전역 선수 ID에 연결한다. 원본 source hash와 두 선수의 전역 ID를 그룹에 자동 포함해 분할 간 누수를 검사한다.
- 기존 개발용 packet을 test로 바꾸는 것을 거부한다. train/validation을 모두 갖추고 기존 trainer의 입력 검사를 통과해야 manifest를 생성한다.

## 실제 자료 실행 결과

원본 packet: `data/derived/two_athlete/pose_reacquisition_v1/raw_review`.
실제 검토본: `data/annotations/landmark_review_v1/reviewer_1`, `reviewer_2`.

| 항목 | 결과 |
| --- | --- |
| 원본 프레임 | 0, 30, 60, 90, 120, 150, 180의 7개 |
| 선수별 표본 | 14개 (7개 프레임 x 2명) |
| 검토자 쌍의 관절 비교 항목 | 168개 (14 x 12) |
| 미검토 비교 항목 | 168개 |
| 양쪽 모두 visible인 비교 | 0개 |
| 내보내기 가능한 행 | 0개 |
| 실제 BJJ 학습 | 이번 단계0회, 누적0회 |

각 검토자에게는 168점이 있고 총 입력 항목은 336점이다. 두 검토자의 같은 관절을 묶은 비교 항목이 168개라는 뜻이다.

준비 실행은 `review_bridge_v1`에 승인되지 않은 초안과 감사 보고서만 생성했다. 같은 준비를 다시 실행해 동일 결과를 확인했다. 미검토 초안에 export를 실제 요청했을 때 실패 상태로 종료했고, `review_bridge_rejected_v1`에는 보고서/계획 snapshot만 있으며 `reviewed_manifest.json`은 없다. 실패는 의도된 검증 결과다. 원본 이미지, 검토자 head/revision, 모델 및 기존 실험 결과를 변경하지 않았다.

## 사용 순서

1. 기존 검토 UI에서 전문가 두 명이 각각 자신의 ID를 입력하고 선수 소유권/해부학적 좌우/가시성을 검토한다. 서로의 답을 보지 않고 원본을 기준으로 작성한다. 한 번에 전체가 어렵다면 30/120/180 프레임을 먼저 검토할 수 있다. 사용하지 않을 프레임도 내보내기 계획에서는 명시적으로 제외한다.
2. 검토 저장이 끝난 뒤 아래 prepare 명령을 **새 출력 폴더**로 실행한다. 현재 제공된 초안은 미검토 revision을 가리키므로, 주석이 바뀐 뒤 승인 칸만 채워 사용할 수 없다.
3. 새 `decisions_draft.json`에서 이용 근거, 경기/선수/동기화 카메라/리플레이 그룹, 전역 선수 ID, split을 사람이 확정한다. 표본별로 선택할 검토자, 최종 결정자와 근거, 검토한 선수 박스를 입력한다. 기존 UI에는 박스/최종 승인 입력 기능이 없으므로 이 버전에서는 별도 JSON 계획으로 기록한다.
4. 별도 경기/선수의 validation packet에도 같은 절차를 수행한다. 각 초안의 `packets` 항목을 하나의 계획에 모은다. 경로는 모두 같은 `--data-root` 기준이다. 같은 선수의 가명을 영상마다 바꾸면 안 된다. 같은 경기/리플레이/동기화 카메라의 그룹은 공통 ID를 사용한다.
5. audit의 차이 목록을 확인한 뒤 export한다. 개별 표본 승인뿐 아니라 전체 분할 검사까지 통과해야 학습 manifest가 생긴다. 생성 파일을 기존 trainer의 `--manifest`에 전달할 수 있다. 실제 학습과 독립 성능 평가는 별도 단계다.

승인 플래그는 프로그램이 자동으로 채우지 않는다. 메타데이터가 true이고 검토자 ID가 서로 다르다는 것만으로 실제 독립 검토, 이용허가 또는 해부학적 정답을 증명하지는 않는다. 사용자는 해당 근거를 실제로 확보해야 한다.

## 명령

아래 명령은 프로젝트 루트에서 실행한다. `v2`는 새 검토 저장 이후 사용할 출력 이름의 예다. 현재 단계에서 이 명령으로 실제 승인을 수행하지 않았다.

```powershell
& .\.venv-tracking\Scripts\python.exe -B tools\two_athlete\bjj_review_export.py prepare --data-root . --packet-dir data/derived/two_athlete/pose_reacquisition_v1/raw_review --store-dir data/annotations/landmark_review_v1 --packet-id pilot_hC6CdluNUy8 --output data/derived/two_athlete/review_bridge_v2

& .\.venv-tracking\Scripts\python.exe -B tools\two_athlete\bjj_review_export.py audit --data-root . --plan config/review_decisions_approved_v1.json --output data/derived/two_athlete/review_export_audit_v1

& .\.venv-tracking\Scripts\python.exe -B tools\two_athlete\bjj_review_export.py export --data-root . --plan config/review_decisions_approved_v1.json --output data/derived/two_athlete/review_export_v1
```

`config/review_decisions_approved_v1.json`은 사용 예시 이름이며 아직 존재하지 않는다. 실제 승인을 거쳐 만들어야 한다. 현재 존재하는 미승인 초안은 `data/derived/two_athlete/review_bridge_v1/decisions_draft.json`이다.

## 입력 결정

| 범위 | 필드 및 의미 |
| --- | --- |
| packet | `packet_id`: 계획 안의 고유 ID; `packet_dir`, `store_dir`: root 내부 경로 |
| 고정 근거 | `manifest_sha256`, `revisions`: prepare가 실제 파일에서 읽은 해시. 임의 수정하지 않음 |
| 사용/그룹 | `usage_cleared`, `usage_reference`, `group_verified`, `group_ids` |
| 신원/분할 | `athletes.A/B`: 전역 선수 ID; `split`: train/validation/test |
| 독립 test | 원본 packet의 `dataset_role=heldout_test`와 `heldout_confirmed=true` 모두 필요. 기존 개발 packet 수정으로 독립성을 만들 수 없음 |
| 표본 | `source_frame_index`, `local_athlete_id`의 모든 조합에 포함/제외 결정 필요 |
| 포함 | `include=true`, `selected_reviewer="1"` 또는 `"2"`, `labels_approved=true` |
| 결정 근거 | `decision_by`, `decision_reference`: 사람의 최종 선택 및 불일치 처리 근거 |
| 박스 | `bbox_xyxy=[x1,y1,x2,y2]`, `bbox_reviewed=true`; 이미지 안의 양수 면적, 보이는 학습 목표 전부 포함 |
| 제외 | `include=false`, `exclusion_reason` 필수. 제외 사실은 계획 snapshot에 보존 |

전환 프레임, 미완료 검토, 두 사람 중 한 명이라도 소유권이 불명확한 표본은 포함할 수 없다. 동일 원본 파일은 source hash로 누수를 검사하지만, 재인코딩/다른 파일로 잘린 동일 경기나 동일 선수의 다른 가명은 자동 탐지하지 못하므로 올바른 그룹 등록이 필요하다. validation으로 쓰는 개발 영상이 독립 test가 되는 것은 아니다.

## 검증 및 재개

- 신규25테스트: 실제 trainer 데이터 검사까지 이어지는 절차적 fixture, 6점 채널 매핑, null/가중치0, 검토자 차이/선택, 승인 누락, source/선수/그룹 누수, 변경 revision, 원본 변조, 경로 이탈, 명시적 제외, 재실행/덮어쓰기 거부 등.
- 전체 **257테스트 통과**: `tools/two_athlete` 204개 + `tests` 53개. 테스트 fixture의 리뷰/승인은 단위 테스트용이며 실제 전문가 주석으로 저장하지 않는다.
- 학습 데이터 계약을 검증한 것이며 모델 인식 정확도 테스트가 아니다. 실제 BJJ 학습, PCK/ID-switch 성능 평가, 발 모델 학습, 자동 선수 재연결은 실행하지 않았다.
- 산출물은 같은 내용이면 재검증하고 다른 내용이면 덮어쓰지 않는다. 작성 중 강제 종료돼 파일이 부분 저장됐다면 새 출력 폴더로 재실행한다. 학습기처럼 스텝 단위 재개가 필요한 긴 작업은 아니다.
- 원본/검토 파일은 읽기 전용이다. CLI는 계획 snapshot과 audit를 먼저 저장하고, 전체 검증을 통과한 export 모드에서만 학습 manifest를 저장한다.

실제 결과 해시:

```text
review_bridge_v1/audit.json
efd831b2907737ec07479fffb8a3ee335298d3e130c31635e5dab0b99ab92773
review_bridge_v1/decisions_draft.json
5b1ee4822b05a835b08dfa04a7d701a80db0e9bbc85bfcb121aafe9c53d3197c
```

다음 우선순위는 소수 프레임의 실제 전문가 검토 및 별도 경기/선수 validation packet 확보다. 그 뒤 고정 기준 모델과 BJJ 적응 모델을 동일 평가 조건에서 비교한다. 인식 개선이 확인되기 전에는 각도나 부상 위험 점수로 확장하지 않는다.
