# Pilot JSON Data Contract v1.0

프로토콜 레이블은 [research_protocol.json](../config/research_protocol.json)을 기준으로 한다. 아래는 실행 도구의 JSON 계약이며 JSON Schema 표준 validator를 사용하는 구현은 아니다. 현재 검수 범위와 미검수 범위는 분명히 구분한다.

## 원본 목록: data/manifests/sources.json

최상위는 schema_version="1.0", sources 배열이다. scan은 각 원본의 source_id=`src_`+전체 SHA-256, sha256, size_bytes, paths, 등록 시각, metadata를 만든다. 동일 hash의 경로들은 하나의 source에 묶인다. 재인코딩본과 다른 카메라본은 hash가 다르므로 사람이 review.original_group_id로 연결한다.

scan은 기존 source 및 review를 유지한다. 입력 폴더에서 사라진 파일의 기록도 삭제하지 않는다. last_scan은 이번 스캔 범위/파일 수/오류를 나타내며 sources에는 과거 등록분도 남는다. 새 파일이 생겼다고 원본 보관이 완료된 것은 아니므로 paths 접근성을 확인한다.

같은 경로의 내용이 바뀐 것이 재스캔에서 확인되면 이전 source의 해당 경로를 historical_paths로 옮긴다. 이전 source와 주석 참조는 삭제하지 않는다. 읽을 때마다 원본 hash를 대조하는 후속 처리도 필요하다.

| review 필드 | 의미 |
| --- | --- |
| bout_id / session_id | 확인된 경기/촬영 세션 식별자; 모르면 null |
| athlete_ids | 영상 간 연결되는 선수 가명 ID; 화면 A/B를 넣지 않음 |
| original_group_id | 같은 원동작의 편집본, 재방송 및 다른 시점 연결 |
| domain | training / competition / unknown |
| usage_status | unreviewed / approved_for_research / not_approved |
| provenance | 제공 경로와 사용 범위의 확인 내용 |
| speed_status | unknown / original_speed_confirmed / altered_or_unknown_rate |
| verified_source_end_s | PTS 및 마지막 frame 지속시간으로 확인한 source-local 종료 시각; 미확인 시 null |
| notes | 촬영 상태, 품질 문제와 검토 기록 |

선수 정보가 부족하면 groups는 연결 누수 검토가 불완전하다고 표시한다. 이 명령은 split을 자동 배정하지 않는다. usage_status/speed_status와 실제 촬영 조건은 사람 검토 필드이며 validator 통과로 검증되지 않는다.

## 주석 작업: data/annotations/pilot.json

schema_version="1.0", dataset_kind="real_pilot", clips, attempts, annotators, intervals, keypoints, events 배열을 갖는다. 빈 배열은 자료가 없음을 의미하며 테스트 사례로 채우지 않는다.

필드별 빈 양식은 [annotation_records.json](../templates/annotation_records.json)에 있다. template_only=true이며 실제 관측값을 입력하기 전 데이터셋으로 가져오지 않는다.

| 배열 | 행별 필드 |
| --- | --- |
| clips | clip_id, source_id, shot_id, start_s, end_s, athlete_ids(정확히 2개 local ID), selection, selection_reason, single_camera_verified, left_censored, right_censored |
| attempts | attempt_id, clip_id, start_s, end_s, attacker_id, defender_id, target_side, subtype |
| annotators | annotator_id, kind(independent/consensus), expertise, confirmed(boolean) |
| intervals | interval_id, attempt_id, annotator_id, start_s, end_s, phase, concern, assessability, evidence(배열), rationale |
| keypoints | keypoint_id, clip_id, annotator_id, athlete_id, frame_index, timestamp_s, side, landmark, visibility, localizable, x, y |
| events | event_id, attempt_id, annotator_id, timestamp_s, event |

local athlete ID와 global 선수 ID의 대응은 clip의 선택적 `athlete_identity_map` 객체에 기록한다. 예: local_A -> athlete_001. 현재 validator는 이 선택적 매핑의 진위를 자동 검증하지 않는다. source.review.athlete_ids와 반드시 사람이 대조한다.

## 시간과 좌표

clip start/end는 **첫 실제 source PTS를 0으로 옮긴 source-local 시간**이다. attempt/interval/event/keypoint 시간은 clip-local이다. clip 자체는 원본의 시간 범위인 가상 clip으로 등록하며 도구가 파일을 잘라내지 않는다.

frame_index는 원본 decoder frame index(0-based)다. timestamp_s는 그 frame의 source-local PTS에서 clip.start_s를 뺀 값이다. 두 값의 매핑은 PTS 추출 결과와 대조해야 한다. 현재 validator는 시간 범위와 값의 형태를 검사하지만 외부 PTS 테이블과의 일치 여부까지 확인하지 않는다.

관절 x/y는 원본 저장 영상 frame의 좌상단 원점 pixel이다. 크롭/리사이즈/회전된 preview에서 표시했다면 원본 좌표로 역변환해야 한다. metadata의 회전 태그는 raw에 보존되며 자동 보정되지 않는다.

clip, attempt, interval은 `[start_s,end_s)`다. 인접 interval의 끝과 시작이 같아도 된다. 같은 attempt/annotator의 interval은 겹치면 안 되지만, 서로 다른 annotator는 같은 시간을 주석한다. 미주석 공백은 concern_absent로 채우지 않는다.

## 검사되는 조건

고유 ID, 참조, 두 선수 역할, 구간 경계, 레이블, 양성 근거, 불확실성 정합성, 일부 좌표 범위, 숨겨진 점의 null, 중복 keypoint가 검사된다. 보이지 않는 점은 localizable=false, x/y=null이어야 한다.

## 별도 검토해야 하는 조건

영상과 실제 일치하는 ID/좌우/좌표, 누락된 dense frame, 복잡한 shot 경계, 속도 변경 여부, 정확한 PTS-annotation 대응, 선수 신원 연결, 데이터 이용 범위, 전문가 판단 타당성은 자동 확인되지 않는다. valid=true만으로 Phase 2 완료나 학습 가능한 정답을 의미하지 않는다.
