# Annotation Guideline v0.2

상태: 전문가와 파일럿에서 검토할 초안. 임상적으로 검증된 위험 등급표가 아니다.

## 1. 기록 단위

| 단위 | 필수 식별자 및 정보 |
| --- | --- |
| source | source_id, 원본 hash, 출처, 사용 가능 범위, 원본 시간 정보 |
| bout/session | bout_id, session_id, 선수 가명 ID, 촬영 도메인 |
| clip/shot | clip_id, source_id, source 시작/종료 시각, shot_id |
| attempt | attempt_id, attacker_id, defender_id, target_side, subtype |
| interval | 시작/종료 PTS, phase, concern, assessability, 근거, annotator_id |
| frame/keypoint | PTS, 선수 ID, anatomical side, landmark, visibility, 좌표, localization 여부 |

시간 구간은 `[start_s, end_s)`로 기록한다. clip-local PTS의 첫 값을 0으로 맞추고 원본 시간과 연결할 offset을 보존한다. frame 번호는 0-based이며 시간의 보조 인덱스다.

## 2. 선수와 표적 하지

첫 식별 가능한 frame에서 선수 A/B를 부여하고 화면 좌우가 바뀌어도 유지한다. referee와 주변 사람은 분석 선수 ID에 넣지 않는다. 동일 선수의 경기 간 연결은 확인 가능한 정보만 사용하며 불명확하면 unknown으로 둔다.

attacker/defender는 attempt 내 역할이며 선수 ID와 별개다. 공격 전환이나 표적 하지 변경은 새 attempt로 기록한다. 동시에 서로 다른 공격이 있으면 attempt를 따로 만들 수 있다. 좌우는 선수 본인의 해부학적 좌우이고 화면 좌우가 아니다. 구분 불가 시 target_side=unknown이다.

subtype은 inside_heel_hook, outside_heel_hook, unspecified_heel_hook, not_heel_hook, uncertain 중 선택한다. inside/outside는 전문가 확인 전 화면 회전 방향으로 자동 배정하지 않는다.

## 3. 단계 주석

아래 단계는 연구용 작업 분류이며 임상 위험 순서가 아니다. 단계는 attempt별로 중복 없이 기록하되 생략, 재진입, 역전이 가능하다. 기술이 끝까지 진행될 필요는 없다.

| phase | 시작/판단 기준 |
| --- | --- |
| background | 해당 attempt의 진입이 관측되기 전 비교 움직임 |
| entry | 표적 다리를 통제하려는 접근/전환이 처음 명확해진 시점 |
| entanglement | 상대 다리가 얽힘 구조 안에 들어간 상태가 식별됨 |
| heel_control | 뒤꿈치 부위 제어가 영상에서 식별됨 |
| rotational_action | 제어 상태에서 신체/하지의 상대적인 회전 동작이 식별됨 |
| disengagement | 탈출 또는 제어 해제 동작이 식별됨 |
| unknown | 단계 또는 경계 판단 근거가 부족함 |

다음 관측 단계가 시작되면 직전 구간을 종료한다. 부분 클립에서는 left_censored/right_censored를 남기고 보이지 않은 단계를 추정해서 채우지 않는다. 경계가 모호하면 가능한 earliest/latest 시각을 함께 적어 경계 불확실성을 보존한다.

tap_visible, release_visible, escape_visible, referee_stop_visible은 별도 event다. tap이 없다는 사실, 보이지 않는다는 사실을 구분한다. 해당 event는 위험 정답을 자동 결정하지 않는다.

## 4. 가시성과 위치 주석

| visibility | 의미 | 좌표 처리 |
| --- | --- | --- |
| visible | landmark 위치를 직접 식별 가능 | 좌표 및 localizable=true |
| partially_occluded | 일부 가리지만 위치를 제한적으로 특정 가능 | localizable=true인 경우만 좌표, 불확실성 메모 |
| fully_occluded | 직접 위치를 특정할 수 없음 | null, localizable=false |
| out_of_frame | 화면 밖 | null, localizable=false |
| ambiguous_owner | 누구의 어느 쪽 관절인지 불명 | null, localizable=false |

보간이나 해부학적 상상으로 만든 좌표를 평가 정답에 넣지 않는다. 모델 confidence와 human visibility는 별도 필드다. bbox 주석은 한 선수의 추정 전신 extents를 일관되게 사용하되 윤곽 추정 불가 frame은 평가 가능 여부를 표시한다.

## 5. 주의 구간 주석

`assessability`는 assessable 또는 unassessable이다. `concern`은 concern_present, concern_absent, indeterminate 중 하나다. 영상이 잘 보여도 해석이 갈릴 수 있으므로 assessable+indeterminate가 가능하다. unassessable은 항상 indeterminate다.

| concern | 판정 지침 |
| --- | --- |
| concern_present | 표적 하지 통제와 관련 동작을 식별할 수 있고, 아래 관찰 근거에 기반해 전문가가 검토/주의가 필요하다고 판단함 |
| concern_absent | 평가 가능한 구간에서 주의 주석 기준을 충족하지 않음; 안전 보증 의미 없음 |
| indeterminate | 가시성 부족, 소유권 불명, 근거 부족 또는 미해결 판단 차이 |

관찰 근거 후보는 `relative_motion_under_control`(통제 상황의 상대 움직임), `abrupt_change_under_control`(통제 상황의 급격한 변화), `continued_action_during_disengagement`(해제/탈출과 동시에 지속되는 동작)다. present는 적어도 하나의 근거 코드와 자유 서술을 요구한다. 각 코드 자체는 위험도 검증 결과가 아니며 단독으로 자동 양성 판정하지 않는다.

회전 단계라는 이유, 각속도가 높다는 이유, 탭 또는 경기 종료만으로 양성을 부여하지 않는다. 일반적인 빠른 scramble, 제어 없이 함께 회전하는 상황, 탭 없이 해제된 attempt도 비교 예시로 포함한다. 보이는 근거가 끝나는 시점에 양성 구간을 끝내며 고정된 '탭 전 N초' 레이블을 만들지 않는다.

## 6. 주석 순서와 합의

1. 기술 식별 가능한 BJJ 전문가 최소 2명이 지침 및 소규모 연습 사례를 검토한다. 생체역학 검토자는 측정 해석과 지침 개선에 참여하도록 추진한다.
2. 새 파일럿 구간을 독립 주석한다. 모델 점수, feature 그래프, 다른 주석자 판단을 보여주지 않는다. 위험 주석은 timestamp 순차 검토로 미래 결과 단서를 가능한 한 제한한다.
3. tap/release event와 결과 메타데이터는 별도 pass에 기록한다. 같은 영상에서 결과 단서를 완전히 차단할 수 없다는 한계를 기록한다.
4. 합의 전 일치율, class별 혼동표, Cohen kappa(2명), positive agreement 및 양성 구간 IoU를 보고한다. 불확실 비율도 유지한다.
5. 불일치 구간을 재검토하고 필요한 경우 세 번째 전문가가 조정한다. 독립 원본 주석은 보존하고 consensus를 별도 저장한다.
6. 지침 변경 후에는 수정에 사용하지 않은 새 구간에서 재현성을 다시 확인한다. 끝내 합의되지 않은 구간은 indeterminate로 유지한다.

## 7. 형식 검수

start < end, 영상 범위 내 시간, 선수 ID 참조, attacker != defender, anatomical side, phase 겹침 여부를 검수한다. target_side=unknown 또는 소유권 불명 구간은 표적 하지 운동학 학습에서 보류한다. 테스트 정답 및 수정 기록은 학습 입력과 별도로 보관한다.
