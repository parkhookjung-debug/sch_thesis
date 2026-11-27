# 3프레임 우선 검토와 고정 모델 비교 v1

완료: 2026-09-18. 프로젝트: `D:\Assign\JIUJITSU`.

## 완료 내용

`pose_reference_evaluation.py` 및 설정 `config/pose_evaluation_pilot_v1.json`을 추가했다. 이미 생성된 예측을 고정하고, 원본 기반 전문가 검토가 완료되면 검토자별 참조 오차를 계산하는 경로다. 새 모델 추론/학습은 실행하지 않았다.

- 선택 프레임: 30/120/180 (1.001/4.004/6.006초).
- 조건: RTMPose Whole-Body, MaskPose no-mask, MaskPose SAM2 mask, MaskPose developer-coarse mask.
- 입력: 기존 출력24포즈, 공통 하지6점으로 총144개 raw 좌표.
- 연구 범위: 개발자 박스 보조 원시 포즈 후보 비교. 자동 두 선수 추적/전체 BMP 재현/부상 위험 분석이 아니다.
- 모든 조건은 같은3프레임과 각 검토자의 같은 visible 참조 집합으로 비교한다. 미완료 프레임을 골라 빼고 먼저 점수를 만드는 것은 허용하지 않는다. 원래7개 프레임 중 이번 계획에서 선택하지 않은0/60/90/150은 평가 완료 조건에 포함하지 않는다.

실제 준비 결과는 `data/derived/two_athlete/pose_reference_eval_v1`에 저장했다. `evaluation_plan.json`은 모델 출력과 비교 기준을 포함하므로 독립 주석자에게 미리 보여주지 않는다. `review_queue.json`에는 원본 검토 대상만 있고 모델 좌표가 없다. 실제 UI에도 예측을 추가하지 않았다.

## 현재 결과

**실제 수치 평가는 보류됐다.** 두 검토자의 실제 선택3프레임은 각각 검토0/72항목이고, 전체7프레임은 각각 미검토168점 상태다. `report.json`은 `status=blocked`, `reference_metrics=null`, `ground_truth_approved=false`다. 예측좌표144개를 확보했다는 사실이 정확한144점이라는 뜻은 아니다.

미검토 상태로 score 명령을 실제 실행해 실패 상태 종료와 수치 미생성을 확인했다. 결과는 `pose_reference_eval_blocked_v1`에 따로 보존했다. 같은 prepare 재실행 결과도 동일했다.

검토 UI 서버가 종료돼 있었으므로, 기존 `.server.lock`의 PID4820이 존재하지 않는 것을 확인한 뒤 잠금 파일 하나만 제거했다. 기존 주석 저장소를 사용해 서버를 숨김 백그라운드로 재시작했다. 확인 당시 PID40368, http://127.0.0.1:8765/ 이며 두 검토자 session API 응답과 head 해시 불변을 확인했다. 서버 상태는 이후 `data/annotations/landmark_review_v1/server_state.json`을 다시 확인한다. 이번 단계에서 UI 코드/레이아웃은 바꾸지 않았고 브라우저 시각 QA를 새로 수행한 것은 아니다.

검토자 안내: [먼저 검토할3프레임](expert_review_three_frames_v1.md).

## 지표 정의

지표는 각각의 검토자에 대해 따로 계산한다. 저장본의 `not_ground_truth=true`를 바꾸거나 두 검토자의 좌표를 평균내지 않는다. 완료 표시는 실제 독립성/정답성의 자동 인증이 아니므로 결과는 최종 합의 정답에 대한 논문용 정확도로 승격되지 않는다.

| 지표 | 정의와 제한 |
| --- | --- |
| visible reference points | 선택 프레임에서 검토자가 visible로 표시한 고관절/무릎/발목 점 수. 가림/불확실은 정답 좌표를 만들지 않음 |
| raw coverage | visible 참조 중 raw 예측 좌표가 있는 비율. 신뢰도/소유권 승인 비율이 아님 |
| mean/median error px | raw 예측이 있는 visible 참조에 대한 유클리드 거리 평균/중앙값. 누락 개수를 반드시 함께 보고 |
| within radius rate | 오차 <=20px인 점 수 / 모든 visible 참조 수. 예측 누락은 실패로 분모에 포함 |
| out of frame count | 참조가 visible인데 모델 좌표가 원본 화면 밖인 수. 해당 raw 좌표를 오차에서 삭제하지 않음 |
| opponent closer candidates | 같은 관절의 A/B 참조가 모두 보일 때, 예측이 자신의 참조보다 상대의 참조에 더 가까운 수. 동점은 세지 않음. 접촉 상황에서도 생길 수 있으며 ID switch 확정이 아님 |
| paired error delta | 두 조건 모두 예측이 있는 동일 참조점에서 second-minus-first 오차 평균. 공통 비교점 수를 별도 제공 |

20px는 이 원본 해상도1280x720에서 사용할 개발 진단 기준으로 고정했다. 임상 임계값/문헌 기반 보편 기준/PCKh가 아니다. 다른 해상도에 그대로 일반화하지 않는다. 참조 오차가 음수 차이로 줄어도 독립 test나 통계적 유의성이 입증되는 것은 아니다.

점별 원시 오차, 선수별/관절별 요약을 함께 남긴다. A/B는 **입력 대상 ID를 고정**하며 정답을 보고 Hungarian matching이나 A/B 교환으로 맞추지 않는다. 모델 score는 척도가 달라 같은 threshold로 자르지 않고 참고 필드로만 보존한다. 따라서 기존 배포 후보의 abstain/measurement_eligible 상태를 승인하는 평가가 아니다. `id_switch_count`와 `injury_risk`는 null이다.

## 무결성 및 검토 저장

prepare는 원본 packet/이미지 및 완료된 모델 checkpoint의 source/manifest hash를 확인하고 프레임 JSON 해시/PTS/원본 이미지 해시를 검증한다. 필요한 모델 출력 JSON만 소비하며, 사용하지 않는 NPZ/미리보기/가중치를 전부 재검증하거나 재추론하지 않는다. 모델별로 checkpoint/record/model/input-box 해시를 계획에 남긴다.

score는 고정 모델 입력을 다시 읽어 계획과 비교한다. 모델/프레임/조건/정규화 좌표가 바뀌면 거부한다. **이전 학습 exporter와 달리 이 평가 계획은 모델을 먼저 고정한 뒤 사람이 주석을 완성하는 흐름**이다. 그러므로 검토자가 새로 저장한 revision은 허용하고, 실제 사용한 두 revision을 결과에 기록한다. 최종 승인된 학습 데이터로 바꾸려면 별도의 review exporter 승인 절차가 필요하다.

계획 파일의 내용 해시를 결과에 보존한다. 이는 변경 탐지/실험 구분용이지 전자서명이나 정식 사전등록이 아니다. 반경/조건을 바꾸려면 새 spec/prepare/출력 이름으로 새 실험임을 명시한다. 이미 본 결과에 맞춘 기준 변경을 같은 실험으로 보고하지 않는다.

기존 개발자 박스/마스크를 사용했으며 특히 developer-coarse mask는 이전 예측을 본 뒤 작성된 비블라인드 조건이다. 조건 간 차이를 순수 마스크 효과나 BJJ 일반화 정확도로 과장할 수 없다. 현재3장은 독립 test가 아니다.

## 실행

프로젝트 루트에서, 두 사람이 우선3프레임을 실제 검토한 뒤 다음을 실행한다. 새 저장 내용이면 기존 report를 덮어쓰지 말고 새 출력 이름을 사용한다.

```powershell
& .\.venv-tracking\Scripts\python.exe -B tools\two_athlete\pose_reference_evaluation.py score --data-root . --plan data/derived/two_athlete/pose_reference_eval_v1/evaluation_plan.json --output data/derived/two_athlete/pose_reference_scored_v1
```

현재 `pose_reference_scored_v1`은 아직 생성하지 않았다. 검토가 미완료면 score는 null 지표 보고서를 저장하고 비정상 종료한다. 원본 주석은 건드리지 않는다. 검토가 완료되더라도 장면 전환이 미해결되거나 한 검토자에게 visible body reference가 하나도 없으면 지표를 계산하지 않는다.

## 검증

신규26테스트: 정확한 예측, 누락 포함 분모, 화면 밖 예측, score 무시, A/B 교환을 오차로 유지, 상대까지 동일 거리, 가림 제외, 검토 미완료/전환/동일 검토자/visible 참조0 차단, 선택하지 않은 프레임의 미완료 허용, 고정 모델에 새 검토 revision 사용, 해시/PTS/이미지/좌표/조건/ID 오류 거부, 예측 없는 검토 목록 및 결정론적 재실행.

전체 **283테스트 통과**: 추적/포즈/주석/학습/평가230개 + 데이터53개. 절차적으로 만든 단위 테스트 fixture만 수치 평가했고, 실제 전문가 정답으로 등록하지 않았다. 테스트 개수는 인식 정확도가 아니다.

```text
evaluation_plan.json
f0852238dd87f438ed50e31af85f4208905470b34041c01b7d04673b4fa6ce31
report.json
397bde287ac41ac6ac6c59e2f6e1a976ad72037168242dcb23fd2e1b1fc41c69
```

이번 단계는 여기서 완료한다. 다음은 실제3프레임 검토를 확보하고 고정 출력의 참조 오차를 확인하는 일이다. 그 결과로 주요 오류 부위/선수 혼동 후보를 정리한 뒤, 합의 주석과 별도 경기 validation을 확보해 실제 BJJ 적응 학습으로 연결한다.
