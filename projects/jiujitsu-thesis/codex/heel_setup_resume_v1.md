## 2026-10-05: 저장 영상 Heel Hook 설정 구간 과제로 전환

사용자 승인으로 저장 단일 카메라 영상 우선. 실시간/부상 진단/과신전 예측을 완료한 것으로 보고하지 않는다. 관절기 설정=부상 발생이라는 가정 금지. 기존 좌표 결과 RTMO15/19 vs cross-model12/19, 공통점에서도 미개선 유지. 새 독립 성능 근거 없음.

새 packet `data/derived/two_athlete/heel_setup_continuous_packet_v1`: Brian Glick 개발 영상 raw PTS [70,84), 실제13.972291초,56표본. 원래[70,94)는 확대 편집을 발견해 제외; C의 parent artifact만 보존. 2초 raw contact sheet 사전 검토는 전 프레임 컷 인증이 아니다. 이용허가 미확인으로 로컬 개발 추론/검토 한정, 학습0/재배포 금지.

`heel_setup_geometry_v1`: RTMO-L CPU56회, 중복 억제 후2후보52/56, 관계 계산28/56, 상체기준점 부족24, 인물수보류4. 세 기하후보 true27/27/21, unknown112/224. 개수는 정확도가 아니며 관계 기준의 추가 효과 없음. local IDs/좌우/관절소유권 미검증, heel grip 관측없음, setup classifier 미학습. 같은 완료 작업 재추론 불필요.

새 `tools/two_athlete/heel_setup_interval_server_v1.py`와`heel_setup_interval_app`: raw video의 start/end만 전문가 독립 검토. 도구41 unit tests + desktop/mobile browser QA. 실제 `data/annotations/heel_setup_intervals_v1`은 초기0개; QA 검토를 복사하지 않는다. 8790 서버 link는 server_state.json 참고. 같은 PC 전용. 기존8770 서버/제출답안/모델 보존. 서버 재시작은 live PID/lock 확인 후 launcher, 임의 중복 실행 금지.

다음 승인 후 새 구간 검토 상태와 실패 원인을 확인한다. RGB 손/발 영역+전신 관계 모델 후보를 준비하되 임시 합의를 독립GT로 승격하지 않는다. 다른 선수/영상 그룹과 이용근거 확보가 학습 및 시험의 조건. ActionFormer는 과제 정의 참고만, 학습/재현 미실행. 초반부터설정보이는 onset은 censored; 실시간경고지연으로보고불가. 상세 `docs/heel_setup_video_v1.md`, 배포 audit 참고. 아래 과거 기록은 보존된다.

