# v77: 주석 도구·모델 추론·평가 코드 준비 (사람 주석 전 단계)

작성: 2026-10-08. 범위: 다리 얽힘 전반 vs 비관절기 비교군(힐훅 하위군 없음). 규약: `docs/eval_protocol_v76.md`.
**아직 사람 주석이 없으므로 성능 결과는 없다.** 아래 합성 점검 수치는 코드 확인용이며 논문에 쓰지 않는다.

## 1. 주석 패킷과 도구

- 패킷 25개: `data/derived/two_athlete/eval_keyframes_v77/packets/<그룹>/` — v76 패킷의 프레임·manifest를 그대로 복사하고
  v77 형식 주석 파일(reviewer_1/2, review_template)을 새로 만들었다. **v76 패킷은 수정하지 않았다.**
- v77 형식(`tools/two_athlete/landmark_review_v77.py`): 프레임별 `position_name`(ashi_garami / outside_ashi / saddle / fifty_fifty /
  other_entanglement / non_entanglement), 선수별 `body_box`·`lr_uncertain`, 무릎·발목 4개 관절별 `occlusion`(L0~L3)과 좌표(L0 필수, L1·L2 선택, L3 없음).
  완료 프레임은 주석자 ID·장면 전환·자세·두 선수 식별·몸 영역 박스·8개 관절 가림 수준이 모두 있어야 한다.
- 도구: `tools/two_athlete/review_app_v77/`(기존 review_app 복사본, 모델 출력 없음). 박스 그리기(B키), 가림 수준(0~3키), 자세 선택,
  좌우 불확실 체크, 자동 저장·revision 이력·충돌 방지는 기존과 같다. 기존 `review_app`은 변경하지 않았다.
- QA: 스크래치 폴더에서 서버를 띄워 박스·L0~L3·좌표·자세·완료 조건 저장과 검증기 통과를 브라우저로 확인했다(콘솔 오류 0). 실제 주석 저장소는 아직 없다.

실행 예(G01):

```powershell
Set-Location 'D:\Assign\JIUJITSU'
& '.venv\Scripts\python.exe' -B 'tools\two_athlete\review_app_v77\launch_review.py' --packet 'data\derived\two_athlete\eval_keyframes_v77\packets\G01' --output 'data\annotations\eval_v77\G01' --video 'data\derived\two_athlete\heel_youtube_collect_v75\sources\AVj485qhWj4\source.mp4' --port 8765
```

각 그룹의 원본 영상 경로는 패킷의 `packet_v77.json`(video_path)에 있다. 출력은 반드시 `data/annotations/eval_v77/<그룹>`으로 둔다(평가 코드가 이 위치를 읽음).

## 2. 동결 모델 추론 (250장 전체)

`data/derived/two_athlete/eval_inference_v77/<모델>/<그룹>.json` — 원 좌표·점수·박스 저장, 조정·정답 박스 사용 없음.

| 모델 | 내용 | 그룹 파일 |
| --- | --- | ---: |
| rtmo_rtmw (주) | RTMO-L 박스 → RTMW-x 133점 (v76 초안 재사용, 해시 기록) | 25 |
| rtmo_l | RTMO-L 자체 17점 | 25 |
| rtmo_dwpose | RTMO-L 박스 → DWPose-L 133점 | 25 |
| yolo11x_pose | YOLO11x-pose 17점(별도 검출기, conf≥0.25, 960) | 25 |

오라클(정답 몸 박스 입력) 진단은 사람 주석 후 `eval_infer_v77.py --action gtbox`로 만든다(rtmw_gtbox, dwpose_gtbox).
MaskPose/PMPose는 기존 별도 환경 의존성 때문에 이번 비교에 넣지 않았다.

## 3. 평가 코드

- `tools/two_athlete/eval_v77.py`: 규약 그대로 구현 — 박스 IoU 선수 대응, 선수 안 순서 없는 무릎·발목 매칭, 0.05·s/0.10·s,
  결과(정답/상대 혼입/위치 이탈/누락/판단 불가), 소유권+위치 및 위치만 정확도, 가림 수준·조건·자세·관절·심판별 표,
  그룹 단위 bootstrap 95% 구간, 신뢰도 문턱 곡선, 오라클 선수 대응 모드. 완료 프레임만 평가하고 누락을 분모에 포함한다.
- 테스트 `test_eval_v77.py` 12개(합성 사례만) 통과: 정답/좌우 교환/상대 혼입/이탈/누락/판단 불가/검출 없음/오라클≥자동/bootstrap/곡선/스키마.
- 합성 종단 점검: `eval_synthetic_v77.py` → `data/derived/two_athlete/eval_v77_SYNTHETIC_smoke/`(README에 결과 아님 명시).
  가짜 주석은 YOLO 출력+잡음+무작위 가림으로 만들었으므로 YOLO가 높게 나오는 것은 설계상 당연하며 의미가 없다.
  정답 박스 오라클 경로도 합성 주석으로 실행해 `eval_inference_v77/*_gtbox_SYNTHETIC`에 저장했다(이름에 SYNTHETIC 표시).

사람 주석 후 실행:

```powershell
& '.venv-topdown\Scripts\python.exe' -B tools\two_athlete\eval_infer_v77.py --action gtbox
& '.venv\Scripts\python.exe' -B tools\two_athlete\eval_v77.py --models rtmo_rtmw rtmo_l rtmo_dwpose yolo11x_pose rtmw_gtbox dwpose_gtbox --output data\derived\two_athlete\eval_v77_results
```

## 4. 원고

`docs/paper_draft_v77.md`: 다리 얽힘 제목, 서론·관련 연구·자료(실제 수집·선별 수치)·주석 규약·지표·표/그림 계획([결과 입력 예정])·
한계(단일 주석자, CC 한정, 힐훅 그룹 없음, 2D)·부록(v69–v72 보정 실패). 참고문헌 일부는 [확인 필요] 표시.
