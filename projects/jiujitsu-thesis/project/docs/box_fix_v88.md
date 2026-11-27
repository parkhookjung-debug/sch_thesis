# v88 몸 박스 다시 그리기 (2026-10-08)

v87 평가에서 저장된 몸 박스 318개(선수-프레임) 중 정상은 45개뿐이었다(다리 미포함 127, 관절 불일치 141, A·B 뒤바뀜 5).
박스가 선수 대응(IoU)과 거리 기준(대각선 5%/10%)을 정하므로, 박스만 다시 그린 뒤 재평가한다. 점·가림·자세는 건드리지 않는다.

## 시작

`박스수정_시작_v88.bat` 더블클릭 → 브라우저가 한 번 열리고 끝까지 이어서 작업(창을 닫아도 다시 실행하면 마지막 위치에서 재개).

- 화면: 분홍 점 = A 관절, 청록 점 = B 관절, 점선 = 기존 박스, 실선 = 새 박스.
- 규칙: **머리부터 발끝까지 보이는 몸 전체**. 가려진 부분은 늘리지 않음. 상체만 감싸면 안 됨.
- 키: `1` A 박스 드래그 → (자동으로 B로 넘어감) `2` B 박스 드래그 → `Enter` 저장 후 다음.
  `S` A/B 박스 바꾸기, `K` 기존 박스가 맞음(그대로 저장), `←/→` 이동.
- 자기 관절점이 새 박스 밖에 있으면 노란 테두리로 표시되고 저장 전에 확인을 묻는다.
- 목록: 문제 프레임 156장이 먼저, 정상 15장은 아래(확인만, 필요하면 K).

예상 시간: 프레임당 20–30초 → 156장 약 1–1.5시간.

## 먼저 할 일 (점 찍기 도구 `정답표시_시작.bat`)

- V02: 완료 3장 → 2장 더(목표 5장).
- G36 프레임 4040: 작업 중 상태 → 마무리.
박스 도구는 "완료" 프레임만 목록에 올리므로, 이 둘을 마친 뒤 박스 도구를 다시 열면 추가된다.

## 저장

- 새 박스: `data/annotations/box_fix_v88/<그룹>/head.json` + `revisions/<sha256>.json`(추가 전용, 이력 보존).
- 프레임 기록: `{"A": [x1,y1,x2,y2], "B": [...], "status": "fixed"|"kept"}`.
- 원래 점 주석 `data/annotations/eval_v79`는 읽기만 한다.
- 평가용 병합본은 복사본 `data/derived/two_athlete/eval_v88_merged_annotations`에 만든다(`status: fixed`인 박스만 교체, 변경 내역 `merge_log.json`).

## 재평가 (박스 수정 후)

```
.venv\Scripts\python.exe -B tools\two_athlete\eval_v88.py merge
.venv-topdown\Scripts\python.exe -B tools\two_athlete\eval_infer_v77.py --action gtbox --annotations data\derived\two_athlete\eval_v88_merged_annotations --packets-root data\derived\two_athlete\eval_keyframes_v79 --tag _v88
.venv\Scripts\python.exe -B tools\two_athlete\eval_v88.py eval
```

분석은 v87과 동일, 출력은 `data/derived/two_athlete/eval_v88_results`. 자동 모델 추론 결과는 박스와 무관하므로 재사용하고, 정답 박스 진단(RTMW/DWPose + 정답 박스)만 다시 돌린다.

## 코드

- `tools/two_athlete/box_fix_v88.py` — 분류(정상/다리 미포함/불일치/뒤바뀜), 작업 목록, 검증, 병합.
- `tools/two_athlete/boxfix_app_v88/` — 서버(127.0.0.1:8785, Host·Origin·CSRF 확인, 잠금 파일) + 화면.
- `tools/two_athlete/launch_boxfix_v88.py`, `박스수정_시작_v88.bat`.
- `tools/two_athlete/eval_v88.py` — merge / eval.

## 점검 (브라우저, 임시 저장소)

드래그로 A 박스 → 자동 B 전환, 박스 밖 점 경고(취소 시 저장 안 됨, 확인 시 저장), S 바꾸기, K 유지, 저장 후 다음, 새로고침 후 위치 재개를 확인했다.
실제 저장소에는 아무것도 쓰지 않았다.
