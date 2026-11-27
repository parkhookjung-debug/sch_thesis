# v78: 주석 전 준비 보완 (gap_audit_v78 2단계)

작성: 2026-10-08. 백업: `archive/backup_20261008_v78prep/`(eval_v77.py, review_app_v77, paper_draft_v77.md, visual_screen_v76.json). 고관절은 추가하지 않았다(미결정).

- **그룹 메타데이터** `data/derived/two_athlete/segment_selection_v76/group_meta_v78.json`: 포함·예비 28그룹의 복장(gi/no_gi/mixed),
  활동(demo/live, 세부 demo/drill/sparring/live_match/competition), 카메라(handheld/fixed), 표시(배경 인물·심판·화면 글자·핸드헬드·소형). 키프레임 확인 기반 AI 판단이며 주석 중 정정 가능.
  포함 25그룹: 다리 얽힘 시연 14·실전 3, 노기 11·기 6 / 비교군 시연 4·실전 4, 기 5·노기 2·혼합 1.
- **평가 코드** `tools/two_athlete/eval_v78.py`(eval_v77을 그대로 쓰고 확장): 주 분석 축=가림 수준, 조건은 보조(활동·복장 층화, 3그룹 미만 층은 구간 없이 기술 통계),
  좌우 확실 관절의 순서 매칭(`auto_ordered_side`), 메타 표시별 층화, 주석자 간 일치도(가림 κ·선형 가중 κ, 자세 κ, 좌표 0.05·s 이내 비율, A/B 지정 뒤바뀜 탐지).
  테스트 `test_eval_v78.py` 8개 + 기존 12개 = 20개 통과(합성 사례만). 합성 종단 실행: `eval_v77_SYNTHETIC_smoke/v78_results_SYNTHETIC/`(결과 아님).
- **2차 주석 하위집합**(시드 78 고정): G10, G11, G15(다리 얽힘), G21(비교군), 40장. 해당 패킷에 `second_annotator_v78.json` 표시,
  `review_app_v77`은 대상이 아닌 그룹에서 주석자 2 슬롯을 열면 경고한다.
- **원고** `docs/paper_draft_v78.md`: 2.4절(주짓수 포즈·밀착 상호작용 자료: Hudovernik & Skočaj 2022, CHI3D, Hi4D, Harmony4D; 모두 [확인 필요]),
  표 1(활동·복장 구성), 주 분석 축·층화 규칙, 2차 주석 하위집합, 조건 혼재 한계 추가.

주석 후 실행:

```powershell
& '.venv-topdown\Scripts\python.exe' -B tools\two_athlete\eval_infer_v77.py --action gtbox
& '.venv\Scripts\python.exe' -B tools\two_athlete\eval_v78.py --models rtmo_rtmw rtmo_l rtmo_dwpose yolo11x_pose rtmw_gtbox dwpose_gtbox --output data\derived\two_athlete\eval_v78_results
```
