# v79 평가 규약 추가본 (2026-10-08) — 고관절 추가, 2D 무릎 각도 분석

기본 규약은 `docs/eval_protocol_v76.md`(범위 변경 메모 포함)이며, 이 문서는 사용자 결정(2026-10-08)에 따른 추가·변경만 적는다.
v76·v77·v78 문서와 결과물은 수정하지 않았다. 이전 코드·UI 백업: `archive/backup_20261008_v79prep/`.

## 1. 주석 항목 변경

- 선수별 관절: **고관절 2개 + 무릎 2개 + 발목 2개 = 6개**(프레임당 12개). 스키마 `eval-annotation-v79`(`tools/two_athlete/landmark_review_v79.py`).
- 고관절 위치: COCO 키포인트 관례의 고관절점(골반 옆, 대퇴골 머리 부근; 사타구니 주름 바깥쪽). 도복·하의 때문에 정확한 점이 안 보이면
  허리선과 허벅지 시작점으로 합리적으로 짚을 수 있을 때만 L1/L2 좌표를 남기고, 아니면 L3.
- 가림 수준 L0~L3, 좌우 불확실(`lr_uncertain`), 몸 영역 박스, 자세 라벨, 완료 조건은 v77과 같다(완료 시 12개 관절 모두 가림 수준 필요).
- 아직 주석된 자료가 없었으므로 라벨 이전(migration)은 없다. 도구: `tools/two_athlete/review_app_v79`, 패킷: `data/derived/two_athlete/eval_keyframes_v79/packets/`.

## 2. 평가 변경 (`tools/two_athlete/eval_v79.py`)

- 위치·소유권 지표에 고관절 포함(관절 종류별 표: hip/knee/ankle). 예측 고관절은 저장된 전체 키포인트 배열의 인덱스 11/12(COCO-17·WholeBody-133 공통)에서 가져온다(재추론 없음).
- **2D 무릎 각도 분석(하위 분석)**: 정답 고관절·무릎·발목 세 점이 모두 좌표(L0–L2)를 가진 선수-측면마다
  투영 무릎각 = 무릎에서 고관절 방향과 발목 방향 사이 각도(0–180°).
  - 예측: 자동 대응된 예측 인스턴스의 같은 측면 세 점(점수≥0.3). 좌우 불확실이면 두 측면 중 정답과 가까운 쪽.
  - 오차 = |예측각 − 정답각|. 세 점 중 하나라도 없으면 '계산 불가'(실패로 계산).
  - **상대 관절 사용**: 각도에 쓰인 예측점 중 하나라도 자기 정답점에서 0.05·s 밖이면서 상대 선수 정답 관절(고관절·무릎·발목 아무거나)에서 0.05·s 안이면 소유권 유래 오류로 표시.
  - 보고: 사례 수, 계산 가능 수, 오차 중앙값, 20°·10° 이내 비율(전체 분모), 상대 관절 사용 비율과 그 경우의 오차 중앙값, 가림 수준(세 점 중 가장 심한 수준)별, 조건별.
    3그룹 이상인 층만 그룹 bootstrap 구간.
  - 이는 **카메라 평면 투영각**이며 해부학적 굴곡각·관절 부하가 아니다. 임상 기준값·위험 판정은 하지 않는다.
- 주석자 간 일치도에 고관절 포함.

## 3. 2차 주석

- 대상 고정(v78, 시드 78): G10, G11, G15(다리 얽힘), G21(비교군), 40장. 2차 주석자가 확보되었다(2026-10-08).
- 2차 주석자는 주석자 2 칸만 사용하고, 1차 주석·모델 출력을 보지 않는다. 안내: `docs/annotator2_guide_v79.md`.

## 4. 실행

```powershell
Set-Location 'D:\Assign\JIUJITSU'
& '.venv\Scripts\python.exe' -B tools\two_athlete\launch_eval_v79.py G01          # 시작 → 출력된 http://127.0.0.1:8765 접속
& '.venv\Scripts\python.exe' -B tools\two_athlete\launch_eval_v79.py G01 --stop   # 종료(주석은 보존)
# 주석 완료 후
& '.venv-topdown\Scripts\python.exe' -B tools\two_athlete\eval_infer_v77.py --action gtbox --annotations data\annotations\eval_v79
& '.venv\Scripts\python.exe' -B tools\two_athlete\eval_v79.py --models rtmo_rtmw rtmo_l rtmo_dwpose yolo11x_pose rtmw_gtbox dwpose_gtbox --output data\derived\two_athlete\eval_v79_results
```

검증: 테스트 29개(v77 12 + v78 8 + v79 9, 모두 합성 사례) 통과. 합성 종단 실행 `data/derived/two_athlete/eval_v79_SYNTHETIC_smoke/`(결과 아님).
UI는 브라우저에서 6개 관절 표시·저장·스키마 확인, 실행기는 시작/종료 2회 반복과 잔여 프로세스 0을 확인했다.
G01 저장소(`data/annotations/eval_v79/G01`)는 이 시험으로 빈 초기본만 생성되어 있다(주석 내용 없음).
