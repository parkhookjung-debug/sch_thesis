# v118 이어서 하기 (2026-10-27 PC 종료 전 메모)

## 멈춘 상태
- COCO 2017 주석·val: 완료(압축 해제됨)
- COCO 2017 train: `data/external/coco2017_v118/train2017.zip` 일부만 받음(18,130,214,912 / 약 19,336,861,798 바이트, 약 94%)
  - 압축은 아직 풀지 않았다.
  - 이어받기가 된다(curl `-C -`). 손상이 의심되면 파일을 지우고 다시 받는다.
- CrowdPose: 완료(주석 + 이미지 압축 해제됨)
- 학습용 캐시(cache_val, cache_train): 아직 없음. 소량 확인용 cache_val_check만 있다.
- 학습·추론·채점: 하지 않음. 계획서 `docs/followup15_plan_v118.md`(부록 1 포함, 해시 고정)는 그대로다.

## 다음에 켰을 때(PowerShell, 순서대로)
1. 다운로드 재개. 남은 약 1.2GB를 받고 압축을 푸는 데 10–20분 걸린다.
   ```
   Start-Process D:\Assign\JIUJITSU\.venv\Scripts\python.exe -ArgumentList 'D:\Assign\JIUJITSU\tools\two_athlete\followup15_v118\fetch_v118.py' -WorkingDirectory D:\Assign\JIUJITSU -WindowStyle Hidden
   ```
2. 캐시 자동 생성(CPU). `fetch.log`에 FETCH_DONE이 찍히면 val → train 순서로 만든다(30–40분).
   ```
   Start-Process D:\Assign\JIUJITSU\.venv\Scripts\python.exe -ArgumentList 'D:\Assign\JIUJITSU\tools\two_athlete\followup15_v118\prep_v118.py' -WorkingDirectory D:\Assign\JIUJITSU -WindowStyle Hidden
   ```
   - 1과 2는 바로 이어서 실행해도 된다. 2는 다운로드가 끝날 때까지 기다린다.
   - 진행 확인: `data/external/coco2017_v118/fetch.log`, `data/derived/two_athlete/followup15_v118/prep.log`(PREP_DONE)
3. 사용자가 "돌려"라고 하면(.venv-vitpose, GPU) 아래 순서로 한다.
   - `train_v118.py train` → `train_v118.py val` → `train_v118.py infer` → `.venv`에서 `score_v118.py`(1회)
