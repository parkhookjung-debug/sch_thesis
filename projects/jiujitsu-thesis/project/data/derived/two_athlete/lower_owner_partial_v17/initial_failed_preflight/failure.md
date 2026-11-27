# v17 최초 실행 보존

2026-10-06. 최초 `output/lower_owner_partial_v17/plan.json` 준비 후 topdown 런타임에서 추론 스크립트 import 실패.

`lower_owner_partial_v17`이4개COCO관절ID를가져오려고평가모듈을import하면서추론런타임에없는SciPy를요구했다. ModuleNotFoundError: No module named scipy. 모델초기화·forward·optimizer0. 원plan/codeSHA기록은수정하지않았다.

관절ID상수만포함하도록추론core를분리하고새 `output/lower_owner_partial_v17_verified`에서새plan을생성한다. 기존실패plan을완료결과로사용하거나기존venv에패키지를추가하지않는다.
