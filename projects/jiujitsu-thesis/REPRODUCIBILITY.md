# 실행 환경과 재현 범위

## 코드 위치

```text
project/bjj_pilot/             자료 등록·검증·주석 일치도·그룹 감사
project/tools/two_athlete/     다인 포즈·소유권·추적·후속 실험 도구
project/tools/pose_smoke/      포즈 추론 환경 점검
project/config/               연구 규약과 초기 설정
project/configs/              단계별 설정
project/tests/                자료 처리·검증 테스트
project/data/annotations/     보존된 사람 주석
project/data/manifests/       출처·선별·분할 매니페스트
project/data/derived/         보존된 구조화 결과·계획·검산
codex/                        연구·검토·편집·검증 작업 코드
claude/recovered-files/       Claude 기록에서 복원한 임시 코드
```

## 실행 전 확인

기존 코드에는 원 작업 환경인 `D:/Assign/JIUJITSU`와 개별 가상환경·가중치 경로가 포함되어 있다. 사용하는 도구의 경로 설정과 입력·출력 옵션을 먼저 확인한다. 원본 영상은 해당 출처의 이용 조건에 맞게 준비하며, 학습·개발·최종 평가의 자료 역할을 구분한다.

환경 명세는 [기본 추적 requirements](project/tools/two_athlete/requirements.txt), [하향식 모델 requirements](project/tools/two_athlete/requirements-topdown.txt), [포즈 점검 requirements](project/tools/pose_smoke/requirements.txt)와 각 실험 보고서에 있다. 여러 도구가 서로 다른 PyTorch·CUDA 환경을 사용했으므로 해당 실험의 실행 기록을 따른다.

기본 자료 도구의 명령 목록은 저장소 루트에서 다음과 같이 확인한다.

```powershell
cd projects/jiujitsu-thesis/project
python -m bjj_pilot --help
```

모델 추론·학습·다운로드 도구는 각 파일과 연결 문서에 기록된 입력 조건·공개 가중치·자료 승인 상태를 확인한 뒤 실행한다. 이 정리 과정에서는 새 추론·학습·벤치마크를 수행하지 않았다.

## 보존된 자료와 외부 자료

코드, 문서, 설정, 사람 주석, 매니페스트와 구조화된 실험 기록을 보존했다. 최종 원고의 표·그림은 원고 파일과 해당 assets 폴더에 있다. 파일 해시는 [catalog/files.tsv](catalog/files.tsv), 개별 제외 목록은 [catalog/exclusions.tsv](catalog/exclusions.tsv)에 있다.

다음 디렉터리·자료 유형은 업로드용 파일 탐색에서 제외했다: `.git`, `.venv*`, `__pycache__`, `node_modules`, `Ultralytics`, `vendor_ext`, `vendor`, `third_party`, `site-packages`, 설치된 `runtime`, `data/raw`, `data/external`, 외부 `official` 데이터 사본, 모델 가중치·checkpoint 폴더, 원본 영상·개별 프레임 이미지·수치 특징 바이너리와 중복 ZIP 배포 묶음. 구조화 결과에 내장 영상을 포함할 수 있는 파생 HTML·노트북도 제외했다. 외부 모델·데이터의 라이선스와 다운로드 절차는 원 문서·설정의 출처를 따른다.

Claude 작업은 파일 변경의 시각·경로·종류·결과와 확인 가능한 코드 복원본을 보존했다. 사용자·AI 대화 원문, 프롬프트, 도구 응답 원문, 개인 메모와 인증 설정 파일은 공개 자료에서 제외했다. 변경 본문은 공개 변경 목록에 넣지 않고 해시로 표시했다.

이 아카이브는 코드·기록의 보존 범위를 설명한다. 외부 가중치·영상 및 생략된 바이너리까지 제공하는 완전한 오프라인 실행 패키지는 아니며, 각 결과의 재현 범위는 해당 실험 문서와 산출물로 확인한다.

## 이번 아카이브 검수에서 실행한 범위

원본 파일 35,810개의 SHA-256과 새 안내 문서의 로컬 링크 531개를 대조했다. 최종 PDF는 11쪽이고 한글 편집본의 소속·표기 제외를 확인했다. `python -m bjj_pilot --help` 실행을 확인했다.

기본 자료 등록·검증 테스트 49개는 통과했다. 묶음 테스트에서 영상 처리 관련 4개 모듈은 검수용 Python에 OpenCV 등이 없어 import 단계에서 실행되지 않았고, 미디어 통합 4개는 프로젝트 미디어 바이너리가 없어 건너뛰었다. 관련 영상 환경은 위 requirements와 원 실험 환경을 준비해야 한다. 전체 연구 도구와 모델 성능을 새로 검증한 결과로 해석하지 않는다.

## Windows의 긴 경로

프레임·검토자·리비전 해시를 보존한 일부 경로는 길다. Windows에서는 짧은 위치에 복제하고 필요한 Git 명령에 `-c core.longpaths=true`를 적용한다. 이 업로드에서도 원래 파일명을 유지한 채 해당 명령 옵션으로 인덱싱했다.
