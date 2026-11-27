# 주짓수 졸업논문 연구 자료

단일 카메라 주짓수 영상에서 고관절·무릎·발목의 위치 오류와 선수 소유권 오류를 평가한 연구의 원고, 코드, 실험 결과 및 작업 이력이다. 소속은 **순천향대학교 AI빅데이터학과**, 저자는 **박상현**이다.

## 핵심 연구·실험 코드

**[핵심 연구·실험 코드 바로가기](project/tools/two_athlete/)**

포즈 추정, 선수 추적, 상대 혼입 평가와 후속 실험에 사용한 코드다. 추가 실험·분석 코드는 [codex/](codex/)에서 확인할 수 있다. 방법과 코드의 연결은 [METHODS.md](METHODS.md), 실행 환경은 [REPRODUCIBILITY.md](REPRODUCIBILITY.md)를 참고한다.

## 최종 원고

2026-11-24 최종 양식 원고에 GitHub 전체 안내 주소를 추가한 **2026-11-27 수정본(11쪽)**을 현재 최종본으로 둔다. 최소 6페이지 분량 기준을 충족한다.

- [최신 PDF](project/docs/paper_github_link_20261127/%EC%A1%B8%EC%97%85%EB%85%BC%EB%AC%B8_%EC%B5%9C%EC%A2%85%EC%96%91%EC%8B%9D_GitHub%EC%B6%94%EA%B0%80%EB%B3%B8.pdf)
- [최신 한글 HWP](project/docs/paper_github_link_20261127/%EC%A1%B8%EC%97%85%EB%85%BC%EB%AC%B8_%EC%B5%9C%EC%A2%85%EC%96%91%EC%8B%9D_GitHub%EC%B6%94%EA%B0%80%EB%B3%B8.hwp) · [HWPX](project/docs/paper_github_link_20261127/%EC%A1%B8%EC%97%85%EB%85%BC%EB%AC%B8_%EC%B5%9C%EC%A2%85%EC%96%91%EC%8B%9D_GitHub%EC%B6%94%EA%B0%80%EB%B3%B8.hwpx)
- [이번 수정·검수 내역](project/docs/paper_github_link_20261127/%ED%8E%B8%EC%A7%91_%EA%B2%80%EC%88%98%EB%82%B4%EC%97%AD.txt)
- [이전 2026-11-24 양식 편집본](project/docs/paper_final_format_20261124/)
- [내용 검토를 반영한 서식 변경 전 Markdown](project/docs/paper_template_v7_revised.md)

## 읽는 순서

| 목적 | 안내 |
|---|---|
| 논문에 사용한 평가 방법과 핵심 결과 | [METHODS.md](METHODS.md) |
| 후속 실험과 전체 실험 디렉터리 | [EXPERIMENTS.md](EXPERIMENTS.md) |
| 원고·방법·도구의 변경 이력 | [CHANGELOG.md](CHANGELOG.md) |
| 실행 환경, 자료 준비와 재현 범위 | [REPRODUCIBILITY.md](REPRODUCIBILITY.md) |
| Claude에서 작성·수정한 내역 | [claude/README.md](claude/README.md) |
| 파일·문서·실험 목록과 SHA-256 | [catalog/](catalog/) |

## 자료 구성

`project/`는 원 연구 폴더의 코드·설정·문서·주석·구조화된 실험 산출물이다. `codex/`는 논문 연구용 Codex 작업 폴더에 남아 있는 연구 코드·검토 메모·편집 및 검증 도구다. `claude/`는 Claude로 작성한 연구 코드 복원본과 파일 변경 메타데이터이다. 초기 Heel Hook 탐색 단계부터 최종 소유권 오류 평가까지의 자료는 [실험 목록](catalog/experiments.tsv)과 원본 [연구 이력](project/RESUME.md)을 통해 연결된다.

공개 영상 원본·프레임 묶음, 설치된 가상환경, 외부 데이터셋 사본, 외부 모델 가중치 및 공급업체 소스 복사본은 로컬 자료로 유지한다. 공개 자료의 출처와 사용 조건은 기존 문서·설정·매니페스트에 남겨 두었다. 개별 제외 목록은 [catalog/exclusions.tsv](catalog/exclusions.tsv), 디렉터리 단위 제외 범위는 [REPRODUCIBILITY.md](REPRODUCIBILITY.md)에 기재하였다.

## 결과 해석

주 평가 자료는 38그룹·234프레임·판정 가능한 하체 관절 1,764개다. RTMO-L 박스와 RTMW-x를 연결한 주 파이프라인의 소유권·위치 정확도는 62.2%였다. 상대 가림과 자기 가림의 혼입률 차이는 불확실했고, 모의 클릭 개발 실험의 개선은 새 경기의 실제 사용자 시험에서 확인되지 않았다. 이 연구의 측정 범위는 단안 2D 위치 및 소유권 오류이며, 운동학·부상에 관한 해석의 범위는 최종 원고의 한계와 결론을 따른다.

이 업로드는 기존 파일의 정리·보존 작업이다. 새 모델 학습이나 성능 실험을 실행하지 않았다. 원 연구 전체에 대한 새 라이선스는 부여하지 않았으며, 외부 자료·모델은 각 출처의 이용 조건을 따른다.
