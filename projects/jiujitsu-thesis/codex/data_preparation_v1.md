# 제공 영상 확장과 공개 BJJ 추가 학습 준비 v1

완료일: 2026-09-16. 프로젝트: `D:\Assign\JIUJITSU`.

## 완료 범위

- 사용자가 보낸 YouTube 6개 모두 로컬 준비 완료. 기존 1개 재사용, 나머지 5개 신규 확보.
- 전체 5,496프레임 디코딩과 ffprobe PTS 개수 일치 확인. 영상별 6개, 총 36개 원본 표본 PNG와 비교 그림 생성.
- 36개 표본의 개발용 겹침 조건 분류 완료. 독립 전문가 주석/관절 정답은 아님.
- 공식 BJJ 주석 120,279건의 형식을 읽고, 12개 이미지/24개 포즈 후보를 실제로 확보·변환함.
- COCO body17 → MaskPose body23 후보 연결, 없는 점 비워 두기, 학습 준비 상태 및 그룹 분할 누수 검사 구현.
- Harmony4D 고정 revision의 실제 파일 목록과 크기를 확인했으며 대형 archive는 다운로드하지 않음.
- 전체 코드 테스트 152개 통과(추적·준비 99, 기존 데이터 53). 재개/재검증 시 불필요한 다운로드·추론 없음.

**이는 데이터와 학습 연결 준비 완료이지 모델 추가 학습 또는 인식 향상 완료가 아니다.** 새 영상에 포즈 모델 추론을 실행하지 않았으며 optimizer step은 0이다.

## 사용자 영상

아래 시간·fps는 내려받은 배포 스트림의 메타데이터/PTS다. 촬영 원본 속도, 슬로모션 유무, 단일 연속 촬영 또는 카메라 컷이 없음을 보증하지 않는다. 브라우저에서 이전에 표시된 길이와 약간 다를 수 있다.

| 제공 영상 | 해상도 | 길이 | 평균 fps | 프레임 | 잠정 개발 용도 |
| --- | --- | --- | --- | --- | --- |
| [msa-iDEgKUs](https://www.youtube.com/shorts/msa-iDEgKUs) | 720x1280 | 17.084초 | 29.970 | 512 | 첫 신규 비교: 분리된 자세에서 밀착으로 변화 |
| [goucySLD3Os](https://www.youtube.com/shorts/goucySLD3Os) | 720x1280 | 17.684초 | 23.976 | 424 | 도립·심한 가림·세로 크롭 스트레스 |
| [7oqDK4kk4-I](https://www.youtube.com/shorts/7oqDK4kk4-I) | 720x1280 | 28.829초 | 29.970 | 864 | 심판 가림/다른 기술 후보 비교 |
| [Ob6Jm8cmB_Q](https://www.youtube.com/shorts/Ob6Jm8cmB_Q) | 720x1280 | 19.133초 | 30.000 | 574 | 큰 자막·제한된 관절 세부 정보 |
| [hC6CdluNUy8](https://www.youtube.com/watch?v=hC6CdluNUy8) | 1280x720 | 80.681초 | 29.970 | 2,418 | 기존 개발 참조, 반복/컷 확인 필요 |
| [vghk73Trxtk](https://www.youtube.com/shorts/vghk73Trxtk) | 720x1280 | 11.733초 | 60.000 | 704 | 자세·구도 전환 비교 |

`data/derived/video_batch_v1` 아래 영상 ID별 폴더에 receipt, metadata, probe, timestamps, frames, contact_sheet가 있다. 기존 가로 영상은 해당 receipt의 원래 source_path를 가리키며 다시 복사하지 않았다. 신규 영상은 각 폴더의 `source.mp4`에 있다. 영상 전용 스트림을 선택했다.

공개 접근만 사용했고 로그인 쿠키·유료 접근·차단 우회는 사용하지 않았다. 이 사본은 촬영 원본이 아닌 YouTube 배포본이다. 다운로드 성공을 연구 이용/학습/재배포 허가로 간주하지 않으며 공식 sources/전문가 주석 목록에는 편입하지 않았다.

### 표본 관찰

동일한 10/25/40/55/70/85% 프레임 위치에서 표본을 선택했다. 프레임 index와 실제 PTS를 보존했다. 아래 수치는 **표본 36장의 개발자 시각 분류**일 뿐 전체 영상 비율이나 모델 성능이 아니다.

- 몸통 구분이 비교적 명확한 장면: 3장. 접촉 자체가 없다는 뜻은 아님.
- 부분 겹침: 10장.
- 심한 겹침/얽힘: 22장.
- 전경 가림으로 평가하기 어려움: 1장. `7oqDK4kk4-I` 604프레임의 심판 가림.

자세한 기준과 관찰은 `developer_screening.json`에 별도로 기록했다. 원본 receipt의 전문가 검토 상태는 미검토로 유지했다. 기술명은 게시자 제목/화면 문구를 참고할 뿐 확정하지 않았고, 다른 관절기를 안전한 음성 사례로 분류하지 않았다.

파일 해시는 6개 모두 다르지만 **6개 독립 경기/선수 집단이라는 뜻은 아니다.** 선수, 경기, 원자료, 리플레이와 다른 카메라 시점 간 중복 관계가 미확정이라 모든 표본을 development-only로 둔다. 인접 프레임 무작위 학습/평가 분할은 금지한다.

### 바로 확인할 그림

- [첫 영상](../data/derived/video_batch_v1/msa-iDEgKUs/contact_sheet.jpg)
- [도립·밀착 영상](../data/derived/video_batch_v1/goucySLD3Os/contact_sheet.jpg)
- [심판 가림 영상](../data/derived/video_batch_v1/7oqDK4kk4-I/contact_sheet.jpg)
- [자막·크롭 영상](../data/derived/video_batch_v1/Ob6Jm8cmB_Q/contact_sheet.jpg)
- [기존 가로 영상](../data/derived/video_batch_v1/hC6CdluNUy8/contact_sheet.jpg)
- [자세 전환 영상](../data/derived/video_batch_v1/vghk73Trxtk/contact_sheet.jpg)

## 공개 자료 준비

### ViCoS BJJ

[공식 데이터 설명](https://www2.vicos.si/resources/jiujitsu/)의 자료를 사용했다. 해당 공개 포즈는 자동 추정 뒤 선별된 자료이며 정확성이 보장되지 않는다. 라이선스는 CC BY-NC-SA 4.0이다. 현재 프로젝트의 사용 범위·출처 표기 확인은 별도로 남겼다.

- `data/external/vicos_bjj_v1/annotations.json`: 208,848,730바이트, 120,279행/18개 위치 클래스.
- SHA256: `b7633ed161372bef7d0dcdd2cb3bc69400147b6a2532a4a5b8070048a1dd62bc`.
- 이미지 archive 전체 크기는 10,043,058,772바이트. 표준 HTTP Range와 Python zipfile로 필요한 구간만 읽어 이번 전송은 11,622,081바이트였다. 전체 ZIP을 내려받지 않았다.
- 위치 클래스를 나눠 12개 실제 이미지와 선수 포즈 후보 24개를 준비. 대표성 있는 학습셋/성능평가셋이 아니라 형식·로딩 검증용 소규모 묶음이다.
- `subset_v1/candidates.json`: 원래 COCO17 좌표·점수 보존, MaskPose23의 0~16에만 연결. 17~22는 null이며 향후 loss weight는 0으로 해야 한다. 이 추가 6점은 발가락/뒤꿈치가 아니다.
- 모델 confidence를 COCO visibility나 해부학적 정답으로 바꾸지 않았다. 발가락/뒤꿈치/선수 mask는 제공되지 않은 것으로 처리.
- 408개 후보 좌표가 모두 해당 이미지 범위 안에 있음은 확인했다. 이는 관절 정확도나 선수 소유권 검증이 아니다.
- 파일명 앞 두 자리의 16개 sequence prefix를 발견했지만, 이를 독립 경기 또는 선수 집단으로 단정하지 않았다. 동기화 카메라와 같은 선수 중복을 추가 확인해야 한다.

[공개 자료 12장](../data/external/vicos_bjj_v1/subset_v1/contact_sheet.jpg)

### Harmony4D

[공식 데이터 저장소](https://huggingface.co/datasets/Jyun-Ting/Harmony4D/tree/3fedb23fd9d1a92541d98ccbce025c695bd752e4)의 revision을 고정해 train 파일 목록을 보존했다. 카드에는 MIT가 명시되어 있지만 설명이 매우 짧아 파일 구성과 개별 데이터/구성요소 조건을 추가 확인해야 한다.

- `train/02_grappling.zip`: 44,070,674,836바이트(약 44.07GB).
- `train/03_grappling2.zip`: 16,950,485,012바이트(약 16.95GB).
- 두 archive는 이번에 다운로드하지 않았다. 실제 이미지/주석 구조 변환도 아직 하지 않았다.
- 향후 활용해도 추론 입력은 한 카메라 시점으로 유지한다. 같은 동기화 장면의 카메라들을 학습/평가에 나눠 넣지 않는다.

## 추가 학습 준비물

`config/adaptation_draft_v1.json`은 **학습 설계 초안이며 실행 가능한 trainer config가 아니다.** 다음을 명시했다.

1. 먼저 body 관절 인식만 비교하고 위험 동작 분류는 학습하지 않는다.
2. 공개 자동 포즈를 검토용 후보로 두고, 해부학적 좌우/소유권/누락을 확인한다. 자동 후보를 무조건 정답으로 되먹이지 않는다.
3. 누락된 관절을 0,0의 정답으로 채우거나 점수를 실제 가시성으로 변환하지 않는다.
4. MaskPose 추가 학습에는 별도 선수 마스크와 검수가 필요하다. 공개 pose JSON만으로 mask-conditioned 학습 자료가 완성되는 것은 아니다.
5. 사용 조건, 이미지 로딩, 주석 검토, 경기/선수/카메라 그룹 확인 후에만 split을 지정한다.

`training_readiness.py`는 상태 플래그와 그룹 누수를 검사한다. 같은 경기·선수 그룹이 train/test에 걸치면 거부하고, 검토 전 자료도 거부한다. 이 도구 자체가 법적 권리나 주석의 실제 정확성을 증명하지는 않는다. 현재 12개 공개 후보 중 이 준비 상태 검사를 통과한 것은 0개이며 학습은 시작하지 않았다.

## 코드·재개·검증

- `tools/two_athlete/video_batch_prepare.py`: 영상별 receipt/checkpoint. 완료 영상은 해시만 검사하며 재다운로드/재디코딩하지 않음. 실패 receipt는 성공으로 취급하지 않음.
- `tools/two_athlete/public_bjj_prepare.py`: 크기 제한 Range 다운로드, 표준 ZIP CRC 검사, 후보 변환. 준비 중에는 `.building`에 보존하고 완성되면 결과 디렉터리로 전환. 중단 시 검증된 이미지 재사용.
- `tools/two_athlete/training_readiness.py`: 검토 상태와 그룹 누수 검사.
- `tools/two_athlete/data_preparation_audit.py`: 영상·공개 이미지·후보 대응 통합 점검.
- `data/derived/video_batch_v1/preparation_audit.json`: 6영상/5,496프레임/36표본/12공개 이미지/24포즈 후보 확인 결과.

기존 Python 환경을 재사용했고 패키지를 추가 설치하지 않았다. 완료 영상 및 공개 자료의 보존 스냅샷 재실행 시 다운로드 없이 검증 종료를 확인했다. 새 준비 테스트 14개 포함 전체 152개 통과. 모델 인식률과 무관한 코드 검증 수치다.

```powershell
Set-Location D:\Assign\JIUJITSU
& .\.venv\Scripts\python.exe -B data\derived\video_batch_v1\runner_snapshot.py --project D:\Assign\JIUJITSU --output data\derived\video_batch_v1 --max-videos 2
& .\.venv\Scripts\python.exe -B data\external\vicos_bjj_v1\subset_v1\runner_snapshot.py --annotations data\external\vicos_bjj_v1\annotations.json --output data\external\vicos_bjj_v1\subset_v1 --limit 12
```

## 다음 실험 제안

우선 `msa-iDEgKUs`의 분리/부분 겹침/심한 겹침 표본에 현재 고정 모델을 같은 조건으로 실행하고, `goucySLD3Os`를 어려운 조건의 비교로 추가한다. 새 영상에서 **어디까지 일반화되는지**를 먼저 기록할 수 있다. 동시에 공개 자료의 이미지-포즈 후보를 검수하고 경기/선수 그룹을 정리해 실제 추가 학습으로 연결한다. 이번 결과를 인식 개선이나 학습 완료로 보고하지 않는다.
