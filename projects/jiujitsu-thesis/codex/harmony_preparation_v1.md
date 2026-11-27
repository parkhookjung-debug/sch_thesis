# Harmony4D 접촉 데이터 준비 v1

작업일: 2026-09-19. 프로젝트: `D:\Assign\JIUJITSU`.

## 완료 범위와 판단

공식 Harmony4D의 작은 실제 표본을 확보하고 2D 라벨 형식, 이미지 대응, 관절 대응, 그룹 분할 계약을 확인했다. **6개 이미지, 이미지당 2명으로 총12개 인물 표본, 하지6점씩 총72개 후보 좌표**다. 12명의 서로 다른 선수를 확보했다는 뜻이 아니다.

6개 원본/오버레이를 모두 시각 검토했다. 선택된 표본은 모두 서서 맞잡거나 접촉을 준비/해제하는 장면이고, 바닥에서 하지가 얽힌 표본은 없었다. 따라서 **데이터 연결은 확인했지만 이 묶음을 Heel Hook 학습셋으로 채택하지 않는다.** 이 관찰은 선택한 6장에 한정하며 Harmony4D 전체에 바닥 동작이 없다는 결론이 아니다.

현재 학습 가능 표본0, optimizer step0, 정확도 미측정이다. 단순 범용 모델 교체를 반복하지 않고 대상 동작 데이터의 적합성을 확인하는 단계다.

## 출처와 라벨의 성격

- [Harmony4D 공식 저장소](https://github.com/jyuntins/harmony4d), 로컬 commit `88065b1b0b89b92b824615e1ea930f317e5b1367`.
- [공식 다운로드 안내](https://github.com/jyuntins/harmony4d/blob/88065b1b0b89b92b824615e1ea930f317e5b1367/assets/DOWNLOAD.md).
- [공식 라벨 설명](https://github.com/jyuntins/harmony4d/blob/88065b1b0b89b92b824615e1ea930f317e5b1367/assets/VISUALIZE.md): 배포 2D는 SMPL45, 3D pose는 COCO-WholeBody, box는 투영한 SMPL mesh에서 생성. 서로 다른 형식을 혼용하지 않는다.
- [논문](https://arxiv.org/html/2410.20294v1)은 다중 카메라, 포즈 추정·삼각측량·mesh 최적화를 이용해 라벨을 생성하고 단안 모델 적응에 활용한다. 공식 연구 라벨이라는 지위와 본 프로젝트의 독립 전문가 수작업 정답은 구분한다. 라벨을 전부 수작업하지 않았다는 이유만으로 사전학습 활용을 배제하지 않지만, 그 생성 방식과 오차 가능성을 기록해야 한다.
- [고정 데이터 버전](https://huggingface.co/datasets/Jyun-Ting/Harmony4D/tree/3fedb23fd9d1a92541d98ccbce025c695bd752e4), HF revision `3fedb23fd9d1a92541d98ccbce025c695bd752e4`.

단일 카메라 조건은 추론 입력에 관한 것이다. 여러 카메라로 생성한 공식 학습 라벨을 쓰더라도 실제 모델 입력을 한 시점의 RGB로 제한하면 연구 조건과 양립할 수 있다. 다중 카메라 추론 성능을 본 시스템 성능으로 제시하지 않는다.

## 이용 조건 확인

HF 데이터 카드는 `license: mit`만 담은 짧은 문서다. 실제 카드를 `data/external/harmony4d_v1/sources/hf_card.md`에 보존했다(SHA256 `d8d7a46d41a1a37fe4f0a5f637bf55c649310185329127d8a2204632e480be17`). 공식 코드 저장소에도 MIT 라이선스가 있다. 프로젝트 웹사이트의 CC BY-SA 표기는 웹사이트 소스에 관한 것으로, 이를 데이터 라이선스로 대체하지 않는다.

SMPL 모델 파일은 별도 등록/사용 조건이 있는 구성요소다. 이번에는 공개된 2D 좌표·이미지만 읽었고 SMPL 모델 가중치 다운로드·mesh 생성·등록 우회를 하지 않았다. 공개 라벨의 후속 학습/배포 범위에 대한 검토 상태를 별도로 남겼으며, 코드 라이선스만으로 모든 구성요소의 사용을 승인한 것으로 간주하지 않는다. 이는 법적 허용 여부를 확정하는 판단이 아니다.

## 최소 다운로드와 고정 표본

대상 archive: `train/03_grappling2.zip`, 전체 크기 **16,950,485,012 bytes**. 전체 다운로드 없음.

- 먼저 ZIP central directory를 표준 HTTP Range로 읽었다. 내부 항목219,881개, 전송30,865,086 bytes.
- 해당 목록에서 이름순 첫 두 시퀀스, `cam01`, 매칭된 프레임 목록의 10/50/90%를 이미지 확인 전에 고정했다.
- 실제 이미지6개/pose NPY6개/box NPY6개만 읽었다. 표준 zipfile의 CRC 검사와 개별 SHA256을 보존했다.
- 추출 단계 전송31,826,244 bytes. 여기에는 ZIP 목록을 다시 읽은 비용도 포함된다. 두 단계 합계 **62,691,330 bytes(약62.69MB)**. 약1MB 이미지 묶음만 받았다고 과소 보고하지 않는다.
- 목록 단계32MiB, 추출 단계48MiB의 회당 전송 상한. HTTP 206 및 정확한 Content-Range/ETag가 맞지 않으면 전체 응답을 거부한다.
- 공식 LFS의 archive SHA256은 메타데이터로 보존했지만 전체 파일을 받지 않았으므로 전체 SHA256을 직접 검증했다고 주장하지 않는다.

| 시퀀스 | 카메라 | 선택 원본 프레임 | 해상도 | 확인한 범위 |
| --- | --- | --- | --- | --- |
| 001_grappling2 | cam01 | 16,79,141 | 3840x2160 | 접근/서 있는 접촉 |
| 003_grappling2 | cam01 | 42,208,374 | 3840x2160 | 서 있는 접촉/분리 |

해당 번호는 배포 프레임 식별자이며 이번에는 시간 분석이나 PTS 검증을 하지 않았다. 본 묶음은 자료 구조 확인용으로 개발자가 이미 열어 보았으므로 독립 test 자료가 아니다.

## 관절 대응과 검사

실제 NPY는 `aria01`, `aria02`를 key로 갖는 object dictionary다. pose는 각각45x2, box는4개 좌표였다. 무제한 pickle 로드 대신 필요한 NumPy 배열 타입만 허용하는 제한된 decoder를 사용했고 허용하지 않은 global, 비정상 shape, 비유한 값, 과대 파일, 덧붙은 데이터를 거부한다. 이 검사로 라벨의 해부학적 정확성이 증명되는 것은 아니다.

첫24점이 SMPL body joint 순서를 따른다는 공식 설명과 [SMPL joint 이름](https://github.com/vchoutas/smplx/blob/main/smplx/joint_names.py)을 근거로 다음 **의미상 대응**만 기록했다.

| 부위 | SMPL index | COCO17 대응 index |
| --- | --- | --- |
| 왼쪽/오른쪽 고관절 | 1 / 2 | 11 / 12 |
| 왼쪽/오른쪽 무릎 | 4 / 5 | 13 / 14 |
| 왼쪽/오른쪽 발목 | 7 / 8 | 15 / 16 |

SMPL 관절 중심과 수작업 COCO 랜드마크의 정의는 완전히 같다고 가정하지 않는다. 현재 trainer에 대한 최종 라벨 호환성을 승인한 것은 아니다. COCO17의 나머지11점은 null, 현재 loss weight는 전부0, visibility/confidence는 null이다. 이미지 내부에 있다고 visible=2를 채우지 않는다. foot/toe/heel mapping과 관절각은 생성하지 않았다.

후보72점 모두 이미지 범위 내이고 원본45점도 보존했다. **72/72는 화면 범위 검사이지 정확도100%가 아니다.** 오버레이는 전반적인 위치 대응을 확인하는 개발자 시각 점검이며 독립 관절 오차 측정은 아니다.

## 그룹 분할과 현재 학습 연결

`aria01/02`는 배포 시퀀스의 인물 식별자이지 모든 경기에서 유일한 선수 ID로 확정된 값이 아니다. global_athlete_id는 null로 유지했다.

모든 동기화 카메라는 시퀀스 그룹으로 묶고, 시퀀스 사이 선수 중복이 해소되기 전에는 `03_grappling2` 전체를 하나의 보수적인 subject pool 그룹으로 취급한다. 서로 다른 시퀀스라는 이유만으로 train/validation을 분리하지 않는다.

`harmony_packet_audit.py`로 실제12개 인물 표본을 기존 readiness 검사와 연결했다. 현행 reviewed-data 학습 경로는 검토/이용 범위/전역 그룹/split이 미확정인 이 묶음을 거부했다. 이 결과는 데이터가 영구적으로 학습 불가능하다는 뜻이 아니다. **공식 모델 기반 라벨을 이용한 별도 사전학습 경로와 독립 BJJ 평가 경로를 구분해 설계해야 한다.** 기존 전문가 정답 전용 검사를 조용히 해제하지 않는다.

검사 보고서: `data/derived/two_athlete/harmony_audit_v1/audit.json`. 전문가 두 명의 기존 head SHA256은 변경되지 않았다. 합성 테스트에서 같은 subject pool의 시퀀스를 train/validation으로 나누면 거부되는 것도 확인했다. 합성 승인 플래그를 실제 자료에 넣지 않았다.

## 저장·검증

- `data/external/harmony4d_v1/index`: ZIP 목록·receipt·코드 스냅샷.
- `data/external/harmony4d_v1/subset_v1`: 원본18파일, 샘플JSON6개, 오버레이6개, summary/checkpoint/코드 스냅샷.
- `tools/two_athlete/harmony_index.py`, `harmony_subset.py`, `harmony_packet_audit.py`, `test_harmony_subset.py`: 신규 도구.
- 신규14개 포함 **전체317테스트(264+53) 통과**. 코드 테스트 수치이며 모델 인식 성능이 아니다.
- 완료 목록/묶음은 네트워크·재변환 없이 검증 성공. 감사 도구 동일 재실행도 성공.
- 추출은6개를 한 번에 실행했고 프레임별 checkpoint를 저장했다. 강제 종료 후 부분 재개의 동일성 실험까지 했다고 주장하지 않는다. 승인 단계에서 발생한 사용량 제한은 파일 복사 전에 중단됐으며 이후 승인 절차로 정상 재개했다.
- 모델 추론/학습/패키지 설치는 이번 단계에 없음.

```powershell
Set-Location 'D:\Assign\JIUJITSU'
& .\.venv-tracking\Scripts\python.exe -B data\external\harmony4d_v1\index\harmony_index.py
& .\.venv-tracking\Scripts\python.exe -B data\external\harmony4d_v1\subset_v1\harmony_subset.py
& .\.venv-tracking\Scripts\python.exe -B tools\two_athlete\harmony_packet_audit.py
```

## 다음 단계 제안

사용자 승인 후, 별도 시퀀스에서 **바닥 접촉·큰 무릎 굴곡·다리 교차·심한 가림**을 실제로 포함하는 작은 이미지 묶음을 먼저 선별한다. 현재 standing 표본을 그대로 Heel Hook 특화 학습 자료로 늘리지 않는다. 기존 index로 다른 시퀀스를 우선 살펴보고 부족하면 `02_grappling`의 목록과 소량 표본을 조사한다. 변경한 표본 목록과 선택 근거는 별도 버전으로 남긴다.

동시에 공식 투영 라벨의 사전학습용 supervision 계약을 명시하고, 최종 효과는 다른 경기/선수의 독립 BJJ 주석으로 평가하도록 분리한다. 현재 head-only trainer는 전문가 검토 데이터용이며, 공개 투영 라벨을 직접 학습하는 경로를 이미 구현한 것으로 세지 않는다. 전문가 주석 수집은 병행하되 모든 데이터 준비 작업을 그때까지 중단할 필요는 없다.
