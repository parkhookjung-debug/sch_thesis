# 바닥 접촉 표본 선별 v1

2026-09-19. `D:\Assign\JIUJITSU`. 이번 단계는 표본 적합성 확인과 학습 후보 구성이다. 모델 재추론/실제 학습/인식 정확도 측정은 하지 않았다.

## 결과

**Harmony4D 14시퀀스42장을 추가 확인하고, 기존 ViCoS BJJ 중 바닥 동작5장을 원본·포즈 비교 묶음으로 선별했다.** 새 범용 모델을 추가한 단계는 아니다.

### Harmony4D

이전001/003 시퀀스를 제외한 cam01의 모든14시퀀스에서 매칭 프레임10/50/90%를 사전에 고정했다. 전체42장과 contact sheet7장을 생성해 모두 시각 검토했다.

- 이번 전송 **37,484,112 bytes(약37.48MB)**, 회당 상한64MiB. ZIP목록을 다시 읽은 비용 포함. 이전단계62,691,330bytes와 합하면100,175,442bytes이다. 전체16.95GB archive 다운로드 없음.
- 36장은 서 있거나 웅크린 자세,6장은 바닥 지지/전환을 포함하는 개발자 분류다. 해부학적 가시성이나 기술 정답이 아니다.
- 밀착된 낮은 자세의 보조 후보는 `014_grappling2/cam01/00006`(index21), `024_grappling2/cam01/00014`(index39)다. 그 외5/22/33/40도 바닥 지지 또는 전환이 있지만,33은 두 사람이 떨어져 있다.
- 이번 표본에서 Heel Hook에 가까운 지속적인 하지 얽힘은 확인하지 못했다. 단일 이미지로 기술 수행을 확정할 수 없으며 전체 archive에 해당 동작이 없다는 뜻도 아니다.
- 모든42장 원본만 추출했다. 이번42장의 pose/box NPY는 다운로드하지 않았다. JSON에는 나중에 대응시킬 archive 경로만 남겼다. 과거6장의 라벨과 혼동하지 않는다.
- `data/external/harmony4d_v1/screen_v1`: 원본42장, 샘플JSON42개, sheet7개, plan/checkpoint/summary/코드 스냅샷.

### ViCoS BJJ

이미 보유한12개 중 다음5개를 골랐다. 추가 다운로드 없이 총10개 인물 표본/COCO17 후보170점, 하지60점을 준비했다. 서로 다른10명의 선수를 확보했다는 뜻이 아니다.

| 원본 ID | 공식 위치 라벨 | 사용 후보 |
| --- | --- | --- |
| 0305648 | 5050_guard | 우선 하지 얽힘 후보 |
| 0400453 | half_guard1 | 바닥 접촉/하지 가림 |
| 0502802 | half_guard2 | 바닥 접촉/하지 가림 |
| 0005785 | closed_guard1 | 다리 교차/깊은 굴곡 |
| 0108132 | closed_guard2 | 몸 뒤집힘/심한 겹침 |

원본/오버레이5쌍을 모두 검토했다. 대상 동작과의 관련성은 있지만 가려진 점이나 선수별 관절 소유권을 독립 정답으로 승인하지 않았다. `5050_guard`는 Heel Hook 라벨이 아니다.

출처는 [ViCoS 공식 BJJ 데이터](https://www2.vicos.si/resources/jiujitsu/)다. 수작업 위치 분류와 자동 추정 후 사람이 선별한 포즈를 구분한다. 저자는 포즈 정확성을 보장하지 않는다. 이용 조건은 CC BY-NC-SA 4.0이며 이번 후보 파일에도 출처와 미완료 이용 범위 검토를 기록했다.

`data/derived/two_athlete/ground_candidates_v1`에 원본5장, 원본/포즈 비교5장, 후보JSON, manifest, 실행코드를 저장했다. 현재 학습가능0/optimizer0/정확도null. 기존 전문가 두 명의 주석 파일은 변경하지 않았다.

## 발견하고 수정한 점

실제 공개 점수가 **0.317565~1.120797**,170점 중9점이1보다 컸다. 처음 만든 adapter의0..1 가정이 첫 표본에서 오류를 내어 중단됐다. 확률로 가정하지 않고 모든 유한 원점수를 보존하도록 수정한 뒤 완료했다. 범위 밖 점수는 `score_in_unit_interval=false`로 표시하며 자르지 않는다.

오버레이의0.5는 표시 기준일 뿐 학습 가중치나 가시성 판정이 아니다. 모든170점의 원좌표를 보존하고 `visibility=null`, 학습가중치0을 유지한다. 모든 점이 이미지 안에 있다는 사실도 정확도100%가 아니다.

## 학습 방향

[공개 라벨 사전학습 계약](publisher_supervision_contract_v1.md)에 별도 weak-label 경로를 정의했다. 기존 전문가 정답 전용 trainer를 우회하지 않는다. **후보 내보내기만 구현했고 weak-label trainer 자체는 아직 구현하지 않았다.**

현재 판단은 대용량 Harmony 추가 다운로드보다 **ViCoS의 실제 바닥 BJJ 후보에서 선수별 crop/관절 소유권을 확인하고 별도 사전학습 로더를 구현하는 것**이 우선이다. Harmony 낮은 자세2장은 보조 자료로 남기며,02_grappling archive 조사는 이번 단계에 실행하지 않았다.

## 검증과 재개

- 신규19테스트 포함 **전체336테스트(283+53) 통과**.
- Harmony 선별의 합성 ZIP 실험: 1개 실행 후 나머지 재개가 일괄 실행과 샘플JSON/시각화 해시까지 동일. 실제42장은 한 번의 실행으로 완료했으므로 실제 네트워크 강제종료 복구를 시험했다고 주장하지 않는다.
- 두 완료 묶음 모두 코드 스냅샷으로 네트워크/변환 없이 무결성 검증 성공.
- ViCoS 첫 adapter 실패는 파일 생성 전이었고 빈 building 디렉터리에서 정상 재시도했다. 데이터가 있는 부분 building의 자동 재개는 미구현이며 새 경로를 요구한다.
- 개발자 검토 기록 `config/ground_screen_review_v1.json`은 원본 checkpoint/manifest 해시와 연결했다. 독립 전문가 검토가 아니다.
- GPU 추론0, 모델/가상환경 변경0, 기존 전문가 head 해시 불변.

```powershell
Set-Location 'D:\Assign\JIUJITSU'
& .\.venv-tracking\Scripts\python.exe -B data\external\harmony4d_v1\screen_v1\harmony_screen.py
& .\.venv-tracking\Scripts\python.exe -B data\derived\two_athlete\ground_candidates_v1\ground_candidate_packet.py
```

다음 승인 단계: 기존5장으로 선수별 crop/소유권 품질을 먼저 확인하고, 고정된 기준 모델과 비교할 수 있는 공개 약한 라벨 학습 경로를 구현한다. 효과 검증용 독립 BJJ 주석 수집은 병행한다. 현재 묶음만으로 인식 개선을 발표하지 않는다.
