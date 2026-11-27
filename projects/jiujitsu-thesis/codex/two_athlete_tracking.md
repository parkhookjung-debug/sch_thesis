# 두 선수 추적: 실행 및 검토

## 변경 방향

이전 MediaPipe 시험은 프레임별 포즈 검출이며 선수별 추적이 아니었다. 이번에는 두 선수를 지정하고 영상 메모리로 신체 영역을 연결하는 SAM 2.1 기반 추적 도구를 추가했다. 포즈와 신체 소유권을 분리하는 실험이며 관절각, 인대 부하, 부상 위험은 계산하지 않는다.

먼저 YOLO11x-pose를 기존 실패 시점 13곳에서 시험했다. 일반 자세에서는 선수를 찾았지만 배경 인물도 다수 검출했고, 밀착 장면에서 선수 둘을 분리하지 못한 시점도 있었다. 따라서 이 모델의 박스를 그대로 선수 ID로 사용하지 않았다. 비교 결과는 data/derived/two_athlete/audit_yolo11x에 보존했다.

## 새 도구

후속 [선수 소유권 검사 v1](ownership_gate_v1.md)은 `--ownership-gate`로 켤 수 있다. 기존 마스크/상태를 보존하면서 외형 모순 또는 단서 부족을 별도 기록하고 화면에 `HOLD`로 표시한다. 아래의 기존 경고 없음 상태만으로 결과 사용 여부를 판단하지 않는다.

- SAM 2.1 Base 영상 메모리와 첫 프레임의 양성/음성 지정점을 이용한다.
- A는 분홍 하의, B는 어두운 하의 선수다. 이름이나 얼굴 기반 신원 식별이 아니다.
- 모델의 객체별 원래 저장 슬롯을 읽는다. 출력 목록에서 가려진 객체가 사라지더라도 남은 선수를 A로 다시 번호 매기지 않는다.
- 프레임별 mask, bounding box, source frame index, 실제 decoded timestamp, 상태/검토 사유를 저장한다.
- 프레임별 영역 누락, 급격한 면적 변화, 과도한 영역, 두 마스크의 겹침을 검토 사유로 기록한다. 모델 점수나 이 상태를 정확도라고 부르지 않는다.
- 별도의 보정 JSON으로 특정 프레임에서 두 선수를 다시 지정할 수 있다. 이때 메모리를 초기화하고 수동 재지정 시점을 기록한다.
- 선택한 실행에서는 메모리에 저장할 마스크의 중복도 억제한다. 출력 마스크의 비중복 역시 강제하는 조건이지 성능 측정 결과가 아니다.

## 실행 이력

1. `sam2_pilot`: 처음 약 10초, FP32, 첫 프레임만 지정. 초반 자세 전환에서 두 선수의 영역을 확인했다.
2. `sam2_full`: 전체 2,418프레임, FP16, 첫 프레임만 지정. 약 20초 이후 두 객체가 같은 선수로 합쳐지는 drift가 발생했다. 실패 결과를 삭제하지 않았다.
3. `sam2_assisted`: 전체 영상 보정 실행. 초기 지정 외에 source frame 480, 599, 719, 959, 1199, 1439, 1798, 2098에서 추가 지정하고 메모리 중복 억제를 적용했다.

추가 지정점은 실패 결과와 원프레임을 본 개발 단계의 수동 설정이다. **첫 프레임 자동 전파 결과와 보정 결과는 서로 다른 조건이며, 수동 보정 실행을 완전 자동 성능으로 보고하지 않는다.** 위 두 전체 실행에서는 두 변경을 함께 적용했으므로 개선을 특정 한 기능의 효과로 분리할 수도 없다.

2026-09-13에 추가 보정 없이 메모리 중복 억제만 켠 `sam2_nonoverlap_only` 조건을 추가했다. [비교 실험과 실패 기록](tracking_ablation_20260913.md), [120프레임 개발용 주석 패킷](tracking_reference_packet.md)을 함께 참고한다. 아래 표는 이전 두 조건의 역사적 결과다.

## 이번 검증 결과

2026-09-11~12에 실행/검토했다. 두 전체 실행은 각각 2,418프레임이며 생성된 영상의 끝까지 decode를 확인했다. 보정판의 410개 저장 마스크, 원본 프레임 순서, timestamp, A/B 슬롯 및 수동 초기화 이력이 일치했다. 기존 데이터 도구 테스트 53개와 새 추적 계약 테스트 7개가 통과했다.

| 내부 상태 | 첫 프레임만 지정 | 추가 재지정 8개 + 메모리 중복 억제 |
| --- | ---: | ---: |
| A: 검토 플래그 없음(정확도 미검증) | 538 | 2,398 |
| A: 검토 필요 | 1,866 | 11 |
| A: 마스크 없음/매우 작음 | 14 | 9 |
| B: 검토 플래그 없음(정확도 미검증) | 647 | 2,415 |
| B: 검토 필요 | 1,770 | 3 |
| B: 마스크 없음/매우 작음 | 1 | 0 |

위 표는 알고리즘 내부 상태의 건수다. 중복 억제 자체가 겹침 플래그를 줄이고 수동 재지정도 들어갔으므로, 이 차이를 추적 정확도 향상률이나 ID Switch 감소율로 해석하지 않는다.

재지정하지 않은 약 2, 6, 10, 14, 18, 22, 28, 36, 44, 54, 64, 76초를 별도로 추출해 화면을 검토했다. 표본에서 A/B 색은 각 선수의 구분 가능한 영역에 붙어 있었지만, 마스크가 신체 전체를 포괄하지 못하는 문제가 남았다. 특히 약 6초에는 A의 머리만 남고 보이는 몸통/다리가 누락된다. 가림이 심한 구간의 손발 경계와 소유권도 미검증이다. 이 12개 화면은 개발자 점검이며 독립 전문가 평가가 아니다.

**현재 결론:** 배경 인물을 제외하고 두 선수 영역을 구분하는 보정형 추적 기반은 마련했다. 첫 프레임 지정만으로 전체 영상을 안정적으로 추적하는 문제와 관절의 정확한 소유권은 아직 해결되지 않았다. 골격을 다시 얹기 전에 부분 마스크 누락과 가림 상태를 별도로 처리해야 한다.

### 결과 바로 보기

- [개선된 보정판 영상](../data/derived/two_athlete/sam2_assisted/athlete_tracking.mp4)
- [보정점 사이 12개 시점](../data/derived/two_athlete/sam2_assisted/between_prompts.jpg)
- [실패를 보존한 첫 프레임 전파 영상](../data/derived/two_athlete/sam2_full/athlete_tracking.mp4)
- [보정판 실행 요약](../data/derived/two_athlete/sam2_assisted/summary.json)
- [검증 결과](../data/derived/two_athlete/sam2_assisted/verification.json)

실행별 runner_snapshot.py와 prompts_snapshot.json을 보존했다. 이후 입력 검증을 보강한 현재 실행 스크립트와 과거 실행 코드 해시가 다를 때는 해당 snapshot을 기준으로 비교한다.

## 재실행

프로젝트 루트는 `D:\Assign\JIUJITSU`다. 기존 환경과 분리된 `.venv-tracking`을 사용한다. RTX 5070 Laptop GPU에서 CUDA 동작을 확인했다. 주요 의존성은 tools/two_athlete/requirements.txt에 고정했고, 실제 모델/소스/지정점/코드의 SHA-256과 버전은 실행별 summary.json에 저장한다.

```powershell
Set-Location 'D:\Assign\JIUJITSU'
$env:YOLO_CONFIG_DIR = 'D:\Assign\JIUJITSU\data\derived\two_athlete\ultralytics_settings'
& '.\.venv-tracking\Scripts\python.exe' -B 'tools\two_athlete\two_athlete_track.py' --source 'data\derived\youtube_smoke\hC6CdluNUy8\source.mp4' --model 'data\derived\two_athlete\models\sam2.1_b.pt' --prompts 'tools\two_athlete\athlete_prompts_assisted.json' --ffprobe 'tools\ffmpeg\bin\ffprobe.exe' --ffmpeg 'tools\ffmpeg\bin\ffmpeg.exe' --output 'data\derived\two_athlete\sam2_assisted_repeat' --precision 16 --memory-nonoverlap
& '.\.venv-tracking\Scripts\python.exe' -B -m unittest discover -s tools/two_athlete -p 'test_*.py' -v
```

출력 폴더가 있으면 덮어쓰지 않는다. `--max-frames 300`은 짧은 시험용이다. 다른 영상에는 첫 프레임과 보정 좌표, source hash를 새로 작성해야 한다. 이 샘플의 좌표를 다른 영상에 재사용하지 않는다.

## 해석 제한

- 신체 영역 추적과 무릎/발목 관절 추적은 다르다. 현재 새 출력의 keypoints는 null이다.
- A/B 슬롯이 유지되는 것만으로 실제 ID Switch가 없다고 말할 수 없다. 마스크가 다른 선수에게 넘어가면 슬롯이 같아도 추적 실패다.
- 보정 프레임을 정답으로 삼아 성능을 계산하지 않는다. 보정점 사이의 프레임과 별도 dense-block 수동 주석으로 확인해야 한다.
- 마스크 경계, 손발 소유권, 가려진 관절에는 별도 검증이 필요하다. 전문가 주석, mask IoU, IDF1, HOTA는 아직 없다.
- 자동 shot 검출/원속도 확인, 경기 간 재식별, 실시간 실행과 모델 학습은 이번 도구의 완료 범위가 아니다.
- YouTube 사본의 공식 연구 이용 허가는 여전히 미확인이다. 출력은 로컬 탐색용이고 공식 연구 source/전문가 주석 목록과 분리한다.

## 공식 기술 자료

- [SAM 2 영상 추적과 프롬프트](https://docs.ultralytics.com/models/sam-2/)
- [YOLO 다중 객체 추적](https://docs.ultralytics.com/modes/track/)
- [YOLO11 모델](https://docs.ultralytics.com/models/yolo11/)
- [PyTorch 설치](https://pytorch.org/get-started/locally/)

Ultralytics 패키지 및 가중치의 라이선스 조건은 제품 배포 전에 별도로 검토한다. 사용 라이브러리 내부의 객체 저장 구조를 읽는 부분이 있어 ultralytics 버전을 고정하고, 빈 객체가 생겼을 때 ID가 재번호화되지 않는 계약 테스트를 포함했다.
