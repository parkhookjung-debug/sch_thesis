# CoTracker3 짧은 구간 비교 v1

## 실행 결과

2026-09-13. 실제 CoTracker3 가중치로 원본 0~60번 프레임, 총 61프레임(마지막 PTS 2.002초)을 처리했다. 기존 광류 초기 점에서 선수별 공간적으로 분산된 16개씩, 총 32개를 동일하게 선택했다. 추가 수동 재지정은 없다.

| 시점 | CoTracker 가시·화면 내 A/B | 같은 초기 점의 LK 생존 A/B |
| --- | --- | --- |
| 0초 | 16 / 16 | 16 / 16 |
| 0.5005초 | 13 / 5 | 7 / 2 |
| 1.001초 | 8 / 5 | 5 / 1 |
| 2.002초 | 3 / 6 | 0 / 1 |

**서로 다른 내부 상태의 집계이며 정확도 비교가 아니다.** CoTracker는 모델의 가시성 판단, LK는 오차 필터를 통과한 생존 여부다. CoTracker 오프라인 모델은 전체 짧은 클립의 미래 프레임도 참고하므로 인접 프레임만 사용하는 LK와 정보 조건도 다르다. CoTracker는 초기에 가려졌다고 판단한 점을 나중에 다시 가시로 표시할 수 있지만, 현재 LK 기준은 소실 점을 다시 추가하지 않는다.

네 시점의 화면을 직접 확인했다. 2초 시점에는 일부 A 복장/B 상체 주변에 점이 남아 있었으나, 정확한 신체 부위 대응이나 관절 위치를 검증한 것은 아니다. 색상은 최초 마스크에서 상속한 선수 라벨이다. 실제 ID 유지와 점의 의미는 독립 주석으로 확인해야 한다. 위험 움직임/관절각/인대 부하는 산출하지 않았다.

- [점 추적 영상](../data/derived/two_athlete/cotracker3_short_v1/point_tracking.mp4)
- [네 시점 검토 화면](../data/derived/two_athlete/cotracker3_short_v1/contact_sheet.jpg)
- [좌표·모델 가시성·동일 점 LK 상태](../data/derived/two_athlete/cotracker3_short_v1/tracks.json)
- [검증 결과](../data/derived/two_athlete/cotracker3_short_v1/verification.json)

## 모델 및 환경

- 공식 코드: [facebookresearch/co-tracker](https://github.com/facebookresearch/co-tracker).
- 고정 commit: `82e02e8029753ad4ef13cf06be7f4fc5facdda4d`.
- 가중치: [공식 고정 리비전 scaled_offline.pth](https://huggingface.co/facebook/cotracker3/resolve/bf55ea50d4390e1820a267f131cd6587240fb2c5/scaled_offline.pth), 약 97MiB.
- 가중치 SHA256: `2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834`.
- [저장소 라이선스](https://github.com/facebookresearch/co-tracker/blob/82e02e8029753ad4ef13cf06be7f4fc5facdda4d/LICENSE.md): CC BY-NC 4.0. 비상업 연구 실험으로 사용하며 상용 배포 가능 모델로 취급하지 않는다. 원본 YouTube 영상의 연구 이용 허가 미확인 상태는 별개로 유지한다.
- 소스는 `data/derived/two_athlete/vendor/co-tracker`, 가중치는 `data/derived/two_athlete/models/cotracker3_scaled_offline.pth`에 보존했다.
- 기존 `.venv-tracking`의 PyTorch/CUDA를 사용하고 vendor 경로를 명시적으로 import한다. pip 설치/기존 환경의 패키지 교체는 하지 않았다.
- 출처 요약은 `data/derived/two_athlete/cotracker3_setup.json`에 저장했다.

## 계산과 좌표 계약

FP32 오프라인 추론을 사용했다. 메모리 절약을 위해 공식 모델의 feature encoder batch를 8프레임으로 제한했으며 vendor 파일/가중치는 변경하지 않았다. 내부 입력 크기는 384 x 512다.

원본 RGB 프레임을 PyTorch bilinear/align_corners=True로 변환하고, 초기 점도 같은 endpoint 비율 `(새 크기-1)/(원본 크기-1)`로 변환했다. 출력은 역변환해 원본 1280 x 720 픽셀 좌표로 저장했다. 모서리/왕복 좌표 변환, 모델 출력 형상/유한성, 초기 점 매핑을 검사했다.

[공식 predictor 코드](https://github.com/facebookresearch/co-tracker/blob/82e02e8029753ad4ef13cf06be7f4fc5facdda4d/cotracker/predictor.py)는 가시성에 0.9 초과 임계값을 사용하고 query 프레임의 좌표/가시성을 입력값/참으로 덮어쓴다. 따라서 프레임 0의 일치와 가시점 수는 정확도의 근거가 아니다. 여기에 포함되는 support grid 점은 결과 선수 점 32개에 합산하지 않는다.

기록된 모델 생성·전처리·추론 구간은 약 2.27초, CUDA 최대 할당 메모리는 약 1.43GiB였다. 다운로드/출력 전체 시간 또는 일반적인 속도 벤치마크가 아니며, 길이를 늘렸을 때의 메모리/시간은 아직 측정하지 않았다.

## 중단 및 재개

`tools/two_athlete/cotracker_probe.py`는 prepared -> predicted -> complete 단계로 저장한다.

- prepared: 입력/코드/가중치 해시, 고정 vendor commit, 초기 점, 설정을 보존.
- predicted: 추론 배열을 `predictions.npz`에 저장한 뒤 체크포인트를 원자적으로 교체. 이후 영상 출력만 다시 실행할 수 있음.
- complete: 핵심 출력 파일 해시를 확인하고 재계산 없이 종료.

GPU 계산 도중 중단되면 해당 61프레임 추론은 다시 해야 한다. 내부 Transformer 메모리를 복원하는 기능은 아니다. 배열 저장과 체크포인트 확정 사이에 끊기면 마지막 단계를 재계산할 수도 있다. 추론 배열이 확정된 뒤에는 GPU 추론을 반복하지 않는다.

별도 `cotracker3_render_resume_test`에 예측 배열과 predicted 상태를 복사해 출력 재개를 시험했다. 생성된 61프레임 추적 JSON이 원래 결과와 동일했다. 완료 상태의 재실행도 GPU 추론/렌더링 없이 종료됨을 확인했다. 강제 전원 차단 실험은 하지 않았다.

```powershell
& '.\.venv-tracking\Scripts\python.exe' -B 'tools\two_athlete\cotracker_probe.py' --source 'data\derived\youtube_smoke\hC6CdluNUy8\source.mp4' --baseline 'data\derived\two_athlete\sam2_nonoverlap_only' --flow 'data\derived\two_athlete\temporal_flow_v1' --vendor 'data\derived\two_athlete\vendor\co-tracker' --model 'data\derived\two_athlete\models\cotracker3_scaled_offline.pth' --output 'data\derived\two_athlete\cotracker3_short_v1' --ffmpeg 'tools\ffmpeg\bin\ffmpeg.exe' --frames 61
```

프로젝트 루트 `D:\Assign\JIUJITSU`에서 실행한다. 현재는 complete 상태여서 검증만 한다. 코드가 바뀌면 보존한 runner_snapshot.py와 같은 폴더의 recovery_probe.py를 사용하거나 새 출력 폴더로 새 실험을 만든다. `.running.lock`이 남아 있으면 실행 프로세스 종료를 확인한 뒤 lock만 정리한다.

전체 출력 영상 decode/61프레임 수, 32개 고정 점 ID와 timestamp, 미검증 신원/null 관절 계약을 확인했다. 단위 테스트는 추적 도구 38개와 기존 데이터 도구 53개, 총 91개가 통과했다. 전문가 정답은 여전히 0개다.

## 다음 단계

현재 결과는 학습 기반 점 추적 실행 가능성을 확인한 짧은 개발 실험이다. 20초 이후 선수 혼동을 해결했다거나 Heel Hook 관절 추적을 검증했다고 주장하지 않는다.

다음에는 동일 초기 점과 좌표 계약을 유지한 채 6초 구간부터 확장하고 GPU 메모리를 다시 확인한다. 생존/가시성만 보지 말고 점이 다른 선수/배경으로 이동하는지 원본과 대조한다. 판정 불가와 실제 가림을 구분하는 전문가 주석을 함께 확보해야 한다. 현재 CLI는 의도적으로 최대 61프레임으로 제한했으므로, 확장 시 새 버전/출력 폴더를 사용하고 기존 결과를 덮어쓰지 않는다.
