# YouTube 포즈 탐색 테스트 결과

실행일: 2026-09-11. Phase 2 내 임시 기술 가능성 점검. 학습 또는 정식 모델 평가가 아니다.

## 실제 실행 범위

사용자의 YouTube 영상으로 우선 시험하자는 요청에 따라 [대상 영상](https://www.youtube.com/watch?v=hC6CdluNUy8)을 yt-dlp로 받아 로컬 추론했다. 로그인 쿠키, 유료 서비스, 접근 제한 우회는 사용하지 않았다. 공개 접근 성공은 연구 이용 허가 확인을 의미하지 않는다. 이번 사본은 촬영 원본이 아닌 YouTube 배포본이며 공식 sources.json에 편입하지 않았다. 외부 업로드나 공개 재배포는 하지 않았다.

- 입력: 1280 x 720, 약 80.6806초, 평균 29.97003fps, 영상 전용 약 14.58MiB.
- ffprobe의 프레임 timestamp와 OpenCV decode 수 일치: 2,418프레임.
- 6프레임 간격으로 실제 원본 프레임 403개를 선택, 약 5개/초 추론.
- 모델: MediaPipe Pose Landmarker Full. [공식 안내](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker).
- IMAGE 모드, 최대 4개 포즈, 검출/존재 임계값 0.5. 컷/리플레이가 미검토인 편집 영상이므로 프레임 간 연결은 하지 않음.
- 표시 조건: x/y가 화면 안에 있고 모델 visibility와 presence가 모두 0.5 이상. 이 조건은 실험 설정이며 가시성 정답이 아님.
- 얼굴 인식, 선수 신원 식별, 관절각/각속도 계산, 위험 레이블 생성과 모델 학습은 하지 않음.

## 수치 결과

| 표본 한 프레임의 검출 포즈 수 | 표본 프레임 수 |
| --- | ---: |
| 0개 | 92 |
| 1개 | 266 |
| 2개 | 41 |
| 3개 | 4 |
| 합계 | 403 |

검출 포즈 인스턴스는 총 360개다. 2개 이상 나온 프레임은 45개지만 **두 선수를 올바르게 검출한 프레임 수가 아니다.** 배경 인물과 중복 검출이 포함될 수 있으며 전문가 정답이 없다. 따라서 이 수치를 recall, 정확도 또는 추적 성공률로 보고하지 않는다.

## 화면 점검에서 확인한 문제

12개 시점의 contact sheet를 검토했다. 아래는 수동 초기 관찰이지 전체 프레임 오류율 측정이 아니다.

- 약 1초와 4초: 화면에 두 선수가 있으나 출력 포즈는 1개다.
- 약 8초: 두 검출 골격이 주로 같은 서 있는 선수 영역에 겹친다. 포즈 2개를 두 선수 검출 성공으로 셀 수 없다.
- 약 20초: 밀착 장면에서 출력 다리 골격이 상대 신체 영역까지 연결되는 것으로 보인다. 소유 선수와 관절 대응을 수동으로 확인해야 한다.
- 약 24초, 32초, 60초: 선수가 화면에 있지만 포즈 출력이 없다.
- 약 40초: 출력 골격이 화면 왼쪽 배경 인물에 붙고 주요 선수들의 포즈는 나오지 않는다.

**결론: 영상 입력과 추론·시각화 경로는 실행되지만, 이 범용 기본 설정의 출력을 바로 선수별 운동학 데이터로 쓸 수는 없다.** BJJ 포즈 추정 전반이 불가능하다는 결론은 아니다. 다음 기술 비교에서는 선수 영역 선택/검출, 도립·밀착 자세에 적합한 포즈 모델, 중복 제거와 선수별 연결을 따로 검증해야 한다.

## 산출물

- [오버레이 영상](../data/derived/youtube_smoke/hC6CdluNUy8/run_01/overlay.mp4)
- [12개 시점 미리보기](../data/derived/youtube_smoke/hC6CdluNUy8/run_01/contact_sheet.jpg)
- [실행 요약과 해시/버전](../data/derived/youtube_smoke/hC6CdluNUy8/run_01/summary.json)
- [프레임별 좌표](../data/derived/youtube_smoke/hC6CdluNUy8/run_01/landmarks.json)
- [원본 decode timestamp](../data/derived/youtube_smoke/hC6CdluNUy8/run_01/probe.json)
- [실행 코드](../tools/pose_smoke/pose_smoke.py)

오버레이는 1280 x 784, 약 4.995fps의 무음 검토용 영상이다. 상단 64픽셀은 상태 표시용이며 원영상은 그 아래에 원래 크기로 배치했다. D1~D4와 색은 해당 프레임의 출력 순서이며 선수 ID가 아니다. 재생은 일정한 간격으로 표본을 보여 주므로 정밀 시각 분석에는 JSON의 실제 decoded timestamp를 사용해야 한다. z_model은 추정값으로 저장만 하며 실측 깊이나 검증된 3D로 해석하지 않는다.

## 실행과 검증

프로젝트 .venv에 설치한 직접 의존성과 버전은 [requirements.txt](../tools/pose_smoke/requirements.txt)에, 실행 당시 주요 패키지 버전과 모델 SHA-256은 summary.json에 기록했다. 모델의 latest URL은 변경될 수 있으므로 재현 시 저장된 모델 해시를 비교한다.

```powershell
Set-Location 'D:\Assign\JIUJITSU'
& '.\.venv\Scripts\python.exe' -B 'tools\pose_smoke\pose_smoke.py' --source 'data\derived\youtube_smoke\hC6CdluNUy8\source.mp4' --model 'data\derived\youtube_smoke\models\pose_landmarker_full.task' --ffprobe 'tools\ffmpeg\bin\ffprobe.exe' --ffmpeg 'tools\ffmpeg\bin\ffmpeg.exe' --output 'data\derived\youtube_smoke\hC6CdluNUy8\run_02'
& '.\.venv\Scripts\python.exe' -B -m unittest discover -s tools/pose_smoke -p 'test_*.py' -v
```

기존 출력 폴더는 덮어쓰지 않는다. stride 기본값은 6, threshold는 0.5다. 이 코드는 탐색용 독립 스크립트로, 배포용 CLI나 확정된 모델 파이프라인이 아니다.

검증: 기존 테스트 53개, 추가 helper 테스트 2개 통과. 생성된 MP4 전체 decode 성공 및 403개 출력 프레임 확인. 이 테스트 수치는 연구 성능 지표가 아니다.

## 프로젝트 상태

후보 6개, 탐색용 로컬 영상 1개, 공식 연구 source 0개, 실제 전문가 주석 0건. 이전 원자료 확보 조사서의 미확보 상태는 당시 기록이며, 이번에 별도의 YouTube 사본이 추가됐다. 촬영 원본/허가 확인은 여전히 미완료다. Phase 3의 본격 모델 개발은 시작하지 않았다.
