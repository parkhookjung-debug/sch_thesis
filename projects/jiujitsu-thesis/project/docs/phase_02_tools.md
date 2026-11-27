# Phase 2 실행 도구

Python 3.10 이상 표준 라이브러리로 동작한다. 현재 확인한 실행 환경은 D:\Python311\python.exe, Python 3.11.9다. 모델 설치나 GPU가 필요하지 않다.

## 실행 위치

```powershell
Set-Location 'D:\Assign\JIUJITSU'
& 'D:\Python311\python.exe' -m bjj_pilot doctor
```

## 원본 등록

```powershell
& 'D:\Python311\python.exe' -m bjj_pilot scan --input 'D:\Assign\JIUJITSU\data\raw' --inventory 'data\manifests\sources.json'
```

외부 폴더도 --input으로 지정할 수 있다. 영상이 없으면 0개라고 기록한다. 원본은 읽기만 하며 자동 다운로드/변환/이동하지 않는다. 파일이 복사되거나 녹화되는 동안에는 scan하지 않는다.

## ffprobe와 시간 점검

프로젝트 내부 tools/ffmpeg/bin에 ffmpeg와 ffprobe 9.0.1을 준비했다. 별도 --ffprobe를 주지 않으면 프로젝트 내부 파일을 먼저 사용하고, 없으면 PATH를 확인한다. 시스템 PATH는 변경하지 않았다.

[FFmpeg 공식 ffprobe 문서](https://ffmpeg.org/ffprobe.html)의 JSON 출력을 사용한다. 평균 fps에서 timestamp를 만들지 않는다. 다른 실행 파일이 필요하면 --ffprobe에 실제 경로를 지정할 수 있다. 배포 출처와 checksum은 [도구 기록](../tools/ffmpeg/PROVENANCE.md)에 보존했다.

```powershell
& 'D:\Python311\python.exe' -m bjj_pilot scan --input 'data\raw' --inventory 'data\manifests\sources.json'
& 'D:\Python311\python.exe' -m bjj_pilot timestamps --input 'data\raw\YOUR_VIDEO.mp4' --output 'data\derived\YOUR_VIDEO.pts.json'
```

YOUR_VIDEO는 사용 예시이며 실제 연구 영상이 있다는 뜻이 아니다. PTS가 없으면 best_effort timestamp를 따로 보존하고 자동 대체하지 않는다. frame 간격의 차이만으로 가변 fps나 슬로모션을 확정하지 않는다. 긴 영상은 timestamps 실행에 시간이 걸릴 수 있고 현재 timeout은 180초다.

## 주석 검수 및 일치도

```powershell
& 'D:\Python311\python.exe' -m bjj_pilot validate --dataset 'data\annotations\pilot.json' --inventory 'data\manifests\sources.json' --output 'reports\annotation_validation.json'
& 'D:\Python311\python.exe' -m bjj_pilot groups --inventory 'data\manifests\sources.json' --output 'reports\source_groups.json'
& 'D:\Python311\python.exe' -m bjj_pilot agreement --dataset 'data\annotations\pilot.json' --inventory 'data\manifests\sources.json' --annotators reviewer_01 reviewer_02 --output 'reports\agreement.json'
```

실제 annotator가 등록되지 않은 상태에서 agreement를 실행하면 실패한다. 오류나 미정의 값을 가짜 일치도 0 또는 1로 채우지 않는다. 출력 파일이 있으면 기본적으로 덮어쓰지 않으며 다시 만들려면 --replace를 지정한다. scan은 기존 manifest의 review를 유지하며 갱신하고 최초 갱신 전 .before-scan.json 백업을 남긴다. 이후 버전 보존은 별도 파일로 관리한다.

## 테스트

```powershell
& 'D:\Python311\python.exe' -m unittest discover -s tests -v
```

테스트는 임시 디렉터리와 명시적인 synthetic fixture를 사용한다. 실제 데이터셋이나 전문가 실험으로 세지 않는다. 응답 대역 검사에 더해 ffmpeg로 짧은 테스트 영상을 인코딩하고 ffprobe로 읽는 통합 테스트 4개가 있다. 고정/불규칙 frame 간격, audio-only 및 손상 컨테이너 처리를 확인한다. 프로젝트 media binaries가 없는 환경에서는 통합 테스트가 skip되므로 결과의 skipped 수를 확인한다.

현재 UI 주석 편집기, clip trimming, 모든 dense-frame 완전성 검사, 실제 키포인트 추출, 위험 모델은 포함하지 않는다. 파일럿의 데이터 준비와 검수에 범위를 둔다.
