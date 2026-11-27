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

현재 ffprobe는 PATH에서 발견되지 않았다. 따라서 hash 등록, 검수, 그룹 점검, 일치도 계산은 실행할 수 있지만 실제 영상 metadata/PTS 추출은 ffprobe 설치 또는 실행 파일 경로 지정 후 가능하다.

[FFmpeg 공식 ffprobe 문서](https://ffmpeg.org/ffprobe.html)의 JSON 출력을 사용한다. 검증되지 않은 parser로 평균 fps에서 timestamp를 만들지 않는다. 실행 파일을 확보한 뒤 --ffprobe에 실제 경로를 지정하거나 PATH에 등록한다.

```powershell
& 'D:\Python311\python.exe' -m bjj_pilot scan --input 'data\raw' --inventory 'data\manifests\sources.json' --ffprobe 'C:\Tools\ffmpeg\bin\ffprobe.exe'
& 'D:\Python311\python.exe' -m bjj_pilot timestamps --input 'data\raw\YOUR_VIDEO.mp4' --output 'data\derived\YOUR_VIDEO.pts.json' --ffprobe 'C:\Tools\ffmpeg\bin\ffprobe.exe'
```

위 C:\Tools 경로와 YOUR_VIDEO는 사용 예시이며 실제 파일이 설치되었다는 뜻이 아니다. PTS가 없으면 best_effort timestamp를 따로 보존하고 자동 대체하지 않는다. frame 간격의 차이만으로 가변 fps나 슬로모션을 확정하지 않는다. 긴 영상은 timestamps 실행에 시간이 걸릴 수 있고 현재 timeout은 180초다.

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

테스트는 임시 디렉터리와 명시적인 synthetic fixture를 사용한다. 실제 데이터셋이나 전문가 실험으로 세지 않는다. metadata/PTS parser는 ffprobe 응답 대역으로 검증하며 현재 환경에서 실제 ffprobe decode를 검증한 것은 아니다.

현재 UI 주석 편집기, clip trimming, 모든 dense-frame 완전성 검사, 실제 키포인트 추출, 위험 모델은 포함하지 않는다. 파일럿의 데이터 준비와 검수에 범위를 둔다.
