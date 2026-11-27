# 영상 도착 전 준비와 접수 절차

현재는 후보 URL, 원본 파일, 전문가 주석을 서로 다른 자료로 관리한다. 후보 링크 등록은 네트워크 조회나 다운로드를 실행하지 않는다.

## 1. 후보 링크 등록

```powershell
Set-Location 'D:\Assign\JIUJITSU'
& 'D:\Python311\python.exe' -m bjj_pilot candidate-add --registry 'data\manifests\candidates.json' --url 'https://www.youtube.com/watch?v=VIDEO_ID_HERE' --title '경기명과 선수명' --provider '공식 게시 채널'
& 'D:\Python311\python.exe' -m bjj_pilot candidate-list --registry 'data\manifests\candidates.json'
```

VIDEO_ID_HERE는 실제 영상 ID로 바꿔야 하는 설명용 문자열이다. 본 프로젝트에 등록된 후보는 아직 0개다. YouTube watch/shorts/live/공유 링크는 video ID를 기준으로 묶고, 원래 링크와 시작 시각 parameter는 discovered_urls에 보존한다. 다른 사이트의 query parameter는 함부로 제거하지 않는다.

## 2. 후보 검토

각 review에 status(unreviewed/consider/exclude), reviewer_id, heel_hook_attempt, single_shot, original_speed, lower_limb_visibility, usage_status, selection_reason을 사람이 기록한다. 판정 전 필드는 unknown/unreviewed로 둔다. 성공 장면뿐 아니라 탈출/해제 및 유사 움직임도 후보에 포함한다.

playback_ranges_s는 웹 플레이어에서 본 대략적인 구간이다. 예를 들어 start_s/end_s와 notes를 가진 객체 배열로 기록할 수 있다. 이는 확보된 파일의 PTS 기반 정답이 아니므로 원본 확보 후 다시 맞춘다. 현재 후보 필드 검토는 수동이며 내용의 진위나 구간 범위를 도구가 자동 검증하지 않는다.

## 3. 원본 확보 이후

scan으로 등록한 source_id를 후보 review.source_id에 연결한다. 사용 가능한 파일을 확보하고 source review 및 clip/attempt를 검토한 뒤 전문가 작업 파일을 만든다. 후보 URL만으로 원본 source나 실제 annotation을 만들지 않는다.

## 4. 독립 전문가 작업 파일

```powershell
& 'D:\Python311\python.exe' -m bjj_pilot prepare-review --dataset 'data\annotations\pilot.json' --inventory 'data\manifests\sources.json' --reviewer-id reviewer_01 --expertise '실제 확인한 경력' --output 'data\annotations\reviewer_01_work.json'
```

다른 전문가에게는 다른 reviewer-id와 output을 사용한다. 같은 output이 있으면 덮어쓰지 않는다. 입력에 선정된 clip과 attempt가 없으면 생성하지 않는다. 현재 빈 데이터 상태에서 이 명령이 실패하는 것이 정상이다.

출력에는 기존 interval, event, keypoint 및 임의의 결과 메모를 복사하지 않는다. 역할과 subtype 등의 사전 검토 문맥은 남으므로 전문가가 확인한다. 영상 자체나 파일명에 결과 단서가 있을 수 있어 완전한 맹검을 보장하지 않는다. 실제 참여자 확인 전에는 confirmed=false를 유지한다.

전문가 파일에 기록된 주석을 회수한 뒤 원본 파일을 보존하고 독립 결과를 합쳐 기존 validate/ agreement로 검토한다. 현재 자동 병합/외부 전송 기능은 없다.

## 준비 완료 범위

후보 URL 접수, 원본 hash 및 metadata/PTS 도구, 독립 작업 파일 생성과 검수를 준비했다. 영상은 아직 없으며 실제 전문가 주석과 BJJ 성능 평가는 미실시다. Phase 3 모델 구현은 시작하지 않는다.
