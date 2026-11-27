# 경기 영상으로 검토 자료 교체

사용자 피드백: 기존 Brian Glick 설명 클립에는 힐훅이 걸리지 않으므로 실제 시합 영상으로 준비 요청. 이 피드백을 원본 구간별 전문가 정답으로 자동 등록하지 않는다. 기존 packet/답안/revisions는 보존하고, 기존 클립은 Heel Hook 양성 평가 자료로 사용하지 않는다. 단순 근접 기준을 양성 기술 확인으로 취급한 것도 아니다.

## 주 검토 영상

Garry Tonon vs Shinya Aoki, ONE Championship 2017 submission grappling 경기. 공식 결과 보도는 https://www.onefc.com/news/garry-tonon-claims-another-big-name-with-submission-of-shinya-aoki/ 이며 힐훅으로 탭을 받아 승리했다고 설명한다. 원본 YouTube: https://www.youtube.com/watch?v=aX0xVlO-MjU . 공식 승리 기술은 경기 단위 출처 확인이고, 모든 프레임의 설정 성립·뒤꿈치 가시성·부상 발생 정답은 아니다.

기존 로컬 원본을 재사용했다. 새 다운로드/모델 추론/학습은 0회. 원본은 과거 개발 비교에 사용했던 자료이며 새 독립 시험으로 주장하지 않는다. 공개 시청 가능 여부는 학습/재배포 허가가 아니므로 로컬 개발 추론/검토에 한정한다.

- 검토 packet: `heel_setup_tonon_match_packet_v3`, source PTS [458,468.12), 10.12초, native 25fps. A=Shinya Aoki(검은 긴팔·파란 반바지), B=Garry Tonon(노란 반팔). 기존 설명 영상의 A/B 의상 규칙을 그대로 적용하지 않는다.
- 0.48초 간격 raw 화면 확인에서 앞쪽 경기장에 심판 없이 두 선수가 보인다. v1/v2 후보의 마지막 화면에 심판이 들어와 끝을 더 앞당겼다. 관중은 배경에 남는다. 모든 native 프레임의 인물 수/컷을 전문가가 확정한 것은 아니다.
- 심판 진입 전에 끝나므로 **탭/경기 종료까지 포함하는 클립이 아니다**. 설정 구간 검토에만 쓴다. 후반부가 잘린 경계는 실제 해제 시점 정답으로 쓰지 않는다. 양성 구간을 AI가 미리 채우지 않는다.
- 참고 영상: `heel_setup_tonon_match_context_v1/context.mp4`, source [458,474), 16초. 동일 카메라의 마무리와 심판 개입 맥락을 보여준다. 심판 없는 두 선수 비교에서는 제외한다. AI 표시가 없는 원본 경기 맥락이다.

## 보조 경기

Kade Ruotolo vs Uali Kurzhev, ONE on Prime Video 3 (2022). 공식 결과 https://www.onefc.com/news/ruotolo-heel-hooks-kurzhev-to-capture-inaugural-one-lightweight-submission-grappling-world-title/ 에서 heel hook 및 경기 시간 4:26으로 기록했다. 이 4:26은 편집된 파일의 seek 위치와 같지 않다. 원본 YouTube https://www.youtube.com/watch?v=BUsPuOYclnQ .

`heel_setup_kade_match_packet_v1/context.mp4`는 source [257.2,271.2), 14초로 마무리 전후를 준비했다. 심판이 계속 등장하므로 **두 선수만 있는 주 평가에서는 제외하고 참고용으로만 보관**한다. source 305초 이후는 리플레이여서 독립 표본으로 세지 않는다. 기존 개발 자료 재사용/이용허가 미확인/학습0 조건은 동일하다.

## 검토 화면과 연결 복구

주 검토 화면은 이전8770/8790 답안을 변경하지 않는 별도 저장소 `data/annotations/heel_setup_tonon_match_intervals_v1`와 8791부터의 빈 포트로 실행한다. 실제 포트와 링크는 해당 저장소 `server_state.json`에서 확인한다. 기존 저장소의 ID, 리뷰 revision, 토큰은 새 데이터로 덮어쓰지 않는다.

새 UI는 packet의 선수 구분을 표시하고 25fps에 맞춰 한 프레임 이동한다. 기존 설명 영상의 23.976fps를 경기에도 하드코딩하지 않는다. 시작·끝·상태·시전자·대상자·다리를 검토하며 가려진 뒤꿈치나 애매한 설정은 판단 불가로 표시한다. 전문가 둘의 원본 독립 검토가 필요하다.

연결 오류는 이전 서버가 종료된 후 lock만 남은 상태에서 발생했다. 실행기는 dead PID/같은 store/같은 lock 확인 후 stale lock만 복구하며, 살아 있거나 확인 불가능한 프로세스는 중복 실행하지 않는다. Windows에서 허용되는 경우 transient job에서 분리된 hidden process로 실행한다. 복구 자체가 Windows 재부팅 후 자동 시작을 제공하는 것은 아니다. launcher 재실행으로 같은 답안을 다시 연다.

이번 단계의 성과는 실제 경기 검토 자료 준비와 연결 복구다. 기술 탐지 정확도 향상, 부상 예방, 과신전 예측, 실제 경고 성공을 측정한 결과는 아니다.
