# v74: 힐훅 및 하체 얽힘 실제 장면 선별

주제 유지: 단일 카메라 주짓수 힐훅 영상에서 가림 수준별 RTMW 하체 관절 정확도와 분석 가능성 평가.

## 이번에 한 일

- screened_source_ids: 10
- browser_screened_source_ids: 6
- local_screened_source_ids: 4
- candidate_windows: 13
- local_decoded_frames: 48
- browser_screenshots_saved: 27
- primary_groups_independently_verified: 0
- expert_confirmed_heel_hook_windows: 0
- joint_annotations: 0
- model_inference_runs: 0
- optimizer_steps: 0

## 연구상 구분

브라우저 재생 화면과 로컬 원본 샘플을 AI 보조자가 직접 확인한 예비 선별 기록이다.
연속 구간 후보는 사람이 다시 볼 범위이며 그 범위 전체의 힐훅·컷 없음·가림 수준 정답은 아니다.
브라우저 화면의 표시는 초 단위 근사치다. 탐색 후 프레임 갱신 지연이 있을 수 있어 프레임 정답으로 사용하지 않는다.
브라우저 스크롤로 플레이어 일부가 가려지는 것과 원 영상의 신체 잘림을 혼동하면 안 된다.
브라우저 스크린샷은 선별 증거만이며 RTMW 입력·원본 다운로드·학습 데이터로 사용하지 않았다.
일반 라이선스 후보는 링크 검토 자료다. 원본 사용 권리와 원 게시자·재업로드 관계는 별도 확인해야 한다.
모든 후보는 미분할 상태다. 같은 영상의 여러 구간을 독립 촬영 사례로 세지 않는다.
탭·해제 시점, 실제 부상, 회전 토크, 부상 예방 효과는 측정하지 않았다.

## 영상별 후보 구간

### -tVAdmopRIE | Revolution BJJ
분류: heel_demonstration_primary_candidate / 확인 방식: browser
53초와 58초 전체 플레이어 화면에서 두 선수의 하체 얽힘과 팔-발뒤꿈치 제어 시범이 보인다. 63초 재확인 화면은 종료 로고다.
- [후보 50~60초](https://www.youtube.com/watch?v=-tVAdmopRIE&t=50) | 연속성·기술 확정 검토 전
주의: 저해상도·상호 가림. 60초 이후는 제외 경계 재확인 필요. 앞선 빠른 탐색 스크린샷은 갱신 지연 가능성이 있어 정답으로 사용하지 않는다.

### 0RZnPM25lKo | Absolute MMA St Kilda - Melbourne
분류: heel_grip_closeup_auxiliary / 확인 방식: browser
84·94·104초 재확인 화면에서 두 사람의 발뒤꿈치-팔 제어와 그립 변화가 보인다. 126초도 그립 시범이며 168초는 한 사람 설명 화면으로 바뀐다.
- [후보 80~140초](https://www.youtube.com/watch?v=0RZnPM25lKo&t=80) | 연속성·기술 확정 검토 전
주의: 가까운 구도라 양 선수의 모든 무릎·발목이 동시에 보이지 않는다. 전신 소유권의 주 평가와 발목 보조 분석을 분리해야 한다. 전체 후보 범위의 컷·재생 연속성은 검토 전.

### 3xEmPci_szw | Digitsu
분류: heel_escape_occlusion_candidate / 확인 방식: browser
32초는 두 사람이 앉아서 설명하는 장면. 65·97초 탐색 화면에서는 하체가 겹친 탈출 시범 자세와 팔-발 접촉이 보인다.
- [후보 55~105초](https://www.youtube.com/watch?v=3xEmPci_szw&t=55) | 연속성·기술 확정 검토 전
주의: 그립 일부와 뒤쪽 선수의 골반·관절이 가려진다. 기술 단계 확정에는 재생 검토 필요. 저장 화면은 브라우저 스크롤 때문에 상단 일부가 가려져 전체 프레임 판정에 쓰지 않는다.

### CfdZCAnSzJo | ZombieProofBJJ
분류: heel_rotation_background_auxiliary / 확인 방식: browser
24·40초의 회전·발 제어 시범, 56초의 자세 전환이 보인다. 무늬가 다른 바지로 두 주 선수의 다리를 구분할 단서가 있다.
- [후보 24~44초](https://www.youtube.com/watch?v=CfdZCAnSzJo&t=24) | 연속성·기술 확정 검토 전
주의: 배경 수강생의 몸·발이 보이므로 순수 두 선수 주 분석으로 확정하지 않는다. 회전 토크나 실제 부상은 영상으로 측정하지 않았다.

### C1KNUy_cVbU | Craig Ewers
분류: competition_background_auxiliary / 확인 방식: browser
38초는 두 선수의 하체 얽힘, 53초는 화면 가장자리, 61초는 하체 제어 장면. 69초에는 두 선수가 분리되어 서 있다.
- [후보 58~68초](https://www.youtube.com/watch?v=C1KNUy_cVbU&t=58) | 연속성·기술 확정 검토 전
주의: 심판·관중과 카메라 이동이 있다. 61초 제어 기술·58~68초의 탭 여부는 미확정이며 탭-해제 지연을 계산하지 않는다. 심판 없는 주 분석 조건에는 그대로 포함하지 않는다.

### -cCynxiBmbM | Legion AJJ
분류: k_guard_entanglement_background_auxiliary / 확인 방식: browser
108·180·252초에서 K가드 진입 및 하체 얽힘 시범이 보인다. 시점에 따라 옷이 다른 파트너와 배경 롤링 선수들이 등장한다.
- [후보 100~120초](https://www.youtube.com/watch?v=-cCynxiBmbM&t=100) | 연속성·기술 확정 검토 전
- [후보 170~185초](https://www.youtube.com/watch?v=-cCynxiBmbM&t=170) | 연속성·기술 확정 검토 전
주의: 제목만으로 힐훅 완성 그립을 확정하지 않는다. 다른 파트너·장면 전환을 하나의 추적 ID로 연결하지 않는다. 배경 인물과 낮은 조도 주의.

### 34ntKPdr2mQ | DanTheWolfman
분류: mixed_leg_control_candidate / 확인 방식: native_file
12개 샘플에서 노란 상의·검은 상의 두 사람의 하체 얽힘과 발 제어가 반복된다. 19.5~39초와 68.2초 부근의 발-팔 접촉을 기술 검토 후보로 남긴다.
- [후보 18~42초](https://www.youtube.com/watch?v=34ntKPdr2mQ&t=18) | 연속성·기술 확정 검토 전
- [후보 60~73초](https://www.youtube.com/watch?v=34ntKPdr2mQ&t=60) | 연속성·기술 확정 검토 전
주의: 여러 하체 관절기 변형일 수 있어 힐훅으로 확정하지 않는다. 가까운 카메라와 신체 잘림, 시점 변화가 있다.

### j_e-4SRIXMg | StrongSpirit
분류: edited_entanglement_auxiliary / 확인 방식: native_file
12개 샘플로 다시 보니 여러 파트너·도복·각도의 시범이 섞인 영상이다. 53.3·60초 부근 한 쌍의 얽힘 장면만 별도 검토한다.
- [후보 51~61초](https://www.youtube.com/watch?v=j_e-4SRIXMg&t=51) | 연속성·기술 확정 검토 전
주의: v73의 세 샘플만으로는 드러나지 않았던 장면 전환이 확인됨. 전체 영상에 같은 두 선수 ID를 유지하는 시험으로 쓰지 않는다. 배경 선수와 정확한 컷 경계 확인 필요.

### mO98kERR_EA | domingo yang (dom)
분류: other_ankle_lock_comparison / 확인 방식: native_file
두 사람의 발목락 진입과 하체 얽힘 시범이 보인다. 49~89초 부근은 낮은 측면 고정 구도의 하체 분석 비교 후보다.
- [후보 45~90초](https://www.youtube.com/watch?v=mO98kERR_EA&t=45) | 연속성·기술 확정 검토 전
주의: 제목·샘플 기준 발목락 비교 자료이며 힐훅 양성으로 바꾸지 않는다. 구간 전체의 기술·카메라 연속성 정답은 미확정. 해상도 낮음.

### TyMzzFlP3kg | Luiz “Dentinho” Rosa
분류: other_ankle_lock_comparison / 확인 방식: native_file
검은 도복·흰 도복 두 사람의 하프가드에서 발 제어로 넘어가는 시범이 보인다. 측면·상단 구도의 도복 가림 비교 후보다.
- [후보 125~180초](https://www.youtube.com/watch?v=TyMzzFlP3kg&t=125) | 연속성·기술 확정 검토 전
- [후보 235~270초](https://www.youtube.com/watch?v=TyMzzFlP3kg&t=235) | 연속성·기술 확정 검토 전
주의: 스트레이트 풋락 비교 자료로 유지하며 힐훅 양성으로 세지 않는다. 서로 다른 반복 시범을 독립 원본으로 세지 않는다. 옷과 상호 가림, 일부 신체 잘림 주의.

## 다음 평가에 사용할 원칙

1. 힐훅 시범이 보이는 주 분석 후보부터 실제 연속 구간을 확인한다.
2. 심판·배경 인물·컷 전환·가까운 그립 구도를 독립 평가 조건으로 분리한다.
3. 확보된 발목락·일반 얽힘은 힐훅 양성으로 바꾸지 않고 비교 자료로 사용한다.
4. 원본 프레임과 시간축을 확보한 뒤 선수별 보이는 무릎·발목만 답지로 표시한다.
5. 보이지 않는 관절·선수 소유권 불확실 구간은 추측 정답을 만들지 않는다.
