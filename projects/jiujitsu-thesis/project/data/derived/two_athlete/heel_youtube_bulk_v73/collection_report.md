# v73: 신규 유튜브 영상 대량 수집 결과

유지하는 주제: 단일 카메라 주짓수 힐훅 영상에서 가림 수준에 따른 RTMW 기반 하체 관절 추정의 정확도와 분석 가능성 평가.

## 실제 수집량

- search_queries: 56
- search_successes: 56
- raw_search_hits: 2061
- unique_video_ids: 1797
- previously_known_ids: 196
- new_video_ids: 1601
- related_new_candidates: 943
- new_related_publishers: 501
- metadata_request_slots: 112
- all_fresh_metadata_verified: 110
- metadata_attempt_failures: 2
- CC_signaled_metadata_videos: 59
- acquired_source_files: 15
- acquired_source_bytes: 663687281
- acquired_publishers: 14
- acquired_duration_s: 3106.381199
- decoded_sample_frames: 45
- source_groups_independently_verified: 0
- whole_clip_scene_eligibility_verified: 0
- joint_annotations: 0
- model_training_steps: 0

## 수치를 읽는 방법

새 ID는 기존 프로젝트 목록에 없다는 뜻이다. 새로운 경기·선수·촬영 세션이라는 인증은 아니다.
관련 후보는 제목·설명 기준 선별 결과이며 실제 힐훅 존재·가림·단일 카메라·두 선수 여부를 검증한 수가 아니다.
검토 대상은 전체 동영상이 아니라 컷/리플레이 없는 단일 카메라 연속 구간으로 정해야 한다.
경기 영상에는 심판과 배경 인물이 있을 수 있다. 순수 2인 주 분석은 적합한 구간을 골라야 한다.
CC 표시가 있는 관련 신규 영상만 파일로 확보했다. 일반/미확인 라이선스도 링크 후보로 보존했다.
원 게시자의 실제 권리와 공개 재배포·출처 표기는 별도 확인 사항이다. 접근 제한을 우회하지 않았다.
파일당 세 시점의 디코딩 확인은 파일 정상 여부와 예비 선별용이다. 전체 영상의 적합성이나 동작 정답이 아니다.
새 관절 답지, 새 모델 학습, 정확도 상승과 부상 예방 효과는 이번 수집 단계에서 평가하지 않았다.

## 샘플 화면의 예비 선별

45개 샘플 화면을 AI 보조자가 직접 확인했다. 전문가 정답이나 전체 구간 판정은 아니다.
하체 제어 후보 4개, 비교용 가드/패스 후보 3개, 배경 인물 포함 보조 후보 3개,
편집 구간 별도 검토 2개, 주 분석 제외 후보 3개로 나눴다.
**15개 파일 확보를 15개 힐훅 원본 확보로 해석하면 안 된다.** 힐훅 확정 구간은 아직 0개다.
파일의 영상 ID가 새로워도 같은 원본의 재업로드일 수 있다. 원 촬영 세션 대조가 필요하다.

## 검색 범주별 관련 후보

한 영상이 여러 검색 범주에 들어갈 수 있으므로 아래 수를 더해 전체 영상 수로 쓰면 안 된다.

- heel_match: 242
- heel_technique: 293
- entanglement: 159
- sparring: 192
- other_lock: 63
- control: 46

## 실제 확보 파일의 유튜브 출처

- [S-Keep Fighter Kado goes through Knee on Belly back pivot leglock Series](https://www.youtube.com/watch?v=34ntKPdr2mQ) | DanTheWolfman | 127초 | leg_control_candidate | 세 샘플에서 두 사람의 하체 얽힘·발 제어가 보임. 가까운 구도와 신체 잘림 주의. 힐훅 확정 아님.
- [Rolling after 40 at 41 Part 8 Leghook Guard Oma Plata Sweep to Reverse Toe Hold](https://www.youtube.com/watch?v=6PxiS6qE5YE) | DanTheWolfman | 341초 | background_people_auxiliary | 체육관 롤링. 여러 배경 선수와 프레임 밖으로 나가는 팔다리. 순수 2인 분석에는 구간 선별 필요.
- [Lost Jujutsu leg lock resurrected and SHARPENED (Mikey Musumeci lock)](https://www.youtube.com/watch?v=9BMtEhaHxTA) | Chadi | 507초 | edited_segment_review | 첫 샘플은 하체 제어 시범, 나머지는 정지 역사 도판. 전체 영상 대신 연속 실사 구간만 별도 검토.
- [Straight Foot Lock from Half Guard](https://www.youtube.com/watch?v=TyMzzFlP3kg) | Luiz “Dentinho” Rosa | 284초 | leg_control_candidate | 두 도복 선수의 하체 제어 시범. 옷에 의한 관절 가림 및 서로 겹친 발·다리 분석 후보.
- [джиу джитсу подольск (ashi garami & saddle)](https://www.youtube.com/watch?v=j_e-4SRIXMg) | StrongSpirit | 87초 | leg_control_candidate | 두 도복 선수의 하체 얽힘 시범, 일부 샘플에 배경 선수. 관절 소유권 분석 후보이며 힐훅 확정 아님.
- [Ankle Lock Setups](https://www.youtube.com/watch?v=mO98kERR_EA) | domingo yang (dom) | 128초 | leg_control_candidate | 두 사람의 발목·하체 제어 시범이 보임. 측면 구도, 낮은 영상 선명도. 정확한 기술은 구간 검토 필요.
- [Get Your Single Leg Lock Back After Opponent Breaks It](https://www.youtube.com/watch?v=u9ZWy-dGOuU) | CMPTV | 113초 | exclude_from_primary_pending_full_review | 레슬링 싱글레그 교육 및 여러 수강생. 주짓수 하체 관절기 주 분석에서는 제외 후보.
- [Chave de CALCANHAR LIBERADA NA IBJJF (Heel Hook)](https://www.youtube.com/watch?v=ulBgtQbW15M) | Tullius Demosthenis | 245초 | exclude_from_primary_pending_full_review | 세 샘플 모두 한 사람의 설명 장면. 제목은 Heel Hook이지만 두 선수 동작 구간은 확인되지 않음.
- [Joel Blanton vs Justin Wieman 6-12-2004](https://www.youtube.com/watch?v=7XHWpsjO-wc) | Kyle Bloyd | 282초 | exclude_from_primary_pending_full_review | 링 안에서 타격이 보이는 MMA형 장면. 현재 주짓수 힐훅 주 분석 대상에서는 제외 후보.
- [Lesson Plan #1 - Guard Break #1 - Joe Stevenson / DH Athletic Fit Center](https://www.youtube.com/watch?v=EwEwgkduZrw) | Dan Henderson's Athletic Fitness Center | 268초 | control_candidate | 두 도복 선수의 가드·상체 제어 시범. 샘플에 다른 인물은 보이지 않음. 힐훅 양성으로 사용하지 않음.
- [all submissions acb jj 14](https://www.youtube.com/watch?v=G0C7OJ5iwTM) | Bjj Freaks | 120초 | edited_segment_review | 인트로·경기·선수 소개가 섞인 편집 모음. 전체 영상은 연속 장면 자료가 아님.
- [Lowcountry Submission Grappling Challenge Crissy Fight # 3](https://www.youtube.com/watch?v=HLSa9ggMD-8) | shrymc | 248초 | background_people_auxiliary | 여성 선수 경기, 심판·관중과 움직이는 구도. 배경 인물 및 일부 하체 잘림 처리 필요.
- [Gillian Davis-Flying Armbar-NAGA Submission Grappling Tournament](https://www.youtube.com/watch?v=L9geX2ViH8I) | Brazen MMA & Jiu-Jitsu | 26초 | background_people_auxiliary | 입식에서 그라운드로 넘어가는 경기, 심판·관중·다른 경기 선수. 비힐훅 비교 구간 검토 후보.
- [Pass Guard like Jozef Chen- Bjj for Beginners](https://www.youtube.com/watch?v=M4vogUgH224) | Jiu Jitsu Concepts  | 313초 | control_candidate | 두 노기 선수의 가드 패스 시범. 비교용 하체 가림 후보, 자막이 일부 신체를 가림.
- [Jiu Jitsu - L13 Positional Control (Side Mount) Roll and Guard Prevention - Mount Transition](https://www.youtube.com/watch?v=UqxyAEa6Ryc) | Fabian Jiu Jitsu | 19초 | control_candidate | 두 도복 선수의 사이드·마운트 전환 시범. 짧은 비교 장면 후보, 힐훅 양성으로 사용하지 않음.

## 다음 선별 순서

1. 심판 없는 시범/스파링 구간을 우선 검토하고, 경기의 심판·배경 인물 구간을 분리한다.
2. 힐훅/일반 얽힘/다른 하체 관절기/비관절기 비교 구간을 사람이 확인한다.
3. 같은 경기·촬영·선수·체육관·재업로드를 묶고 독립 시험 그룹을 먼저 남긴다.
4. 구간별 가림과 선수별 관절 정답을 만들고 RTMW 원본 출력의 위치/소유권을 평가한다.

[YouTube 라이선스 안내](https://support.google.com/youtube/answer/2797468?hl=en)
