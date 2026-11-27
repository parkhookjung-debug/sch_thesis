## 최신 2026-10-04: 원본 3장 전문가 검토 UI와 잠정 위치 평가 준비

- 사용자 다음으로 승인에 따라 원본만 보는 소량 검토 화면/평가를 구현. 새 영상/학습/모델 교체/전문가 실제답지/논문PPT 0. 기존 자동 합의를 사람 정답으로 사용하지 않음.
- small_expert_review_v1/core/prepare/evaluate/launch/install/test35 + small_expert_review_app/{server,index,app,style,lucide}. RTMO/BUCTD/PMPose/cross/temporal 다섯 조건은 기존 dedup 보고서를 동결한 개발 비교; 새 NN 호출0. 원본3 expert키 new002/010/018, source -j_IZ7OVQGM, 640x360, 패킷 cb597c0ac6aaa30118f8434efc7fd02b747117bc13a63ffd5606b765a78f89c7. 로컬개발 추론/검토만, 영상 학습·재배포 미허가 상태 유지.
- 검토자당 30점(3frame*2athlete*코+무릎2+발목2). A첫왼쪽보라상의/B첫오른쪽검정상의, 동일인물 유지/해부학적좌우. raw-only화면, AI좌표자동채움X. 불확실/가림/화면밖은 xy=null. explicit소유권일괄불확실/자동다음선택/확대이동/드래그/undo-redo/autosave/localdraft복구/export/충돌보호. 각검토자token/API역할과revision분리, loopback만.
- 둘다 제출/서로다른이름/전문가직접확인/AI사전노출no일때만 평가. 실제독립성은UI만으로보증X. 8px동의한보임점평균은잠정합의not확정GT. 두코합의참조있는frame만소유권평가. 모든조건에같은RTMO입력row코→humanA/B Hungarian max35/margin12대응; 실패면누락분모유지. owner-kind안rectangular2후보Hungarian,10px적중비율+매칭오차+누락+coverage+보조상대근접오류후보. BUCTD named좌우null, unknown영역추가점FP로단정X, clinical警告/AP/IDSW/논문우월성없음.
- C합성새35+기존30=65 skip0; Playwright1440x1000/390x844 원본nonblank/넘침X/역할분리/zoomdragundo/가림null/autosave복구/제출수정해제/video H264640x360 3.378378s/pageerror0 확인. C output/small_expert_review_qa_v1은합성QA만, 실제Dannotation으로복사X. QA서버종료완료; PowerShellStop-Process런타임오류 후경로검증WindowsAPI로이번QA만종료.
- Dderived/small_expert_review_packet_v1 동결raw/privatepred/context, Dannotations/small_expert_review_v1 새별도store 실제빈1/2. 이전 expert_raw24점빈파일/annotationheads/modelweights 불변. 세 raw이미지당hash·packet·pred·context startup검증, revisionshash검증. Dderived/small_expert_review_audit_v1 설치/검증영수증·C/Dtest·QA스크린샷·current_evaluation 보관. 실제검토전metricsnull/submittedfalse/0reviewed 확인.
- Ddocs/small_expert_review_v1.md 검토순서/제한/실행명령. 서버는8770부터빈port; Dannotations/.../server_state.json urls1/2확인. launcher는창없는detached subprocess로그리다이렉트, 기존서비스종료X. 새thread/goal/automation없음. 이전RESUME본문·라이선스 보존.
- 다음: 두 전문가 소량 원본 검토→불일치/누락/소유권 후보오류까지비교. AI예측사전노출있으면독립평가제외. 3장같은개발구간으로일반화·부상경고입증안됨; 이후권한확보다른두사람영상/더깊은가림평가. 사용자가다음승인할때진행.

