## 최신 2026-10-04: 실제 검토본 두 개 제출 후 고정 개발 비교 산출

- 사용자 검토했어/했어 답변 후 실제 저장본 확인: slot1 f19836f9baec006e8a1eba7d6b90287165d137dde6c5d0ecfa73860a19c5124e, slot2 1e528c1af0497de1778c34905e479a87718a62cf2600614b9764841d43ebb63f. 각30/30 submittedtrue/visible28 occluded2, 서로다른이름/전문가confirmed/사전예측노출no로저장. 실제 독립전문가여부는선언외검증없음; 제3자조정확정GT아님. 모델이사람답지채우거나좌표수정X.
- 원본3장/기존고정출력으로 잠정합의 lower19/24, owneranchor3/3. shared가림2점(Aleftknee new002/new010), coordinate차이3점: new002 Bleftknee8.3853px/new010 Aleftankle10.5268px/Arightankle8.4924px. 고정8px기준넘은점제외, 점수위해threshold/labels수정X.
- primaryowner-kind sidefree10px hit/missing/meanmatched: BUCTD10/19 52.63%,0,53.4310px; RTMO15/19 78.95%,0,18.3559px; PMPose14/19 73.68%,0,22.4932px; cross 및 temporal각12/19 63.16%,missing5,14matchedmean5.2007px. 합의조건두개이번3장동일, 시간추가개선관측X. 소유권rival근접후보RTMO1/나머지0은검증IDerror율not/후보수차이보정없음.
- **같은매칭14점비교** RTMO14/14 mean4.8424px vs temporal12/14 mean5.2007px. 큰오차점을보류한14점평균을RTMO19점평균과비교해개선이라말하지않기. retainednew010 Bleftankle RTMO8.0506→ours12.3557, new018 Bleftknee2.8574→ours10.6831. 현재잠정표본에서우리방법우월성지지X/RTMO기준유지·운영승격X.
- small_expert_review_result_v1/report/test11 구현. Hungarianprimary통계를2후보 exhaustive좌표매칭으로독립산술대조통과. JSON전체점별모델오차/합의불일치/가림/검토revision+로컬스냅샷/한글report 동결. 파서dict문법오타1회수정, 해당실패산출/NN/학습0. 첫D재현dict비교가JSONint→str키정규화로중단/수치차이없음, canonical직렬화비교로수정후재시도검증. 이전공식모델·old3annotationheads·새humanheads·기존packet불변확인.
- Dderived/two_athlete/small_expert_review_results_v1/{evaluation,comparison,report,receipt,review_snapshots,tests_C,tests_D,deployment_receipt}. Dtools/two_athlete 새result/test/deploy 스크립트. C/D각76관련test skip0, Dfreshsummary(created_at제외)·한글report C와동일. 원본전문가이름포함snapshot은로컬연구보관only/public배포X. 이번새모델추론·학습·운영모델교체·논문PPT0.
- 3장같은짧은개발영상/원래중복제거적응에쓴source라독립test·일반화·통계유의성·injurywarning증명not. 임상warningnull/실시간성·각도ROM검증없음. 기존영상권한/사전학습중복미검증상태 유지.
- 다음승인후: RTMO정확점이PMPose치환으로악화되는원인과정확점보류를분리한ablation부터설계. 이번답지로기준조절하면개발적응이라고기록하고다른두사람/다른시점자료로재평가. 평가점확정없이무작정weak학습반복하거나점수좋은답지만선택하지않기. 검토UI8770은계속유지/원본검토재수정필수요구없음.

