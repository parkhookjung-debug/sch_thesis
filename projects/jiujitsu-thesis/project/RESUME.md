# 다음 작업 재개 지점

## 2026-10-06: 논문 주제 힐훅 관련 구간 탐지 기틀 v26

사용자가 추천주제 진행 승인. 이전v25다음COCOtrain계획보다 최신지시 단일카메라힐훅관련구간 과제우선. 주질문sameRGBframe vs temporal; AI주석효율보조질문/신뢰가능pose추가선택. injury/부상예방효과검증X.

기존v4 raw영상6clip41.956274s/5source그룹 재사용(Tonon2동일), newvideo0/newNN0/training0. oldcoarseweak .5 union 3controldrafts/low미검토 notnegative, kneebar같은다른하체제어높은score→GT승격X. 정의entanglement(뒤꿈치영역확인필수)/heelcontrol(twoevidence)/other/unassessable, release/tap선택point사건분리/end·심판·가림으로추정X. oldTonon2.12s/관절답지불변·newstate자동GT이관X.

새heel_interval_review_app_v26: timeline/select/split/끝경계/merge/undo/redo, AI초안조회저장0/인간구간확인/evidence2/장면/선택사건/자동저장/단일reviewer완료. frame이동실제nativePTS표사용. video전환로딩동안수정disabled/old영상clear. 개발model-assisted/예측노출True/not독립GT. 새data/annotations/heel_interval_v26 qa분리/appendonlysha/optimisticconflict/loopbacktokenOriginCSRF. 기본8826/freefallback.

metricsv26 scipy일대일tIoU.5/F1/오탐분당/확인가능onset오차/unknown시간커버리지. 모델보류및누락knownpositive FN/사람unknown음성X, humanunknownclip full-eventF1막음, 인접같은state병합. 신규human0→현재실제F1미산출. 원본session선수group split/이번5source전부development/rightsoptimizerFalse. MS-TCN/ActionFormer는설계참고not이번재현·새학습.

C/D316tests각skip0/새30; 첫C sandbox os.replace 권한2오류→같은코드승인실행pass. 첫UIQA video선택저장완료대기없어서실패/QA답지보존; run2wait통과31receipt/32console 집계순서차이→run3최종32receipt/assetsSHA일치검증. errors0/external0/실픽셀nonblank/desktopmobileoverflow0. QA서버정상shutdown. Dpacket+provenance byteexact재생성/보호old자료불변. docs/heel_interval_task_v26.md. artifacts data/derived/two_athlete/heel_interval_task_v26.

다음사용자짧은구간수정후submittedreviewer1 snapshot/reference_export/result.py로 상태분포/가시성/경계가용성먼저확인; 단일AI-assisted를blind시험X. 다음개발은다른원본·positive전후맥락/hardnegative와같은backboneframe/temporal 대조. 현재새모델훈련완료나논문결론성공으로보고X.

## 2026-10-06: 사람 주석 보조 진단 v25 (새 답지 요구 없음)

사용자 다음 승인. COCO 공식 human 관절 주석/instances val2017 두 파일을 공식 HTTP ZIP exact ranges 9,516,513bytes로 확보(전체252,907,541bytes downloadX), 개별사진CC BY/BY-SA 2.0 metadata선택/외부발표시사진작가·권리확인별도. exact2person/nocrowd/torso및lower주석필수/조건완화X. 초기6+6목표 겹침조건만족2장→추론전max6 cap로8장, raw서류광고+collage2제외/대체X. 실제6장(박스겹침1분리5; contactGT아님).

RTMO6회/RTMW자동box10crops; two pair5/6, visible45points10px RTMOposition/owner38/45, RTMW39/45, v1occluded3개각1/3. 한명만검출한158945도분모포함/force2X, GT상체센터slotmap진단only not실전reID·좌우다리·COCOAP·영상추적. 기존모델COCO/body7학습중복가능 not독립시험/BJJ인식률/학습개선.

전체lower8visible일때visibleelbow/wrist가모든lower와40px이상떨어진 보수적대리음성전체19/scene통과16, 각0/16표시오류/일반FPR아님/수동비관절GT아님. v=0/1·사용자보류9개음성변환X. COCOval은optimizerFalse/진단전용 새training0/모델승격0. BJJ43acceptedAI도기존승인조건유지/동일답지평가X.

C/D286tests각skip0/새24. D단계data/inference/scoring/report cache재생성 bytesexact/newNN0, 보호humanv22전체·v24audit·두ONNX불변. docs/lower_aux_diagnostic_v25.md, derived/lower_aux_diagnostic_v25 official주석/선택계획/scene/packet/inference/analysis/readable6PNG/receipt. 원래작은밀집PNGreport도보존/표시개선은report_readable.

다음사용자승인시별도COCOtrain원본human주석으로knee/ankle/other보조학습 후BJJ개발과별도평가분리; 사전학습원모델/무학습대조/학습후같은분모비교. 이번새수동검토없음. ViCoS좌표AI추정notGT, Hi4D/OCHuman승인없어자동취득X. 부상예측·힐그립·탭논문성과새결론없음/아직SOTA주장X.

## 2026-10-06: 수정 답지 재검증 v24 (3번 개수 경고 해소)

사용자 했어다시해봐. 최신submittedTrue revisionbf2da3ca59e083284945d4f3bde9dc3a18a4f26e7c03f7f6b4f05fbce62f4f4e 고정, v23旧592409c7...와동일패킷/동일QC비교. 3번만4표시추가제외(rtmo0_14/2_13/2_14/2_16), 좌표kindowner다른변경0/추가점0. 최신52판정=무릎23발목20보류9, positive43=accepted_ai_draft43 ownerAB35/unknown8/nonjoint명시0. 3번무릎3발목3합6→QC경고전체0/분리해제/준비후보43, 37→43은수동답지+frame포함변화/not인식률향상·독립정확도.

새snapshot/export/analysis/candidate_export/revision_diff/전후3번그림, docs/lower_candidate_review_result_v24.md. C/D262tests각skip0/새8, D스냅샷분석+diff+그림bytesexact. 원본live humanrev 및oldv23 전체불변/이력보존. 개수경고해소는실제관절·owner정답보증X/남은43좌표전부AI원값/AI입력노출단일자확인notblindGT.

이번신규학습0/추론0/새영상0. owner불명8·explicit nonjoint0·source1·권한/optimizerFalse남음. 9보류를nonjoint음성X/목적·승인플래그자동변경X. 사용자이기존답지재작성요구안함. 다음승인시기존모델유지하며다른원본/허가된학습자료·명시비관절예시·독립평가를분리준비. 현재결과를성능개선/부상경고로주장X.

## 2026-10-06: 검토자1 v22 완료 답지 고정 및 품질 감사 v23

사용자 검토완료. submittedTrue revision592409c75d50f368ec298e21b6e6135a52d08b081e6048f79efc37c7a39a67a8 snapshot고정. 6frame1source52판정=무릎26발목21제외5; retained47모두accepted_ai_draft/위치kindowner변경0/추가0. ownerAB36/unknown11/nonjoint명시0. 수용이독립정확도X/동일AI좌표100%자기일치평가X. QA나expertconsensusGT승격X/사람좌표·submitted 상태불변.

3번220초6knees4ankles총10 for두선수→개수·근접중복가능성audit경고. 해당framepositive10만학습준비목록분리/not자동삭제·판정·denominator개선. 남은5frame37positive/owner확인33 준비후보만. optimizerFalse/재사용권한미확인, nonjoint0/source1/수정대상signal부족/품질경고 때문에신규학습0·추론0·새영상0. 초기export출력폴더없음FileNotFound0파일→폴더생성후동일리비전완료. report첫그림label밀집보존/report_readable label간략·배치개선6PNG만/답지값불변.

C/D254tests각 skip0/새12, Dsnapshot분석exact+6읽기쉬운PNGbytesexact. docs/lower_candidate_review_result_v23.md,derived/v23 snapshot/export/analysis/candidate_export/report_readable. 최종정확도·학습전후우월성·clinical 경고미계산. 다음은v22화면3번만중복·종류·소유권재확인; 모르는것제외/notnonjoint자동음성. user전체답지재작성강요X/검토자2강요X. 향후explicit비관절확인과다른원본분리/권한자료선별후기존모델기반소형학습비교.

## 2026-10-06: AI 초안 수정형 하체 검토 v22

사용자 AI가인식한것을수정만요청. v21 원cacheRTMO/RTMW만재사용, 6frames52주후보(RTMW40/RTMO12), 보조23점화면제외/notFP·음성. 원v21답지출력SHA보존. 상체RGB4patchsqrt hist/Hellinger첫화면좌A우B reference appearance draft, .85distance/.08margin/unknown유지; 실제owner정답·연속physicalIDX.

lower_candidate_review_app_v22: 초기kind/owner/xy점선AI표시, 조회시저장0/사람확정0. drag만으로수정저장/종류·owner단독수정/프레임A/B교환/제외보류·명시nonjoint/추가점/undo/redo. 이화면확인버튼한번으로기존수정유지+남은AI수용+다음, 마지막전체완료. A/B초안·선수기준도사람프레임확인시수용/not모든화면자동완료. export accepted_ai_draft/corrected_ai_draft/manual_added와AI원본보존/독립GTX.

별도v22답지저장소에v21원본리비전스냅샷기록해기존사람작업migration, 제외된old후보에human판정있으면manual점보존. old서버나중편집자동동기화X. C/D242unit각(skip0)/새17, QA25checks/errors0/mobileoverflow0/캔버스nonblank. D초안재생성bytesexact/추가NN0·학습0·새영상0·새사람답지0/인식률개선주장X. docs/lower_candidate_correction_v22.md. 서버8822기본/자유포트선택별도; v21서버중단삭제X. 권한미확인/optimizerFalse/임상경고X. 사용자검토후다음단계승인대기.

## 2026-10-06: 새 2인 영상 간편 후보 검토 v21

새 원본 S46WqRwc9v4 한 편의 추론 전 고정 6시점,75미검토 후보 준비. RTMO6회/RTMW10person crops; source 신규지만 Bernardo/Lachlan 기존개발 선수겹침/not독립최종시험. 세다인원후보 원본화면 확인후 제외, aHQozQc-feU 메타만예약/two-only·권한·선수독립 미확인. 공개권한CC미확인/optimizer_approvedFalse.

lower_candidate_review_app_v21 별도저장소: 종류선택 후 A/B 한번선택, 소유권불명·명시nonjoint·보류, drag수정/+누락점, 전후8초맥락, autosave/localdraft/append-only/conflict, 남은항목체크리스트, reviewer1단독완료가능. 사람human_model_assisted/not원본blindGT, QA별도/미검토·보류음성X/옮긴원좌표음성X. owner A/B source-scoped/modelslotX; 향후상체anchor대응추가필요/좌우다리ID각도그립탭부상정답X.

C/D225unit각 통과/새20. QA25check/errors0/mobile overflow0/실제canvas nonblank, 실제사람새답지0/학습0/정확도개선null. 첫QA stale저장표시실패기록보존→run2재시험. 권한읽기·원자교체실패수정 없이 권한재실행, 최초public403 뒤 일반재시도성공/cookies우회X. v15humanhead/v20원model·protected 불변. docs/lower_candidate_v21.md 및derived/v21/provenance/packet/qa.

다음은사용자후보검토후 명시무릎·발목·nonjoint 분류학습을 개발대조로준비. 답지미완료자동제안정답승격X/독립테스트와겸용X/최고성능·임상경고주장X. 사용자다음승인후.

## 2026-10-06: 사람 답지 감독학습 v20 (학습우월성 미입증)

사용자 해봐 승인. 기존v15 evaluationonly원본purpose/training_approvedFalse/좌표불변. 별도derived_use=user_authorized_local_supervised_development_pilot 신규기록; media훈련권한인증False/원rights inferenceonly/CCsignal미인증보존/로컬파일only. 검토자1 pending자료4장10visiblepositive를초기소형감독학습으로사용. 원본polaris l1J-6468ffM vsBattleBeetle ezlxJG2AA4E hash분리2fold: 2frames5labels→다른2frames5labels,역방향. 기존재사용개발자료/not새독립평가/선수세션독립미확인. hidden/nonjoint negative0.

공식BUCTDpreNet 원weights SHA951016c4.../vendorcommitdc635742.../BN·backbonefreeze. currentRTMOunion sameRGB+own shoulderhip prompt, kneeankleGTprompt0/수동crop0/사람xyencoder입력X. 신규4paired fullRGBforward/8personexamples,2x48x96x72 finalfeatures. local48 및upper straight route144 특징. 기존weakadapterX/route실제해부학chainX. 학습146/434param owner sharedlinear contrast+kind2cls, trainonlymean/std/AdamW.01weightdecay.01clip1/steps100/seeds10031,32,33/2arms×2fold×3seed12models 본1200updates. 20→100재개(240+960). 모든GT10/current32 sharedfeature지원. teacherpseudo라벨0.

mainfixed3seedmean/no bestseed. 자동좌표·kind유지 capacitymax2/owner/kind SciPyLSA: inputowner3/10→local4/10,route4/10(20px4→5/5),둘다16/32재귀속. 위치 primary6/10고정/전체v17位置19/26불변이나이번head적용4frames32후보only/다른8frames48및aux16owner승격X. oraclehumanxy조건부(not검출)nearestRTMO owner7/kind7/joint5 /10,local4/4/2,route5/5/2. seed결과전체보존/route10032owner7만선택보고X. 모든12model자기trainowner/kind5/5 fit but타원본저하. 과적합양상/원인단일확정X.

첫trainedscore후추가한posthoc zero-update진단: 동일step000/normalizer/seeds/decoder initial local5/10 vsroute3/10. 학습4/10증가만으로성공주장X/운영승격X. 최초zero logitsmasktorch2.1 vs학습torch2.11 numericdifference3.56e-5, 1e-5검사오류(logits순서/owner부호/kind동일). 원진단보존하고초기logits도torch2.11 CPU에서다시계산한same_runtime주대조(결과동일5/3). 숫자/decision차이분리기록/무학습추가optimizer0. reportparse오류및toolhoststdout닫힘보존 technical_failures.md/학습settings·checkpoint·답지불변.

C/D205regressiontests(skip0). 각12model100step uninterrupted scratchaudit=추가C1200+D1200updates; 본1200과분리총3600, model/AdamW/history/normalizer exact. 새scoredmodel아님/원본weights변경0. D완성encoder캐시4재사용NN추가0/학습완성checkpoint0updates/predictions·score·zero둘군·4PNG exact再現. 원humanheads/model/sourceRGB/media/v16-19 artifactsSHA불변. docs/lower_owner_supervised_v20.md/visual 및derived/training/feature/samples/analyses/controls/audits.

결론: 실제human-supervised source-split학습기틀완료 but학습generalization/우월성입증X. knee vsankle positive분류only/notjoint-vs-nonjoint검출; 얼굴손을하체오탐하는문제미해결. 마지막층5labelfit 반복만으로논문성능주장X. 다음자료source별확장/소유권·종류·명시nonjoint negative분리/쉬운후보검토/새원본평가설계. 평가GT학습한자료를최종blindtest로쓰지않기. 각도ROM·힐그립탭·부상경고0. 사용자다음승인후.

## 2026-10-06: RGB외형·시간적 소유권 v19 (CoTracker GPU실행/개선 없음)

사용자 해봐 승인. 같은v17 12장/26visible하체/4장10ownerGT/후보80 유지. 과거<=1초 마지막3자동쌍 RGB prefix, LK와공식CoTracker3 FP32 GPU forward+역prefixreturn 각1비교. 최대32frames/48queries; 미래0/queryGT0/새영상0/새RTMO·RTMW0/학습0/답지변경0. CoTracker pointtracker를owner classifier라고하지않음. 원본modelSHA2670d456... 및vendorcommit82e02e... 확인. 상체부터v18현재modelanchor대응,lowerpatchHSV192sqrt/Hellinger/12px거리/.25margin. 이동좌표측정fillX/aux16점ownerunknown 유지.

agreement seed RTMO/RTMW12px/.3/상대margin8, eligible7/총lowerquery22. 실제CoTracker14call/LK144. 추적coverage후GT채점전에rawRTMWpositive현재시작점별도plan등록(개발ablation/not사전등록), 같은prefix/고정문턱/raweligible8/152lowerquery, 실제CoTracker16call/LK152. 합계본30GPU modelcalls/296LK/optimizer0. 새의미classifier학습X/실시간FPSX/공식onlineAPI아님offlineprefixonly. queryframeoverwrite는채점X/supportgrid제외. visibility>.9/confidence>=.6/왕복1.5px은anatomicalvisibility아님.

두seed군 input_slot/LKmotion/LKRGB/CoTrackerRGB fallback모두位置19/26·owner3/10(20px4/10)/슬롯변경0. selective agreement0/10(64소유권보류),raw1/10(50보류). 후보80/모든현재좌표exact/분모유지. raw152query중LK97/CT104왕복생존은독립관절/정답수X; agreement양쪽17생존. primarycase03 sample1CTlower4/sample2 11생존 but양쪽상체대응불가 usable0. case04 sample1 8usable2current소유권제안/sample2 20usable5제안모두기존slot지지. 소유권개선없음/보류를precision개선으로주장X/운영승격X/경고0/각도ROM그립탭부상X.

4그림 rawRGBoldseed/currentGT/baseline/CTpixels/LKRGB/CTselective 비교. oldpinkgreen inputslot/notA/B; currentyellowcyan owner가설/grayunknown, CTpixel은관절semantic아님. docs/lower_owner_temporal_v19.md,visual. C/D각177tests(skip0),D두track캐시 model추가0/LK추가0/분석·4PNG exact재현. GPU전체fresh재추론감사아님(cache 재현 범위명시). 원humanheads·v16/v17/v18·자동cache·sourceRGB·modelhash 불변/이력보존.

CoTracker3 ICCV2025/CVF논문및공식github, OpenCV공식LK참고. 기존점추적이query의관절종류/owner정답을새로알아내지않음. 상체대응실패와seed의semantic/owner가병목후보/인과원인증명아님. 다음은pointtracker반복추가보다 관절의미·선수귀속학습자료/표현을분리준비. 현재evalGT학습한다면개발학습명시/다른원본·선수세션holdout필요; AI예측을답지삼아평가X. 사용자다음승인후.

## 2026-10-06: 선수 소유권 재연결 대조 v18 (개선 없음)

사용자 해봐 승인. lower_owner_reassociate_v18 독립 단계 설치. v17 전체12장/26visible하체/80후보를 보존하고 RTMO 입력 상체와 RTMW 출력 상체로 전체pose 및 hip-chain 재귀속 비교. 신규모델0/학습0/새영상0/답지변경0. 기존 검토자1 revision9ed02ec8... 단일 개발자료, primary4장10ownerGT, 독립평가X. auxiliary16점 ownerunknown/measurementFalse 그대로. 하체GT에 가까운 슬롯 선택X/좌표변경X/후보추가X.

전체pose named공통upper최소3/어깨hip각포함/RTMOtorso median scale min20px; cost<=.75/행열margin>=.15. hip sidefree 최근접/<=.5/margin>=.15; owner로3+chain충돌시전부보류. 모든threshold 평가전sealed/기존개발결과후설계/notpreregister. 입력RTMO->human몸통60px mapping/10pxsidefreematching exact유지.

input_slot,whole_supported,whole_selective,hip_selective 위치모두19/26(20px21/26)/후보80 exact; 소유권3/10,3/10,1/10,1/10(20px4,4,1,1). slot재귀속0; 소유권보류0,0,24,26. whole supported_same5/ambiguous3/no_pair4. primary4중3whole모호. hip ownercapacity case03sample2 4chain,case04sample1 3chain,case04sample2 3chain 충돌. 가까운hip 및wholepose교환만으로 mixed 하체 귀속개선못함. 감소후보/보류를precision상승으로주장X. 새정책운영채택X/경고0/각도ROM그립탭부상평가X.

초기cache wholebody=null adapter TypeError, 결과저장0/threshold변경0; failedplan보존후empty출력adapter수정 verifiedplan별도. 처음 report그림 label밀집, 원본report보존하고 report_readable에leaderline label배치만개선. leaderline은 label연결/not해부학chain. 4비교그림/단일검토자GT/상체anchor/baseline/whole지원/whole보류/hip보류. docs/lower_owner_reassociate_v18.md 및visual. C/D각142review/eval/partial/reassociate tests(skip0),D분석+4읽기쉬운PNG exactreplay. protectedhumanheads/v16/v17/cache/model SHA불변, 기존이력보존.

문헌 PAF arxiv1611.08050/BUCTD2306.07879 원문확인. PAF재현X/BUCTD새학습X. 다음은박스slot근접추가튜닝보다 실제RGB관절/다리별ownership+시간연결의독립대조. 기존point owner정답에는hip/좌우/다리pairingGT없음; 보이지않는관절추정답지/평가답지학습후동일평가X. 새로운개발학습자료와원본/선수세션분리시험 필요. 사용자다음승인후.

## 2026-10-06: 단일관측 보존형 하체 위치 복구 v17

사용자 해봐 승인. lower_owner_partial_v17 설치. v16미출력4장모두rawRTMO1/retained1→쌍선택unknowncount;중복제거삭제나여러쌍경쟁실패X. v16RTMW8primary쌍출력/평가exact보존,scopeunknown+native1관측에만current자동bbox RTMW133추론. 실제신규RTMW4/RTMO0/학습0/영상0/수동crop0. currentCOCO어깨·hip조건새생성X/2명강제X/좌표fusionX. 모델SHA bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054,rtmlibcommit원본확인/CPU4thread/RGB288x384.

single16하체후보frame별aux_single namespace/ownerNone/identityFalse/measurementFalse/velocityNone. 기본RTMW64후보+single16=80. bodymissingGT없음을추정으로채우지않음. singleposecrop두사람포함·modeltarget변경가능이라primaryID귀속금지. 기본UI/운영경고/측정변경0. 기존GTsingle review revision9ed02ec8... 그대로/합의·독립GTX.

같은26위치10px기준 baseline10/26→+native16/26→+singleRTMW19/26. 20px11→17→21. primaryowner10점3/10모두동일/새verifiedowner0/두선수복구0. 이전미출력12GT중native6/RTMW9위치일치: case02sample1 4/6 vs4/6;case02sample2 0/4 vs3/4;case05sample1 0GT;case05sample2 2/2 vs2/2. 출력있는frame8→12는후보증가not2선수검출률. 기존paired8좌표·matchingexact/기존hit10ref목록보존.

후보budget64→80/추가추론4로다른compute/coverage조건. precision/FPRnull,미주석추가후보FP단정X. 19/26=owner무시위치일치/not73.1%선수별인식률. 단일한개검출의관절위치복구효용확인only/소유권·각도·그립·탭·부상위험미검증. 전체새분류기학습X/최선모델/SOTA승격X. RTMO CVPR2024/RTMW공개model사용/논문APFPS차용X.

4그림/비교report docs/lower_owner_partial_v17.md,visual.md. case02sample2실제RTMO상대상부발후보→RTMW서있는사람하체로target바뀔가능성시각확인/별도GTX;case05sample2visible2일치 but소유미검증. 최초topdownimport SciPy오류모델0(4관절상수import때평가모듈연결) failedplan보존/상수분리후verified새plan4forward;기존venv추가설치0. C/D각120review/partialtests(skip0),D캐시추가call0/analysis+4png bytesexact. 기존humanheads·v16/model/이미지SHA보호. 아래이력보존.

다음은primary RTMW잘찍지만상대선수로연결되는3개개발사례의현재RGB소유권근거비교. partial좌표를자동A/B승격X/사용자검토2강요X/이답지학습과최종평가겸용X. 사용자다음승인후.

## 2026-10-06: 검토자1 답지 기준 선수별 하체 비교 v16

사용자 검토자2못구함/1로진행 요청. reviewer1 submitted revision9ed02ec8ed557cb1f604005a41b63a34b5e44859824bc33688d5695ecfd12b8c 고정private snapshot,원humanhead·좌표·상태·이름불변. 120항목=visible37(몸통11+하체26)/occluded48/ownerunknown35. 새라벨·학습·모델추론0. 단일자기보고전문가/기존개발6clip5source/not독립·합의GT. 새분류기학습X,현재고정baseline평가.

owner/kind sidefree와위치비교분리. 양human몸통있는case03/04각2장=4장/10하체점을primary소유권분모. 나머지16은위치참고만/숨은몸통생성X. 공통v12선택RTMO 어깨mean-골반mean중앙점→human몸통양방향margin12px/max60px대응. 모든모델입력slotmapping같음/하체GT로owner결정X,modelunmapped미일치분모유지. sensitivity40/60/80별도/튜닝X. 지도대조이전에코드/settingsseal butlabels가용성확인후/공개사전등록X.

전체26위치10px일치(선수무시)RTMO3/RTMW10/preNet4/CoAM1. owner+kind+위치10px일치/10은1/3/1/1,20px는2/4/1/2. primaryRTMW3/10=개발부분집합30%not일반인식률. 상체대응안되는humanframe모델소유gray/unmapped. 모델positive-response 유한영상내좌표raw진단/가시성threshold·확률보정X. kind별max2/slot동일예산. scipyLSAdummy+maxhit/min거리,중복대응X/미예측미일치유지.

12장중4nopair,그안visible12점이라선택쌍파이프라인출력없음. 원rawRTMO완전미검출과선택기거부구분추후/RTMW자체미검출12개로주장X. owner4장RTMW위치6/10 vsowner3/10,공간매칭상대slot3(전체IDerror율X). v14single_regiongate좌표정제X/originalargmax유지: preNet후보64→47/CoAM64→41,일치수원본동일. 제거모두FP단정X/precision·FPRnull/정확도상승X. RTMW현재자료최다일치not새SOTA/운영모델교체X.

12frame모두human/RTMO/RTMW/preNet/CoAM6panel 그림보존. case03sample1및case02sample1/2 개발시각확인/별도GTX. docs/lower_owner_compare_v16.md/visual.md. C/D각100review/evaltests skip0, analysis/report12png byte재현. 사람답안헤드/영상/기존모델cache SHA보호. 기본UI·모델·그립탭·부상경고0,좌우/다리pairing/시간ID없음. 원검토자2빈상태유지/사용자재답지강요X.

다음은기준선RTMW유지하며선택쌍실패12점과소유권연결오류분리대조. 원개발답지평가용으로유지/여기학습·문턱튜닝하면개발적응으로기록하고별도heldout자료확보. 기존weak최적화무작정반복X. 사용자다음승인후.

## 2026-10-06: 간편 하체 소유권 원본 답지 v15

사용자 답지부터 시작 요청. lower_owner_reference_v15 설치/서버 8810 실행. 원본6case/5group에서 modelscore·검출성공여부 읽지 않고 task시간1/3·2/3 총12장 선택(case02실패포함), 기존development/notindependent/새촬영X. 각선수몸통1+무릎2+발목2 최대120항목. sidefree/kind-owner 목표,번호는좌우·같은다리pairing·시간ID아님. 모든초기좌표null/실제두검토자0/120 확인. source images/media이전SHA보존, 기존humanheads불변. AI점표시/모델학습0.

사용자편의: 예시도식·저장안되는연습click,case별A/B옷설명,전후영상,클릭자동다음,점끌기/zoom/pan/undo/redo,가림·화면밖·ownerunknown좌표null,전체불확실입력,autosave+localdraft/append-onlyrevision/conflict409,역할별token분리/CSRF/host검사,exportJSON. 비전문가/기존AI노출도기록가능 but맹검독립GT승격X. 사람답지purpose development_evaluation_not_training,학습자동사용X. single검토임시기준후합의/조정필요.

예시desktop/mobile확인, QA24checks/errors0/networkexternal0. QA는C/Dderived별도annotation_source=qa/실제human변환거부. C/D각76reviewtests(skip0). 초기CSPblob영상차단수정, QA상대output 절대경로수정,Windows포트중복bind SO_EXCLUSIVEADDRUSE수정. 실패로그보존. 사용자서버이전답안/포트임의종료X/미확정좌표자동생성X. 시작cmd tools/two_athlete/start_lower_owner_review_v15.cmd. docs/lower_owner_reference_v15.md.

다음은사용자가답지를만든뒤 기준완성·두검토일치/중복/가시성 검증→선수별무릎발목owner/kind 분류·고정모델위치비교부터. 이12장을학습과최종평가에동시사용X/좌우다리·각도·부상·힐그립추정GT승격X. 독립새촬영평가 별도. 사용자입력기다림.

## 2026-10-05: 복수 히트맵 영역·수치 모호도 보존 v14

사용자 다음 승인. heel_event_heatmap_v14 설치. v13 현재선택61프레임/2공식모델의 own_torso 입력 전체 재실행, 실제244 paired forward/488person RGB examples. full122 x (2,17,96,72) 평균heatmap+공식inverseaffine 저장. 원 v13 input SHA동일/좌표repeat두모델61/61 exact. 51미선택/case02검출실패시험X. 새학습/영상/정답/경고0. 코드/settings 새maps전 SHA고정, 개발자료/notindependent.

기존 joint_shank/bodychain 강제 후보 배정/MaskPosecodec과 다르게 95%상대응답8-connected영역과 절대1e-6+상대1e-6수치동점영역 보존. 최대4표시/전체count·잘림유지,격자span>3넓은분포보류. 서로다른영역평균X,확률/가시성/소유정답X. single_region도measurementFalse. 공식geometry원decode976관절 교차오차0.

preNet488관절: single355/multimodal131/broad2. CoAM488: single334/multimodal150/broad4. 총287/976복수·넓은후보(not정확도/검출률). ownmaps±1e-7 checkerboard에 argmax10px초과변화0/대표영역집합변화0 두모델. v13 blank case03_w0016 joint14 사후수치예외만별도: 원slot거리58.243px,3영역[35,44]/[32,48]/[24,51] 여섯perturb조건모두보존·uniqueNone. 수치오류확정방지only/올바른무릎선택·실제2선수분리X. 원cache·주추적·답안불변/기본승격X.

5case중앙x2모델10그림+numerical1 저장. case06CoAM 시각확인 single인팔/상체무릎발목오류남음=>모호도는모든해부학오류포착못함. 시각메모NOTGT/not학습. DARK/UDP CVPR2020공식논문참고 디코딩/geometry문제의식only; DARKTaylor/UDPcodec완전재현X,COCOAP차용X. docs/heel_event_heatmap_v14.md 및 visual.md.

C/D각523data(vendor41skip0포함)+33torch=556관련tests. Dcapturecache추가forward0/analysis·report11png bytesexact. 보호과거모델/원영상/답안SHA불변. accuracy/physicalID/그립탭/임상예측null. 아래이력보존.

다음은 single영역인잘못된팔/상대관절까지구별할수있는 현재RGB상체-하체귀속근거를 비교하는 방향. 후보수/보류율을정확도로쓰지말것. 새로운 학습·소유권증거 필요성과 독립관절기준 부족 유지. 사용자 다음승인후후속.

## 2026-10-05: 동일 RGB 상체 조건부 하체 생성 대조 v13

사용자 다음 승인. heel_event_condition_v13 설치. 단순 후보 통합이 아니라 공식 원본 COCO-BUCTD preNet/CoAM 포즈 모델에 어깨5/6·골반11/12 조건을 실제 입력했다. v12 현재선택61쌍 전체, 112중51미선택 제외/case02복구시험X. 두 슬롯에 동일 현재bbox합집합 RGB, blank/own_torso/swapped_torso3조건. 무릎13/14·발목15/16·얼굴·손 조건0; hip은입력앵커라정확도평가타깃X. 이전 individual crop/current0~10조건·weak domain학습과 다르게 동일RGB/조건교환 통제. 이전학습head 미사용, 새학습/optimizer/다운로드/영상/정답/수동박스0.

원본weights 크기MD5/SHA와 vendor commit dc635742f8fd7a44d9639f2d925e03559cbc3c70/trackedSHA/strict tensoronly load검증. 기존RTX5070Laptop torch2.11cu128/float32 TF32off cudnn deterministic. 본실제pairedforward732/personRGB1464, numericalaudit2/personRGB4=>총734forward/1468examples. pairedbatch2·flip원본+반전2call hook계수. 모델 trainingX. code조건새출력전SHA고정 but이미개발자료/notblind/publicpreregX.

own upper자기근접선호 preNet97/122,CoAM105/122; swapped15/10. 조건교환=원출력row반전 두모델61/61 좌표exact, own→swap 무릎발목 평균변화 preNet59.668px/CoAM99.491px. 같은하체6px근접 blank243/244→own50/244(preNet),244→17(CoAM). 조건에따라하체가달라지는통로확인 only/not정확한소유권·인식률·오류율. 현재RTMO무릎발목agreement own3/244·2/244이고 RTMO도오류라GT아님. 각도·ROM·velocity·heel/toes/손21측정/그립·탭·부상경고활성X. 모델변경·승격X,primary(v9/v12)·검토답안·맹검UI불변.

blank 동일슬롯 CoAM61/61, preNet60/61. preNet case03_w0016 joint14에서 input6채널SHA동일한데 decoded좌표차이생김. 사후같은입력2forward+rawjoint14 heatmapaudit: avgmap pairdiff2.980232e-7, argmax[48,32]vs[51,24], 거의동점두peak 선택다름→58.243px Euclidean차이(최대성분55.254px). 감사repeatdecoded 원결과exact. 수치예외이지실제2선수분리X/모든가림원인X. 원cache수정X. summary.condition_response_observed 엄격전체flagFalse(blank1예외포함); condition routing반응과총대조완전일관성 구별.

sameRGBslot366/crossarmRGB122/fullinputswap122/lowerinputexclusion366 SHA검사. 각선택case중앙2arch10 + firstaux3*2=6 그림/heatmapexception1 저장. 개발자 case06중앙CoAM/case05firstauxpreNet 시각확인: 입력조건반응하지만 팔영역에무릎발목/상체가로지르는다리연결혼동남음. visual_notes.md NOTGT/not학습타깃. docs/heel_event_condition_v13.md/visual.md, rawheatmap NPZ/수치receipt보존. ICCV2023BUCTD arxiv2306.07879/공식repo 실제가중치·prompt/flip/decoder활용; 원AP/MOTA/FPS차용X/완전OCHuman재현X.

C/D각499data(새25+기존vendor41포함skip0)+33torch=532관련tests. D완성cache 추가forward0/numericalaudit추가0, analysis/report17그림 bytesexact. source/v12/원모델/답안SHA불변. 실제관절/ID정답0/accuracy null/경고0. 아래재개기록보존.

다음은 argmax1좌표로확정하기전 모델heatmap의복수후보/모호도를보존해 체인/선수소유권을비교하는방향. 이전 joint_shank/bodychain decoder와중복여부먼저검토. 상체응답·좌표분리만정확도로쓰지말것. 별도학습과독립평가기준미확보 한계유지. 사용자다음승인후후속단계.

## 2026-10-05: 기존 주추적 보존형 현재 ROI후보 보완 v12

사용자 다음으로 승인. heel_event_fallback_v12 설치. 기존v9/11 현재모델출력cache만재사용, 새RTMO/RTMW/LK/학습/영상/수동답지0. v9선택있으면58쌍 선정·17/133포즈배열 그대로 우선보존. 보류프레임에만 v11completepair+현재ROIorigin최소1+2현재모델관측/wholebody를후보추가. task/imageSHA/available_s동일·sourcearrayexact증거검증; 검색/impute관절허용X, nativeonly재정렬추가X. 선택indices는원native vs보조배열namespace분리. 사후v11결과를보고설계한통합비교/not새독립시험/정확도검증X.

동일선택61프레임으로2통합대조: (1)sequence_insertion 원래v9 UpperPairCandidates부터재실행: pair61/continued35/guardchain17. baseline선택58프레임의 상체상태·native후보순서·측정/속도의미차이0·기존usable체인소실0. generation문자열만바뀐것은ID오류로세지않음/physicalIDswitch미평가. 이번자료에서회귀관측X지만다른영상보장X. (2)isolatedsupplementary 원래112analysis행exact·58modelpairs exact보존: 주pair58/continued33/chain17 유지+보조pair3 표시로총61. 보조ID는frame별aux_v12 namespace, 원streamID연결X/속도0/continuedFalse/notifications0. 보조본검사통과체인0/그립null. 기존unknown주행을양성으로변경X.

추가pair3: case03_w0017(native1),case04_w0007(native3),case05_w0011(native1); 현재관측6exact native3+ROI3. case03 두상체model불일치,case04 한상체불일치=>하체보류. case05 상체모델대응되나3lowerchain불일치+1관절누락=>보조하체0. 기존보다관측후보늘어난것not인식률↑/정확한2선수복구. 원래잘못된포즈도보존되므로보존원칙이해부학정확성보증X. 양headscene+handheellink0/accuracy null/physicalID0/알림0/기본포즈모델승격X.

case각중앙6+첫보조3 원본/nativeRTMO/표시pair/RTMW그림저장. case04추가그림시각확인상대몸하체혼동남음; nonblindillustration/notGT/not학습타깃. docs/heel_event_fallback_v12.md/report/receipts保存. PoseTrackCVPR2017(arxiv1611.07727),PoseFlowBMVC2018(arxiv1802.00977) 시간대응문제참고only/원ILP/PF-NMS/FPS수치차용X. 실제새영상에서는과거v11 flow/ROI추론비용필요; cache재사용0호출을실시간효율개선으로주장X.

C/D각433data+33torch=466관련tests. primary우선/딥카피/미래frame·availability불일치거부/partial noforce/search·unknownorigin거부/보조ID·속도격리/semanticdiff generation vsnative순서·velocity구별검증. D prepare/analysis/reportbytesexact, 보호원본/맹검답안/점수/model/v11불변. 아래기록보존.

다음핵심은더많은bbox나느슨한filter가아니라 현재구별가능상체가어떤하체를소유하는지 포즈생성단계에서제약하는새비교. 같은bbox/overlap에서RTMW가같은사람·섞인몸을예측하는문제. 이전BUCTD/domain/upper조건실험과중복여부먼저검토. 성과를관측후보수로만증명X. 사용자다음승인후후속진행.

## 2026-10-05: 시간 상체 검색·현재 RGB 재검출 대조 v11

사용자 해봐 승인. heel_event_flow_v11 설치. 기존6clip/5source/112프레임에 memory_native/flow_native/flow_roi3조건336행. 같은현재RTMO cache공유. 초기v9구별쌍검출순서로임시slot생성(x좌우순요구X), 마지막실제관측부터.64s TTL/.35s samplegap reset. current공통shoulder+hip 평균40px/자기상대·차선margin12px대응. 검색slot은physicalID아님. 사람이한명만현재대응되면관측1/쌍·하체관계보류. 처음2쌍없는case02전체초기화못함.

OpenCV PyrLK 실제중간RGB프레임(미래X)로 어깨/골반 검색점전달. win21/maxLevel3/30iter/.01eps/minEig1e-4, FB1.5px/patcherror20/상태경계/.15s중간gap보류. 관절confidence·flow는가시성/소유정답X. 이전박스+유효상체median움직임+.15padding으로current RGBROI RTMO재검출. actual26RTMOroi/6RTMWpersoncrop/1696LK방향calls. 신규image0/정답0/학습0; 이전wholebody와동일crop조건간공유. 검색/이전하체를측정으로복사X, 각도·손뒤꿈치는current모델후보만입력. 코드조건새추론전SHA고정 but이미개발자료/notindependent/publicpreregX.

기존v9 pair58/continued33/guardchain17. memory49/33/16, flow41/23/12, flowROI44/26/12. ROI가flow보다쌍3/연속3↑ but하체이득0, 기존보다전체가용성↓. ROI쌍3frames case03_w0017(native1),case04_w0007(native3),case05_w0011(native1). 원래1명에서추가쌍2지만 실제2선수·소유정답검증X. 모든조건양head scene+handheellink0,physicalID0/accuracy null/알림0/기본승격X. 신규초기화·TTL도바뀌어v9차이를flow효과로단독귀속X.

각case중앙6+firstROI3 비교그림 저장. 개발자 비맹검 case03/05firstROI와case06중앙확인: 상대몸에다리연결/동일다리혼동여전히남음. visual_notes.md NOTGT/not학습타깃. docs/heel_event_flow_v11.md/visual_notes.md. 초기randomnoise이동QA4중2추적이라전부추적기대실패→조건그대로knowncorner이동QA로정상동작/무텍스처·gap실패검증, 절차적QA는BJJ정답X. PoseFlowBMVC2018(arxiv1802.00977) 시간대응문제의식+OpenCV공식LK API참고; PFBuilder/PFNMS/논문FPS·MOTA차용X. BUCTD이전모델실험읽고병목참고 but이번BUCTD재학습X.

C/D각409data+33torch=442관련tests. current관측300exact(native296/roi4), stream318prefix상태·848미래flowstep금지검사. D완료캐시 추가RTMO0/RTMW0/LK0, analysis/report그림 bytes exact, 기존raw/맹검답안/score/modelSHA그대로. transportedmeasurements0/3D관절각X/임상예방X. 아래기록보존.

다음우선 전면flowgating대신 기존v9관측쌍/포즈보존하면서 실제current추가ROI후보만 별도fallback으로제공하는 대조. 이번결과후제안이지사전가설X. baseline후보보다항상나쁘게만들지않되source보존·신체소유근거부족보류. 단순후보증가를accuracy로주장하거나AI답지정답사용X. 사용자다음승인후별도실험.

## 2026-10-05: 회전 입력 상체 쌍 일치 기반 후보 복구 v10

사용자 다음으로 승인. heel_event_rotation_v10 설치. 단일 카메라 기존6클립/5출처 고정112프레임 전체에 RTMO90/180/270도 추가336회, 원본112cache 재사용. 실제원본좌표로 역변환한 이름별 어깨+골반 일치/자기상대margin과 v9쌍선택을 만족하는 서로다른회전2개 이상 지지 요구. 지지쌍 상충시 보류. 같은 모델 상관된 입력이지 독립모델/다중카메라X. 단일회전 선택의 전체 skeleton만 사용; 관절fusion/숨은관절impute/수동박스/강제2명X. RTMW도 선택회전에서 추론 후 복원. 설정/코드SHA 새결과전 로컬고정 but이미개발자료/notindependent/publicpreregX.

기존v9쌍58개 RTMO/RTMW 좌표그대로 exact보존. 추가쌍 1개(case06 원본검출5명/90도선택), 쌍58→59, 상체임시IDcontinued33→35. 원본검출1명에서 추가0; case02 전부복구못함. 소유권검사후체인17→17, 양head지속scene+손뒤꿈치연결0, 실제ID/관절정답0/accuracy null/알림0. 새RTMW2personcrops+기존116재사용, 학습0/새영상0. 주요가림·하체소유권 문제해결X, 최선모델/운영모델 승격X.

초기1frame JSON회전번호dictkey int→str 캐시 비교오류 중단. 초기RTMO3회/RTMW0 보존(inference_initial_failed)하고 JSONroundtrip검사추가 후 새336회 정상완료. 총실제RTMO339회; 실패출력정량결과제외. 평가회전검출 CPU합 84.953s, 앱전체FPS/실시간경고latency측정X. 원래추론불변; 상체generation연속상태는 gap복구후다를수있고 IDswitch정확도개선주장X.

각case중앙6+case06첫추가1 비교그림, case02중앙4회전동시그림. 개발자비맹검/정답X. 추가case06도 하체혼동시각관측남음. 후사후진단 회전별단독쌍선택 [case01 6/4/2/5,case02 0/1/0/0,case03 11/6/11/4,case04 16/18/7/6,case05 4/5/0/0,case06 21/21/22/22]; 튜닝없이기록. 단독쌍선택수는 accuracyX. 기존맹검UI/답안/이벤트점수/모델SHA보호. docs/heel_event_rotation_v10.md 및 diagnosis/analysis/receipt저장.

C/D각383data+33torch=416관련tests 통과. 좌표pixelcenter/boxedge roundtrip, 입력불변, 순서반전, 한회전금지, 모호쌍보류, JSONroundtrip 검증. D완료캐시RTMO0/RTMW0추가, analysis/report/진단그림 bytes exact. 아래기록보존. 다음우선 시간상 먼저관측된 선수상체와 현재 신체조각의 조건부대응/가시관절 관측후보개선. 회전 threshold완화로 성공수치만올리지말것. 사용자다음승인후별도실험.

## 2026-10-05: 배경 인물 분리 쌍 선택·다리 중복 소유권 보류 v9

사용자 다음으로 승인. heel_event_pair_v9 설치. 기존v8 112RTMOcache재사용/새RTMO0. torso구별/normalizedcenter거리/양방향손상대몸근접/scale차이cost,차선margin.25미달unknown. n1/n>8/상체정보부족/손근거부족/duplicate구별불가unknown,detector상위2·큰box2강제X. v8실패·Dan한개발frame관측후설계/이미개발자료/threshold v9결과전고정NOTindependenttest/학습된pair모델X. PoseTrack CVPR2017 arxiv1611.07727 사람관절시간대응문제의식참고only/ILP·원논문수치재현X.

기존43pairframes→새58, 기존exact2중36유지/7보류, n>2중22추가(단일Tonon1+Dan21). 기존RTMW72personcrops재사용/추가44crops실제CPU추론. 기존86crop보존/새학습·manualboxes·영상0. 상체임시IDcontinued17→33frames,Dan0→19. n1복원X/실제pair정확도미검증. case02새선택0이라모든환경개선X.

같은새선택/포즈출력에서selectiononly vsownershipguard 대조. RTMOownhip와상대hipmargin8px+동일hip/knee/ankle중복반경max4px/.05torso면충돌모두withhold,재배정/숨은관절imputeX. selectionchain22→guarded17:hip소유모호3/중복관절2(1frame). 보류로consistency지켰다는뜻not실제오배정5고침/poseaccuracy개선. guardedstate unusable시각도None/velocity누락보간X. finehandheel+지속scene link양head여전히0/physicalID0/ownerGT0/운영경고0/3D관절각X.

case01/case06중앙원본/전체RTMO/선택RTMW그림저장. Dan예시관람자제외전경pair선택시각확인oneframeonly/nonblindillustrationNOTGT. 다리좌표혼동남음;green=guardpassnotverified. 기존맹검review그림/답안/점수변경X. docs/heel_event_pair_v9.md/모델cache/analysis/receipt저장.

C/D각365data+33torch=398관련tests. background detector 높은 점수에도상호작용pair선택/ambiguousabstain/orderinvariance/sharedjoint양쪽보류/hipownerambiguity unit검증. D완료cache추가RTMW0/analysisreportexact/sourceimages·이전모델답안SHA그대로. 아래기록보존. 다음실질과제 n1프레임검출복구·접촉환경하체관측후보개선. pair/continuedcount를정답으로학습X/인식률보장X. 사용자다음승인후후속단계 진행.

## 2026-10-05: 자동 손·뒤꿈치·상체 ID와 사건 후보 연결 v8

사용자 해봐 승인. heel_event_body_v8 설치. v4 원본6clip/112창 마지막관측프레임을 RTMO17 자동검출·upperduplicate 후 exactly2후보시에만 자동박스로RTMW133. actual112RTMOcalls/43frames*2=86personcropRTMWcalls,manualboxes0/훈련0. n!=2면추론/연결보류 nottop2force. CPU. 기존모델SHA/vendorcommit확인; RTMO BGR/RTMW RGB,actualRTMW288x384graph확인. RTMW arxiv2407.08634및공식MMPoseWholeBody mapping heel19/22 hands91..132참고,발표성능차용X/3D복원X. 첫maskposevenv ort없음/일반sandbox vendorGit권한실패 후 기존topdownvenv+권한승인으로정상완료;새설치X.

기존UpperPairCandidates 어깨/골반임시generation ID재사용; track신원/관절소유/좌우 검증X. 새RTMO↔RTMW upperalignment&crosspersonmargin,hip/knee/ankle namedchain agreement,heel/toes/hand confidence 및투영선분조건으로2D손뒤꿈치근접proxy/영상평면무릎내각·shankfootaxis각/연속derivative구현. scoreconfidence NOT visibilityproof;2Dnear NOT contact/grip. conditionalprojected proxies NOT anatomical flexion/dorsiflexion/torque/injury/ROM.

실제상체임시IDcontinued17/112,투영chain11 samples/velocity1,손heelstaticproxy1frame(Cobrinha)이고v7지속scene 후보와같이통과한link양head0frames. 높은scene점수구간에서신뢰할관계연결성공X. 기존wristankleproxy9frames vsnew1는조건/모델다른측정 notFPR↓. 주요원인 personcount/uppertemporal/crossmodel lowerdisagreement. gate결과전고정후완화튜닝X. unknown 음성변환/보간/실제ID강제배정X. 접촉정답0/관절정확도null/물리ID0/경고0/학습0. 이전v4review/v7scores/v6models그대로.

6case각중앙고정frame raw/RTMO/RTMW 나란히1920x426설명그림저장. case01/04시각확인 다리연결혼동있음. M0/M1은localcrop순서not선수A/B. 그림notblindGT/선별좋은frame벤치마크X;기존전문가review화면에추가X. docs/heel_event_body_v8.md에서실패원인/원래운동학목적/논문근거/한계정리.

C/D각353data+33torch=386관련tests. namedmapping/orderreversal/missingunknown/2Dgeometry/derivativegate 검사. D완료cacheRTMO0/RTMW0추가,analysis/reportexact. 원본imageSHA·모델·이전답안/점수SHA보존. 아래기록보존. 다음실질개선우선은다인중실제대결pair구분 및접촉환경하체소유권/crossmodel mismatch. 단순confidence/거리완화로성공수치만증가시키지않음. 현재전문가자료없이개발계속가능,최종정확도/부상예방검증은별도. 사용자다음승인후후속 진행.

## 2026-10-05: 전문가 답안 없이 후보 시간 안정화 개발 v7

사용자 개발계속 요청. heel_event_temporal_v7 causal scorepostprocessor 별도설치. 영상·추가학습·AI답지생성0. 기존v4 6clip/5source/112창 두head 원점수재사용. rawthreshold.5/causalEMA tau.32/confirmhysteresis on.5 off.35 on/offdwell.64 maxgap.65 설정결과전고정·최적튜닝X. missing/gap 상태초기화; score가가림을인식한다는의미X. 원본1.28RGBwindow scorecenter를displaytime으로쓰지않고 conservativewindowendavailable 시각만사용. 원본입력timestamp/sha확인 224checks(112x2),모델wall latency미측정/실제streaming검증X/경고0.

6클립합 coarse rawcandidate5/EMA2/confirm1, rawstatetoggles9/EMA3/confirm1; global candidates6/EMA3/confirm2,toggles10/4/3. 후보분절↓ NOTfalsepositive↓/정확도↑/그립·힐훅확정X. 짧은실제사건삭제·merge위험. scenelevel noathleteID/nojointassociation. on_confirm첫high부터약.64추가소프트웨어확인지연,backdate출력X. left/rightcensoring/missing/gap/endarchive 분리. 실제HeelHookonset지연·부상사전예방능력미검증.

절차적점수fixtures6types(단발·지속·thresholdjitter·briefhigh·missing·gap) notBJJ/notGT. 단발/briefhigh 억제라는비용함께기록. 모든prefix JSONstate복원969conditions exact,미래시점입력의존없음 unit검증. snapshotwrongstream/config/futureverifiedepisode거부. MS-TCN CVPR2019 arxiv1903.01945 oversegmentation/smoothing문제의식참고only,네트워크·손실·논문수치재현X/새학습알고리즘주장X.

C/D각332data+33torch=365관련tests. D후처리·reportexact replay. 기존v4review/점수/pendingeval·v5자료·v6 27모델SHA그대로. actualexpertanswers0/independentmetricsnull/추가encoder0/optimizer0/운영알림0/tap학습없음. docs/heel_event_temporal_v7.md 및 candidate_streams/fig/receipt 저장. 아래기록보존.

다음개발은후보구간을선수ID·손뒤꿈치접촉/무릎발목관찰가능성과연결하는별도검증. 지금구간합치기를인식률개선으로포장X. 전문가기준없이도개발계속가능하나최종그립오탐미탐·onset평가는독립reference필요. 사용자다음승인후후속단계 진행.

## 2026-10-05: 논문 연결 반전 증강·일관성 학습 대조 v6

사용자 계속논문연관·확실한연구요청. heel_event_consistency_v6 controlled개발실험설치. Laine/Aila ICLR2017 arxiv1610.02242 Π-model pairedprediction MSE원리참고only; 우리frozenRGB weakobservedgrip/반전쌍/.5선형15stepwarmup변형, dropout/temporalensemble/EMAteacher/unlabeledtraining/원논문수치재현X. MeanTeacher arxiv1703.01780 다른방식임구별.

v5진단 후v6모델전 localprotocol·코드·자료·조건 SHA고정, protocol_seal firsthead없음기록 NOTpublicpreregistration. 기존304창중AIweakpositive36+negative54=90만, unknown214/probe/competition optimizer제외; targetmask원구간에서재계산exact. 반복kneebar/heel Battle같은세션group,Strong별도=>지도학습2groups/3원본,새출처X/이미development사용NOTindependenttest. 한group제외2+allsource1, originalonly/flipaugmentation/flipconsistency3arm, seed721/722/7233=>27models 동일22884params·60updates/initfingerprint동일. 반전원본2view라동일계산량주장X. 원래고정기준두heldfold모두gap20%↓/원본weakBCE증가<=.02/weak양음성separation>=.02. 결과후튜닝X.

held Battle mean3seed original gap.05644/BCE.62317→aug .04716/.60659→cons .04672/.61020. Strong .03090/.51932→aug .03322/.46654→cons .03322/.46628. augmentation weaklabelBCE낮지만방향gap조건상충,consistency추가이득작음. aug/cons 둘다고정기준미통과=>보편안정성개선가설미지지/최고성능승격X. BCE=AI추정일치 noteventaccuracy/seedSD notvideoCI/clinical없음. 반전평균추론BCE 별도기록,rule효과와training효과구별.

반전90*7+원본재현7=실제637encoderexamples/identitymax0/encodertraining0. 본27models1620weakAdamupdates. Windows progressrenameWinError5 한번발생:15번째job step60checkpoint/tmp검증·step45과pending백업후promote,추가update0. 첫900+재개720=1620/설정불변. C/D allsource seed721cons step45재개15씩weights+original/mirror scores exact=>phase총1650검증포함. 완료Dcache추가encoder0/train추가optimizer0/reportexact. C/D각308data+33torch=341관련tests. 보호기존모델/v4rawreview·점수/pendingevalSHA그대로,사람답안0/운영경고0/tap 미학습/추적·과신전·부상사전예방효과미검증. modelpromotionX.

docs/heel_event_consistency_protocol_v6.md 및 results_v6.md,fold/seed/arm별모델·점수·figure·receipts 설치. belowhistory보존. 다음우선순위는전문가v4최소사건JSON확보와별도출처정답기준에대한오탐/미탐평가. 이결과만보고일관성계수반복튜닝해최고방법으로포장X. 현재약한labelsemantic/손뒤꿈치접촉·가림은미해결,관절추적성과별도평가필요. 사용자다음승인후후속실험 진행.

## 2026-10-05: 힐 그립 방향·화질 안정성 진단 v5

사용자 그 다음 승인. heel_event_stability_v5 설치. 전문가결과아직미제공이므로 정확도꾸며내거나 QA답을 GT로 쓰지 않음. 기존 raw reference6사례에서 새점수전 균등4창씩총24창/5출처group 고정. 겹치는창/Tonon2사례 독립표본X/새출처X. 반전·밝기.75·JPEG35 각72창*7views+원본재현7=실제511 frozenencoderexamples, 원본featuremaxdiff0 및두head원점수1e-6내재현. encodertraining0/headoptimizer0/alert0. Hendrycks ICLR2019 arxiv1903.12261 commoncorruption평가원칙 only/notfullImageNet-C. Lakshminarayanan NeurIPS2017 arxiv1612.01474 불확실성아이디어 only, 두sharedencoderhead는calibrateddeepensembleX.

평균abs점수변화 coarseuniform 반전.07244/밝기.02242/JPEG.02336 vs global.08795/.02578/.02623. 미보정.5cross coarse4/0/0 of24 vs global6/1/2. coarse 반전max.21667/global.35341. 이표본에서방향민감도중요/후보화질민감도작음 NOT eventaccuracy개선. groupbalanced진단 별도저장; correctness/CI/independenttest/추적/임상/시간경계/탭검증X.

새 mirror_pair_candidate.json 원본·반전평균추론후보(24선택창only) 분리. 방향쌍대칭은수식특성 NOT맞는정답증거/전체영상성능. v4고정두모델점수/검토화면/평가계약미변경,후보운영승격X/임계튜닝X. investigation_queue6항목은case당최우선내부조사,자동정답/위험점수/학습허가아님. blind전문가payload 예측공개X. 전문가결과metricsnull유지.

C/D각296data+27torch=323관련tests. D완료cache추가encoder0/headupdate0/score/reportexact. 이전publicrawreviewbundle·두모델·privatepredictions·pendingeval SHA 보존. docs/heel_event_stability_v5.md/figure/receipts 설치, 아래기록보존. 다음은전문가JSON제공시먼저검증; 학습방향은좌우반전증강·일관성학습을기존동일용량/steps와대조하되학습용/평가용변형분리 및원본반전평균후보도대조. 독립라벨없이최고모델확정X. 사용자다음승인후별도단계진행.

## 2026-10-05: 좌표 없는 오프라인 힐 그립·탭 최소 사건 검토

사용자 다음 승인. heel_event_reference_v4 별도 설치. 현재 coarseuniform6와 이전 global window-reset all-source checkpoint를 전문가 답안 전 SHA 고정. 원본5출처/6사례 약41.96초, 시합3사례와 혼동·가림 사례. 같은 Tonon 시합2사례 동일출처group, 이미development사용출처라 NOT independenttest. Tonon466~478초 스크리닝 후 심판진입 종료맥락 제외466~469초로 단축; 전문가/새모델답 전 approved_ranges에 기록. 권리/배경사람/엄격two-only 인증X. 원본native PTS/framecount 확인, 검토MP4 시각오차<=.002초. 입력원본PNG/112창; frozen R3D actual791examples(112*7+7repeat), encodertraining0/headupdates0. Dcache추가examples0, 두후보예측exact. 점수 private_predictions, reviewerpayload scores/titles없음. threshold.5/maxclipscore 답전 고정 미보정 개발rule NOT 운영경고.

최종 review_v2/index.html standalone local HTML, 서버불필요. 서로다른 전문가 각6클립 grip/tap 선택, positiveheel/leg evidence2checks; optionalinterval/taptimes/notes, 좌표/프레임별coverage요구X. reviewer1/2 순서다름/blankinitial/localStorage/reload/export/stale-tab refusal. 자기보고 자격/독립선언; 브라우저저장 인증X/보안ID분리X. AI예측노출·동일이름·미완료는 reference막음. unknown/disagreement 음성변환X. 합의해도 provisionalclipreference NOT independentlyverifiedGT/temporalGT. 탭모델untrained, 그립≠부상, 예방/실시간/임상주장X. 실제전문가답0/metricsnull/운영경고0.

C/D각282data+27torch=309관련tests. offlineQA6videosdecode/desktopmobile/reviewerreload/export/incompleteblocking/staletab/외부HTTP0 통과. QA답안 qa_fixture=True와 QA접두사, 일반검증거부 확인. 실제annotation폴더 생성/가짜전문가답안입력X. 기존답안·모델보호SHA유지. docs/heel_event_reference_v4.md와 deployment_receipt 보관, 아래기록보존.

다음은서로다른전문가2명이 review_v2 검토후 내보낸JSON파일경로 제공. validate provenance/QA거부/자기보고blind확인→일치가능 grip positive+negative 모두있을때만 고정두후보 descriptive개발 confusion/F1/recall 비교. 현재독립정확도null이며 새모델학습/최고성능주장X. 같은자료사후threshold선택을독립성능으로포장X. 사용자의검토나다음승인후 진행.

## 2026-10-05: 공간 영역 크기·학습형 중요도와 효율 대조

사용자 “다음” 승인. youtube_event_spatial_v3 설치. 기존5유튜브/304창/약한양성36/음성54/unknown214·출처분리유지, 새라벨/좌표답지/영상0. prior labels unchanged notexpertGT,자료가이미development사용됐으므로held-source진단NOTindependenttest. 권리미확정시합74창은추론only/학습제외.

전체화면+영역pool0.5:0.5결합/windowreset. 기존coarse320x240 6views 재사용, fine160x120 overlap40px 20views 추가. frozenR3D tutorial6100+competition1500=실제7600 encoderexamples(각repeat20포함),repeat오차0/encodertraining0. feature벽시계120.4+29.2초는취득·학습제외notrealtime시스템지연. coarseattention/fineuniform/fineattention 같은60steps 각3fold=540weakupdates; 원결과후효과분리를위해coarseuniform3fold대조군추가180, post-initial 추가명시/튜닝X. 원총12models720steps. C step45resume15+Dfresh15=>phase총750검증포함. uniform22884/attention31101params; coarse/fineattention동일params,uniform과attention동일용량주장X. ICML2018 Ilse etal gatedMIL집계식참고,우리R3D/온도.25/context/약한영상라벨변형이며논문전체재현X.

제외Battle AIweakBCE 기존global.837→coarseuniform.628/coarseatt.667/fineuniform.673/fineatt.675. 제외Strong .676→.517/.522/.558/.554. coarseuniform약한양성/음성mean Battle.334/.201,Strong.250/.126. 방향개선은개발추정라벨일치only,실제eventaccuracy/FPR/recall없음. coarseuniform은기존특징재사용/같은22884params라현재효율후보,최고검출기확정X/운영승격X. allsourcefineattention entropy2.9947(max2.9957),coarse1.7910(max1.7918)거의uniform/설정기준distinct0/304. 손·뒤꿈치위치인식성공X. raw+weightspreview에semanticbbox없음,우선순위평탄함표시. 세예시는developer nonblind 고정시각not평가GT.

기존시합74창coarseuniform최대Polaris.532/Tononfinish.302/guard.445, 이전global.725/.375/.444. fineatt.506/.166/.114. 점수상승감소NOT탐지성공/실패,독립그립탭GT없음. 안내0/tapnull/임상위험라벨0. 1.28offlinefuturewindow 실시간사전예방주장X. 선수ID/무릎발목trackingaccuracy개선을이번head실험으로주장X.

C/D각267data+27torch=294관련tests. D새source/labels/geometry입력계약exact,기존pixel/PTS SHA검증·fine완료cache추가encoder0,main/control재개추가optimizer0,transfer/reportexact. C/D step45 fineatt 재개15씩weights/scores/attention exact. 보호26기존답안·모델SHA보존. docs/youtube_event_spatial_v3.md,phase코드/모델/그림/receipt 저장. 아래과거기록보존.

다음은현재효율후보coarseuniform고정하고명확한그립/혼동다른발관절기/unknown을독립최소사건기준으로평가. 사용자매프레임좌표답지요구X. 손발전용검출/접촉관계전용학습은위치/관계자료필요별도후보;평탄한attention을localization이라포장X. 사용자다음승인후진행.

## 2026-10-05: 유튜브 출처 다양화·동일 용량 사건 학습 비교

사용자 “다음으로 해봐” 승인. youtube_event_diversity_v2 설치. 새 CC Attribution 신호 영상 NltrDyH8PLQ(heel setup144s), ezlxJG2AA4E(kneebar74s), RLfzQWYDT78(practice66s) 실제 확보. 게시자 BattleBeetle/DanTheWolfman 제목/URL/license/SHA 보관, 권리 관계 독립 인증X/우회X/외부재배포X. 기존2영상합쳐5원본/4출처그룹. Battle두영상 같은선수/배경/세션그룹으로연결, 반복을독립경기로세지않음. 배경관람자로exactly-two-person recognition benchmark아님.

모델점수전 raw4s+heel dense0.5s 시각확인,304창/약한양성36/음성54/unknown214. exact lock semantics 불확실AI추정 notexpertGT, tap/entry/release미학습. Dan 발가림 unknown/probe, kneebar제목만으로음성라벨X. 이전약한구간유지. 큰FFmpeg select식 OOM실패 C inputs_raw보존, 새native arithmetic-run압축/48term분할추출기로정확한원본번호/PTS유지. 정상inputs만설치.

frozen R3D18 실제2135encoderexamples(304x7+repeat7), repeat오차0, encodertraining0. globalRGB512/hidden32/22884params 동일3arm Sequence/WindowReset/ResetCrossSource,seed721/60step고정. group별평균loss,contrast계수.02/cosmargin.2 결과전고정. 한출처제외2진단+allsource1학습,1domain의crosscontrast0모델2개는Resetalias로중복최적화생략. 실제7모델x60=420weakAdamsteps. C step45resume15+Dfresh15=>phase총450(검증포함). 기존v1모델3개보호,새head별도저장/운영승격X.

제외Battle 약한labelBCE Sequence.967786 vs Reset.836728,Reset양성mean.234719/음성.250080. 제외Strong BCE1.183141 vs.675671,Reset양성.187106/음성.194837. BCE낮아져도양음성분리안됨=>generalization개선결론X. allsource fit .005335/.010097/.010659는AI약한학습lossnotaccuracy. CrossSource와Reset거의같음,대조학습이득미입증. 기존시합개발74창: Polaris최대old.25→Reset/Cross.72,Tononfinishold.25→.38/.36. 점수상승NOT탐지성공,독립eventGT없어FPR/recall계산X. safe_notification보류/안내0/tapnull/부상실시간예방효과주장X.

CoLA arxiv2103.16392, DCC CVPR2022 authorpdf(tianyu-yang.com/resources/dcc.pdf) 원문확인: 영상조각/영상간비교·라벨잡음아이디어참고only,전체논문/메모리뱅크/마이닝재현X/논문성능차용X. 우리구간AI라벨은video-level supervision과다름.

C/D각262data+15torch=277관련tests. Dfresh전체nativeframes/labels/groups receipts exact,완료encoder추가0/학습추가0,transfer/report exact,step45 재개weights/scoresexact. 보호19기존답안·가중치SHA보존. docs/youtube_event_diversity_v2.md 및 phase 그림/JSON/체크포인트/영수증보관. 사용자좌표답지요구X. 아래과거기록보존.

다음우선순위는무작정더학습아닌 실제손-뒤꿈치공간특징과다른관절기마무리혼동구분,독립최소사건구간검토확보. 학습출처2그룹만으로최고방법선정X. 단일카메라offline초심유지,선수ID/무릎발목인식률개선을이번head실험으로주장X. 사용자다음승인후진행.

## 2026-10-05: 실제 유튜브 교육 영상으로 그립 후보 약한 학습 실행

사용자 “이어서 해봐 근데 그냥 유튜브 영상을 써” 승인. youtube_event_weak_v1 별도 설치. OB5Z-2nZnzg(Strong For Life Method), 7v9tVMKWzz4(Cobrinha) 공개 CC Attribution reuse 신호와 제목/게시자/URL/SHA 보관. 저작권 관계 독립 인증 아님, 로그인/쿠키/우회 없음, 원본/모델 외부 배포 없음. 첫 영상 메타데이터40s vs 실제PTS82.149s/검은후반부 제외, 선택구간23.5s전 raw시각확인. 배경다른pair존재로 exactly-two-person 평가자료 아님. 세로영상비율패딩 보존.

실제 64창, 같은원본2회시연42창(one train group)+Cobrinha22창 unlabeled probe. 모델점수전고정 AI추정 양성9/음성21, 나머지34 unknown. heel detail 불명확해 다른footgrip일수있음. 전문가GT아님. weak0.35설정, unknown을negative승격X, tap/entry/release손실마스크/출력보류. frozen R3D18 실제455encoderexamples(448+repeat7), repeat error0, CNN optimizer0. RGB512 GRU22884params / RGBdense1024 GRU39268 / shuffledcontrol22884 각각60Adamsteps=원180(정상120/대조60). real YouTube weak head 학습 시작됨; 기존 strict expert GT gate는그대로. 선수/관절추적 인식률개선 학습아님.

약한학습손실 global0.239389→0.005312, dense0.246197→0.006588, shuffled0.240010→0.138574. 손실NOT독립정확도, 같은원본자세/배경/시간외우기가능. dense우월증거X/params다름. Cobrinha점수최대0.126/0.173은GT없어negative정확도아님. 기존시합개발74창 transfer: Tononfinish최대0.25/0.35, guard0.31/0.48, Polaris0.25/0.26. 독립eventGT없음/기존development자료, low score환경전이한계의심, recall/FPR계산X. calibratedfalse=>안내0, 탭모델없음, 임상부상/실시간예방효과주장X.

원학습180 + C step30재개90 + D새step30재개90=실제총360약한optimizer업데이트(검증포함), 최종각모델60단계 지문/점수exact. 캐시재개추가optimizer0/encoder0. C/D 각250data+10torch=260관련tests. Dfresh raw RGB/actualPTS clock 입력receipt exact. inherited schedule-age필드 inputs_native에서actualsourceage로정정, 원inputs보존. copied hashes/16기존답안·가중치보존. docs/youtube_event_weak_v1.md, data/derived/two_athlete/youtube_event_weak_v1 증빙/모델/비교그림. weakhead 별도보관, production 승격X. 아래과거기록보존.

다음은같은클립더학습/입력인프라추가만아닌 다른게시자·선수·각도의명확한heelgrip/혼동footlocks 자료확보와 source별분리. 자동약한라벨가능하나독립논문성능측정GT대체불가. 좌표답지다시요구X, 최소사건구간expert검토는정확도결론시필요. tap은별도실제탭관측자료/촘촘한시간분기필요. 사용자다음승인후진행.

## 2026-10-05: 공통 사건 GRU·미확정 마스크·학습/평가 준비 상태 검증

사용자 “해봐” 승인. `heel_hook_event_learning_v1` 설치. 같은74창 RGB512/pose137/RGBpose649/RGBdense1024/RGB7views3584에같은hidden32 GRU+4독립sigmoid채널. adapter용량달라총params10884/22884/27268/39268/121188, 동일params모델이라고주장금지. 실제5arm×74=370창untrained forward검사,3clip별hiddenreset. 랜덤확률사용자저장표시X, 안내0. prefixcausalGRU테스트는RGB1.28offlinewindow 실시간경고증명아님.

관측pose44/74는일부계산가능notaccuracy,localgeneration변경mask보류. event_targets296모두unknown,미검토를negative로승격X. 기존setupvisible2.12초잠정합의그대로보존,grip/tap GT변환X. 모든class정답0,rightsunverified,developmentsplitunassigned => 실제BJJ optimizer0/성능null. unknown-only손실거부,학습미완/미검증prob높아도안내보류,split연결group/기존developmenttest승격거부. current0.32s중앙target시간격의짧은tap누락별도검출,실제tap에는더촘촘한분기필요.

PyTorch기반별도합성smoke C48optimizer+Dfresh48=총96,각24uninterrupted vs12stop+12resume model지문exact. loss0.697252→0.040955는절차검증only NOT 주짓수학습/정확도. syntheticcheckpoint명확히notdeployable. eventtIoU/Hungarian일대일매칭/오경보수numeric커널tests,실제독립GT평가없음. mAP/관측시간마스크/잘린boundary추가구현필요.

C/D각242기존·자료tests+6torchmodeltests=248통과. Dfresh동일timeline/5arm/target/mask/receipt exact,untrainedforwardreceipt exact,completedsmoke재개optimizer0,freshsmoke결과exact.16기존답안/가중치SHA보존. docs/heel_hook_event_learning_v1.md, phase data_roles/event_annotation_template 및증빙저장. 좌표답지없음·새semanticlabels없음·논문성능완료주장X.

MS-TCN/ActionFormer공식primary시간구간연구참고only,논문재현X. ViCoS는positionlabels CC BY-NC-SA문맥보조candidate(현재그립탭GT아님),BJJ-VQA정지화면VQA57viewer/카드초기규모상이시간GT아님,MMA-82는combat아닌microaction제외. 새dataset다운로드/자동GT변환0.

다음은허가확인사건학습자료와독립event기준확보. 매프레임좌표나매영상사용자답지요구X; 소수구간사건start/end·명시적양성/음성/unknown expert확인필요. 입력확대만계속해개선됐다고보고하지말것. 구체적그립/탭domaintraining아직시작X. 아래과거기록보존.

## 2026-10-05: 포즈 없는 RGB 6영역 실제 실행과 영역 보존 비교

사용자 “다음으로” 승인. `heel_hook_rgb_tiles_v1` 설치. 이전2경기3개development구간74창 그대로(새heldout아님). 별도RGB-only inputs_ready에332개샘플JPEG/원본시각/스케줄만복사,pose/ID/정답파일없음. 관절영역메타데이터변경이RGB스케줄에영향없음테스트. 전체화면+320×240겹침6타일로640×360기하화면전체보존,각112입력선형2배pixel배정. 카메라가여러대라는뜻아님.

OpenCVFarneback공식함수로RGBmotionpriority만계산(160×90/15transition,median2Dflow빼기heuristic). 힐훅/탭/선수/foreground탐지아님. 74창모두priority선택2영역이지만선택영역만화면50%를덮으므로기본은7뷰모두유지. weak/flat/cutproxy는allfallback규칙+tests. 실제대표Tonon상위영역은상체치우쳐발을자름, 움직임우선순위단독탐지로배포금지. Polaris전체타일은포즈없이foot주변영상포함하나소유권/heelgripGT아님.

실제R3D18분류기제거features444예제+동일입력반복6=GPU450,전체화면74features는동일백본/원본/스케줄SHA검증후이전cache재사용. repeatmax0. tileextractionwall10.626초/GPU합7.372초(광류준비·전역baseline·사전검사제외,전체실시간eventlatency아님). 74×6전부finite/nonzero,포즈불가로drop0. dense/motionpooled512,globalconcat1024,unpooled7×512 저장. pooling은학습된attention아님. 계산비용증가하여기존보다빠르다/정확하다주장금지.

C/D217tests, DfreshRGB스케줄/광류/receipt전체exact, cache재실행새NN0,analysis/previewexact,16priorheadsweightsSHA보존. gridv1footer겹침은all_tiles_polaris_v2.png로새로수정·원본보존,사용자6영역그림은v2만. docs/heel_hook_rgb_tiles_v1.md와visualnotes,phase receipts/logs보존. SlowFastICCV2019는문헌참고만재현/학습X. 학습0/그립탭확정0/경고0/임상효과미평가. 권한미확인localdevelopmentonly.

다음은입력만계속늘리지말고event의미학습을우선. 이용허가확인자료/경기별split/독립event평가 필요. 소량event수준검증은논문용이며매영상사용자좌표답지전제금지. pseudo/공식경기결과를frameGT로승격금지. 포즈전용/RGB전용/다중영역을같은temporalhead로공정비교할것. 아래과거기록보존.

## 2026-10-05: 2경기 3구간 공간 RGB 입력 비교 및 중복 추론 재사용

사용자 “다음으로 해봐” 승인. `heel_hook_regions_v1` 신규phase 설치. 기존Tonon마무리전10.12초·공방10초·Polaris6.94초(독립경기2개, 기존development자료, 새heldout아님). 심판없는후보구간711nativeRGB, 기존pose캐시재사용/newpose0. 원본25/29.97fps를pastRGB12.5fps 목표에맞춤,1.28초/0.32hop74창. Polaris최대샘플age약0.033초. 단일카메라각경기이며multi-view아님.

공식중앙/전체화면/선수영역/손발목문맥4뷰. 관측손목팔꿈치+상대발목무릎 근접8/16프레임및localgeneration불변때만crop, 불확실시fullfallback. 손발목영역Tonon24/28·공방1/28·Polaris2/18(총27/74), 나머지47전체화면유지. crop선형확대중앙값각3.06/3.22/3.12배는pixel배정이며정확도아님. 네뷰각74/74유효. 심판제외로가림/ID/관절소유권해결된것아님.

명목뷰296중정확히동일입력94개재사용(31.8%예제생략,동비율latency개선주장X). 실제특징202+반복4=GPU206예제, 반복오차0. extractionwall7.217초/GPU합3.846초(전처리모델셋업포함,다운로드사전검사제외,실시간eventlatency아님). 학습0/그립탭확정0/임상경고0. cache중단재개및D재실행새NN0.

실제spatial_inputs.png확인: Tonon손다리픽셀증가하나Polariscrop은몸통상체포함·발목명확하지않음, 관절연결오류영향가능. 좌표crop을heelhook탐지로배포하지말것. `visual_notes.md`는developer입력점검이지GT/전문가정답아님. 공방접촉crop도positive/negative확정X. crop은고정windowoffline context이므로causalwarningX.

FineParserCVPR2024 primaryarXiv확인: targetforegroundregion중심설계참고만,논문모델/학습/손실/데이터재현아님. 기존R3D18분류기제거실행. 원본권한미확인localdevelopmentonly·도메인training0. C/D196tests, D711nativefreshrebuildreceipt전체동일,analysis/actualpreview exact,16priorheadsweightsSHA보존. docs/heel_hook_regions_v1.md·visualnotes, phase receipts및로그보존.

다음승인후RGB기반선수/손발다중영역제안으로pose잘못붙을때도분석되는입력비교, region신뢰도/보류설계. 실제grip/tap분류에는허가자료및독립event평가필요. 답지매번요구금지·geometry를GT로승격금지·학습성능완료주장금지. 아래과거기록보존.

## 2026-10-05: RGB 특징 추출 실제 실행 및 포즈 결측 대응 입력 설치

사용자 “해봐” 승인으로 frozen R3D-18 Kinetics400 공식 모델 특징 추출. 새 이벤트 헤드는 미학습. `heel_hook_rgb_features_v1`: 기존 토넌–아오키 [458,474) 16초 개발영상의 47창 × 중앙크롭/전체화면/순서섞기 = 141예제 + 동일입력반복3, 실제 GPU144예제. model SHA b3b3357ead25631ec9c57362ff2128a92d0427e01e2cd184951a44380c3f2e9d. 분류기 제거,512Davgpool. 실제 native샘플링12.5fps, 공식15fps평가재현 아님. 학습0/semantic event0/notification0. 타경기 독립평가 아직 없음.

RGB3조건 각각47/47유효. 포즈 사용가능28/47, 캐시없는15창·임시ID세대변경4창은명시적으로masked하여다른선수시퀀스로연결안함. 포즈불가19창에서도RGB유지. 이 수치는입력coverage이며힐훅/탭recall/정확도아님. 가시포즈소유권/선수physicalID 미검증. RGB중앙512/전체512/두뷰1024/포즈137/융합입력1161 저장; 단순입력결합은학습된융합모델아님.

동일입력반복 최대오차0, 순서섞기 cosine평균0.057080은특징진단만. 중앙크롭밖하체예측관절0/5520(중복창반복예측,GT아님)으로본영상에서전체화면이더낫다고주장금지. 실제112입력preview확인: 전체화면은손발작아짐, 후속고해상도상호작용영역비교필요. 심판포함마무리는challenge/development이며primarytwo-athlete로재분류X. 포즈없음!=안전, motion!=tap, referee!=tap, grip!=injury.

추출wall5.256초/GPU배치합2.938초, 다운로드/사전검사제외, 이벤트시스템실시간지연증명X. C/D177tests통과, D캐시재실행 새NN0, 분석배열/요약/실제입력preview C/D일치. 이전답안과가중치모두SHA보존. docs/heel_hook_rgb_features_v1.md 결과보고, phasefolder에inference/analysis/preview/deploymentreceipt 및로그. 중간중단후같은plan으로캐시재개가능.

다음 승인 후: 다른 경기/공방 RGB 비교 + 선수/손뒤꿈치 고해상도 입력. 실제 이벤트학습에는이용허가/독립분할/이벤트자료필요. 사용자의매번답지입력을전제하지말것. 가짜GT/학습/정확도수치생성금지. 기존research_v2 유지. 아래과거기록보존.

## 2026-10-05: 사용자 요청으로 이벤트 중심 논문·구현 방향 재설계

사용자는 매번 구간판단/답지입력을 먼저 하는 방식을 원하지 않음. 기본을 영상입력→자동후보/이벤트→상황안내로 변경. 기존 검토링크 완료를 더 요구하지 말 것. 이전 모든human답안/UI/결과 보존. 최종논문성능은 소규모독립전문가이벤트평가가 필요하며 의사라벨을GT로승격금지.

권장제목: 단일카메라 주짓수 경기영상에서 RGB–포즈 융합을 이용한 힐훅 수행단계 및 시각적 탭 동작의 시간적 탐지. 진입시도·그립관찰·visualtap 개별head, 해제/중단맥락보조. 반드시entry→grip→tap순서강요X, refereeentry!=tap, handankleproximity!=heelgrip, grip!=injury, posemissing!=negative. 전신track은지원입력, RGB분기필수, 임상부상예측·실시간경고 완료주장금지. docs/heel_hook_event_research_v2.md에 연구질문/가설/모델후보/공정비교/지표/초록계획안/결론작성조건/참고문헌정리.

기존Tonon마무리context[458,474)16초 nativeRGB400장 준비,43pose캐시재사용·253프레임pastpose참조·147pose없는프레임도RGB보존,32native/8hop 47창. 심판포함마무리는별도challenge/development이며primarytwo-athlete로재분류X. 시작부터다리제어보일수있어실제entryonset미확인. `heel_hook_event_rebuild_v2` protocol,RGB/pose/windowindex,4자동기하가설,semantic확정event0/notification0. 모델헤드미학습/이용권미확인/독립평가없음. motion!=tap, officialfinish결과로frameGT만들지않음. 새NN/encoder/학습0.

eventcandidatecore12tests 추가, C/D161통과. Dproducer로400native+43pose+47window 재생성receipt전체C/D동일. 모든priorold/newstorehead와가중치hash보존. 코드와sourcehash스냅샷 보존. RGB인코더 R3D18 기준+작은VideoMAE후보, ActionFormer/SkeleTR는공식자료참고만재현아님.

다음 승인 후: RGB특징추출기실제구현→RGB전용/pose전용/융합 공통head 비교. 학습권한/독립split/이벤트학습자료 필요. 이번연구계획을 완성논문/탭탐지완료라고말하지않음. 아래과거기록보존.

## 2026-10-05: 경기 상체 연결점 게이트 비교와 새 원본 구간 준비

`heel_setup_pair_expansion_v1` 실제 RTMO CPU120회, 학습0, 같은캐시의 기존코양어깨필수 vs 가시어깨골반체인 비교. 토넌마무리 geometry23/43→41/43; 잠정양성9표본0→7(지속근접후보3, NOT recall). 토넌가드1/42→10/42; Polaris0/35→18/35. 가드후보인원불명29/42·Polaris16/35, 무릎/발목 소유권 의심 남음. 계산coverage != 정확도/안전성. 실시간/경고지연/임상미검증.

공식FloGrappling Musumeci–Pinheiro 132초,8.4MB intake: 마무리심판으로 two-athlete평가제외,추론0. 공식Polaris Jones–Shields509초12.6MB intake: [223.06,230)6.94초 두선수후보, 이벤트GT미작성. 기존Tonon–Aoki[110,120)10초 가드후보GT미작성. 새store `heel_setup_tonon_guard_intervals_v1`/`heel_setup_polaris_pair_intervals_v1` 각각별도blank, 이전제출답안유지. 원본샘플만검토UI,새구간AI표시노출금지. 기존마무리모델비교영상은 이미검토한구간only·samplehold영상이지native25fps추론아님.

C/D149tests, D fresh120samplecache replayexact/새모델0. protected모델과기존모든headSHA유지. docs/heel_setup_pair_expansion_v1.md 및 신규phase folder report/summary/frozenplan/receipt. 원본권한미확인 로컬개발only, 개발군/선수/재게시중복 때문에 독립test로 주장금지. RTMO/SkeleTR primary공식초록참고; SkeleTR학습·재현아님.

다음: 새원본이벤트검토 후 평가가능양성/음성확보. 상체연결availability 개선을 하체소유권정확도로 주장금지. 다음승인전 추가phase넘어가지않음. 아래과거기록보존.

## 2026-10-05: 실제 경기 구간 검토자 둘 제출, 잠정 합의 결과 동결

사용자 둘다 끝 이후 실제 head 확인: slot1 f3ba23156f7f5568d9051ed279b9356acdaff4b0008f4b85c7c23e3a1dacf192, slot2 86145c238ea11ace3446a4d921e201a598bc28826e9c59675d208426d58cc55d. 둘다 submitted/전문가/두선수단일카메라확인/AI미노출no, 서로다른이름 선언. 실제 전문가 독립성은 검증되지 않음. UI 답지수정/자동대체 없음.

둘다0–8초 판단불가,8–10.12초 heel_hook_setup_visible B토넌→A아오키 왼쪽,leg+heel evidence 선언. 라벨/역할시간일치100%는 모델정확도not. 판단가능2.12초20.95%, 확인된 비힐훅0초,불일치0. source466–468.12. 앞판단불가→8초는 실제 onset 확인불가,clip끝잘림→offset/tap 확인불가. 조기경고지연/부상예측 산출불가. 확정GT/heldouttest로승격금지. 기존 설명영상28/56 기하진단을 경기정확도로사용하지 않음.

`heel_setup_tonon_review_results_v1/{summary,report,receipt,private_review_snapshots,tests_C,tests_D,fresh_D_check,deployment_receipt}` 보존. private snapshots 전문가이름 포함 로컬only. 새result/tests14/deploy 구현, C/D137skip0, freshDsummary+report동일, oldweights+모든기존head+현재humanhead불변. 새NN/학습0. 다음승인후 판단가능 비힐훅 구간과 추가선수/경기그룹 확보, 비교계획고정→실제모델비교. 2.12초양성만으로 성능·논문우월성 결론 금지. 서버8791 유지/재검토강요없음. 아래 과거기록보존.

## 2026-10-05: 연결 복구 및 사용자 요청으로 실제 경기 검토 자료 준비

사용자: 기존 Brian Glick 클립에는 힐훅이 안 걸리므로 시합 영상 요청. 기존 클립을 양성 평가에서 제외하되 원본/답안/revisions 보존. 피드백을 자동 구간 GT로 만들지 않는다.

공식 ONE Garry Tonon vs Shinya Aoki(2017) 개발 원본 aX0xVlO-MjU 재사용. 새 primary `heel_setup_tonon_match_packet_v3` source[458,468.12)10.12초, A아오키검은긴팔/파란반바지 B토넌노란반팔, 두선수raw화면 확인. 끝을 심판 진입 전에 잘랐으므로 탭/종료를 포함하지 않는다. 모든native 인물수/컷 전문가 확정아님. `heel_setup_tonon_match_context_v1`[458,474)16초는 탭/심판맥락 참고only. `heel_setup_kade_match_packet_v1`[257.2,271.2)14초는 실제 heelhook 피니시 경기이나 심판 있어 two-athlete 평가 제외. 리플레이 독립 표본으로 계산금지.

새 저장소 `data/annotations/heel_setup_tonon_match_intervals_v1`, 별도8791 시작/actualserver_state 확인. 이전8770/8790 답안·token 불변. 앱선수규칙packet별표시,25fps프레임이동 확인. C/D123tests,합성QA별도store/실제label0. source권한미확인 로컬개발검토only/독립test아님/새다운로드·NN·학습0. 공식경기결과는 frame별 GT/부상증거 아님. 상세docs/heel_setup_match_v1.md.

연결오류원인: 이전서버deadPID/lock잔존. launcher deadPID+동일store+lock 확인후만복구,active/unverifiable 거부. hidden breakaway Windows가능시 적용;venv프로세스 PID와 실제서버 PID 다른 경우 새state변경+sessionstore확인으로처리. 재부팅자동시작 아님. 최신launcher C/D 동일, recoverytests6추가; 이전실행기audit connection_recovery_v1 백업. 기존installreceipt의launcherhash는패치전스냅샷이므로현재hash는matchaudit 참조.

다음: 사용자가 경기클립 직접 확인 후 독립 전문가 구간 검토. 고정 개발 분석28/56밖에되지않은 이전 결과를 경기 성능으로 적용하지 않는다. 아직 setup정확도/부상예방/실시간경고검증없음. 아래 과거 기록 보존.

## 2026-10-05: 저장 영상 Heel Hook 설정 구간 과제로 전환

사용자 승인으로 저장 단일 카메라 영상 우선. 실시간/부상 진단/과신전 예측을 완료한 것으로 보고하지 않는다. 관절기 설정=부상 발생이라는 가정 금지. 기존 좌표 결과 RTMO15/19 vs cross-model12/19, 공통점에서도 미개선 유지. 새 독립 성능 근거 없음.

새 packet `data/derived/two_athlete/heel_setup_continuous_packet_v1`: Brian Glick 개발 영상 raw PTS [70,84), 실제13.972291초,56표본. 원래[70,94)는 확대 편집을 발견해 제외; C의 parent artifact만 보존. 2초 raw contact sheet 사전 검토는 전 프레임 컷 인증이 아니다. 이용허가 미확인으로 로컬 개발 추론/검토 한정, 학습0/재배포 금지.

`heel_setup_geometry_v1`: RTMO-L CPU56회, 중복 억제 후2후보52/56, 관계 계산28/56, 상체기준점 부족24, 인물수보류4. 세 기하후보 true27/27/21, unknown112/224. 개수는 정확도가 아니며 관계 기준의 추가 효과 없음. local IDs/좌우/관절소유권 미검증, heel grip 관측없음, setup classifier 미학습. 같은 완료 작업 재추론 불필요.

새 `tools/two_athlete/heel_setup_interval_server_v1.py`와`heel_setup_interval_app`: raw video의 start/end만 전문가 독립 검토. 도구41 unit tests + desktop/mobile browser QA. 실제 `data/annotations/heel_setup_intervals_v1`은 초기0개; QA 검토를 복사하지 않는다. 8790 서버 link는 server_state.json 참고. 같은 PC 전용. 기존8770 서버/제출답안/모델 보존. 서버 재시작은 live PID/lock 확인 후 launcher, 임의 중복 실행 금지.

다음 승인 후 새 구간 검토 상태와 실패 원인을 확인한다. RGB 손/발 영역+전신 관계 모델 후보를 준비하되 임시 합의를 독립GT로 승격하지 않는다. 다른 선수/영상 그룹과 이용근거 확보가 학습 및 시험의 조건. ActionFormer는 과제 정의 참고만, 학습/재현 미실행. 초반부터설정보이는 onset은 censored; 실시간경고지연으로보고불가. 상세 `docs/heel_setup_video_v1.md`, 배포 audit 참고. 아래 과거 기록은 보존된다.


## 최신 2026-10-04: 실제 검토본 두 개 제출 후 고정 개발 비교 산출

- 사용자 검토했어/했어 답변 후 실제 저장본 확인: slot1 f19836f9baec006e8a1eba7d6b90287165d137dde6c5d0ecfa73860a19c5124e, slot2 1e528c1af0497de1778c34905e479a87718a62cf2600614b9764841d43ebb63f. 각30/30 submittedtrue/visible28 occluded2, 서로다른이름/전문가confirmed/사전예측노출no로저장. 실제 독립전문가여부는선언외검증없음; 제3자조정확정GT아님. 모델이사람답지채우거나좌표수정X.
- 원본3장/기존고정출력으로 잠정합의 lower19/24, owneranchor3/3. shared가림2점(Aleftknee new002/new010), coordinate차이3점: new002 Bleftknee8.3853px/new010 Aleftankle10.5268px/Arightankle8.4924px. 고정8px기준넘은점제외, 점수위해threshold/labels수정X.
- primaryowner-kind sidefree10px hit/missing/meanmatched: BUCTD10/19 52.63%,0,53.4310px; RTMO15/19 78.95%,0,18.3559px; PMPose14/19 73.68%,0,22.4932px; cross 및 temporal각12/19 63.16%,missing5,14matchedmean5.2007px. 합의조건두개이번3장동일, 시간추가개선관측X. 소유권rival근접후보RTMO1/나머지0은검증IDerror율not/후보수차이보정없음.
- **같은매칭14점비교** RTMO14/14 mean4.8424px vs temporal12/14 mean5.2007px. 큰오차점을보류한14점평균을RTMO19점평균과비교해개선이라말하지않기. retainednew010 Bleftankle RTMO8.0506→ours12.3557, new018 Bleftknee2.8574→ours10.6831. 현재잠정표본에서우리방법우월성지지X/RTMO기준유지·운영승격X.
- small_expert_review_result_v1/report/test11 구현. Hungarianprimary통계를2후보 exhaustive좌표매칭으로독립산술대조통과. JSON전체점별모델오차/합의불일치/가림/검토revision+로컬스냅샷/한글report 동결. 파서dict문법오타1회수정, 해당실패산출/NN/학습0. 첫D재현dict비교가JSONint→str키정규화로중단/수치차이없음, canonical직렬화비교로수정후재시도검증. 이전공식모델·old3annotationheads·새humanheads·기존packet불변확인.
- Dderived/two_athlete/small_expert_review_results_v1/{evaluation,comparison,report,receipt,review_snapshots,tests_C,tests_D,deployment_receipt}. Dtools/two_athlete 새result/test/deploy 스크립트. C/D각76관련test skip0, Dfreshsummary(created_at제외)·한글report C와동일. 원본전문가이름포함snapshot은로컬연구보관only/public배포X. 이번새모델추론·학습·운영모델교체·논문PPT0.
- 3장같은짧은개발영상/원래중복제거적응에쓴source라독립test·일반화·통계유의성·injurywarning증명not. 임상warningnull/실시간성·각도ROM검증없음. 기존영상권한/사전학습중복미검증상태 유지.
- 다음승인후: RTMO정확점이PMPose치환으로악화되는원인과정확점보류를분리한ablation부터설계. 이번답지로기준조절하면개발적응이라고기록하고다른두사람/다른시점자료로재평가. 평가점확정없이무작정weak학습반복하거나점수좋은답지만선택하지않기. 검토UI8770은계속유지/원본검토재수정필수요구없음.


## 최신 2026-10-04: 원본 3장 전문가 검토 UI와 잠정 위치 평가 준비

- 사용자 다음으로 승인에 따라 원본만 보는 소량 검토 화면/평가를 구현. 새 영상/학습/모델 교체/전문가 실제답지/논문PPT 0. 기존 자동 합의를 사람 정답으로 사용하지 않음.
- small_expert_review_v1/core/prepare/evaluate/launch/install/test35 + small_expert_review_app/{server,index,app,style,lucide}. RTMO/BUCTD/PMPose/cross/temporal 다섯 조건은 기존 dedup 보고서를 동결한 개발 비교; 새 NN 호출0. 원본3 expert키 new002/010/018, source -j_IZ7OVQGM, 640x360, 패킷 cb597c0ac6aaa30118f8434efc7fd02b747117bc13a63ffd5606b765a78f89c7. 로컬개발 추론/검토만, 영상 학습·재배포 미허가 상태 유지.
- 검토자당 30점(3frame*2athlete*코+무릎2+발목2). A첫왼쪽보라상의/B첫오른쪽검정상의, 동일인물 유지/해부학적좌우. raw-only화면, AI좌표자동채움X. 불확실/가림/화면밖은 xy=null. explicit소유권일괄불확실/자동다음선택/확대이동/드래그/undo-redo/autosave/localdraft복구/export/충돌보호. 각검토자token/API역할과revision분리, loopback만.
- 둘다 제출/서로다른이름/전문가직접확인/AI사전노출no일때만 평가. 실제독립성은UI만으로보증X. 8px동의한보임점평균은잠정합의not확정GT. 두코합의참조있는frame만소유권평가. 모든조건에같은RTMO입력row코→humanA/B Hungarian max35/margin12대응; 실패면누락분모유지. owner-kind안rectangular2후보Hungarian,10px적중비율+매칭오차+누락+coverage+보조상대근접오류후보. BUCTD named좌우null, unknown영역추가점FP로단정X, clinical警告/AP/IDSW/논문우월성없음.
- C합성새35+기존30=65 skip0; Playwright1440x1000/390x844 원본nonblank/넘침X/역할분리/zoomdragundo/가림null/autosave복구/제출수정해제/video H264640x360 3.378378s/pageerror0 확인. C output/small_expert_review_qa_v1은합성QA만, 실제Dannotation으로복사X. QA서버종료완료; PowerShellStop-Process런타임오류 후경로검증WindowsAPI로이번QA만종료.
- Dderived/small_expert_review_packet_v1 동결raw/privatepred/context, Dannotations/small_expert_review_v1 새별도store 실제빈1/2. 이전 expert_raw24점빈파일/annotationheads/modelweights 불변. 세 raw이미지당hash·packet·pred·context startup검증, revisionshash검증. Dderived/small_expert_review_audit_v1 설치/검증영수증·C/Dtest·QA스크린샷·current_evaluation 보관. 실제검토전metricsnull/submittedfalse/0reviewed 확인.
- Ddocs/small_expert_review_v1.md 검토순서/제한/실행명령. 서버는8770부터빈port; Dannotations/.../server_state.json urls1/2확인. launcher는창없는detached subprocess로그리다이렉트, 기존서비스종료X. 새thread/goal/automation없음. 이전RESUME본문·라이선스 보존.
- 다음: 두 전문가 소량 원본 검토→불일치/누락/소유권 후보오류까지비교. AI예측사전노출있으면독립평가제외. 3장같은개발구간으로일반화·부상경고입증안됨; 이후권한확보다른두사람영상/더깊은가림평가. 사용자가다음승인할때진행.


## 최신 2026-10-04: 새 유튜브·상체 중복 제거·다모델 시간적 대조 완료

- 사용자 다음 우선순위 승인 및 새 영상은 유튜브 검색 사용 답변에 따라, 같은18 AI약한 답지 반복 학습을 멈추고 새 출처+실제 연속 프레임 비교를 구현했다. 새 optimizer0/전문가정답0/운영모델교체0/논문PPT0. 새로운 goal·thread·automation 없음. 이번 단계 완료 후 다음 승인 대기.
- 첫 후보 qWsxhvpHZ5Q Brian Glick K Guard 영상은 고정 원본6장에서 세 사람이 보여 자세 추론 전에 제외. 이후 유튜브 공개 검색으로 Brian Glick -j_IZ7OVQGM, The Small Change That Will Transform Your Heel Hook, 306초 확보. 공개 로그인·쿠키·DRM 우회 없음. 480p avc1/60MB 제한, 실제21,744,992bytes/source SHA0DCBEEB7729386359C2950C5F3D9DE934601C0C788E9A18DA480555C7ED8F3B9. 새 영상 학습·재배포 권한 미확인/로컬 개발 추론만. 채널·파트너·사전학습 중복 미검증, 독립test라 하지 않기. C output/new_source_intake_v1(제외),v2(사용) 보존; 사용 영상·메타·타임스탬프는 D 새 실험 intake에 복사/SHA 동일.
- 원본6분율 먼저 확인, 25% 겹침 anchor1831부터1911까지81native(76.367958~79.704625s), stride4의21장을 전체854x480→640x360 축소. 세 raw_screen 이미지에서21장 모두 두 명/심판 없음/같은 구도 확인. native 최대 평균RGB변화2.4674/255는 컷 부재 GT 아님. 기존 two_only_refine 2clip42장 포함 총63; 이전4장 current pair 없어보류. 기존 RTMO/PMPose38쌍+RAFT40쌍 SHA검증 재사용.
- cross_model_temporal_v1/core/experiment/test18 구현. 고정 BUCTD upper_robust+paired independent80 전체 RGB·반전 재추론, RTMO-L/PMPose-S 무마스크/RAFT-Small 비교. 머리·어깨 최소2점 Hungarian 양쪽 row/column margin.75/.15 대응→동일 COCO joint12px 이내 current PMPose 좌표 채택(평균·정답화X). 과거 cross candidates→현재 RAFT FB1.5px/residual12px 확인, 미래0/flow-onlyfill0/cut·source·shot·역시간·gap>.25s reset. 로컬행 not verified persistent ID. 임계값 BJJ 보정·의학 threshold 아님. 전역facehand negative 금지 유지.
- 엄격 두 후보 조건에서 새21장 중11장은 실제2명을 RTMO3후보로 중복검출. 개발 new_002의 거의 동일 머리어깨를 본 뒤 별도 upper_duplicate_v1/core/fork/test12 구현. 공통upper2 이상 mean<=4/max<=6px만 높은score후보 유지/원래행순서 복원, 남은 수를강제로2명X. 이 개발 적응을 미사용test로 둔갑시키지 않기. 엄격 baseline폴더불변, 별도 cross_model_temporal_dedup_v1 비교/동일 박스·raw·expert선택 유지/변경없는 pose와flow재사용.
- 새21장 strict→dedup 두후보가용10→21, uppermatch7→18, cross후보프레임7→18/점35→100, temporal후보프레임3→16/점16→87. BUCTD/RTMO/PMPose 각점80→168. 기존42장 양조건동일: paired38,uppermatch37,cross100/37frames,temporal69/32frames,BUCTD304 RTMO304 PMPose252. 후보coverage not 인식률·precision·recall/독립accuracy·IDSW·각도ROM·injurywarning null. 운영 승격 안함.
- 비교9장 전부확인(6기존+3새), dedup기존6 JPEG SHA동일/새3도확인. 얼굴무릎·손발목·배경 일부 보류하지만 정상점도빠짐/가려진관절 owner·좌우/신체연결 오류가능성 남음. 안정적인동일오류도cross+flow통과가능, 우월성·임상안전개선 입증X. 모두21frames 비교동영상 comparison_all_new.mp4 생성·21frame해독·1280x828/nonblank 확인; SHA C7059A3626302BB197B8A4A98F2AE49441AC86EA4A2DE2C8278668A43E346451. 로컬검토 only, 공공재배포허가X.
- 원본 expert3 keys new002/010/018은 모델 출력 전에 고정. expert_raw PNG3+reviewer1/2 blankJSON(각24labels x/y=null,submittedfalse)+raw_context. AI답지채우기X/전문가정답GT0. 원본으로A/B 정의, 가림·좌우·소유권모호하면판별불가. 기존 UI연동 아직미구현/대량답지 요구하지않기. 새3장은 작은개발검증이지논문일반화증명not.
- C/D 각74관련tests skip0(새30포함). 첫 tracking환경scipy없음으로test0, maskpose환경사용; 초기dictflow API 단위오류 수정 후모두통과. 파서--stage report누락(0NN)·보고서str→Path(0NN) 한줄수정 SHA역검증 및 기존output불변영수증별도. 첫Dsuite 기존test_raft_flow_prior 미설치로67pass+1importerror; 원C회귀test 복사 후C/D74pass 영수증기록. 실패를pass로포장X. 기존전체325suite를다시검증했다고말하지않기.
- C/D각 모든126frame report JSON/JPEG exact재생,21frame dedup exact/old예측불변/protected4불변/blankexpert검증. 각 freshRTMO3/PMPosebackbone6/BUCTD5쌍10/RAFTbidirectional3 exact. 전체59쌍 모델 재추론 감사 아님, 고정subset감사. 본RTMO21/PMPose42/RAFT20/BUCTD118 calls, C/D감사각22 추가/본optimizer0. 실시간 전체FPS/지연 측정0. 추가 파일목록은 설치영수증 참조, 모델source와 vendor SHA 확인, 필요한 실행 세션 전부완료.
- D tools/two_athlete 새code/감사/검증 및회귀test, docs/cross_model_temporal_v1.md/configs/source2·rawreview, derived cross_model_temporal_v1/{intake,frames21,raw_context,expert_raw,4stages,report9,수정receipt2}, cross_model_temporal_dedup_v1/{4stage,duplicate_summary,report9,comparison}, cross_model_temporal_audit_v1/{C,D,tests_C,D,verification}. strict summarySHA5F165C43BBF0E0075A1F4295D0A82EB89C0E228010CBE467703589DF2AAA90E0, dedup19C5C1971EDCF911038B52F40DC7D0021734254DD6F7C4D560CA934601C26FE0, verificationD3040044EC42B74CD8E7DA46C90793901A8A610838C98CAF28FA42C9B13ADE51. 문서에 SimpleBaselinesECCV2018/RAFT2020/RTMOCVPR2024/ProbPoseCVPR2025/BBoxMaskPose 공식저장소+v2사전논문 기록, 전체방법 재현 아님. 이전 RESUME본문·ViCoS/Commons 출처·라이선스 그대로 유지. 이전 upperprompt D전체재생 미완료는 이번 재시도하지 않고 기록 보존.
- 다음 우선순위: 중복 규칙을 고정한 뒤 다른 두 사람 영상과 소량의 독립 전문가 정답으로 coverage와 오류를 함께 평가. 자동 합의를 학습 정답으로 사용하거나 부상 전 경고를 활성화하지 않기. 깊은 겹침의 정확한 하체 소유권·추적 소실 후 복구는 미해결; 다음 승인 후 이어가기.

## 최신 2026-10-04: 조건 안정성 기반 약한 지도 신뢰도 대조 완료

- 사용자 해봐 승인에 따라 supervision_trust_v1/core/experiment/audit/verify/test24 구현, SSCPCM CVPR2023·Soft Teacher ICCV2021 공식논문 초록/방법 참고. 전체논문·EMA·두독립teacher·pseudo좌표교정 재현 아님. 하나의 frozen upper_robust teacher clean/noisy/stress 기존3조건으로 reliability 계산. 기존18frame/36origflip/75AI약한표시150노출, 새video·expert·negative0/temporal학습0. 잘못된상체연결을실제로교정했다고하지않기.
- 4arms control/uniform_release/selective_release/selective_label 동일28034independentdecoder 초기+동일80step60old/20new+seed10031AdamW1e-4clip1. frozenRGBencoder/BN/base. mapvariance exp(-populationvar/.05^2) anchortrust, localradius6hm peak3view spread exp(-meansquaredspread/3^2), pointweightfloor.25. 原points/targets/mask不변/unknownnegativeX/전역facehandnegativeX. uniform input별평균trust로selective와가중치질량맞춘대조. labelweighted는knownpositive·ownership상대가중치만 변경/weightmass정규화, 하드dropX/overlapmin。
- main320updates완료. rawweakMSE old14/new4 control.0562514890/.0587311760, uniform.0562514991/.0587309492, selective_release.0562503333/.0587316207, selective_label.0562410909/.0588149503. control대비label -.018485%/+ .142640% 최근악화, ownershiphinge양군악화. selective_release -.002055%/+.000757% 미소혼합. fitnot독립accuracy/유의성·우월성주장X. retainedanchorold99.1658%/new99.5928%, pointweights .429105~1/mean.934433. 조건에안정적이라고정확한관절not; 안정적인오탐걸러내기실패한이번설정의한계/모든uncertainty방법실패라고과장X。
- 8장6panel전부시각확인: 002/011/020얼굴무릎·손목발목지속,023/032owner미해결,041얼굴손·먼배경knee지속;demo300허리몸통label점이동not소유권정답,1379거의동일. unfiltered같은candidate_decoder, 원본RGB포함. upperID실수교정false/의학각도ROM·IDSW·부상경고null/운영모델교체0/논문PPT0。
- C/D각325relatedtests skip0. control80weights·AdamW·legacyhistory·maps 이전independent80exact. 각각108freshRGB로36trust3views전체exact, 4arms20→40각20/감사80update weight·AdamW·historyexact, initial+4arms×8cases×2flip80assembledRGBexact; report260cached/mapJSONJPGexact. fullRGBprepare72+C188+D188=448, decoderupdatesmain320+C80+D80=480, cachedreport260×3=780. freshRGBcache라벨누설0/새targets변경0/protected4·official SHA不변. verifywrapper괄호typo1번실행전수정/해당실패NN0update0. 기존upperprompt D재현미완료는이번재시도하지않고보존/신규D감사통과와혼동금지/필요세션전부끝。
- Dtools/two_athlete 새code5개, derived supervision_trust_v1/{trust36+progress,4arms,state20/40/80,preregistration,summary,report_maps,compare8,candidates8}; supervision_trust_audit_v1/{evidence,models,audit,tests_C,tests_D,d_verified}; docs/supervision_trust_v1.md/configs/supervision_trust_verify_v1.json,visual_v1.json/최종설치영수증. summarySHA0B03F3BE395D8982FD561E526203A60911C5CCF76244231CF947D02683E0BF19, maps9EE2834DF6B28EF005AE66C89DD400BDCB0D602B5333750CDD262E7F9F8AB93E, C/DauditD7D9619ED3116185591576006BCDFF5C780F6491ED39D3EE9B1B8E1B6758361A/DF8C4AC523229AB87AFF380BFFACF7865269E6DB4E7C6974695F44E71ADAA749. 기존ViCoS비상업CCBYNCSA/CommonsAhbealladaptedCCBYSA출처유지/교육YouTube학습추가0/이전RESUME본문不변。
- 다음승인방향: 같은teacher18AIlabel의소폭조건변형반복만진행하지말것. 다른pose/part모델과검증가능한연속프레임근거로실제오탐/소유권대조; 자동다모델합의도GT아님. 재사용8dev블라인드로둔갑금지/소량source-athlete분리독립전문가평가필요, 대량사용자답지요구피함. 운영승격근거없음/사용자에게이번단계완료보고후다음승인대기。

## 최신 2026-10-04: 두 선수 정렬 특징 공동 판별기 학습 대조 완료

- 사용자 해봐 승인에 따라 paired_decoder_v1/core/experiment/audit/verify/test26 구현. MIPNet ICCV2021 및 Associative Embedding NeurIPS2017의 겹침 인물·grouping 관점 참고; 논문 모델 재현 아님. 기존18 AI약한 프레임/36조건/8기사용 개발 장면 고정, 새 영상·전문가 정답0. 단일 카메라 두 선수 Knee/Ankle 초점 유지, 논문/PPT0.
- 동일 초기 가중치/명목28034파라미터/AdamW1e-4/seed10031/동일60+20순서 각80 본160updates. upper_robust fusion_robust80 full RGB encoder·BN·base 고정; 마지막 decoder만 cached-feature 학습. independent own48+masked duplicateown48+coverage1 vs paired own48+alignedpeer48+coverage1. 중복control은 실효표현력까지 동일하다는 뜻 아님. 공통crop 정확반전/다른crop affine 전역좌표 bilinear/바깥0, coverage는 가시성not. 실제관절2D접촉 강제배타적 할당X. 신규peer채널초기0/이전ownadapter복사, initialarm exact/legacy max5.96e-8<사전1e-6.
- weak partial MSE old/new 초기 .05778572/.05953258, independent .05625149/.05873118, paired .05638566/.05876751. paired/control +.2385%/+.0619% 악화. ownhinge old개선/new악화, 선수 인식률not. peer를own으로 대체한 mapRMS independent0/paired.00286318로 상대특징 사용은 확인하나 정확한소유권·우월성미입증. 모든80addedblockgrad nonzero. 더학습해서AI답지fit좋아졌다고실영상성과라하지않기.
- 비교8그림 전부시각검토: old002/011얼굴무릎·손목발목,020상체/배경추가,023/032소유권미해결,041얼굴손·새먼배경knee, demo300허리몸통/혼합owner,1379상체오류남음. 운영승격0/기존모델·주석불변/independentaccuracy·IDSW·좌우·각도ROM·risknull. Commons demo adaptedCCBYSA Ahbeall출처유지/ViCoS학습 CC BY-NC-SA 비상업범위.
- C/D각301selectedtests skip0, new26포함. 처음D2skip는 C상대vendor/runtime경로 때문; 실제공식경로를dependenttestimport전해결하고skip0재검증/영수증보존/원test코드변경0. 양경로 각각 freshRGBfeatures52 exact, 20→40decoder/AdamW/history exact40임시updates, 8cases×2flip×3models48assembledRGB exact, report228cachedcalls/JSON/JPG/mapsSHA재현 exact. 준비52+C100+D100=완료fullRGB252; 본160+C40+D40=240decoderupdates. 별도prepare104초기headchecks/report228×3=684, 실시간FPS측정0.
- 이전 upper_prompt D감사 미완료를2회재시도(default+torch4 wrapper)했으나 allobservedthreads Suspended 확인/명령신원확인 ownPID종료. completedreceipt없음/추가NN정확수unknown/optimizer0/완료검증counts에제외. 기존manifest모든artifactSHA intact확인. 이전configs/영수증의미완료기록보존; 신규D감사통과와혼동금지. 모든필요session종료.
- D tools/two_athlete 새code5개; derived paired_decoder_v1/cache52/initial/independent,paired state20,40,80/summary/report_maps/비교8 및 paired_decoder_audit_v1/{audit.json,d_verified/audit.json,tests_C.json,tests_D.json}; docs/paired_decoder_v1.md/configs/paired_decoder_verify_v1.json,paired_decoder_visual_v1.json/최종설치영수증. summarySHA385460F4D277C02267DC30E2C9902BF251F60EA242EAD497929D3B002E720A10, mapsSHA4B40BC100AC43FCDCBBA39631B83CB196DE5A93BAFC080483C1AACF950617BED, C/DauditSHA3D94C17B24C5E51368ACECBD5B4D80FF49B70DEAAB6963DD95B9295E56C98FC9/82B4D04F77526769320BCA78DFFFF1E99B94011E6887EAAC1F2612A6B10E57F1. olderRESUMEtail불변/official·protected4불변。
- 연구판단: 마지막층peer특징추가만으로현겹침오류해결못함. 잘못된앞단condition·unknown teacheranchor의오탐유지·지도품질이병목일가능성(원인증명아님). 다음승인후 후보: owner조건부negative 및 temporal visible support 대조/자동합의도weak임을유지/작은 source-athlete분리블라인드독립평가. 전역face/hand영역negative금지(다른선수leg가같은픽셀에있을수있음). 사용자대량답지불필요하게요구하지않기. 이번결과보고후다음승인대기。

## 최신 2026-10-04: 상체 조건 구성 대조와 원인 분리, D 전체 재생 미완료

- 사용자 이어서 승인에 따라 새 upper_prompt_diagnostic_v1.py/audit/test19. BUCTD 조건 자세의 인물 안내 역할 본문과 Associative Embedding 공식 초록 참고; AE 모델/embedding 학습 재현 아님. 이번은 추론 ablation+고정 평균 개발, optimizer0/newvideo0/expert0. 기존 모델과 운영 파이프라인 불변. singlecamera 두 선수 Knee/Ankle 운동학 proxy 초점 유지.
- 기존 학습36조건 모두 같은 RGB/crop 중심/scale. common_start 및 fusion_robust 두 모델의 첫 입력 행 교환→출력 행 교환 exact; common crop36의 zero prompt 두 map 행 exact identical. 따라서 상체 swap ranking 추가는 기존 weak ownership hinge와 중복. 조건 민감도가 정확한 소유권 증명은 아님.
- full upper0~10 vs head_shoulders0~6 vs zero3채널 vs average map0.5+0.5 사전 고정. 가중치 변경/조건 제한 재학습 없음, subset 분포 변화 가능. 최소 core2/owner 실제36+8cases 모두 지원; core52tensor(훈련36+개발8xflip2) 신선 재구성/동일RGB·crop/하체prompt누설0/기존좌표불변/diagnostic_only. 실제 조건채널 변경 train34/36,dev16/16. 나머지2 no-op/not새오류사례. zero는 정체성 없는 대조/not운영2선수검출. 평균은 두forward 필요/latency 미측정/추가보류필터0.
- weak fit only 최근 robust full old.05778572/new.05953258; core.06481764/.06901897(+12.17/+15.93%); zero.07751144/.07999008; average.05725472/.06277341(-.92/+5.44%). core signed contrast .22742→.10833 / .21170→.11309; 평균 ownership hinge .01330→.01796/.02737→.02950 악화. 같은18 AI약한 프레임/반전·점 노출/not 독립GT/인식률 아님. 원full개발후보 두모델 exact 이전결과재현, CPU loss집계와 이전 GPU reduction 약1e-9 차이는 명시.
- 두모델x8개발16그림 전부 시각확인. core/average old002/011/020 얼굴·상체·배경오탐,023/032 작은차이·상체/손 소유권 혼동,041 얼굴/손 오류; demo300허리/몸통,1379팔/상체 오류 남음. 운영 승격0/기존모델우위·정확도/전역IDSW/해부학좌우/관절각ROM·부상전경고 미검증. Commons adapted demo media는 기존 Ahbeall CC BY-SA4.0 attribution 유지; 교육/YouTube 새 학습0.
- C/D 각각303tests skip0. C52 core fresh reconstruction exact + 전체314forward 재생으로 maps/JSON/JPG exact. 성공한 본314+C감사314=완료검증628 inference; optimizer0. 중단3pass의 정확한 추가 forward수 unknown/628에 제외. 첫 audit필수stage누락0NN, mkdir누락0NN 수정. 첫 C감사 Wait/Suspended 정체로 확인된 own PID종료/manifest intact; 동일기준 승인재실행 exit0. faulthandler120s 출력은 hash검사 stack/not실패timeout. Dpipe와PTY감사는 모두 Wait/Suspended 정체로 own PID종료/재현영수증 없음. **D 전체 재생 미완료**: Dtests/설치SHA일치를 D추론재현통과로 적지 않기. 모든 필요한 세션 종료/기존originals보존.
- D tools/two_athlete upper_prompt_diagnostic_v1/audit/test; derived upper_prompt_diagnostic_v1/inputs52/evidence_maps.pt/summary/비교16/후보16, upper_prompt_diagnostic_audit_v1/C감사만, installreceipt; docs/upper_prompt_diagnostic_v1.md/configs/upper_prompt_diagnostic_verify_v1.json. summarySHA0CDC0EAD32D7135AF8FCF00EAC17EBE0E640515DD0C8227571730E0A47666441, C auditSHA9FF72E26EC428BA98C8525FAFD37AF1A56F33240A9FE9E0B0C624D478D654171, mapsSHACEBCF72601685EB665EAA9B7B9E261B7127413617D7313909925232BB440D52C. 초기설치94파일319576567bytes/중단후SHA전부동일. 최종 문서+verify+RESUME설치영수증 참조. 이전RESUMEtail 불변.
- 연구 판단: 단순 팔 조건 삭제/무조건 평균은 현 가중치에서 채택 근거 없음. 다음 승인 후보는 두 조건부 특징을 함께 보는 공동decoder 대조이며 아직 구현·우월성 확인 아님. 현재 독립행함수와 보류필터만 반복하지 않기/2D 실제관절접촉 강제배타적 좌표할당 금지. 약한 지도품질과 소량 독립 전문가평가 필요/사용자대량답지 피함. 먼저 D재생 실행정체는 별도 해결·검증 범위 유지. 논문/PPT0/이번 결과 보고 뒤 다음 승인 대기.

## 최신 2026-10-04: 상체 조건 초기 융합층의 실제 RGB 오류 내성 학습

- 사용자 다음 단계 승인에 따라 BUCTD 3.2.1/B.5 조건 jitter/miss 발상을 적용. 새 upper_robust_v1/core/audit/preview/test17. 전체 논문 재현, CoAM, inversion/swap, 잘못 검출된 선수 교정은 아님. 단일 카메라 두 선수 Knee/Ankle 초점 유지. 기존18 AI약한 가시 지도/36조건/같은 선수 pool, 새 영상 학습 및 전문가 정답0, independent GT 아님.
- 공통 시작은 heatmap_focus_v1/mse/state_080.pt. 전체 공식 preNet 조립+이전 마지막 module/head 복원. RGB preNet/HRNet 전체/공식 final conv/모든 BN 고정. cond_preNet[0] Conv444 + residual adapter13922 =14366만 학습. 캐시 특징이 아닌 실제 RGB 전체 역전파. 새 AdamW 조건1e-5/head1e-4/seed10031/clip1. 두 군 각80 본160updates, 같은 기존60+추가20 순서. fusion_clean 정상80, fusion_robust 정상40/noisy40. 두 층 효과 분리 head-only 대조 없음.
- upper0~10만 jitter +/-8px·기존 팔조건 하나 miss, 최소2 유지; stress 다른 seed +/-12px·최대2 miss. 실제 RGB 가림/선수 swap/새 사람 생성 없음. RGB/crop/target/mask/teacher 동일, lower prompt false. 준비140tensor, 훈련조건108 재구성 exact/target changes0. stress는 optimizer 제외지만 같은18 training images: robustness FIT not independent test.
- 위치 MSE clean old/new: common .05864039/.06052117, clean .05753323/.05990270, robust .05778573/.05953258. stress old/new: common .06183674/.06519166, clean .06096475/.06429739, robust .06083122/.06392174. robust 대 clean stress 손실0.22/0.58% 감소, 정상old0.44% 악화/new0.62% 감소. stress weak ownership hinge0.47/0.54% 감소는 선수 인식률이 아님. 단일seed·상관18frames·약한 지도/유의성·우월성 주장 없음.
- 비교16장 전부 및 corrected inputs028 확인. 얼굴/손목/상체 하체오탐·선수 소유권 혼동 여전. preview 조건 값 이미0~255인데 처음 표시만255배 클립되어 display-only 수정 후 재생; 학습 입력/checkpoint 변화0. 네 번째 원본 RGB 패널 포함. 실영상 일관 개선 미확인/운영 승격0/관절각ROM/위험경고null.
- C/D 각284tests skip0. 양군20→40 exact weights/AdamW/history; BN/backbone frozen unchanged, condition/adapter changed, main80각 모든conditional grad nonzero. 임시 재개 감사 C40+D40=80별도, 본160 포함 gradient fullforwards240. 본 보고312+C감사312+D감사312=936 non-gradient fullforwards 별도. 이전 common_start 후보 exact. C/D reports SHA·20preview·manifest exact/완료 D재실행 zero additionalupdates. 원official model/protected4 불변/모든 필요한 세션 종료.
- D tools/two_athlete upper_robust_v1/audit/preview/test, derived upper_robust_v1/{fusion_clean,fusion_robust}/state_080.pt/inputs/summary/compare16, upper_robust_audit_v1/d_verified, upper_robust_preview_v1/compare16+input4; docs/upper_robust_v1.md/configs/upper_robust_verify_v1.json/installreceipt. summarySHA BEB8D9FDBF13E66171A216791DE3B27DF1A77A42EF82719222743E1EB97B0F7A, C/DauditSHA616DBE3B32E37F59F5062F33B78C2C34132E0E95CEB76C5C16760A9BB2E9A999. 새 checkpoint는 조건층/adapter만 저장하므로 official + 이전 MSE가 필요.
- 논문 예비 결론: 합성 상체 오류 적합도 변화는 작고 실제 겹침 장면 선수별 하체 인식 개선은 미입증. 다음 승인 시 잘못 연결된 상체 조건/하체 소유권/약한 지도 품질을 분리해 다룰 것; 같은 AI답지 재학습만 늘리지 않기. 소량 독립 전문가 평가 필요/대량 사용자 답지 요구는 피함. 논문/PPT0/이번 단계 완료 후 다음 사용자 승인 대기.

## 최신 2026-10-04: 논문 기반 관절 집중 손실 학습과 새 수업 영상 진단

- 최신 요청 교육용 후보 학습/유용한 논문 방법/논문 결과 설계 반영. BUCTD arXiv 2306.07879 방법 3.1~3.3, Adaptive Wing 1904.07399 식3~5/매개변수, Data Distillation 1712.04440 방법3~4와 반복학습 비교 읽음. 실제 적용은 기존 preNet+AWing 부분 손실 대조; CoAM 재학습/새 영상 자동 증류/논문 전체 재현 아님.
- 새 Ahbeall 수업 시연 OGV(CC BY-SA4.0) 6,868,513bytes/publicSHA1 검증 취득. 4/10/16/22/28/34/40/46초8 raw; 16초 제3자,22/28/34초 확대·하체 연결 부족 제외. 두 사람 raw4장의 RTMO 검출3/2/1/2; 10/46초2장만 자동상체조건입력 가능. 2/4 not accuracy, 상체 소유권 오류/중복포즈 남음. 새 영상 전체 optimizer 제외/source-held-out DEVELOPMENT/not blind GT. 일반 시연이며 HeelHook 확인 아님/edited shots·gi·camera scale변화/not 연속 전역ID벤치마크. 새 독립선수군 검증0. BJJGlobetrotters 무료시청 library 재사용권한 미확인 학습0. 원instructional_sources_v1 불변/v2 registry 별도/출처·변경·adaptedmedia CC BY-SA ATTRIBUTION.md.
- heatmap_focus_v1.py: 기존18 AI약한 가시 관절/36조건, 같은 시작 rotation module_clean80, 새AdamW3조건, expanded18 기존60+추가20 동일80순서. mse/weighted_mse/weighted_awing 각80 본240update. 최종stage4[-1]Conv+head14,146,658만/BN전부고정/20·40·80checkpoint. 3x3 graydilation target>=.2에11배/그외1배/partialmask/weightsum 정규화. AWing alpha2.1 omega14 eps1 theta.5, 손실/14 스케일은 연구변경. unknown을negativeGT로취급X/teacheranchor .1·ownhinge .1동일. 새2paired×flip4 actual full preNet cache는 heldout role/optimizer가드.
- 공통 MSE 재평가 fit only: 기존14 mse.0586403876/weightedMSE.0602356346(+2.72%)/AWing.0607169875(+3.54%); 최근4 mse.0605211742/weightedMSE.0583502399(-3.59%)/AWing.0581931304(-3.85%). 최근4는 학습표본/not새수업영상/not 독립accuracy. localpeak +/-6hm창거리도fit/notPCK. 기존6+새2 모든 비교그림 AI검토/얼굴무릎·손목발목·upperowner혼동·20/41새배경오탐남음. 일관된실영상개선미확인/운영승격0/anglesROMrisknull.
- C/D 각각 새18+관련249=267tests skip0. 3arm20->40 weights/AdamW/history exact, BN불변, MSE 최종 learned+optimizer 이전 expanded18와exact같음. 감사 C/D 각임시60=120updates, 본240과별도/총360(unitoptimizer호출별도). 새full calls cache4+감사각8=20, RTMO4별도. 캐시freshRGB/실제3학습모델fullpreNet조립 map차0, summary·8JSON/8JPG 전수 재계산exact, official/protected4불변. 첫RTMO git소유권/잘못된legacyenv 오류는 NN0/optimizer0; command-localsafe.directory와 기존topdownenv로 해결/글로벌Git수정·새dependency설치0. 필요한세션종료 후 완료.
- D tools/two_athlete demo_acquire_v1/demo_upper_probe_v1/heatmap_focus_v1/heatmap_focus_audit_v1/test18/instructional_sources_v2; derived demo_intake_v1/demo_upper_v1/heatmap_focus_v1/heatmap_focus_audit_v1(d_verified)/heatmap_focus_install_v1; docs/heatmap_focus_v1.md/configs/heatmap_focus_verify_v1.json. summarySHA DEB8CE6E0D9E3C8ED235326572145C19E565054B3935BE6971F7DB31A540781F, auditC/DSHA05B6FFD87A1DBBA20084B3B6DDC2D08BF09304F3BBCC98F016D47FC16481D53A. C/D설치코드·모델·원자료·보고서SHA일치/이전RESUMEtail불변.
- 다음 승인 우선순위: 마지막module손실만 변경하기보다 상체조건 오차/결측에 대한 초기조건-영상융합부 robustness 비교. 원인확정X/아직미구현가설. 허가교육자료 영상·세션·선수군별 split고정; 같은영상연속프레임randomsplit 금지. 자동가안 불일치만검토/대량사용자답지요구X, 독립평가소량2검토자는별도. 선수별위치/소유권/비관절FP/출력범위·보류/두선수동시추적/IDSW/전체latency 함께 측정. one seed·약한fit상충으로 유의성·기존모델우위·부상경고 주장X. singlecamera twoathletes KneeAnkle/HeelHook 운동학proxy 초심유지/논문PPT0/단계완료후다음승인대기.

## 최신 2026-10-04: 실제 특징층 회전·가림 학습 및 새 공개 프레임 확장

- 사용자 “교육 영상을 찾아 학습 개선” 및 도중 “이어서 해봐” 반영. 두 유한 대조 실험 완료. Evolve/Bruno Pucci Heel Hook 교육 페이지와 공식 ViCoS, Synthetic Occlusion 논문 1차 초록 확인. 교육 영상 재사용 허가 미확인으로 다운로드/학습 0. 기존 CC BY-NC-SA 4.0 비상업 로컬 범위 유지. 단일 카메라 프레임별 두 선수/다중 카메라 융합 없음/새 사용자 답지 없음/AI 근사 가안은 독립 GT 아님.
- rotation_occlusion_v1.py: head_clean 13,922 vs module_clean/module_augmented 각 14,146,658 학습 파라미터. 마지막 HRNet stage4[-1] 전체 Conv 및 잔차 head만; 전체 백본 아님. 앞단·공식 final Conv·모든 BN affine/통계 고정. seed10031, AdamW head1e-4/module1e-5, 각80 본240 업데이트, 20/40/80 checkpoint. 원14장/28조건 동일 기초순서; 증강 arm의40회는 실제 RGB 확장회전 ±25/±90 및 절차적 사각 가림. 숨긴32 가안 제외→76 증강영역, 덮인상체16점 및 가림 teacher anchor도 제외. 지도노출310 대262로 같은 label/compute budget 아님. 완전 가림 복원 지도/실제 카메라 시점 재현/3D 논문 재현 아님.
- 최초 캐시 opencv 배포명 metadata guard 실패: full28/optimizer0, 제외 output/rotation_occlusion_v1 보존. opencv-python 실제 배포 버전으로 새 verified 폴더 full28 재계산. accepted 원본 MSE head.06648825/module.06262556/aug.06394313, 증강 MSE head.06872619/module.06689920/aug.06518437. module 원본 fit5.8096%↓, aug 증강fit2.5633%↓; 인식률 아님. 개발6 고정그림 전부 확인/얼굴·손목·소유권 오류/새 배경 오탐 남음. 기존 comparison 폭1920이라 네 번째패널 잘림; JSON은온전. 새 rotation_occlusion_review_v1/all_four_* 2×2 및 before_after_*12장이 온전한 비교.
- 이어 실제 신규 ViCoS open_guard6 raw 취득:0001436/0004012/0101326/0103762/0200900/0203515, 11,088,210bytes bounded ranges/전체ZIP 없음. open_guard는00~02에만 존재; 최초03~05 빈선택은 network0/optimizer0로 종료, 실제분포 확인 후 3sequence×2role 중앙 선택/기존±90 제외/점수선택 없음. raw6+upper6 개별검토 두선수/심판없음. 0001436/0101326 겹침·흐림 격리. 나머지4장 visible-only AI근사21영역/반전42; 옷/가림·AI좌표오류 가능/해부학좌우unknown/새독립선수군0/새교육영상6개라는뜻아님.
- open_guard_training_v1.py: 공통 시작은 앞 module_clean/state_080.pt; 두 조건 모두 새 AdamW로 reset(optimizer continuation 아님). control14 기존80 vs expanded18 기존60+새20(4회중1회교체), 각80 본160updates. 기존28조건캐시 불변/새8 actual fullpreNet cache. 기존fit control.05787226 vs expanded.05864039(1.3273%↑), 새fit .06471042→.06052117(6.4738%↓). 새weak owner margin .03622048→.02918056. AI가안 적응만; 개발6 모두확인, 20번얼굴 일부후보 감소but 손목후보 증가/41배경무릎 등 오류 남음. 운영 승격/최선 선정/독립accuracy/관절각ROM위험경고 모두 없음.
- C/D 각각 249 GPU+100 annotation=349tests skip0. 두 실험 본400, 임시 재개검증 C/D 합200=600updates(unit optimizer 호출 별도). 회전 실험 각3arm20→40 delta0/검증120/새full검증18; 확장 각2arm20→40 delta0/검증80/새full검증14. 전체 full 호출96=회전 제외28+accepted28+검증18+확장cache8+검증14. 전체cache/fresh assembled maps 차0/BN/원official256MB 및 protected4 주석SHA불변. C/D summary 및후보JSON·비교그림 재현; 모든필요세션종료후완료.
- rotation summarySHA839459C9339F62F4E8D8F46B34891604006A767EB03C8855F26B7840074861E5, auditSHA B8B12183C3F8D23BAC3154EC23B6B9CEB935C558C2201F748925672F0B97F01C. expansion summarySHA94FA700130BAA494BF8E29B6F5B74EDA21A513AF8B22FA4BFFC462C1ACCF572A, auditSHA C6FAB75C2087A164A052CFF3D53FE734C1B56C1AF02E204DA09CEA4502DE9DDA. D 프로젝트 derived의 rotation_occlusion_v1_verified/review/audit 및 open_guard_intake/training/audit_v1; docs 각 md/configs rotation_occlusion_verify_v1.json/installreceipt.
- 다음 사용자 승인 우선순위: 사용권 확인된 실제 교육/시연 영상, 서로 다른 선수·촬영환경 확보와 가안 품질 관리. 같은 AI 가안 fit만으로 인식/부상예방을 증명할 수 없음. 대량 사용자답지 요구 대신 소량 독립검토를 훈련과 분리. 가림 관절 hallucination 측정금지/단일camera2athletesHeelHookKneeAnkle 운동학 proxy 목표 유지. 논문·PPT 생성은 성능판단 뒤/이번생성0.

## 최신 2026-10-03: 상체·예측 골반 경로 소유권 비교 및 과거 확인

- 최신 “다음으로 해봐” 완료. 새 linked_owner_v1/experiment/audit/test36. prior candidate_validator_v1·모델·주석·좌표·38후보 불변. licensed14검토/기존rankingeligible35위치70반전입력 중 양쪽어깨결측20제외→7프레임25 AI근사소유권위치50입력(owner26/24) 공통지원. 새user답지·video·선수군0/not독립GT/같은약한훈련pool. 28 RGB조건재구성inputSHA·geometry exact 확인/valid11: false/새전체backbone·heatmaphead forward0.
- local48 vs upper_path144 vs pelvis_path144 선형공유scorer/조건1-조건0 logitcontrast. 동일물리적지점을선수별crop에서투영/밖clamp0X. 상체어깨중점/기존teacher11·12최고예측골반/3×3특징·구간9지점평균경로. 골반observedfalse/actualanatomychainX/발목경로무릎경유X/좌표·ID·파일명분류입력X. 개발COCO17반전은공식flip_back좌우채널+1열보정/복사해캐시불변. train-onlynormalization/balancedBCE/AdamW.01/100step각=본300/20checkpoint·실제재개. sourcehash+packages guard. BUCTD·ArtTrack primary초록참고/후자graphengine재현X/논문성능전이X.
- margin0/.5/1/2 고정그림.5/not확률. 원anatomyMLP를통과한후보만owner판단/재배정선수조건에서도kind통과필요/physical좌표생성·이동X/동종반대owner6px상충전체보류/동일owner Torchvision NMS·종류별최대2. 과거확인existingupperID 아래OpenCV상호최근접/currentonly/3확인/maxgap.25/이동min어깨span×.45/clip·shot·ID순서·빈입력·gapreset/미래·보간·held좌표0/not새tracker·검증ID. 유지·재배정모두identityfalse/measurementfalse/sideunknown/anglesROMrisknull.
- fitonly50가안 전체부호agreement local48/50 upper50/50 pelvis50/50(not100%인식률/과적합주의), .5유지local48(일치46) upper50(50) pelvis49(49). 기존심판없는2 gym developmental38(not독립test): baseline216유지→local157/upper153/pelvis159, 재배정28/32/33(notcorrected수);causal66/48/68. pelvis추가보류57=margin4+assignedkind28+NMS/cap25, 과거확인91추가보류. 공간·시간12그림과2route가설그림 모두AI시각검토/예측소유권오류·출력손실남음/운영승격0/최선선정0.
- **목표 미충족 결론**: 두 잠정owner각각 knee+ankle 출력 frame baseline28/38→공간local9/upper6/pelvis7; 시간세조건모두0/38. 출력범위notaccuracy지만 두선수동시추적목표와충돌. 동종6px반대owner후보쌍11→모든조건0은규칙작동이지오탐율향상X. causal완전보류local[2,3,23,24,37],upper/pelvis[2,3,23,24,36,37,38], 처음clip2확인대기之外 inverted36~38도손실. 다음은보류필터강화중단/후보생성자체접촉가림학습강화·상체소유권하체feature전달검증 우선. 최소독립검토필요/AI자가정답성과금지/초심 singlecamera2athletesHeelHookKneeAnkle운동학proxy유지.
- C/D각새36+기존model176+annotation100=312tests skip0. pairedfeature·labels·exclusions전수재생/3arm20→40weightsAdamWhistorydelta0/summary+38JSON全재현/원38anatomy후보 exact불변/causal906points currentsource좌표&pasttime 검증. 임시감사C최초60+시각가설추가최종C60+D60=180updates/본300과구분/새unit시험15 별도(이전module시험계수미포함). D완료prepare/train3 zero newupdates. officialweights+원protected4sha 불변.
- summarySHA5ACCDB485364F28C4B1A6D98FB744890FEBD85BDD5CA923183D35254C78AEE5D; C/DauditSHA45AEA1FE6F7CB3F51C70FF27E5B24B4A3ED96CBDBAC8E988EB636B955C8FF1EF. Dderived linked_owner_v1/{local,upper_path,pelvis_path}/state_100.pt/samples/summary/external38/comparison6/causal6;linked_owner_audit_v1(before_after002/020/041,routeanchors020/032,d_verified). docs/linked_owner_v1.md/configs/linked_owner_verify_v1.json/installreceipt. 논문·PPT0/필요세션종료후단계완료·다음사용자승인대기.

## 최신 2026-10-03: 영상 특징 기반 관절 후보 판별과 보류

- 최신 “이어서 해봐” 완료. 새 candidate_validator_v1/experiment/audit/test27. 기존14 licensed ViCoS/AI 관절54+안전비관절37=91근사위치, orig/flip×2owner조건=364특징 입력(knee104/ankle112/nonjoint148). 사용자추가답지0/새video·선수군·download0/not독립GT. 다른owner조건에서진짜관절을negative취급X. 48채널실제BUCTD상체조건feature의3×3평균만분류입력/xy·ownerID·imageID입력X/훈련정규화만/noexternaloptimizer.
- linear147params vs MLP1667params, 동일seed10031·balancedCE·AdamW.01·100step각=본200updates/20마다checkpoint/실제20→100재개. 원후보좌표·기존모델불변. featureclass와candidatekind일치+logitmargin 기준으로유지, 불일치·비관절·부족patch보류. margin0/.5/1/2 고정/그림.5/score not확률/소유권아님/identityverifiedfalse/sideunknown/measurementfalse/angles·risknull. SelectiveClassification초록의reject발상및Calibration초록참고but논문risk보장재현X/독립calibrationX/temperature scalingX.
- 훈련가안fit only .5: linear관절160/216유지·negative144/148보류;MLP184/216·143/148. MLP가AI관절32도보류하므로오탐억제만성과X/독립accuracyX. 기존심판없는gym2clip38개development(not독립test/같은unresolvedgroup) olddomaincache재사용, 여섯fixedcache원본·반전특징teacher·geometryexact일치. 기존raw302후보중linear223/MLP216유지;MLP보류86=patch밖28+nonjoint35+kind20+margin3. 양쪽출력전체0인frame없음but올바른유지증명아님.
- fixed비교6그림AI시각확인: 일부얼굴/지지손목/상체오탐보류, 다른face·선수ownership오류남음. AI작은head진단patch안원후보2보류butpatch밖오탐해결X/진단only/nooptimizer. default배포·최선선정0/실시간latency미측정/새관절회복·tracking증명0. 다음은상체-골반-다리연결및시간적선수소유권증거를분리해검증;crop밖clampX/가림hallucination측정X/최소독립확인필요.
- C/D각176model+100annotation=276tests skip0. 364sample전수재생/2arm20→40weights·AdamW·historydelta0/summary·38JSON전수재현/old6raw후보목록불변. 최초감사 JSON int key vsserializedstr key만실패;JSON표현정규화/엄격Tensor상태불변, failedconfig보존. 임시감사updates 실패40+C40+D40=120;본200과구분. 새unit시험updates20별도(기존testoptimizer총계미집계). 신규fullbackbone0;pairedcachedhead 본report76+failed76+C76+D76=304. D완료prepare/train2 zero newupdates. officialweights·원protected4불변.
- summarySHA B0724E405BE0B9A38085146CE3BEAE5E2786EECD259A30EB7C5E45186487658A;C/DauditSHA46741245AD501239FB2394C9DF5A9D95A5B32ABD41FEDEF101CD68F00FFCF3A2. Dderived candidate_validator_v1/{linear,mlp}/state_100.pt/samples.pt/summary/external38/comparison6;candidate_validator_audit_v1/before_after_002,020,041.jpg及d_verified. docs/candidate_validator_v1.md/configs/verify/failed_audit/install_v1 receipts. 論文PPT0/次ユーザー承認待ち。

## 최신 2026-10-03: 국소 비관절 약한 학습 3조건 대조

- 최신 “다음으로 해봐” 완료. 이전14 ViCoS licensed훈련raw재검토(새video/download0/not다양성확보), 머리28+명확손10=AI작은nonjoint가안38. 가린관절음성X/머리전체억제X/두사람singlecamera개별처리/GT임상해부학좌우X. 0008130손index2가positive지원영역과겹쳐orig/flip2제외→원본37/반전74negative. 기존28paired입력/40조건featurecache 재사용/no신규학습fullforward. 모든새seed AIweak/not독립GT, 기존expert/user heads 및권한미확인YouTubeoptimizer차단유지.
- 새 nonjoint_experiment_v1.py/loss_v1/seed_v1/report_v1/audit_v1/test29. control(이전loss),release_only(확인negative에서teacher제약만해제),nonjoint(해제+relu(score-.05)^2 가중1+positive-vs-nonjoint hinge margin.1 가중.1). 같은13922headparams·init·순서·LR1e-4·80step각=본240update/20checkpoint및실제20→80재개. 원backbone/BN/baseconv고정. control최종head 이전채택feature_v2/head_only와0delta로대조재현. FocalLossprimary초록hardexample취지참고butFocal/RetinaNet구현X/확률BCE아님/BUCTD기존condition공식feature실사용.
- **report는별도 nonjoint_report_v1.py 사용**. 최초exp내장report는external조건선수별crop에서다른머리patch가밖에있는것을strictguard로거부/출력0·optimizer추가0·full추론0. frozen훈련코드변경X/새report에서24region-owner-map projections중19in-crop만집계/5밖skip notclamp/coverage명시. 실패configs/nonjoint_failed_report_v1.json보존. evalnegative12patch6frames는developmentonly/optimizer혼입0/unverifiedtrainingblocked 유지.
- fit notaccuracy: frozenMSE.06827640/owner.02469866;control.06663704/.02518009;release.06663703/.02518010;nonjoint.06668805/.02513071. nonjoint관절MSEcontrol대비.07655%↑/weakowner.196%↓but원본보다나쁨. 훈련negative초과loss4.448%↓/positive-negmargin3.205%↓. 개발AI머리patchuncalibratedmean frozen.04341273/control.03783947/release.03783246/nonjoint.03259947→control대비13.848%↓ NOT인식률13.8%향상/6framesnot독립test/새선수군X/유의성검정X/확률임상thresholdX.
- 6raw/6fourconditions/negative14montage/2beforeafter 모두AI시각확인. index2control의지지손목ankle후보사라짐;index20한선수face·머리후보사라지지만지지손새ankle생김. 다른선수faceknee·invertedowner오류남음/전체정확도·추적·위험개선미확정/운영승격0/COCO17측정관절각ROMrisknull/최선미확정. 선택적오탐약화신호만있음/좋은그림만선택성과주장금지.
- C/D각 새29+기존GPU120+annotation100=249tests skip0. C/D감사28mask전수재생/6후보JSON·summary전수재현/3arminit동일frozen불변/controlprev0delta. 임시3arm20→40각60update=검증120별도/파라미터AdamW0delta. C/Dfresh공식fullpreNet learnedhead조립각3×2forward=검증12/map0delta. 이번실제총360optimizer=본240+검증120/신규학습full0+검증full12. 실패reportcachehead再생은추가components지만optimizer/full추론0. D완료prepare/train3 zero newload/update검증. officialmodel및원protected4SHA불변.
- summarySHA1A76C18F99DE7767FC82C757B801789618B20579B6D8C2C0B258CBF67E55DA33; C/DauditSHAEBE9A08945388EB9BE7575DE16727B8BD84B47056EE92985433A10B826ABD73F. Dderived nonjoint_v1/control,release_only,nonjoint/state_080.pt/summary/compare6; nonjoint_audit_v1/AI_nonjoint_regions.jpg/before_after_002.jpg/before_after_020.jpg/d_verified. docs/nonjoint_v1.md/configs/nonjoint_verify_v1.json/visual_v1.json/failed_report_v1.json/install_v1 영수증. C/D설치SHA동일/필요세션종료/논문PPT0/다음사용자승인대기.
- 다음방향: 오탐확률낮추기만으로다른오탐으로바뀔수있음. 진짜관절유지·새오탐거부·불확실보류를분리한candidate판별/시간적상체-다리소유권연결 검증. 실제관절loss는가능한최소독립확인필요/AI답지자기정확도금지/대규모사용자답지요구X. 최신연구모델자동배포X/초심 singlecamera2athletesHeelHookkneeankle injuryproxy유지.

## 최신 2026-10-03: 새 접촉 자료와 실제 특징층 부분 적응 대조

- 최신 “다음” 단계 완료. 공식 CC ViCoS 새6프레임:0006626/0106688/0206228/0305385/0405632/0505627. 00~02 closed_guard,03~05 5050_guard의 시간중앙/기존±90제외; 관절점수·completelegchain선택0. raw6/upper6 개별검토2명심판없음. 11,010,463bytes range취득. 같은6sequence/같은unresolved2athletepool/not새독립선수·영상6개. single-camera프레임별처리/다중카메라융합0/HeelHook위험라벨0. AI근사visible-only20영역,가림·소유권미확정보류. 기존AI8/34와합쳐14프레임54영역/반전28입력108영역/70rankgate. 사용자추가답지0/AI notGT/sideunknown/YouTube권한미확인optimizer차단유지.
- 새 hard_contact_acquire/contact_feature_v2/labels/audit_v2/test20. 공식preNet 전체forward에서 stage4[-1] 실제4branch 입력cache; 상체0..10조건 유지/no forward_feature우회/하체condition누설0. head_only13922params vs feature_branch179810params(추가laststage4 highres branch0 Conv165888). basefinalConv/다른branches·fusion/모든BN통계affine고정. 같은init·28입력순서·손실·80step각=채택160updates; headLR1e-4/featureLR1e-5,20checkpoint/resume 실제진행/같은계산량X/전체백본X. default운영변경0.
- **v1수치계약실패보존**: prepare에seed누락 TF32캐시 vs disabled학습재생차,진단train000 feature.0014140755/map.0003060102. v1본160updates/cache40fullforward결과제외/임계값완화0. v2전모델load seed통일/새output재실행. contact_feature_failed_v1.json,코드v1·출력v1D보존. v2원lastmodule40cache재생특징·맵차0.
- 채택훈련fit not정확도: frozenMSE.06827640/margin.02469866; head_only.06663704/.02518009; feature_branch.06628120/.02509838. feature위치head대비.534%↓butmargin원본대비1.618%↑. 외부기존gym2개발6고정frames(2/11/20/23/32/41)전후그림전부검토/not독립test/AI주석기존자료. faceknee·손/상체ankle·owner혼동남음/시각차작음. 성능향상확정X/운영승격0/COCO17측정poseX/관절각ROM위험경고null/독립인식률null. 해부학적좌우·글로벌ID추론검증X. 작은seed1/80step/14frame의한계이며모든백본학습무효결론X.
- C/D각 새20+GPU기존100+annotation100=220tests통과skip0. C/D감사 임시2arm20→40각40update=80별도/파라미터AdamW차0/본모델변경0. C/D실제조립fullpreNet RGB각2arm×2=8forward/캐시map차0. 단계실제총updates400=채택160+제외160+검증80; fullforwards88=채택cache40+제외cache40+검증8. feature/head component calls별도. C/DauditSHA28423EA46BBF77076C24659C451CB48F32E10359690ED6FB12EAF513A131A295;summarySHA563177DBFA04AB4FA04ACA4002E94833A761718B82A5D28B789ADD2B080E1C86. D완료prepare/train2추가모델로드·update0확인. 원officialmodel/protected4SHA불변.
- D tools/two_athlete contact_feature_v2.py(사용할버전)/audit_v2.py/labels; derived hard_contact_intake_v1/contact_feature_v2/contact_feature_audit_v2 및 제외v1. docs/contact_feature_v2.md,configs/contact_feature_verify_v2.json/visual_v2.json/failed_v1.json. 비교6jpg 및 새AI영역montage확인. 설치코드/모델/결과C/D SHA일치. 필요세션종료/다음사용자승인대기/논문PPT0.
- 다음승인방향: positive-only localfit+teacher보존으로얼굴/손의teacher오류도보존할가능성(가설/not인과확정). 분명히관절아닌visible영역의AIweakhard-negative/소유권대조학습 smallmatched실험. 머리상체근처전체억제X(실제발이위치할수있음),가림보류유지. 독립선수·소량외부확인없이AIselfGT인식률증명금지. 사용자대규모답지요구X/최소틀린후보교정. 원초심 singlecamera2athleteskneeankleHeelHook부상proxy유지/아직최고방법미확정.

## 최신 2026-10-03: AI 약한 소유권 가안으로 실제 학습·대조

- 최신 “그럼 다음으로 해봐” 완료. 사용자 새답지 없이 기존CC ViCoS raw8장 개별상체표시/원본검토→AI근사knee/ankle34/owner불확실9제외. source IDs0003712/0008130/0102694/0107048/0204401/0206961/0306728/0506778,5video sequences butsame2athlete/unresolvedpool(not5독립선수집단). no새download/멀티카메라융합0/YouTubeAI12원본훈련차단유지. CC BY-NC-SA4 localnoncommercial 이전scope유지/권한없는후보optimizer투입0/새전문가GT0.
- 새 ai_owner_data/model/train/inspect/seed/rank_only/audit/live_probe/preview+tests34. 상체0..10조건 실제preNet고정cache재사용/동일unionRGB/기존baseconv48→17고정/양쪽knee·anklemax로sideunknown2evidence+48→32 3x3/ReLU/32→2zero residual(13922trainparams). 미표시공간음성GT아님/teacher보존. partialpositiveGaussian sigma2hm/소유권은같은kind양ownerannotated+가장가까운rival>=6hm px일때만/68flipregions중56ranking가능. oddletterboxflip원공간순서교정tests.
- 실제 NN 본학습3×120=360optimizer updates. AI_regions(위치+outsideanchor),AI_ownership(+margin),AI_rank_only(좌표fit0+margin+전체anchor/첫결과후추가한탐색/not사전등록). 동일init·16paired输入·순서·예산·base고정. 본학습/report신규backbone0/기존108feature추출 재사용. reporthead276. checkpoint20마다/resume20→120 실실행/완료C/D 명령newoptimizer0. 새head는별도파일/notstandalonefullpose model/운영승격0.
- 훈련AI가안fit not인식정확도: frozenMSE.072543 margin.023804;AIregions.064886/.027050;AIowner.065037/.026654;탐색rankonly.074396/.022213(weakmargin6.7%↓but위치fit악화). 전체가개선결과아님/학습성과를PCK·IDSW·부상성능이라부르지말것. 기존개발38pair 재현(not독립test), f1205/f11945 그림2검토 faceknee·상체ankle·owner혼동남음/탐색face새후보도있음/not38전수GT. 분포마커최대2/kind·score확률X·sideunknown·COCO17poseX·관절각/ROM/risk측정X. 최고모델미확정.
- C/D각 새34+기존관련166=200tests(GPU100skip0/주석100) 통과. 16target/좌표/weakgate재생성·init같음·frozenbaseline0delta·본360counter/history/order/weights변화/base불변·38paircandidate·집계검증. C/DauditSHA CC37C99CFF087232E8A676FEBE18BCF0BCC98DC3F6E075E259C5E6B735785D90 같음. 성공감사3arm20→40 60update각C/D=120임시/차0; 감사장치비교오류20+parentmkdir오류60=추가80임시업데이트(실패config보존)/검증200별도본모델불변. 실제freshfullpreNet학습head메모리조립C/D각2forward=4/캐시map·candidate차0, probeSHA FD327A1FF5F028B64627643ABE436CC187370A6E4E2678D16D16875E978AAD76 같음/원weights수정0. 원protected4SHA불변.
- D tools/two_athlete ai_owner_*; derived ai_owner_v1·ai_owner_rank_only_v1·ai_owner_inspect_v1·preview_v1·audit_v1·probe_v1; docs/ai_owner_v1.md/configs/ai_owner_verify_v1.json 및 ai_owner_install_v1/install_final.json. 3head state_120.pt(main2는arm하위폴더/탐색은rank폴더). 기존 domain/AIvideo 코드·모델·답지·운영변경0/필요세션종료. C/D 설치SHA같음/다음사용자승인대기.
- 현재개발결론: AIsidefree약한학습 경로실행/효율적cache재사용·재현대조성공, 실영상인식향상X. 다음승인: teacher점수/completelegchain스크린에만기댄쉬운표본편향 줄여권한있는hard-contact raw샘플/visible-only AIannotate, 고정head vs일부backboneadapt 같은예산검증. 독립다른선수·영상+최소외부검토 필요한상태/AI답지로자기정확도증명금지/가린관절null·singlecamera kneeankle HeelHook·부상proxy 원칙유지. 논문/PPT0/DETR논문소개·공식matcher참고but실제Hungarian/DETR구현X/BUCTD공식코드재사용.

## 최신 2026-10-03: AI 작성 관절 소유권 가안과 빠른 검토

- 최신 요청: 다양한 영상으로 AI가 답지를 먼저 작성. 단일 카메라 기존 gym2영상 고정6장씩 12원본 개별 시각검토/새download0. 시합6링크 미리보기 심판·제3자·crop 제외(not영상전체불가). 두영상 같은지도자미해결pool/not2독립선수군/새다양성확보주장X.
- 실제 AI근사 답지: 24athlete instances/머리몸통영역anchors47/소유권있는 하체후보38/위치보이지만소유권보류12/가림판단보류null항목13. not정확히인식한관절수/not독립GT. 상체복장국소A/B가설/not전역IDtrackingGT. side전부unknown/COCO17직접학습불가/반경AI근사표시 not실측오차CI. identity·risk·independentaccuracy false/null. 원head·모델수정0/운영승격0/NNforward0/optimizer0.
- `tools/two_athlete/ai_video_labels.py`/seed_v1/template/qa/audit/test27. 독립AIpacket D `data/derived/two_athlete/ai_video_labels_v2/annotations_ai.json` SHA4e8be5a41b33100caae8739b1e82fd26a8b1b59dee1e1a59857134b7218dfcfd. `ownership_candidates.json`38개도 source권한미확인 차단유지/훈련가능0. 원AIpacket불변/사용자JSON 별도revision/부모SHA·원본metadata·수정origin 검증/전문가GT자동승격금지/가림xy null강제.
- UI `review.html` 서버없이원본이미지embedded/선수·부위·상태/상체와하체drag또는좌표편집/undo/add/remove/zoom/AI원본vs수정/기기내autosave+별도JSON export/import. C/D desktop1440x960 mobile390x844 QA통과/가림null·확대좌표·상체교정·reload·잘못된GTimport차단·nonblank·overflow0 검증. QA수정본 연구가안에반영X. v1 desktopinput overflow실패 C보존/v2해결.
- C/D각 새27+기존73=100tests통과. C/D설치코드·원영상2SHA·PNG12SHA·seed/packet/receipt·보호4SHA감사동일/기존개발영상sourcepool평가혼입차단검증. 설치 C/D SHA일치/기존모델·전문가·사용자head불변. `configs/ai_video_labels_verify_v2.json`, `docs/ai_video_labels_v2.md`, derived `ai_video_audit_v2`·`ai_video_install_v2/install_final.json` 참조. 필요세션종료/다음사용자승인대기.
- 현재답지는AI근사소유권가안 not진짜좌우관절정답/인식개선·실시간·부상예방미입증. 원intake사용권한unverified차단유지/사용자답지없어도AI훈련보조생성가능하지만그답지로독립정확도평가금지. 다음승인: 권한확인CC/다른선수카메라자료확장+좌우비의존소유권지도학습/별도소량독립평가. 기존 gym2영상38pair는이미개발진단이며 AI주석후독립test재활용금지. 사용자대규모처음부터표시요구X/틀린후보만최소교정가능. 논문PPT생성0.

## 최신 2026-10-03 설치 확인: BUCTD 약한 도메인 학습

- 아래 domain 단계 D 설치·재검증 완료. 코드/별도head모델2개/캐시/결과·감사·전후그림 모두 C/D SHA 일치, 기존모델·전문가head·사용자head 보호. domain25+CTD41+기존497 = C/D각563 tests 통과(D GPU skip0). D설치코드·원자료·캐시로70입력/target·38외부학습출력·학습ID/order/counter·모델가중치변경 재감사 통과; C/D audit SHA동일593db251c33943a239009be4e3e86ef0c94c616251d2af092fc0fde24239d5d6. 본학습240 update, C/D감사임시replay20회씩=별도40 update/파라미터차0/본모델수정0. 실제조립모델fresh2forward 좌표peak차0. 완료D학습재개모델생성/추가optimizer0 확인. 검증 configs/buctd_domain_install_verify_v2.json 및 derived/buctd_domain_install_v2/install_manifest.json 참조. 필요한세션종료/운영승격0/인식률개선미입증/다음사용자승인대기.

## 최신 2026-10-03 추가: 상체 조건 BUCTD 약한 도메인 학습

- 최신 승인 “도메인 학습을 진행해봐”. 실제 NN학습 C완료: 공식preNet 고정특징·BN, final conv 복사본+48→32 3×3/ReLU/32→17 residual 0출력초기/15,250params. 상체0~10조건/하체조건누설0/훈련동일unionbbox/평가는기존detbox. 기존ViCoS retained16 raw montage재검토 두사람심판없음/32person instances(not32선수)/원본다양한crop aspect-preserving letterbox pixel-center. v1 16:9가드실패 forward·optimizer0 보존; 새v2 성공.
- 전문가 head 관절 미작성/새인간GT0. 공개자동관절+기존screen/.7threshold/not확률visibility. 모든unresolvedathletepool16weaktrainonly/32반전paired입력/같은조건하체chains양인물retained·6hm px분리때만rivalmargin .05; sameRGBupperprompt로owner조건. 두arm weak_pose vs weak_ownership(랭킹weight.05) 동일초기·순서·120update각/본실험240업데이트. cachebase32훈련+76외부flip=108forward. 원공식가중치·head·기존모델/운영변경0/새download0.
- 출력domain_v2 summarySHA32b4a562...; 약한훈련MSE .00130493→.00126166(control3.32%↓)/owner.00127561. weak margin .02341738→control.02357860/owner.02294152(2.03%↓). **학습fit not인식률**. 외부기존38pair dev(notblindtest/not전역선수분리확인/notoptimizer입력) seatedknee-headflag14→13/13, inverted2→2/2; meanlower변화control2.80/2.52px, owner.19/.12px/not정답. f1205/f11945 2비교시각확인(not38GT전수) 얼굴무릎·다리소유권오류남음/최고성능미입증/위험경고null/독립정확도null/운영승격0.
- 새 domain orchestration/data/model/audit/preview/live_probe/test25+기존CTD41+관련497 = C563tests통과. 70input/targetSHA재생성·원본teacherhead캐시차0·38외부학습head출력전수재현·optimizer ID/order/counter/weights변경·원protected4SHA감사. 감사head344/신규base0, 임시20→40 resume추가20업데이트·파라미터차0(본모델수정0). 실제learnedhead를fullpreNet에조립추가RGB2forward·좌표/peak차0. 설치/설치D검증은후속최신블록/영수증확인.
- 문서 docs/buctd_domain_v2.md / 출력derived domain_v2·domain_audit_v1·domain_preview_v1·domain_live_probe_v1; models는각arm/state_120.pt(head+optimizer/notstandalonefullmodel). 원vendor/model/runtime변경0. 새조건은새output/frozen학습코드수정금지/CLI반드시v2output명시(기본v1은실패실험). completed학습추가optimizer0명령검증완료.
- 개발결론 작은약한지도·frozenfeature로겹친하체소유권해결미흡; 다음승인: 자동후보+최소독립선수좌우·가시성·knee/ankle교정 및hardcontact domain자료/독립평가분리. 자동GT자기평가금지/보이지않는관절null/같은약한자료장기학습성과확정금지/인식개선논문결론아직X. ViCoS공식license/auto pose비보장확인/BUCTDcode실행/POST초록공식소개참고(EMA전체재현X/본문403). 학습영상은매입력단일시점/다중카메라융합0/HeelHook위험라벨0/논문PPT0. 필요세션종료후단계보고·다음사용자승인대기.

## 최신 2026-10-03 설치 확인: 공식 BUCTD 대조

- 아래 단계 D 설치 완료/공식 vendor tracked 소스만 복사(.git 제외)/yacs 격리/공식새weights 별도 경로/원보호4SHA 불변. 새41 tests(skip0)+기존497 tests C/D 각각 통과. D설치코드·모델·원자료로 42prefix/38pair/현재입력·조건·회전·912receipt 재감사 통과; C/D audit SHA 동일 e5a08cdcfcbec7220a76f54e4a134e21913edba53811f15fc9c0aa59fc5dc899. `configs/buctd_install_verify_v1.json`, `data/derived/two_athlete/buctd_install_v1/install_manifest.json` 참조. 모델이정답이라는검증X/운영승격0/학습0/독립정확도미입증/필요실행세션종료. 다음사용자승인대기.

## 최신 2026-10-03 추가: 공식 BUCTD 두 아키텍처·회전 대조

- 최신 승인: 여러 최선 후보 실제 시도·인식률 개선과 논문 결론을 위한 최대한의 진행. C 구현/실추론/감사 완료. `docs/buctd_compare_v1.md` 참조. D 설치 영수증은 `data/derived/two_athlete/buctd_install_v1/install_manifest.json` 확인. 심판 없는 기존두구간42표본/38pair 그대로 사용/not새영상/not42독립trial. 운영·위험설정 변경0/새학습0/관절답지0/전문가head0.
- official BUCTD commit dc635742f8fd7a44d9639f2d925e03559cbc3c70/CoAM·preNet COCO-W48 공개파일 실제다운로드/공식MD5·크기·SHA·tensor-only strict로드. yacs0.1.8만격리 설치/기존환경변경0. torch2.11cu128/vision0.26/RTX5070Laptop8GB/float32TF32off. OCHuman17stack조건 script vs실제COCO3색채널 호환실패0forward 보존; actual6input=RGB3+색의미3/원benchmark재현X/modernantialias명시.
- 새2아키텍처11설정: CoAM rtmo_all/upper/pmpose_all/현재3-pass/전신회전/상체회전, preNet 반복제외5. priorPMPose3조건 재사용 문맥/총14설정(not14모델학습). 원RGB·currentbox/ID 고정/upper조건0~10만/회전축current5/6/11/12(upper도hip사용)/누락0회전fallback/영역척도함께변화/역변환단위test. 반복현재2추가/미래·GT0. 실제batchforward380+228+152+152=912(two-person+flip 포함), 추가fixedpreNet replay2/좌표·peak차0/총914. 전체실제input SHA 재생성 감사NN0.
- 정량진단flag는GT아님: seated knee-head<20px priorPM0/CoAMfull29/upper16/iter20/preNetfull12/pmpose1/uprightfull7; inverted0/6/5/8/1/1/3. 선별6복합샘플시각검토에서소유권·팔다리혼동·회전후얼굴무릎남음/not38전수/not전문가GT. PMPose대비독립정확도 향상미입증/CoAM반복·회전일괄승격0/최선모델확정0. GPU두사람preNetflip중앙.385s/CoAM.40s/iter1.21s/검출추적IO제외/CPU기존과속도비교X/실시간X.
- 신규 core/experiment/orientation/audit/replay·tests41+C기존497통과. 원source/protected4SHA/공식vendor전체trackedSHA/runtime/weight/42prefix/38pair/현재조건/반복receipt/진단검증. outputs compare_v2/upright_v1/audit_v1/replay_v1. MD5와실패호환기록문서보존. C/D최종설치검증은보고및영수증확인. 새코드/조건변경은새output사용/frozenrun수정금지.
- 개발결론: 현재공개COCO조건부모델만으로BJJ하체소유권해결X(전체논문무효결론X). 다음사용자승인: 최소독립선수·좌우·가시성·무릎발목검토로domain소유권평가셋/자동후보교정으로답지부담축소/가린관절강제GT금지. 독립영상·선수분리 test+동등예산 full-body-conditioned joint ownership/domain fine-tuning 후보. 자동관절을정답으로자기검증X/독립PCK·IDSW·warningrecall/FPR/leadtimenull/진짜축회전힘측정X/부상유도X. 논문·PPT아직작성X/사용자승인후다음단계.

## 최신 2026-10-03 설치 확인: 두 사람 전용 자동 프롬프트 대조

- 아래 two_only_refine 단계 D 설치 완료. 수동7+결과2폴더296파일8651390bytes/총303파일 C/D SHA 일치. C/D 각497 관련tests 통과(D tools+tests 경로 지정/초기 경로 누락 재검증 완료). 설치D코드+원D자료로42scope·38pair·현재RTMO/RGB·3stage입력/프롬프트/집계·보호4SHA 재감사통과/원C감사와SHA동일 F002E3.../추가NN0. 완료D masked 명령 모델load/forward0. 결과뷰어는queued 응답/not화면확인. 필요세션종료/잠금정리/운영승격0/최고성능·독립정확도 미입증. 다음단계는 BUCTD 의미별조건 후보 검증으로 사용자 승인 대기.

## 최신 2026-10-03 추가: 심판 없는 두 사람 자동 프롬프트 대조

- 최신 사용자 승인: 심판 없는 두 사람 영상만 테스트하며 논문 기반 발전. C 구현·실제추론·결과감사 완료. `docs/two_only_refine_v1.md` 참조. 운영승격0/최선 확정0/독립 정확도 null/위험 경고 null. 새 학습·영상다운로드·관절 답지·전문가 head 변경0. D 설치/설치 검증은 후속 확인 블록 참조.
- 신규 `two_only_refine.py`, `two_only_refine_audit.py`, `test_two_only_refine.py`19tests, scope/visual review configs. 두 영상 gym_seated w-W0ug7Edag f1199~1259, gym_inverted 7k9gz9O2CWE f11939~11999/각21·stride3/총42. raw6sheet에서42전체 두사람·제3자없음 개발자 시각확인(not영상전체/관절GT). 경기2구간 새추론 제외/기존혼합결과 보존. 기존 자동 current pair 초기각2표본 보류/38pair·76slots(not정답인식수).
- PMPose-S 동일 RGB/current detectorbox/ID/가중치: no_mask vs upper_mask(RTMO 코0·어깨5/6 score.3/최소2) vs visibility_mask(PMPose keypoints_visible 상위3 in-image). SAM-pose2seg 전체RGB/box·negative prompt0/겹침제거0/공식PMPose alpha.25/한번보정/not전체BMPv2재현. body23/no발가락뒤꿈치/측정·소유권 false. 모델sha PMPose725598.../SAMc89ee...·기존vendor49a070...·전체pyhash·runtime 고정.
- 실제PMpose38batch×3arm·flip backbone76×3=228회/SAM imageencode38·promptdecode152/두masked조건76입력씩모두달라짐. 하체inside각구간조건152. 존재/가시성>=.5 count seated100/75/74, inverted152/145/145(not정답확률). same-named6px seated0/0/0 inverted1/1/3(not확정오류). 상체own거리 seated4.61/4.70/4.67 inverted5.67/5.96/5.89px(notGT). 구성요소경로median no-mask .20~.21s/uppermask.33~.34/visibilitymask.44s(two-person)/검출추적IO제외/FPS·실시간미입증.
- 출력6sample시각검토(not38전수): f1205 T2 mask조건무릎13머리부근·뒤집힌팔다리혼동의심. 마스크개선성공채택0. C497관련tests 통과(기존437+새19+PMPose/pose_mask/tracked41), 원자료·prompt재계산·조건boxID·실제입력SHA·집계·보호4SHA감사통과(감사NN0). C output/two_only_refine_v1와audit_v1. 완료stage추가모델로드0 계약. 필요추론세션종료.
- 문헌SAM-pose2seg4.3.2/부록A 음성점일관개선없음·crop악화; BMPv2 3.1~3.3; KPR ECCV24 semanticprompt/ReID(not실행); MIPNet ICCV21 한box다중pose(not실행/공식zoo HRNet표기·models저자로컬symlink라가중치오인금지). BUCTD ICCV23 공식repo/초록/OCHuman testscript확인/17관절의미조건attention 다음우선후보. PDF CVF403/arXiv50MB제한으로전체본문미검토; 공식CoAM Zenodo가중치링크확인하지만webtimeout/429·다운로드/설치/추론0. 제한을 계정승인요구라 말하지말것.
- 다음승인: BUCTD-CoAM W48 official17조건·변환·decoder코드확인/권한있는공식모델접근/격리runtime smoke. currentRTMO조건과논문CID조건다른domain/원benchmark재현X/학습된CTD없이heatmap그리기개선주장X. 심판없는독립선수/회전/겹침자료 확장·소량독립소유권가시성검토. 초기단일카메라 knee+ankle/riskproxy 유지/가려진 회전·힘·임상예방보장X. 논문PPT/UI/운영추적·위험엔진 변경0/단계보고 뒤 다음승인대기.

## 최신 2026-10-03 설치 확인: 전신 flow 영역 RTMW 재추론

- 아래 flow_roi 단계 D 설치 완료. 수동7+4결과폴더113파일48492081bytes/총120파일 C/D SHA일치. C/D각437관련tests 및 topdown각25tests 통과. D설치코드+원D자료로84영역·이력/44prefix/현재RGB입력·matchingbudget·reuse·집계·보호4SHA 재감사통과(C원audit와SHA동일/새forward0). C `flow_roi_installed_audit_v1`은D자료재계산검증 결과. 완료D추론/검증명령 모델load·forward0/잠금정리확인. 실제이번비교198+4frame재추론검증15forward/학습0. 운영승격0/두선수정확도미입증/24개샘플시각검토만. 경기심판선택병목 확인/다음접촉기반pair·재획득우선. 필요한세션모두종료/다음승인대기.

## 최신 2026-10-03 추가: 과거 전신 flow 영역의 현재 RGB RTMW 재추론

- 최신 승인 “다음으로 또 해봐”. 이번 flow_roi 단계 구현·실제추론·C검증 완료, `docs/flow_roi_v1.md` 참조. **최고성능/두선수하체정확도 개선 미입증/운영승격0**. 초기 단일카메라BJJ knee/ankle·운동학·위험proxy 유지. 기존모델 새실행198+검증15forward/학습·다운로드·새영상·새주석0. UI/경고/논문PPT/자동화/백그라운드 변경0. 단계보고 뒤 다음사용자승인대기.
- 신규 flow_roi_pose.py/experiment.py/verify.py/test25. ECCV2018 Simple Baselines ECVA PDF 3.1~3.2와RTMW arXiv2407.08634/고정rtmlib 공식코드 확인. 과거전신flow 영역proposal->현재RGB새pose; 자체구현/not전체논문재현. 기존RTMW dw-x-l ONNX SHA bd033.../vendor03a169... trackedclean/전체Pythonhash보존/RGB/288x384실제graph/133점/공통padding1.25. 모델명최대RTMW-x라부르지말것. maskpose np1.26/cv4.9 준비감사 vs 기존topdown np2.4.6/cv5.0/ORT1.30 추론(패키지변경0/SciPy없는환경분리).
- 동일기존3영상4구간84표본(~.1s/640x360)/RAW RTMO/uppergroup재현/flow79cache. pair전단기존continued어깨폭큰2최초유지 ->경기심판선택오류 실제확인. 두현재slot52frame/한slot8/0slot24(not선수인식률). 각조건112입력/총224요청/동일현재RGB박스재사용26=>198freshforward(단독검출112보다빠르다는뜻X). 과거seed공유RTMO17/currentraw만이력/RTMWarmfeedbackX. flow .25s/min6점·양어깨·lower2/박스각쪽.15확장/minspan32/현재어깨포함/검출면적비.2~2 elsefallback/컷reset/미래0/전파관절측정값승격0.
- 달라진박스86/112(seated34/inverted32/referee8/merged12). 하퇴표시detector/flow76/76,76/76,34/31,18/15 =>204/198. same-labelnear6px12/9(not오류정답/접촉가능). rawlower12 score.797~7.419 모두.3초과/확률X/표시감소영상밖제외때문(notconfidence보류). 상체ownRTMO preference104/104양조건이지만심판까지포함하여선수정확도X. CPU198호출합22.824s/중앙110ms/not전체FPS·실시간속도대조. 모델원좌표새현재RGB/ID·measurementfalse/anglemeasurementsnull/risknull. 원RTMO열은별도모델문맥/notcropablation.
- C437관련tests통과(이전412+신규25)/topdown25통과. infer8+76 실제재개/프레임checkpoint·SHA·잠금. 원자료·보호4SHA/84박스결정·이력재계산/44prefix일치/현재RGB박스budget·reuse index·진단·집계감사통과(감사새NN0/모든84출력재추론X). 첫changedbox1208/11948/949/3738 입력기반4frame별도15forward재추론/좌표score차0(not정답검증). 기존모델·전문가2head·사용자head·이전snapshots불변. D derived flow_roi_packet_v1/compare_v1/audit_v1/reinfer_v1 설치예정/최종설치블록확인.
- 현재4example+3sheet=24/84샘플개발자시각검토만/notGT/전수X/GIF전재생X; config flow_roi_visual_review_v1.json. referee f961+후반심판T14/후반단독심판, merged f3756심판T2+한선수 ->전단pair실패. seated/inverted 팔-다리·상대소유권혼동의심남음. raw상체proxy100%를실제선수성공금지/독립PCK·IDSW·위험recall·오경보·선행시간null.
- 다음승인: 큰어깨둘고정규칙대신 접촉관계/전신연결 기반pair선택·잘못된ID재획득 대조. 심판제외만으로두선수복구보장X/한선수만보이면둘지어내지말것. 그뒤검증pair하체소유권학습/최소독립역할·가시성확인/권한확인새독립선수자료. 동일개발영상문턱맞추기성과주장X/자동proxy GT승격X/부상유도X. 필요세션종료후보고/초심유지.

## 최신 2026-10-03 설치 확인: 인과적 현재 하퇴 메모리

- 아래 causal_leg 단계 D 설치 완료. 수동6+2결과폴더33파일44850170bytes/총39파일 C/D SHA일치. C/D각412관련tests 통과. D설치코드로84결정·집계/44prefix인과성/기존상체·현재원좌표·원자료·flow·보호4SHA 재감사통과(새추론·학습0). C `causal_leg_installed_audit_v1`은D자료재계산검증 결과. 완료Dcompare추가처리·추론0/잠금정리확인. 필요세션모두종료/다음승인대기. 운영승격0/실제두선수복구미입증/25개샘플개발자시각검토만(notGT/전수X).

## 최신 2026-10-03 추가: 연속 현재 하퇴의 과거 flow·지역 외형 배정

- 최신 승인 “이어서 해봐”. 이번 단계 구현·비교·C검증 완료, `docs/causal_leg_v1.md` 참조. **두 선수 하체 정확도 개선 미입증/운영 승격0**. 초기 단일카메라BJJ 선수별 knee/ankle·운동학·위험proxy 유지. 새학습/pose/flow forward/영상/인간주석0. 논문PPT/UI/경고/예약/백그라운드 변경0. 결과보고 뒤 다음 사용자 승인 대기.
- 신규 causal_leg_memory.py/experiment.py/test25. ECCV2018 Simple Baselines 공식ECVA PDF 3.1~3.2 확인: 과거flow 영역proposal+현재pose 추론 아이디어. 이번은 기존현재RTMO후보선택만/영역재추론X/논문재현X. 기존3영상4연속구간×21=84 표본(~.1s/640x360)/RAFT79cache 재사용/이전21sparse영상과다른자료/독립평가아님.
- 기존 upper grouped84 정확재현. 공유pair는continued 어깨폭큰2ID 최초유지/둘모두만료or컷reset/선수·심판판별GT아님. 현RTMO한skeleton내 kneank>=.3/길이4px/currentcoords불변; complete-link6px 후보클러스터 공동4행 Hungarian/NULL1/margin.15. 실제다리구분보장X/원hip회색문맥만. flow과거→현재양점필요/거리어깨폭.45/공백.25초/3연속확인/실패streak0. flow_appearance 현재shank7원반경5 HSV128/Hellinger.65/비용motion.75+appearance.25/학습embedding아님. 비paircontinued소스제외/모호소스존재. tentativehistory허용/초기오류강화가능. 보간·과거좌표출력0/공식hipanglenull/ID·measurementfalse/risknull.
- frame_group vs flow_memory vs flow_appearance 출력하퇴 seated17/10/12, inverted45/18/17, referee21/7/7, merged4/0/0 ->총87/35/36. pair존재63/84(not인식률),양쪽pair표시12/1/0. **출력개수정확도X/전체이득X**. frame은3확인없어순수시간ablation아님/외형효과는두시간조건대조. 피부·상대몸·배경섞임/어깨척도·초기pair실패/현재후보누락해결X. 현재25/84출력만개발자시각검토(4example+3sheet/전수X/GIF전재생X), config causal_leg_visual_review_v1.json. 팔-다리의심 시간조건에도남음/컷후pair실패. 독립PCK/IDSW/오경보/선행시간null.
- C412관련tests 통과(새25+이전375+flow12). compare1+3구간실제재개/잠금·checkpoint·SHA/84결정·집계재계산/44prefix일치/미래입력의존X/상체원결과·현재원좌표·원자료·flow·보호4SHA감사통과. 감사는재현성과인과성notID정답. 코드6snapshot/전이dependency전체독립bundleX. D derived causal_leg_compare_v1/audit_v1 설치 예정/최종설치블록확인. 기존모델/전문가2head/사용자head/운영설정불변.
- 다음승인: 같은후보보류·같은영상문턱조정반복중단. 과거전신/flow의선수별proposal영역+현재RGB새pose추론 vs detector-only동일모델·예산대조. flow위치측정값승격금지/선수pair실패와관절누락분리/최소독립소유권·가시성검토/권한확인새선수자료. 실제위험경고임상주장X/부상유도X. 현재필요세션종료 후 보고.

## 최신 2026-10-03 설치 확인: 골반-하지 연결 대조

- 바로 아래 body_chain 단계 D 설치 완료. 수동7+5결과폴더254파일19854648bytes/총261파일 C/D SHA일치. C/D각375관련tests 통과. 설치D코드로85packet/원weak64/30fold/OOF·모델export·문턱·graph결정·집계·보호파일SHA 재감사통과(추가fit/pose0). D완료compare명령추가decode/fit0. 설치diagnostics의실패분해/영상출력/보호SHA/코드 원C결과동일(input경로만D달라별도C installed_diagnostics보존). C installed_audit/diagnostics는D자료재계산(not새모델실행). 비교000앱열기queued/not화면확인. 모든필요세션종료. 다음승인대기/운영승격0/실제두선수복구미입증. 약한ViCoS접촉자료는HeelHook전용GT아님/동시표시frame0도성공확정X.

## 최신 2026-10-03 추가: 현재 골반-하퇴 연결·경로·graph 대조

- 최신 승인 “이제 이어서 또 해봐”. 이번 body_chain 단계 실행 완료, `docs/body_chain_v1.md` 참조. 초기 단일카메라BJJ 두선수 knee/ankle/운동학/위험proxy 유지. **일부clean weak이득, 가림악화/실제두선수복구미입증**. 운영모델/UI/위험경고/논문PPT/자동화/백그라운드 변경0. 다음승인대기.
- 신규 body_chain.py/experiment.py/diagnostics.py/test30. CVPR2017 PAF 저자arXiv초록/NeurIPS2017 AssociativeEmbedding공식초록 참고(이번CVF403). 공식PAF/embedding재현·벡터필드/end-to-end학습X. 현재 골반peak3(.05/NMS3)+이전slot6shank ->최대18triplet. 특징기존23+hip7=30 nodes vs+edge21=51(상체map중심-hip/hip-knee/knee-ankle 경로7 frozen특징). uppermap중심은관절아님/직선실제표면검증X. 원관절정수peak그대로/새poseforward·update0/영상0/인간답0.
- 3점weakweights전부1만label/각자target4px근접양성/미주석-1제외. 기존14원본/반전·가림동일image그룹/oldhold2 fit·문턱제외/선수독립X. 2522반복후보행218weak양성. sklearn격리1.5.2/LR C1/scaler/imageweight/seed1003/LOGO14+final2조건=실제30fit. head이미같은14학습/OOF전체독립X. 문턱nodes.5/edges.6(사전grid OOFweakprecision.8+support12). TP139/172 vs131/156/Brier.03508/.03468(이전2관절라벨과분모다름). safeJSON확률미독립보정/임상prob아님.
- local각shank최고hip로marginalize후6개전역열거/정확한globalhip최적화X. hipNULL포함대안margin.05 미만이면proposedhip보류/공식hip항상null/관측false/ID·measurementfalse/risknull. oldtorso원출력동일/nodes/edges/edges+thighgraph 비교. graph 같은확신hip+knee1.5 경쟁, 한점접촉허용/불확실hip추가경쟁X. 기존same-shank중복/margin.05 유지. 실제다리구분보장X.
- weak4px miss포함kneank: hardclean old40/nodes44/edges42/graph42 of88, synthetic33/36/32/32; oldholdclean23/23/24/24 of28, syn18/18/13/13. fulltripletweak 상한hardclean37/44,syn33/44; graph출력20/16. hardclean진단44 raw없7/localhip손실3/NULL10/모호4/weak근접20; syn raw없11/local1/NULL12/모호4/근접16. 원시후보만부족한게아님(weak자료내결론). graph는easy2slot만변경,contact/hold0/영상edges동일 ->운영승격X.
- 실제21frames outputshanksold12/nodes9/edges6/graph6, 모두양조건표시1frame이나장면다름/정확도X. K2f60 edges에B추가(not검증성공),c2f2088보류증가,ONEf4995회색상체골반횡단오연결의심,경기심한가림미해결. 21개7sheet 개발자전수시각검토(not전문가GT) configs/body_chain_visual_review_v1.json. 독립PCK/IDSW/경고recall/오경보/선행시간null.
- C375관련tests통과(신규30). packet8+77/fit3+27/compare8+77 실제재개,85packet/원weak64/30fold/export/threshold/결정graph/집계/보호파일SHA 감사통과(추가fit/pose0/재학습감사X). Dderived body_chain_packet_v1,fit_v1,compare_v1,audit_v1,diagnostics_v1 설치 예정/최종블록확인. 기존모델/전문가2head/사용자head/SHA/snapshot불변. 필요한세션종료후보고/다음승인대기.
- 다음은같은정적score·제약반복만하지말것. 기존연속구간에서가리기전선수별연결을유지하는causalassociation/사람별지역특징/두선수선택대조. 21sparseframes는temporal시험X. 컷·가림·ID보류/미래0/자동GT0/전수답지요구X/최소독립소유권·가시성/권한확인된다양한선수자료. 초기주제변경X/부상유도X.

## 최신 2026-10-03 설치 확인: 상체 관계 점수 보정

- 바로 아래 shank_quality 단계 최종 D 설치 완료. 수동6+결과4폴더247파일12284719bytes/총253파일 C/D SHA일치. C/D각345관련tests통과. D설치코드+원자료85packet/원weak64/30fold/점수배정집계/보호SHA 재감사 통과. 추가학습·pose0/완료compare명령추가decode0. C installed_audit는D자료재계산(not모델실행). 비교006 앱열기 queued/not확인. 필요한세션모두종료. 다음사용자승인대기/운영승격0/실제두선수하체개선미입증.

## 최신 2026-10-03 추가: 약한 하퇴 신뢰도·상체 관계 보정

- 최신 승인 “다음도 이어서 해봐”. 이번 scorer 단계 완료, `docs/shank_quality_v1.md` 참조. 초기 단일카메라 BJJ 두선수 무릎·발목/운동학/위험proxy 유지. **같은선수 보류 weak지표 일부 개선, 실제 두선수 복구 미입증**. 운영모델/UI/위험경고/논문PPT/예약/백그라운드 변경0. 다음 승인 대기.
- 신규 `shank_quality.py`/`shank_quality_experiment.py`/tests25. ICML2024 On the Calibration of Human Pose Estimation 공식초록 확인, confidence학습 문제의식참고; CCNet재현/독립확률보정/가시성확률 아님. 기존 early96포즈·원시heatmap·frozen특징·uppermaps 고정/새poseforward0/새pose업데이트0/새영상0/인간답0. 격리 C output/sklearn_runtime_v1 sklearn1.5.2/joblib1.4.2/threadpoolctl3.5.0 설치, 기존venv변경0.
- 공통후보 floor.05/peak3/NMS3/slot6/길이1px/영상밖공통제외. floor_only는 기존rawmean-.3+.2contrast; quality는12히트맵특징LR; torso는+11현재상체pooled cosine/거리 관계. quality vs torso만 상체추가대조. 배정NULL0/exclusive양점1.5/margin.05 고정/원정수좌표/hipnull/measurementfalse/IDfalse/risknull. coarse상체표현이며 실제골반-하지연결학습X/좌표중복0이진짜다리구분보장X.
- 기존14원본훈련(반전·가림그룹동일), 두관절weight1만약한후보라벨/자기target각4px이내양성/미주석-1제외. 1206행206양성(독립표본X). image균형weight/scaler/LR C1 lbfgs1000 seed1003. scorer-only LOGO14+final 각각2모델=실제30fit. 고정포즈head도같은14이미지학습했으므로 OOF전체독립X. oldhold2 fit/문턱선택제외/선수독립X. 두문턱.6 사전grid/OOFweakprecision.8+support12기준. OOF quality114/136 Brier.06654 vs torso130/152 .06023; 임상신뢰도나배정후보장X. 안전JSON계수추론/pickle0.
- weak4px miss포함점: hardclean floor39/quality34/torso40 of88, synthetic25/20/33 of88; oldholdclean20/19/23 of28, synthetic13/16/18 of28. 기존ownership oldhold18/15. torso 쉬운clean82<quality87/124로전면개선X. 실제video21 출력하퇴floor10/quality5/torso12, 양쪽조건frame1/0/1, 좌표중복0. oldownership8/0/0. 유일양쪽frame c2JcG8fy18g2088도소유권혼동의심/정확도아님. 21개7sheet개발자전수검토/전문가GT아님.
- Dderived 예정 `shank_quality_packet_v1`,`shank_quality_fit_v1`,`shank_quality_compare_v1`,`shank_quality_audit_v1`; 당시snapshot/SHA/packet8+77/fit3+27/compare8+77 실제재개. C345관련tests통과. 감사85packet 원자료/원weak64/특징/30fold/OOFexport/threshold/decision/집계 재계산통과(재학습아님), 감사추가fit/pose0. 보호원모델/전문가2head/사용자headSHA변경0. 설치후D동일검증 예정, 최종추가블록확인.
- 다음승인: scorer만반복하지말것. 두선수선택+상체-골반-하지소유권연결/사람별지역특징/인과적영상연속성 후보; 팔연결/동일다리분할/원시후보상한 별도평가. 최소핵심원본 소유권·가시성 검토(not전수답지/자동GT). 독립PCK/IDSW/위험경고recall/오경보/선행시간null/부상유도X. 필요한실험세션종료 후 단계보고.

## 최신 2026-10-03 추가: 현재 히트맵 공동 하퇴 배정

- 최신 승인 “오케이 이제 그 다음으로 가봐”. 이번 공동배정 단계 완료, `docs/joint_shank_v1.md` 참조. 원래 단일카메라BJJ 두선수무릎·발목/운동학/위험proxy 유지. **중복제거 구현됐지만 실제 두선수 하체복구 개선X**, 운영승격/UI/위험경고/논문PPT/예약/백그라운드0. 다음 승인 대기.
- 신규 `joint_shank_decoder/experiment/audit/diagnostics.py`+test19. CrowdPose CVPR2019 복수후보/전역배정 개념참고,저자repo/검색본문확인,CVF재열기403;공식SPPE/학습graph/AlphaPose재현X. 기존PAF/offline미래graph와달리early동일현재heatmap/미래0.
- A-L/A-R/B-L/B-R shank무릎발목2점,peak3/NMS3px/score.3/후보6,길이1px미만제외. 양점모두거리<=1.5면중복제한/한점접촉허용. independent/exclusive/ownership 상대반응.2 비교,대안margin.05/NULL0/최대7^4열거. 전조건같은후보/영상밖공통제외. 실제관절관측이나물리연결GT아님/확률미보정/hipnull/각도경고0. 정수coords원형보존/DARK없음,실제vendorcodecactivation192x256/(47,63)역변환확인(size-1일반식아님).
- 새학습0/새영상0/인간주석0/fullbackbone0. 이전early96checkpoint+32clean/synthetic64에서suffixbatch2/headbatch2각64회만weakheatmap저장. 기존3영상21/17eligible/4보류rawearlycache재사용영상pose0. weak64+video21=85비교,8+77실제재개/85재계산출력일치/243decoder재계산. 기존weak라벨64일치/원early지표정확재현. CPUcached3decoder중앙5.62ms(not전체실시간).
- 영상독립14하퇴/두조건사람모두3frame/중복쌍4 ->exclusive7/0/0 ->ownership8/0/0. **누락증가,정확도아님**,공동배정운영채택X. eligible17중8하퇴후보0,6frame양쪽조건후보있으나확신부족. 모든identity/measurementfalse/risknull. 21개/7sheet개발자전수시각검토(not전문가GT).
- hard약한kneank분모88:clean within4 independent28/exclusive26/ownership36,synthetic16/16/22,보류miss포함. oldimageholdoutclean18/28/synthetic15/28조건동일(선수독립아님). 제한pool하퇴접근가능상한clean23/44/syn14/44. 원strongestpeak약한radius4내clean68/88/syn65/88 중score<.3인15/28점 ->amplitude신뢰도문제/낮추면실제복구된다는증거X.
- Dderived결과 `joint_shank_weak_heatmaps_v1`,`joint_shank_compare_v1`,`joint_shank_audit_v1`,`joint_shank_diagnostics_v1`. 마지막review_queue는양쪽후보6원본만/답0/overlay정답안내없음/실패기반개발triage비독립. 기존원본가중치/전문가2head/사용자headSHA동일. snapshot/progress/SHA보존,완료확인추가추론학습0.
- 다음은상체표현보존+점수·위치/가시성보정/몸통-하퇴관계학습대조. 같은후처리배정만반복해중복0성과로쓰지말것. 최소독립핵심장면소유권/가시성검토필요/전수답지요구X/자동GT승격X/숨은관절확정X/부상유도X. 독립PCK/IDSW/위험경고recall/오경보/선행시간null.
- 최종D설치검증: 수동7+4결과폴더315파일45284961bytes/총322파일C/D SHA일치. C/D각320tests통과/D원자료85감사·보호SHA통과/비교snapshot완료확인추가배정·추론·학습0. C installed_audit는D재계산감사(not모델실행). 필요한세션모두종료/다음사용자승인대기.

## 최신 2026-10-03 추가: 이른 상체 결합 실제 학습·대조

- 최신 사용자 승인 “그다음으로 가봐”에 따른 이번 단계 완료. 원래 단일카메라 BJJ 두선수 무릎·발목/운동학/위험proxy 목표 유지. 논문/PPT/예약/백그라운드0, 운영 모델/UI/위험경고 승격0. 결과 보고 뒤 다음 승인을 따른다.
- `docs/early_upper_v1.md`에 문헌·설계·실행·약한 개선과 실제 영상 실패 정리. MIPNet/TokenPose 공식 저자 자료 참고, 이번 CVF 재열기403/저자README확인. 공식모델 재현이나 관절토큰 추가 아님. 원본 backbone은12block VisionTransformer384/192tokens/CLS없음. 기존 adapter를 zero-based block9 앞에 넣고 고정 마지막3block/ln/head 통과. backbone gradient는 없음/adapter입력gradient만 허용.
- `early_upper_conditioning/experiment/video/audit` 및 tests15 신규. 기존 ViCoS16원본/train14/oldholdout2/flip32쌍/weak approval·label·split·cutout 불변. 새64 full backbone+64suffix replay 기존특징정확일치. head+adapter2663191params/seed1003/각96step/spatial.0005. late/early_zero/early_prompt 3조건+direct재현96 총384update. early48+48/direct96의학습head/adapter/optimizer/손실이력정확일치(시간제외), 새late는이전spatialocc96과정확일치.
- 하체weak peak거리 hardclean/hardocc/oldholdclean/oldholdocc: base5.90/6.65/2.24/2.24, late6.71/6.71/2.24/2.53, zero4.06/4.12/3.00/3.64, early1.41/1.41/1.00/1.41. hardclean weak own preference late54/112,zero56/112,early92/112. **독립 정확도 아님**, 작은동일선수weak자료단일seed. 계산CPU4 update중앙 late58.27ms/early96.14ms(notFPS/전체추론). 조건위치변경으로특징통계/gradient도달라져순수연산량동일아님.
- 신규ONE Tonon-Aoki `aX0xVlO-MjU`,500s/12489frames/17585560bytes,D derived `early_sources_v1`;중복`dhziGnwMcLk`독립표본제외. 새6고정비율+원본검토후학습출력전후반.90/.94/.98 표적3(not무작위). 기존12+새9=21/3영상;출처계열ONE중복가능/권한미확인/훈련0/컷간추적0. config `early_sources_v1.json`/`early_visual_review_v1.json`.
- 기존RTMO12cache재사용+새9forward,상체어깨폭큰2후보17/보류4(not17/21인식률/선수판별기아님). 영상prefix17 full backbone+17suffix replay,head batch2 비교85/suffix51. 학습+약한평가head batch2 총960/suffix736(재개초기평가포함). 이전9eligible base/late원시heatmap정확재현,zero두행동일/prompt교환출력교환. 모든identity/measurementfalse/risknull.
- 최종 `early_upper_audit_v2`: audit/SHA/snapshot/21개정리된개별그림/7sheet. 초기C auditv1중간보존,최종v2사용. 개발자전21시각검토(notGT): early같은다리중복일부감소하지만문턱이상표시도감소;팔-다리연결/합침/상체밖/심판선택여전. pairedscore>=.3 coincidence base80/80,late41/49,zero52/52,early23/35;분모감소/접촉가능/확률미보정이라정확도·coverage개선으로금지.
- 회귀301tests C통과(신규15). 최초혼합300검사기존Harmony numpy._core의multiarray없는호환오류2;기존np.core.multiarray fallback만수정/allowlist확대0. NumPy2자료16+새호환1통과. 원본모델/전문가2head/사용자identityheadSHA이전동일. 기존snapshot변경0.
- 다음: 조기상체조건을후보로보존하고동일다리중복경쟁을다루는공동소유권배정대조+최소독립핵심프레임평가. 상체전단선수/심판/관중선택별도해결. 전수답지요구금지/자동예측GT승격금지/숨은관절확정금지. 독립PCK/IDSW/경고recall/오경보/선행시간null,부상유도X. 같은late소규모학습만반복하지말것.
- D설치검증: 수동11파일+8결과폴더382파일698941998bytes,총393파일C/D SHA일치. D에서도301tests/원보호SHA/전체감사통과. 학습·영상당시snapshot완료검증추론·최적화0. 첫학습snapshot기본권한은D잠금파일권한으로시작전실패,승인권한재검증성공. C `early_upper_installed_audit_v1`은D자료로감사재계산결과이며모델실행아님. 필요한세션모두종료/다음승인대기.

## 최신 2026-10-03 추가: 새 자료·실제 겹침 학습·공간 손실 대조

- 최신 사용자 승인: 새로운 방향 학습/계속 문헌 및 영상 탐색/다양성·정확도 발전, 초기 단일 카메라 BJJ 선수별 무릎·발목/운동학/위험proxy 목표 유지. 이번 개발 단계 실제 실행 완료. 예약/백그라운드 작업 생성0. 논문/PPT 보류. 이번 결과 보고 후 다음 단계는 사용자 지시에 따른다.
- `docs/contact_learning_v1.md`, `config/contact_research_registry_v1.json`에 문헌/실행/실패/다음 설계 후보 정리. **추적·하체소유권·부상전경고 독립 정확도 향상 미입증**. 운영 모델/UI/위험경고 승격0. 자동좌표나 가림을 GT로 변경하지 않음.
- 문헌: UniFrame ECCV2022 원문/저자코드, OR-POSE arXiv2501.02773 원문HTML, HamiPose CVPR2026 1차검색본문(전문재열기실패/공식실행0). 관련WACV2026 PDF403. 이번은 영감 받은 자체 약한 실험이며 공식전체모델/EMA teacher/스타일변환/자세prior/Hamiltonian 재현 아님. 자연가시성 정답 없으므로 가시성 curriculum 생성X.
- 새 `contact_pose_learning.py`, `spatial_weak_loss.py`: 마스크없이같은RGB/상체조건, frozen backbone+학습head/adapter2663191params/BN고정/seed1003. 기존쉬운10이미지+마스크만실패6이미지=16원본/32이미지내사람인스턴스(32고유선수아님). 기존관절소유권배제8장유지. 기존이미지holdout0107048/0204401그대로(선수독립아님), train14. 원본/flip32쌍, lower약한점360/body1006반전포함. 기존clean20feature재사용+hardclean12/가림32=44새backbone. 하체작은meanRGBcutout32개/상체prompt영역보호,자연가시성미확인/발추가6채널weights0. 원래마스크/weak승인파일변경0,이번별도weak최적화경로.
- 5조건 각96update: easy_clean/contact_clean/contact_occlusion/contact_spatial_clean/contact_spatial_occlusion, matchedinitialhead+adapter같음. 공간손실.0005/temp.05 탐색값,Gaussian관절별공간목표+logsoftmax/MSE/weakranking;처음3조건결과후추가한탐색조건not사전등록. 실제480+중단재현96=576optimizerupdates. contact_occlusion48+48와별도direct96의head/adapter/optimizer/표본손실이력정확일치(step_ms제외). 새학습 source ViCoS localNC CC BY-NC-SA4.0만/새YT훈련0/새인간주석0.
- 감사하체약한peak거리(heatmap48x64격자중앙/notGTaccuracy): hard6clean 학습전5.90/easy7.51/contact8.57/occ8.60/spatial6.96/spatialocc6.71; hardsynthetic전6.65/7.21/7.21/7.07/6.96/6.71. 기존보류clean모두2.24, synthetic전2.24/2.92/3.08/3.00/3.00/2.53. 마지막이새학습조건중일부낫지만원본기준보다확실개선X,손실하락이위치개선아님. 단일seed/작은biasedweak자료,예방/실시간성능증거아님.
- 새YT `K2-kYHZA0jg`(TheB-Team,CraigJonesHH세로20s,806632bytes),`c2JcG8fy18g`(BJJHacksTV,32subs편집696s,43081637bytes). 480p이하공개연구사본/접근우회0. `config/contact_sources_v1.json`,D derived contact_sources_v1. 같은BTeam누수풀/인물중복가능,학습·재배포권한미확인/학습대상X. 고정10/25/40/55/70/85%각6새고유12frame. normal초크등도포함/컷간추적X/한프레임단일카메라.
- 새 `contact_pose_probe.py`: 현재RTMO상체group후어깨폭큰2후보제안(선수/심판분류기X/정답ID아님),같은currentcrop/features/anchors에서base/easy/contact/occ 비교. v3는spatial조건. 각12관측9미검증pair/3상체부족보류(not9/12정확도). 총24RTMO/18backbone/90headbatch2forward(180predsamples). 세로후반화면밖상체/팔을다리로오인/동일다리중복/관중및선수혼합남음. 모든출력신원·측정false/risknull. probev1 ORT미설치실패0infer보존,v2/v3기존격리ort_directml_runtime_v1 ORT1.24.4 CPU사용/기존패키지변경0/GPU·실시간개선주장X.
- D설치완료 derived: contact_pair_features_v1;contact_head_easy_v1;contact_head_clean_v1;contact_head_occlusion_v1;contact_head_occlusion_direct_v1;contact_head_spatial_clean_v1;contact_head_spatial_occlusion_v1;contact_new_video_probe_v1(실패);v2;v3;contact_learning_audit_v1. 각code/checkpoint/SHA/snapshot보존. 과거캐시/3학습/v2후spatial/probe박스검사등코드추가되어현재코드와과거provenance다름정상,각당시snapshot재개. 완료검사는무최적화/무추론.
- 새 `contact_learning_audit.py`: 32약한캐시/holdout배제/상체프롬프트원천/원파일SHA/완료5+대조1초기값·용량·head변경/48+48재현/두비교source·pair재산출/원시heatmap동일base2출력·promptswap검사통과. 8sheet/24실행프레임개발자시각검토완료not전문가GT. 관련211tests C통과(새16). 기존MaskPose/전문가2head/사용자headSHA이전동일. 추가큰학습/운영승격X.
- 다음: 같은lateadapter/head의작은학습반복보다상체조건을더이른features에결합/두사람동시디코딩과실제HH소유권학습자료대조. 아직구현안함. 새자료권한·선수세션누수그룹/정상구간·가림구도다양성유지. 전수답지최소화하되소수독립소유권·가시성/전문가2원본사건검토필요,그전정확도/오경보/선행시간null. 부상유도X/보이지않는관절·3D회전부하추정치를관측GT로만들지말것.
- 최종설치: 코드4/tests2/config2/docs1/RESUME1 총10파일 및11실험폴더428파일876153354bytes C/D SHA일치. 기존RESUME본문개행정규화동일확인. C/D각211tests통과. 최초D시험은이전4tests가D/tests에있어path누락ImportError였고 PYTHONPATH tools/two_athlete+tests로해결,코드실패아님. D당시snapshot cache1/학습6/probe2 완료검증통과,새추론·update0. 필요한세션모두종료. 비교이미지Codex열기는queued결과라사용자실제표시확인이라고주장하지않음.

## 최신 2026-10-03: 문헌 기반 다리 가설·영상 대응·신체 부위 대조

- 최신 사용자 목표: 선수별 무릎·발목 안정 추적/시공간 운동학/위험 동작 탐지. 논문을 다시 검토하고 현재 기술을 발전. 논문/PPT 제작이 아니라 구현·동일입력 비교 우선. 이번 단계 완료 보고 후 다음 사용자 지시를 따른다.
- `docs/limb_motion_semantics_v1.md`가 이번 설계/문헌/실행/한계/재개 안내. 핵심 결론은 **전체 추적 정확도·두 선수 소유권·부상 전 경고 향상 미입증**. 운영 기본 모델/UI/위험 경고 활성화 변경0. 새로운 가설을 정답이나 관측 확인으로 승격하지 않았다.
- 문헌: WACV2024 Rethinking Visibility/HUPOR ECCV2022의 명시적 관측·가림 구분(모델 실행X), Simple Baselines ECCV2018의 영상 대응 연결 개념(우리 구현, 공식 추적기 재현X), RAFT ECCV2020 공식 TorchvisionSmall C_T_V2 실제 CUDA, SCHP TPAMI DOI2020/arXiv1910.09777 저자7부위/Pascal-Part 모델 실제 CUDA. Sapiens2 소스·라이선스 검토만: 생체정보/민감건강정보 용도 관련 확인 필요로 모델 다운로드/forward0. `output/sapiens2_runtime_v1` Transformers5.18.0 격리설치/import만 성공, 모델 사용 성과로 세지 않는다.
- 새 `limb_hypothesis_tracker/experiment`는 기존 상체 그룹/임시ID에 복수 원시 다리 가설을 시간 연결. 무릎·발목+가능한골반을 동일 현재 원시source에서 선택, 부분가설 지원/골반없으면각없음, 원시검출없는관절생성X, 포인트평균/후보간조립X, 3관측확인/.25s공백/대안여유/샷초기화/전체하퇴중복보류. 흐름점은 이동 prior만, 측정·선수ID는미검증. 기본 candidate_filter=None으로 기존동작보존. 별도필터가아닌경우 과거RAFT조건84정확히재현확인.
- 같은 기존3영상4구간 각21관측/stride3 총84/640x360/개발용. 기존 RTMO84캐시/상체ID/원본PTS/컷(3762앞)고정, 포즈forward/학습/새영상/인간주석0. all-person임시ID에는심판/관중포함. 2선수 정답아님. D `limb_hypothesis_v1`: 기존 완전가설35/60/21/13(total129), 시간만33/51/9/1(total94), LK36/20/6/0(total62). D `limb_hypothesis_raft_v1`: RAFT36/35/10/0(total81). 기준선부분2/새부분0. 상대후보증가는정확도X.
- D `raft_flow_v1`: 79샷내인접쌍/158방향/FP32/RGB원본/12update/batch2. 공식weightsSHA01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27. 실제CUDA RTX5070LaptopGPU/Torch2.11+cu128/Torchvision.26. batch2중앙50.50/p9553.64ms,peakTorchallocated376MB. 호출79+warmup3=82. 전처리/전송/CPU복사포함,포즈/추적/카메라/저장/표시제외. RAFT gate FB1.5px/LK FB+광도서로달라순수core인과효과확정X. 미래프레임X.
- 새 `body_part_semantics`, `schp_inference_adapter`, `schp_parts_probe`, `limb_parts_experiment`, `limb_motion_audit/evidence` 및관련tests. SCHP 모델/원본MIT/LICENSE/9소스보존 D models/schp_pascal_part. commit eb84c432cc697f494d99662a05f2335eb2f26095; 모델267422621bytes/SHA3b03d343c39fb0696f75d45c44c67b2fc23f5d0bf0925a82c0465e415799fa85(상류게시전체SHA없음,저자공개Drive다운로드후고정). 66717246파라미터strict로드,실제eval. 원본InPlaceABN평가 abs(weight)+eps/running-stat 계산식Windows추론포트,학습/공식C++빌드X/bitwise동등성미검증. 공식BGR정규화/512입력/affine역변환사용. Sapiens와혼동금지.
- D `schp_parts_v1`: 사전정한0/10/20인덱스/4clip=12관측. D `schp_parts_sequence_v1`: 동일12파일SHA캐시재사용+새72forward=84. 하퇴내부5점/팔softmax>=.6&다리<.25면incompatible_arm_surface보류,다리>=.5는unverified지지. thresholds고정탐색값/확률미보정/정상다리위팔도해당가능. 492원시하퇴가설=336leg지지/106미확인/50팔충돌,정답50오류가아님. 단일프레임분할중앙69.65ms/p9573.92,새72중앙69.96ms/p9574.02. 전처리/복원포함,포즈/추적/표시/카메라제외. peakTorchallocated494MB. 모델84+2실행warmup6=90회. 이번총신규GPU호출172=RAFT82+SCHP90,새포즈0.
- D `limb_parts_ablation_v1`: 같은원시포즈/상체ID/RAFT에서부위검사하나추가. 상체사용가능479가설중50보류. RAFT+parts 완전가설43/31/10/0(total84) vsRAFT36/35/10/0(total81). 교육+7,역자세-4,경기0,정확도상승아님. 골반의심/팔다리오인/분할자체오류/심판+선수혼합남음. 모든관절측정false/소유권미검증;검토각은2Dproxy일뿐/발목점하나로발각·축회전·인대부하불가. 운영승격X/임상경고실행X.
- D `limb_motion_audit_v2/audit.json`: 496artifact SHA/84기준선일치/496출력가설1488같은현재source점/79샷내양방향쌍/479부위판정50보류/12캐시완전일치검사. 조건간중복집계포함/정확도검증X. D `limb_motion_evidence_v1`: 교육1220/1259후보증가,역자세11951감소,경기3756실패,4비교그림+개발자시각관찰. 12접촉시트/84관측시각검토완료;독립전문가주석아님.
- 회귀141tests통과(C). 최초CUDAvenv에SciPy없어preflight실패했고격리C `output/ort_directml_runtime_v1` SciPy를sys.path추가하여해결,기존패키지변경0. 기존maskpose는CPUtorch2.1.2/NumPy1.26.4/OpenCV4.9.0로연결실험/감사,tracking CUDA는NumPy2.4.6/OpenCV5.0.0로RAFT/SCHP. 캐시후처리수ms를실시간전체성능으로쓰지말것;현재분할+RAFT추가비용때문에오프라인실험이며이전전체재생134~158ms도별도조건. 누락/가림0을안전0으로주장금지.
- 모든완료실험각당시코드snapshot/checkpoint보존. 현재코드와과거contract다를수있으므로해당폴더snapshot사용. 완료runner해시검증은무추론,중단checkpoint이어가기. `limb_motion_audit.py`최신은v2감사범위이며v1은이전부분검사보존. 보호MaskPose/전문가2head/사용자identityhead SHA이전동일확인.
- 다음 성능 단계의 근거: 단순시간연결/후처리만반복하지말것. 원시검출의팔·골반오인/2선수합침을해결하는BJJ도메인특화검출·명시적가시성·소유권학습/독립시험이필요. 자동분할/추적출력을정답으로맹목학습하거나최선/SOTA/부상예방입증이라쓰지말것. 전프레임답지대신소수핵심프레임소유권·가시성/전문가2명원본blind사건시작끝·대상다리/정상구간완전검토로최소평가. 출처·선수·세션분할,가시성별PCK/IDSW/coverage+사건recall/오경보/실제출력선행시간. 위험동작유도X. 사용자새지시전새대규모학습/UI변경X.

- 최종 D설치검증: 새코드10/tests4/문서1/RESUME1 총16파일C/D SHA일치. 이전RESUME 본문을문자단위개행정규화동일검사후최신블록만추가. C/D각141tests통과. 설치D감사v2동일통과;RAFT/SCHP84/부위대조완료runner당시snapshot및현재코드로무추론검증완료. 필요한실행세션모두종료. 다음단계승인지시대기.

## 최신 2026-10-02: 실시간 경고 가능성과 논문 결론 검증

- 최신 사용자 목표: 단일 카메라에서 다치기 전 유용한 경고, 기존 방법 대비 장점 입증. 논문/PPT 작성보다 실제 성능 결론 우선. 이번 판단은 아래 이전 단계의 다음 제안보다 우선한다.
- `docs/extension_warning_v1.md`에 구현/실측/독립 평가 계획 정리. 현재 **부상 전 경고 정확도 향상 미입증**, 선수/하지 소유권 미해결. unsigned2D 무릎각으로 과신전 또는 HeelHook 회전 부하 확정 금지. 주제 자동변경 없음; 신전 접근 검토신호는 HeelHook 위험 전체와 별도.
- 신규 `extension_warning.py/probe/realtime_replay/audit`, `rtmo_latency_benchmark/device_benchmark`, `test_extension_warning.py`. 인과적 과거각속도/짧은예측, dwell/hysteresis, ID/shot/gap/stale 보류, latest-only 큐, 늦은 경고를 조기성공으로 세지 않는 event_metrics. 임계170/165도 및0.25s는 시험값not의료기준. 완전독립정답 없으면점수null. 마지막비유한평가창/문자열정답승인거부추가; 과거snapshot과코드hash차이정상.
- D `extension_warning_shadow_v1`: 기존84관측/404group-leg/각도275/각도양성6frame-leg,정적shadow1event/예측shadow3event. 실제운영404전부unknown/0경고/coverage0. 경고0을성공으로주장금지. 전문가정답없음/정확도·오경보·유효선행시간null. shadow3=부상3건아님. 입력은기존3영상4짧은개발구간/stride3,독립시험아님.
- `rtmo_latency_abba_v1`: ORT1.30 CPU기본187.12ms vs4threads332.46ms 중앙값;4thread채택안함. `rtmo_device_abba_v1`: 격리ORT1.24.4/동일옵션CPU329.07ms vsDML047.21ms,p95각462.67/57.47,24표본각48회. 후보수동일/최대순서대응좌표차.00309px,GT정확도아님. adapter0실제GPU명/전체노드배치미확인. 두런타임CPU값혼합비교금지.
- `extension_realtime_replay_v1/v2/v3`: 실영상PTS속도표본재생,미리decode/카메라·표시·음향제외. 처리63/71/62 out84,drop21/13/22,중앙153.38/134.08/158.19ms,agep95268.72/236.45/273.47ms. v2/v3추론시간97.56/98.11%. 실시간완성아님/고립47ms전체시스템재현안됨. v2복합설정gc/CPU보조1thread/spinningoff효과인과확정못함. v1maskpose기본,v2maskpose개선설정,v3topdown동일코드. v2/v3출력시stale면engine.clear보완. 기존모델/UI승격없음.
- `extension_warning_audit_v1/audit.json,evidence.png`: 6폴더257등록artifact SHA/84input회계/404unknown/stale경고차단/단계합 검증. 관련101tests(신규25)통과. 새forward421회=벤치216+재생205(warmup포함),학습0/새영상0/주석0. 재실행은각당시snapshot사용,감사는추론없음.
- 격리추가패키지만 C작업폴더`output/ort_directml_runtime_v1`에설치: onnxruntime-directml1.24.4,scipy1.17.1. 기존venv패키지변경0. 재생v2maskpose NumPy1.26.4/OpenCV4.9.0,v3topdown NumPy2.4.6/OpenCV5.0.0. D CLI실행시이runtime절대경로참조필요.
- 보호MaskPose/전문가2head/사용자identityhead SHA이전동일. 다음은독립사건평가: 전문가2명 원본blind 주의시작/끝·대상선수/다리·판단가능/근거,정상구간완전검토;전관절전수답지요구금지. 기존bjj_pilot interval스키마재사용. 같은backbone에서각도기준선/품질정적/품질예측 비교,오경보·조기사건recall·실제출력선행시간·coverage동시보고. 알고리즘보류도확인가능정답사건에서는miss포함. 분할은선수/세션/출처계열,현재자료는모두개발용. 무리한과신전/부상유도수집금지.

업데이트: 2026-09-30. 프로젝트: `D:\Assign\JIUJITSU`.

## 사용자 진행 조건

- 최신 요청: 논문/PPT/포스터 작성 보류. 사용자 답지 부담을 줄이면서 인식 성능과 계산 효율을 먼저 개선한다. 제출 양식/마감은 아직 없다.
- 단일 **카메라** BJJ Heel Hook, 두 선수 A/B 및 무릎/발목 추적 연구.
- 단계별 결과를 보고한 뒤 사용자 승인으로 다음 단계 진행.
- 최근 사용량 약 20%가 남았다고 했고, 중간 종료해도 이어갈 수 있도록 요청함. 무조건 전체 GPU 영상을 다시 실행하지 않는다.

## 현재 완료

- 2026-09-30 상체시간연결 단계: 기존3영상4구간 각21관측/stride3 총84. 시작18/22/24/25환경표본 픽셀동일4캐시재사용+새RTMO80forward,추론전처리/forward/decode합14.94초. 새다운로드/학습/사용자주석0. 결과는 D upper_sequence_frames_v1,upper_sequence_rtmo_v1,upper_sequence_analysis_v1에직접생성. sourcePTS/해시/코드snapshot보존. 교육1199-1259,11939-11999;ONE931-991,3726-3786. 컷은표본3762앞에서개발자시각검토로수동경계분리(자동컷검출아님/다중시점융합없음).
- 원시vs상체그룹에동일한보수적코/양어깨Hungarian연결(.45s/.8scale/.15margin/3연속확인). 원시임시ID22/16/45/8 ->그룹2/3/26/5;grouped2continued관측19/19/9/6 out21. 정확도/IDSW수/실제2선수성공률아님. 교육상체T1/T2시각적으로안정,경기심판+혼합선수골격안정추적실패/관중검출잔존. 모든84원본/84비교12sheet검토. lowerconflict125/시간경고20group-joint보류,점좌표평균/보간없음,측정전부false/athletepairnull. 상체ID유지만으로하지소유권복구못함. 기본모델/UI승격없음.
- 신규upper_sequence_prepare/tracker/experiment/audit/test18개. 관련76tests pass;offline84x2=168조건재실행완전일치,lower3162slot/원좌표682검증. docs/upper_sequence_v1.md, config upper_sequence_review/observations(관중포함총인원GT아님정정). 기본MaskPose/전문가2head/사용자head해시이전동일. 보고후다음승인대기. 다음은경기실패구간독립2선수몸통-하지가설복구/역할배제검증;같은상체시간연결만반복하거나안정성을정확도라고주장하지말것.

- 상체묶음 D설치완료:코드4/문서2/결과3폴더 총136파일C/D SHA일치. D 관련58테스트pass(신규16포함),완료runner무추론검증,분할/일괄등록118파일+checkpoint동일확인. 기본MaskPose/전문가2head/사용자head기존동일. 단계완료/사용자다음승인대기. 대표D upper_group_v1/case_018.jpg,미해결case_025.jpg. 운영모델/UI변경없음. 같은27후처리재실행불필요.

- 2026-09-30 상체묶음단계: upper_hypothesis_groups/upper_group_experiment/upper_group_audit/test_upper_hypothesis_groups 신규. RMPE NMS/CrowdPose개념참고(공식재현아님),기존환경27RTMO재사용/추론학습다운로드0. 양어깨score.3/폭>=4px,공통코+양어깨max거리/min어깨폭<=.30,코없으면양어깨만,Scipycomplete-link로연쇄합침방지. lower필수3점/.30대조vsupper-only. 대표원본상체score최대/좌표평균없음. 모든원본sourceindex보존,하지가설maxspread>.35를conflict로표시(정답아님/measurement전부false). 양어깨없으면미확인singleton보존. 선수2명선택null/ID추적없음/기본승격안함.
- 27장후보175 ->대조153묶음/upper136묶음,36다중가설묶음/하지conflict27group-joint;정확도아님. 교육6장upper각2묶음/시각적으로각인물상체주변으로정리,하체소유권여전히미검증. ONE3726은2=심판+합쳐진선수영역그대로실패. 전27비교9sheet검토/대표확대. 다음짧은single-shot시간연결+경기선수선택별도검증;하지자가정답학습금지.
- 결과 upper_group_v1(9+18)와 upper_group_direct_v3(실제27일괄)의checkpoint/등록59파일해시정확동일;upper_group_audit_v1 재계산54조건/대표289/하지좌표1950/그룹내쌍65검증. direct_v1Win5중단후재개완료,Cdirect_v2는Win5중단보존;권한승인direct_v3일괄완료. 신규16테스트pass. 문서docs/upper_group_v1.md. D배포및회귀검증은최신설치항목확인. 기존주석/모델/UI변경없음.

- 환경확장 D배포/종료검증완료:266파일C/D SHA동일복사. D코드42테스트재통과, D relocation적용원본9영상/27이미지/172예측artifact/54진단재계산완료. environment_review_v1/portable_plan.json의입력27개모두D경로/해시확인;뷰어등록29artifact확인. 기본MaskPose/전문가2head/사용자head기존동일. 추가다운로드/추론은필요없음. 이번확장phase완료,다음승인대기. HTML실브라우저QA미완료는위한계대로보존.

- 2026-09-29 환경확장: 사용자 추가영상요청에 따라 신규공개3개 w-W0ug7Edag/7k9gz9O2CWE/BUsPuOYclnQ 취득. 같은ONE재업로드jAX2dw5z0IY제외;앞2개Giles공유/독립선수분할금지. 실제640x360(<=480설정),미디어합89,565,455bytes,비디오only,새모델/설치/학습0. 권한미확인/개발진단만/훈련false. 신규18원본샘플6x3;기존6영상36샘플재사용. 각slots0/2/5를출력전고정,9영상27장면,전체화면RTMO640/PAF368 각각27추론 총54. 각9+18재개완료및무추론재검증,직접27재추론대조아님. 수동박스/점/자동ID추적0. 이전조건부MaskPose비교아닌전단후보진단.
- 결과 environment_video_batch_v2, environment_plan_v1.json, environment_pose_v1(rtmo,paf),environment_comparison_v1(9sheet),environment_review_v1(27개별그림/HTML/audit/portable_plan). 신규코드environment_video_prepare/environment_pose_probe/environment_report/test_environment_probe. config environment_sources/visual_review/relocation_v1. docs/environment_expansion_v1.md에전체내역. C한글PNG실패v1보존후이미받은파일재사용v2;Git명령local safe.directory사용/전역설정안함. 기존D모델/UI/원본주석미변경.
- 27비교모두시각검토+새18원본검토. 배경없는교육영상도RTMO중복/혼합,PAF부분누락. ONE3726 RTMO2후보=심판+합쳐진선수영역,두선수성공아님. 기존다른환경도심판/관중/역자세/잘림문제. 후보수/점수/연결수not정확도. 새360p기존720급혼재로환경인과주장금지. 16신규+26기존RTMO/PAF=42테스트pass,172artifact해시/54diagnostic재계산/원본9영상27이미지검증. HTML file URL IAB정책차단으로브라우저검증미완료/우회없음;그림직접확인. 이후짧은단일shot·고화질·상체중복/부분ID+하지공동배정우선. ViCoS6장partialweak학습은아직미실행. D배포시원래C경로/해시를바꾸지말고명시relocation으로D원본재검증/portableplan사용.

- 자료단계 D설치 완료: 신규/갱신 코드7개, 자료3폴더,보고서/설정/README/RESUME 총220파일C/D SHA일치. D 관련134테스트재통과, 실제24후보로더/24NPZ원소동일/감사등록74산출물+source/provenance해시재검증. 모델/주석head이전동일. 이번단계완료/다음승인대기. D contact_packet_v1에모두있으므로재다운로드불필요. 실제학습은0이며추가준비를성능향상으로보고하지말것.

- 최신 자료단계 `docs/contact_data_v1.md`: Harmony02_grappling 미확인아카이브44,070,674,836bytes에서cam01고정24장/48인물 확보. revision3fedb23...,35대응시퀀스중균등8개001/012/023/031/038/044/049/055의10/50/90%. 새code harmony_contact_packet/contact_projection_loader/contact_packet_audit/test_harmony_contact_packet16개; harmony_subset restrictedNPY np._core호환수정(allowlist확대없음). 실제성공Range96,442,331bytes(192MiB상한),전체ZIP미다운로드,원격일괄24완료/오프라인완료검증. 원격강제중단시험아님;합성3+3/6sample산출물동일(summary전송량제외).
- 결과C output/harmony_contact_packet_v1 ->D data/external/harmony4d_v1/contact_packet_v1, output/harmony_contact_audit_v1 ->D derived동명. body12의미매핑576후보/하지288,코얼굴발세부비움,visibility/confidenceNone,groupunresolvedpool,body23로더loss전부0/자동학습거부. 다중시점유래감독/영상입력cam01만. 24전신비교6sheet전체검토,바닥지지전환[6,9,12,15,20]5/나머지19standing_crouched; 관련바닥12=038frame37,15=044frame30;HeelHook전용확인0(not전체archive부재). 모델/학습0/정확도null. 새자료독립평가아님.
- 기존ViCoS pointownership제외8장유지,mask-only6장0004976/0008130/0106471/0206439/0206961/0301625를 vicos_hard_packet_v1에 별도후보화. 원래weak선택body174/lower66,상체>=2두선수6/6이나정확도아님. 기존box/좌표/keep/threshold.5변경없음. approvedweights0이며학습복귀승인아님. 원본/라벨6전부확대검토,closedguard형바닥밀착있지만가림/좌우소유불확실. 신규vicos_hard_packet/test5. config/contact_data_review_v1.json 개발자적합성분류notGT. 다음은이6장관절별불확실성/partialweak입력;서있는Harmony확장우선아님.
- 관련134테스트pass,그중Harmony39는maskpose NumPy1와tracking NumPy2각pass. 사용자답지/전문가주석/모델/UI/환경변경0(공유loader코드호환수정만). 최종D설치/검증결과는배포항목확인. 아래이전조건부학습결과보존.

- 2026-09-28 배포검증 완료: 신규코드7개/보고서/README/RESUME 및 결과12폴더, 총751파일 C/D SHA256일치 복사. D에서관련90테스트재통과, 등록산출물729개 및감사source progress해시 무추론 재검증. 단계완료/다음사용자승인대기. 기존기본모델/UI/주석미변경. 최신판단은아래조건부학습결과이며이전단계의다음제안보다우선한다.

- 최신 2026-09-28: `docs/prompt_feature_v1.md`. 상체 조건부 feature adapter 34,816파라미터 실제 구현/학습. frozen MaskPose backbone+head, 공유 RGB/crop/features에 목표/상대 코·어깨 Gaussian 두 map. 파라미터수/초기값/순서 같은 zero-prompt 대조. 상대 동일 하지 관절 ranking hinge(margin.2,weight.005,distance>=8 heatmap px) 추가. MIPNet 개념 참고이며 공식 MIPNet 구현/가중치 아님.
- 기존 ViCoS weak10이미지 중8학습/2이미지 보류(0204401,0107048), 반전 포함16/4쌍, body weak532/126, lower186/42. 이전에 혼합6장 제외한 쉬운 풀 편향, 선수독립아님/정확도null. 네 주조건96씩384 + plain조건 직접96 재현성 = 실제480update. plain24+72와직접96 adapter/optimizer/history exact. ranking은 결과열람후추가 탐색/독립 재현성 미실행. 원본모델/BN고정. 하지 보류loss plainzero.00058696/조건.00056567, rankzero.00061010/조건.00056440은 약한target적합도일뿐.
- 결과12폴더: prompt_pair_features_v2; prompt_feature_conditioned_v1/control_v1/conditioned_direct_v1/ranked_v1/ranked_control_v1; prompt_feature_video_v1/ranked_video_v1; prompt_feature_maskbox_v2/ranked_maskbox_v2; prompt_feature_audit_v1/prompt_maskbox_audit_v1. 신규코드 prompt_feature_adapter/experiment/video/audit, prompt_ownership_loss, prompt_maskbox_audit, test_prompt_feature_adapter. 학습·추론은모두완료, 신규패키지/다운로드/답지0. D설치 여부는 배포검증 기록 확인.
- 고정crop42시점x2학습조건(각base/zero/conditioned), 각각84선수시점중62조건적격22보류. 기존SAM현재박스합집합12x2는각19적격5보류(out24). 실제영상 backbone108, swap포함rawhead출력864; 준비backbone20포함이번128forward. 학습cachedfeatures라backbone재실행없음. 3프레임간격기존개발구간이며독립/전영상/실시간평가아님. 기존보조seed상속/자동상체도오류가능.
- 고정84비교14sheet+mask24비교6sheet전체검토/주요확대. msa72/93 상체조건효과있으나상대하지혼합, goucy69/72/75심판하지연결,84부위혼동/끝Alost잔존. maskunion박스는심판픽셀제거아님,잘린몸체도있음. 기본승격안함/인식개선미입증. 같은쉬운8이미지업데이트늘리기중단, 실제밀착데이터/소유권감독확보가다음우선. 사용자전프레임답지요구금지;자동합의를정답으로자가학습금지. 논문/PPT보류.
- 신규22포함관련90테스트통과(전체suite미실행). 마스크crop의sourceindex/unionbox/누락보류/실제features+prompts동일/기준출력동일검증. 모든swapexact/zero같은입력출력동일은기능검증not정확도. 모델SHA2ace4a.../전문가두head/사용자revision053e2... 유지. UI8766은이전조건이며이번미변경. 새비교그림prompt_maskbox_audit_v1/crop_compare_001.jpg 및007.jpg. 과거snapshot과현재소스hash차이정상;완료등록파일check_files검증/재개시snapshot사용. 실패cachev1(Git),maskbox2개v1(JSONschema)은forward전0회/C보존. 아래이전기록.

- 최신사용자: 성과부족인정, 겹친두선수하지인식문제를깊게생각하고구조적으로구현. `docs/joint_ownership_graph_v1.md` 및 joint_ownership_graph/highres_paf_observations/joint_graph_audit/joint_graph_failure_report/test_joint_ownership_graph 신규. C작업폴더/output생성후D승인정상처리: tools/two_athlete코드5개, data/derived/two_athlete완료폴더5개와failureJSON설치완료, 등록산출물362개C/D동일검증 및D84테스트재통과. 기존D운영/UI/주석변경없음. 지난턴미반영회전보고서도함께설치.
- 그래프: 원시PAF그룹화전관절peak최대6/타입, 다리두edge지지후목-골반단일소유연결, 네다리공동배정/중복금지, slot당top3+null, 프레임당최대256상태, clip21개 forward/backward exactDP(제한후보내). 비용margin.1, 후보좌표만/가림보간금지. 직접근거없는현재다리후보는양끝stableanchor/중간<=2관측/<=.4초일때만출력. 미래문맥오프라인이며실시간아님. 관측상체selective_recovery고정, 기존보조seed상속.
- C `output/joint_ownership_graph_v2` 1+1클립 대 `joint_ownership_graph_direct_v2` 2클립 일괄 모든progress/등록해시동일. 두영상21시점씩총42(3프레임간격), clip별84다리기회초기포함. 이전24/4, 368 spatial39/5 temporal72/4; 736 spatial52/0 temporal67/0. 후보수not정확도/GT없음. msa에는팔을다리로연결한오류잔존. goucy완전다리풀0인시점368=6/21,736=17/21. 새기본배포안함/어려운얽힘개선미입증.
- `highres_paf_observations_v2` 기존maskposeCPU736추론42개14+14+14완료, 새학습/설치/모델다운로드0. v1은tracking환경pycocotools없어import실패/추론0, 보존. `joint_ownership_graph_high_v2`42그래프. 최초graph_v1은옵션추가전탐색본보존/최종v2사용. 코드해시변경이후기존출력재개는snapshot사용. 신규추론총42, 고해상도별도42일괄재추론비교는안함.
- `joint_graph_audit_v1` 감사JSON/14sheet/2GIF(느린300ms표본재생),84그림모두sheet검토+확대. 368/736공간/시간재계산일치, 좌표현재후보일치/정의한중복0/측정신원승인0, 실제forward입력42장resize/pad픽셀일치. `joint_graph_failure_v1.json` 실패단계원인별최초사례/집계, 사람정답아님. 신규18포함관련84테스트통과(전체기존suite이번미실행). 사용자head053e2.../전문가2head/PAFweight기존동일확인.
- 다음은범용모델후처리/회전해상도스윕중단우선. 목표구조선수조건부검출특징+공동배정+시간문맥. 이번공동배정만구현, 부분하지표현/선수조건부특징학습/새독립평가미구현. 기존weakhead마스크학습과차별화필수, 잘못된현재출력자가학습금지, 모든답지요청대신오류묶음최소검토. 논문/PPT보류. 아래이전기록.

- 최신 `docs/masked_pose_rotation_v1.md`: 동일12장면/기존자동마스크/박스 고정 PMPose 0/90/180/270도. 20대상x4=80포즈, 4+4+4 분할과 별도12일괄 총160포즈. 신규SAM/학습/다운로드/주석0. masked_pose_rotation/masked_rotation_audit/test_masked_pose_rotation16개 추가. 기존추적/UI 변경없음.
- `masked_pose_rotation_v1` 및 `masked_pose_rotation_direct_v1` complete12, progress/등록파일 해시 전부동일. 0도 실제입력RGB/좌표/모든품질필드/진단값 이전masked대조와 정확일치. 감사 `masked_rotation_audit_v1`: audit.json, agreement12PNG, sheet3JPG. 전체12장면/주요확대/actualinput 검토.
- 상체경고없음 17/18/16/17(out20), 하지경고없음56/52/53/51(out120), 회전순0/90/180/270. 정확도아닌자기일관성proxy/GT없음. 다리전체(hip-knee-ankle) 적격방향>=3, pairwise maxdistance<=.2scale, unique largest clique/실제 medoid선택. 평균/관절짜깁기/좌우swap없음. 유효40다리중 미검증후보8/적격부족30/불일치2, 소실8추가 총48중8후보40보류. 8후보모두msa, goucy전부보류. 기본4방향채택안함/개선미입증, 오인상체/얽힌하지잔존.
- 고유526코드테스트: tracking473중458pass15SciPyskip, maskpose torso51+rotation16+tracked16+upper18+learned18 pass(15skip보완), base53pass. 그림 frame_007.jpg goucy72실패비교, agreement_001.png 첫영상후보/007.png 두번째전부보류. 보호모델/전문가/사용자head유지. 다음단계미실행; 같은정적회전반복중단, 시간정보/소유권접근검토시이전CoTracker장기실패읽기. 사용자다음승인대기. 아래는이전기록.

- 최신 `docs/tracked_pose_refine_v1.md`: tracked observed_upper -> SAM-pose2seg -> 선수별 box/PMPose3조건. 신규tracked_pose_refine/tracked_pose_audit/test_tracked_pose_refine16개. 기존코드/모델수정없음. 추가사용자/개발자점/박스주석0,다운로드/설치/학습0. 출처기존42관측/selective_recovery,표본indices[0,7,14,20,21,27,30,31,32,33,35,41] 비블라인드개발12장면. msa51/72/93/111,goucy42/60/69/72/75/78/84/102. 전영상/전프레임/장기추적평가아님.
- actualobserved상체목/어깨/코최소2최대3양성점 -> SAM. 예측memory금지/현재PAF unshared/edge검증,seed는기존보조초기화. msa111A,goucy60B/69A/102A 총4targetslots 보류. SAM20마스크, PMPose60포즈(20대상xpair_box/mask_box/mask_conditioned). pair_box는초기두seed합집합+.75scale고정약한대조(심판포함가능),mask_box현재maskbounds+.1긴변,masked는동일box+alpha.25. 상대음성/마스크강제겹침제거없음.
- 주출력tracked_pose_refine_v1 sam/pose각4+4+4,tracked_pose_refine_direct_v1각12일괄과progress/등록산출물전부동일. 실제총40마스크/120포즈(재현성중복포함). audit_v1에서원관측prompts일치/소실보류/20box쌍동일/20actualRGB변화/measurement승인0검증. SAMprogress98ce28b0c139b04047b61f0dbeeed742fb0061abdfd2bb19a6d80bd9e2e43459,pose80dc6b768289a470ae806b5d7c61d33d77a541e2ea404425fb29b219f4c8ba24.
- 상체경고없음 pair5/20,maskbox17/20,masked17/20;하지경고없음15/120,52/120,56/120. 모델입력/자동마스크/PAF에대한자기일관성proxy이며정확도아님/GT없음. 원시body23출력보존,발꿈치/발가락지원없음. 공통박스대조는같은사람/심판선택실패,개별영역은큰몸통분리도움. 얽힌하지/상체좌표오류/끝소실미해결. 전체6contactsheet+주요프레임/actualinput확대검토,GT아님. 기본추적기/8766검토UI변경없음.
- 코드테스트고유510:tracking457중442pass15skip,maskpose torso51+upper18+learned18+tracked16pass(15skip보완),base53pass. 모델/SAM/PMPose/전문가2명/사용자head불변. 결과보기tracked_pose_audit_v1/compare_007.png(goucy72),compare_010오류/011끝소실. 다음은원시포즈정확성/자세방향별후보/더긴깊은가림평가,기존RTMW회전실패읽고설계. 사용자다음승인대기. 아래는이전기록.

- 최신 단계 `docs/learned_identity_v1.md`: 공식 OSNet-AIN MSMT17 공개 모델 실제 실행. 17,293,009bytes, SHA8a07e8da38946f7cee37f4561617bf8b6d2fe8f3a4027852893ea092e46d919f. vendor/osnet_ain 코드/라이선스 보존, codecommit f8cd150fdf77e8d9e1ed143b7f308c2c609ded50, HF revision a5c5cc037c24235cda3b21085b93ad77c9616224. weights_only/strict load, CPU4thread, 추가학습/패키지/사용자주석0. 상체사각형(분할아님),4회전 평균512벡터,113영역452뷰. 보행자 모델의 부분상체/주짓수 도메인 격차 잔존.
- `learned_identity_features_v1`42완료(14+14+14). 처음3조건 `learned_identity_v1` 별도보존. 이후 `learned_identity_selective_v1`42(14+14+14) 대 `learned_identity_selective_direct_v1`42일괄의 progress/등록산출물모두동일. `upper_identity.advance` cost_function 인자만추가, 기존upper_motion 상태42/비seed진단정확동일. 신규 learned_identity/learned_identity_audit/test_learned_identity18개.
- 동일42관측/비블라인드보조seed. 20비seed시점 후보배정: upper_motion msa17/18,goucy7/17; reid_local17/4,7/17; reid_recovery17/14,11/17; selective_recovery17/18,11/17. 선택적기존유지+재연결은goucyA frame72/75/78/84 네시점만추가(그외배정동일). frame72재연결1회, frame81보류, 최종Alost. 정확도증명아님/기본운영모델승격안함. 외형필수회귀확인후선택조건추가한탐색적비교임.
- 재연결: fixedseedbank, cosine<=.25/상대margin>=.12, lastobserved<=1s, 공간<=2.5scale, 인접2관측단일후보(<=.2s,center<=.35scale),Hungarian일대일/.15. localappearance .35/.08. 자동참조갱신/과거소급관측승격없음, recovery후속도reset. sharedgroup/PAF하지보류유지, measurement승인0.
- `learned_identity_audit_v1`: audit.json,42comparePNG/7sheetJPG/2표본GIF. 전체7sheet및재연결/후속확대확인. 아래쪽선수재연결했으나목어깨가팔근처에찍히는오류/끝소실잔존,개발검토GT아님. 고유494tests:tracking441중426pass15skip,maskpose torso51+upper18+learned18pass(15skip보완/나머지중복),base53pass. 기존8766UI는이전3조건이며이번새결과편집조건추가안함. 다음은더긴/깊은가림/전프레임및인물조건부전신후보개선,사용자다음승인대기.
- 과거결과재개는폴더보존snapshot사용. 현재learned_identity extract를features_v1에재실행하면코드해시변경으로거부정상(선택적조건추가전캐시). 모델변경없이캐시만검사할때verified사용. 이전검토UI문서는지난턴D설치미완료였으며이번문서와함께설치. 아래는이전기록.

- 최우선 최신사용자요청: 결과를직접보고잘못된부분을수정해서알려주고싶음. `docs/identity_feedback_ui_v1.md`, 새 `tools/two_athlete/identity_review_app`(server.py/index.html/app.js/style.css/기존lucide복사/browser_qa.cjs),test_identity_feedback13개. 원본/모델2canvas,42관측/3조건,표본재생/슬라이더/원본동영상,선수판정/IDswap기록,10관절선택클릭/끌기/수치입력/가림/undo/redo/메모/자동저장/임시복원/JSON내보내기. 모든점을표시할필요없이오류장면만입력가능.
- 사용자서버 `http://127.0.0.1:8766/`,확인PID27736/launcher37696(hidden). 실제state는data/annotations/identity_feedback_v1/server_state.json. 사용자저장head/revisions신규분리,시작수정항목0/42프레임3조건미검토확인. 처음head053e2d7da11d69312f23854b0ddbc7a683eebf65302f1373c9d151c277a4edef이었으나사용자입력이후바뀔수있음;덮어쓰기금지. 기존전문가두head불변. 모델표시보조피드백not_ground_truth/model_assisted true,학습/독립GT승격안함.
- QA별도derived/two_athlete/identity_feedback_qa_v1에서실행,8876 PID520/25328명령줄확인후종료/해당stale lock만제거. QA파일인간주석아님. Playwright16체크(좌표/zoom/drag/undo/save/reload/method분리/IDswap/원본video/표본play/mobile/임시복원/conflict/CSRF/range등),desktop/mobile PNG/verification JSON보존. 고유476:tracking423중408pass15skip,maskpose torso51+upper18pass(그15포함),base53pass. 새모델추론학습0. 관측/실험소스hash검증,기존전문가head불변.
- 실제Codex IAB에8766표시/미검토화면확인,tab2 markDeliverable. 사용자편집대필0. 사용자가수정완료알리면identity_feedback_v1/head→revisions파일읽어조건/프레임/선수/관절별피드백요약후개선실험으로연결. 현행서버살아있으면재시작금지,죽은경우lock PID/명령줄확인필수. 기존8765전문가UI와다름. 아래는이전알고리즘단계기록.

- 최우선 최신: `docs/upper_identity_v1.md`. 부분상체ID와하지연결분리,신규upper_identity/upper_identity_audit/test_upper_identity18개. temporal공통예측만predict_states로분리(기본advance상태/진단42시점정확재현). 추적중골반없이목1/어깨2,5/코0중중복아닌최소2점+목어깨PAF1경로로ID후보. 초기화는기존완전한보조몸통seed/scale유지,자동초기화아님. 부위기억3누락제한,관측observed_upper와예측carrier upper/anchor_memory분리.
- `upper_identity_v1` complete42(14+14+14),`upper_identity_direct_v1`42일괄과progress/등록파일전부동일. full_control기존HSV상태42/비seed진단정확동일. seed제외20시점당후보배정 full msa1/0,goucy3/5;upper_motion msa17/18,goucy7/17;upper_appearance msa1/15,goucy6/4. 위치최종msaAabstain/Bcandidate,goucyAlost/Bcandidate. 외형최종msaAlost/Bcandidate,goucy모두lost. 정확도/안정2선수유지미입증,기본모델/운영설정유지.
- upper각조건초기목/양어깨/코원형패치HSV고정,초기scale*.1반경8~40px,48px이상. 외형자기/상대/후보공통부위>=2+목어깨경로,평균Hellinger .55/상대차.08,갱신0. 위치.8/배정.15/누락3유지. 관절공유는ID에서해당점만제외하지만하지는그룹shared일때전부보류;PAF상체+하지경로통과좌표만미승인후보보존. 관측ID없으면observed_upper와lower후보비움.
- `upper_identity_audit_v1`42확대/7sheet전체검토+초기패치2+마지막/재연결3확대검토. 위치59배정중골반누락10/어깨부분15/shared하체보류16/하지후보없는43;외형26중3/10/10/21(범주겹침). 예측관측승격0/하지gate우회0. 고유463테스트:tracking410중395pass/15skip,maskpose torso51+upper18pass(그15포함),base53pass. 기본모델두개/전문가양쪽head불변. 새추론/학습/다운로드/사용자주석0. 이후기존appearance검증도그폴더보존코드사용(현행temporalhash변경). 다음은색상외형오염/자세변화실패와아래쪽상체후보누락을분리해서개선,더긴/깊은가림구간평가. 학습ReID임베딩아직미실행. 사용자승인대기. 아래과거기록.

- 최우선 최신: `docs/torso_appearance_v1.md`. 기존42관측 재사용, 좁은영역대조/넓은pooled/6부위distinct3조건. 초기색상참조고정, 자기/(자기+상대+주변)>.65,48px/25%/2부위지지, 기존motion/.55/.08/.15/maxmiss3유지. 새추론/다운로드/패키지/학습/사용자주석0. PCB/RPP재현이나학습ReID가아님. 초기seed는이전보조포즈/GT아님.
- `torso_appearance_v1` complete42(14+14+14), `torso_appearance_direct_v1`42일괄과progress/등록파일전부해시동일. 기존recovery motion_appearance상태42및비seed진단정확재현. 후보배정(seed제외20시점)msa 좁은A1/B0,pooled1/0,parts3/0;goucy3/5,4/5,4/5. 모두최종lost. 추가배정msa63/66,goucy63(3시점)이지정확도상승아님. 초기A영역피부/팔혼입지속,기본모델/운영설정유지.
- `torso_appearance_audit_v1` 전체42시점7sheet,변경3시점전신연결확대,초기bank2그림개발시각검토완료. 고유445테스트:tracking392중380pass/12skip;maskpose torso51pass(그12포함,39중복);base53pass. 보호모델/전문가head불변. source42캐시모두보존. 감사전역후보수는배경인물포함가능하여두선수검출률아님. 양어깨/골반존재조건을유지한외형분리대조이며부분관측ID유지는아직미실행.
- 현재 `torso_temporal.advance`에선택적cost_function인자추가,기본동작변화없음. 과거temporal/recovery검증은각결과폴더보존코드사용(현행codehash다름). 다음단계는선수ID를완전한몸통/하지포즈검출에서분리하여머리/어깨/의복부분관측으로유지하고하지경로확인시만붙이는비교. 아직구현안함,사용자다음승인후. 아래는과거기록이다.

- 최우선 최신: `docs/torso_temporal_v1.md`. msa51~111(2.002초),goucy42~102(2.5025초),3프레임간격21개씩42관측. `torso_temporal_observations_v1` complete42(14+14+14),신규PAF40추론+기존full출력2재사용. 초기seed는기존case01/06에서두상체매칭이있었던비블라인드선택이며추가수동점없음/GT아님. 전프레임추적아님.
- `torso_temporal_v1`: 광류위치+상체일대일배정에서motion대motion_appearance두조건. 초기HSV12x4x4색상참조고정,새외형학습없음. 광류부족으로양조건동일: seed제외20시점당msaA1/B0,goucyA3/B4 후보배정. `torso_temporal_recovery_v1`에광류부족시짧은Kalman예측보완,같은관측재사용/재추론0. motion msaA10/B0,goucyA3/B5;외형추가msaA1/B0,goucyA3/B5. 후보수는정확도/연속길이아님. 모두구간끝lost. msa초기영역피부->후속빨간옷변화로외형거부확인(63프레임거리.8296>.55). 기준완화안함/기본모델유지.
- 신규torso_temporal/torso_temporal_audit/21테스트. recovery14+14+14재개대`torso_temporal_recovery_direct_v1`42일괄에서42JSON/42JPG/summary정확히동일. 감사126기록초기참조불변/중복배정0/신원승인0. `torso_temporal_audit_v1` review7sheet전체42시점+appearance패치검토. 고유431테스트:tracking378중368pass/10SciPyskip,maskpose37pass(그10포함),기본53pass. 보호모델두개/전문가head불변. 관측/첫추적/recovery/감사보존코드무추론검증완료. 신규다운로드/패키지/사용자주석/optimizer0. 논문PPT보류.
- 현재torso_temporal.py는--motion-model옵션추가본. 초기관측/첫추적완료확인은각폴더의보존코드(해당옵션없음)를사용해야한다. 회복형은replay --motion-model flow_kalman. 완료42관측재추론/재생불필요. next는상체영역품질과외형표현개선이며공개ReID/복수부위임베딩실행은아직없다. 아래는과거기록이다.

- 최우선 최신: 사용자 상체-하지 연결 제안에 따라 `docs/torso_paf_v1.md` 완료. 기존MaskPose도body23전신/약한COCO상체감독이있었고하지전용이아니다. 명시적연결검증을추가한것이다. 공식LightweightOpenPose vendor d23c284b09acf27a163e1febd511e7482cac25ed, 모델87,959,810bytes/SHA517c86f769c6636583083f1467e3d212a0006c27109edb3aeffc19a79622d411. 공개저자URL/weights_only=True/추론모든텐서strict,추가training refinement176텐서만제외. 새환경설치없음,CPU실행.
- `torso_paf_v1` complete12/12(4+4+4).두영상기존6장면×full/pair_roi,높이368.공식18점PAF조립+기존미검증MaskPose어깨/목과상체만Hungarian배정+margin보류+sharedjoint보류+목-어깨/골반-무릎-발목field검사. 박스는기존개발박스,자동ID추적아님. rawNPZ/입력PNG/JSON/코드해시보존,모든12비교그림/실제입력12개검토. full상체후보배정5/12·하지지지1경로,roi4/12·3경로는정확도아님. goucy359full부분1개/roi0,양쪽보류. 기본모델유지/주석0/optimizer0/인식향상미입증.
- 신규torso_paf_probe/torso_paf_audit/16테스트. `torso_paf_audit_v1` 저장12조건공식parser재조립정확히동일/좌표왕복4.26e-14px/입력오차0/재추론0. 보존probe무추론검증통과. 고유410테스트통과: tracking357중352pass+SciPy5skip,maskpose신규16pass(그5개포함),기본53pass. 초기tracking전체SciPy5오류,maskpose전체기존Harmony np._core의NumPy환경4오류후환경분리검증. maskpose에서기존전체suite통과주장금지. 기존모델/전문가head불변. 논문/PPT보류. 아래이전특징학습제안보다사용자상체신원연결을우선한다.

- 최우선 최신: `docs/mask_conditioned_training_v1.md`. 공개16이미지/두 입력점 조건의 자동마스크64개 생성 및32비교그림 검토. `public_masks_v1` 상체점과 `public_masks_distributed_v1` 머리·어깨·발목점 대조. 심한 혼합6이미지(0004976/0008130/0106471/0206439/0206961/0301625)를 양쪽 학습에서 동일 제외. 마스크는 정답 아닌 보조 입력이며 원본 약한 좌표의 오류를 상속한다.
- `mask_matched_control_v1`과 `mask_conditioned_train_v1` 각각 complete80/80, 실제총160updates(조건부24+56재개). 동일10이미지/20인물/40변형/329body·114하지약한점. backbone/BN고정·head만학습·alpha.25. 대조군40특징 재사용, 두 조건 teacher40개씩 재사용. paired_audit의 targets/weights/teacher/order 정확히 동일, 특징40개변경. 쉬운표본편향/독립GT없음.
- `mask_training_compare_v1` 3모델×2입력×6장면×2인물=72포즈. 기존no-mask36재사용+masked36신규. 이번단계전체신규60(학습기비교24포함). 모든matrix6개/조건부입력sheet4개검토. 조건부대대조군 하지좌표차 무마스크중앙.081/최대3.005px, 마스크중앙.080/최대240.482px는 정확도아님. 평가마스크는기존AI영역점보조로학습자동점마스크와다름. 소유권혼동해결미입증/기본모델유지/accuracynull.
- 새 public_mask_packet/mask_training_compare, expanded_weak_train 선택적mask/reference캐시. 전체394테스트(341+53)통과. 두마스크·두학습·행렬 모두보존코드 무추론/무최적화완료검증통과. 완료결과재실행불필요. 기본모델·전문가head보존, 사용자추가주석0. 논문/PPT보류. 다음우선은특징추출단계의선수구분표현검토이며아직미실행. 아래항목은과거기록이다.

- 최우선 최신: `docs/expanded_weak_v2.md`. ViCoS expansion_v1에24장(12,439,178bytes Range),자동선별28,057행/후보5,532행,비교그림24개전부검토. 후보48인물/자동하지264점이지만독립GT아님. 개발검토6장제외로expanded_weak_v1을24/144까지실행후실제입력확대에서2장추가보류. v1은재개/배포금지기록으로그대로보관한다.
- `weak_expansion_review_v2.json` 총8장보류,원본모델에서새로시작한`expanded_weak_v2` **complete128/128**(32+96재개).16장/32인물/64입력/공식codec선택503body/180하지점. 이번optimizer총152(v1 24+v2 128),유효최종128. 같은학습풀loss0.00099439625->0.00094989034(약4.48%감소)일뿐정확도null.6장면12포즈비교전체시각검토,혼동해결미입증.하지변화중앙.498px/최대132.493px(goucy359 A COCO15),오차감소아님.
- 신규vicos_expansion/expanded_weak_train 및16테스트,전체377(324+53)통과.완료표본무다운로드/최종학습snapshot무모델로딩무최적화검증통과.기본모델·전문가양쪽head해시불변.데이터prefix는독립선수/경기분할아님.원본좌표수정0.현재기본추론모델유지.논문/PPT보류.

- 최우선 최신 기록: `docs/weak_adaptation_v1.md`. 별도 공개 weak 경로에서 실제 MaskPose head 학습40회(10+30재개) 완료. ViCoS5장/10인물/20변형/약한선택96점(하지16점). loader+전처리감사완료,캐시20입력,backbone/BN고정,미선택COCO17은teacher보존loss0.1,추가6채널감독0. 원래후보/전문가reviewed gate는그대로다.
- `weak_adaptation_v1` summary/progress complete40. 같은학습풀loss0.00078484236->0.00075046517(약4.38%감소),독립정확도null. 원본두영상6장면/12포즈대조모두그림검토. 하지변화중앙0.063px/최대131.371px(goucy359입력A COCO15). 혼동해결미입증,기본모델배포안함. 변경량은오차감소아님. 계산시간feature+teacher1.394초/head40회합1.681초는전체실행시간아님.
- 신규 publisher_weak_data/weak_loader_probe/weak_loader_audit/weak_adaptation 및25테스트. 전체361(308+53)통과. 완료학습snapshot무모델로딩/무최적화검증통과. 기본모델SHA와전문가양쪽head기존해시동일. 합성작은head2+2/4일치;실제MaskPose40연속vs재개bitwise대조는미실행. 아래학습0회표기는과거기록이다.

- 최신 바닥표본 단계: `docs/ground_screening_v1.md`, `docs/publisher_supervision_contract_v1.md`, `config/ground_screen_review_v1.json`. Harmony `screen_v1`에미검토14시퀀스cam01 10/50/90% 42장/7sheet/JSON/코드/checkpoint. 전송37,484,112bytes(전체64MiB상한), 이전단계합산100,175,442bytes. 실제42장일괄완료/모든sheet검토, 완료snapshot오프라인검증. synthetic ZIP 1+2/3 일괄 샘플/그림해시동일. 실제강제중단시험아님.
- Harmony 개발자분류36standing/crouched,6floor_support_or_transition(index5,21,22,33,39,40). 보조밀착낮은자세21=014frame6,39=024frame14.33분리. HeelHook형지속얽힘확인0(전체archive부재주장금지). 이번42장은이미지만추출했고라벨NPY는미다운로드.02_grappling조사미실행.
- `ground_candidates_v1`에기존ViCoS5장(0305648,0400453,0502802,0005785,0108132),10인물표본/COCO17 170점/하지60점,원본+overlay5쌍전부검토. 새다운로드0. 자동pose+저자수동선별이지독립GT아님. 점수범위0.317565..1.120797/9점>1. 최초adapter0..1가정오류로빈building단계실패후유한원값보존으로수정완료. visibility=null/loss0/학습가능0/optimizer0/정확도null. 실제weak-labeltrainer미구현,후보export+계약문서만완료.
- 신규harmony_screen/test_harmony_screen,ground_candidate_packet/test_ground_candidate_packet.19테스트추가,전체336(283+53)통과. 완료2묶음snapshot무다운로드검증. 기존전문가head불변. 다음우선은대용량추가다운로드아닌실제바닥ViCoS의선수crop/관절소유권확인과별도공개weak-label학습로더. 기존reviewed_bjjgate를우회하지않는다. 아래이전단계의다음제안보다본항목을우선한다.

- 최신 Harmony4D: `docs/harmony_preparation_v1.md`. 공식 vendor88065b1b0b89b92b824615e1ea930f317e5b1367, 데이터revision3fedb23fd9d1a92541d98ccbce025c695bd752e4. `data/external/harmony4d_v1/index`에03_grappling2 ZIP목록219881개, `subset_v1`에cam01/001(16,79,141),003(42,208,374) 6이미지12인물표본72하지후보. 전체16.95GB다운로드없음, 목록30,865,086+추출31,826,244=62,691,330bytes전송.
- SMPL45 2D/mesh박스실물확인. 의미상SMPL1,2,4,5,7,8->COCO11..16, 나머지null, visibility/confidence=null, loss전부0. 모든6장standing으로바닥얽힘표본0. 72점화면내는정확도아님. 공식모델기반라벨이지본연구독립GT아님. 학습가능0/optimizer0/정확도null. 전문가양쪽head해시불변.
- 신규harmony_index/subset/packet_audit/test_harmony_subset. 무다운로드완료검증/감사동일재실행, 실제12행기존readiness거부, 전체317테스트(264+53)통과. `data/derived/two_athlete/harmony_audit_v1/audit.json`. 사용량승인오류로미실행됐던파일복사는사용자계속요청후승인절차로완료. 부분강제종료재개동일성은미실험. 더다운로드/같은추론반복불필요.
- 최신 PAVE/DETRPose: `docs/pave_detrpose_v1.md`. PAVE vendor `3e55cd8560809cd0a0281f168710280dbd898e2f`, 기존 MMCV2에서 runner누락/저자 vendored1 경로에서 _ext누락. 실제두시도 `pave_preflight_v1/audit.json`. config base 상대경로도 정적검사상 잘못됨. 모델/15점mapping/연속영상 추론0. 컴파일·legacy환경 구축 전체를 시도한 것은 아님.
- DETRPose vendor `da12e0cd29864b1d3a289c562c34d423371a4157`, 공식 공개 safetensors SHA일치/strict로딩. `.venv-tracking`+별도 `runtime/detrpose_v1`, 기존패키지 변경없음. `detrpose_v2` 3+3+3으로9장면18회 완료, 모든그림검토/완료snapshot무추론검증, 전체303테스트(250+53). 신규 `detrpose_probe.py`, `test_detrpose_probe.py`10테스트, `pave_preflight.py`.
- `detrpose_v1`은 첫forward1회 후 어댑터가 공식2class를1class로 가정해 실패한 초기기록. raw예측은 미저장/완료프레임0. v1덮어쓰기·재개 금지. labels보존 수정후v2에서18회완료로 총forward19회. deep overlap 해결미입증, goucy359 full1/ROI0. body17/no joint confidence, A/B미승인, BJJ학습0. 원본/전문가양쪽head이전해시동일. PAVE/SAM을 실행한 것으로 세지않음.
- 최신 방법 탐색: `docs/method_search_v1.md`. PAVE-Net/DETRPose/GroupPose/CloseApp/CloseInt/BUDDI/SAM 3D Body/SAM-Body4D/Harmony4D 등 공식 논문·코드 확인. 전수 조사나 전 후보 실행이 아님. 다음 구조 실험 1순위 PAVE-Net, 환경·가중치·15점 mapping 검증부터. PAVE 논문은 temporal tracking을 범위 밖으로 명시하므로 지속 A/B를 별도로 평가한다. 기존 환경을 다운그레이드하지 않는다. SAM 3D Body 승인/로컬 모델은 사용자가 없다고 답변했으며 승인 우회 금지.
- 최신 실제 추론: `rtmo_v1` 9/9장면, 18 image inferences 완료. hC6 30/120/180, msa 51/204/434, goucy 42/169/359 전체/공동ROI. 공식 RTMO-L ONNX, 640 BGR, graph 내부 NMS 존재. 일부 배경/중복 감소에도 깊은 얽힘 해결 미입증. goucy359 ROI 후보1개. 모든 그림 검토, 독립 GT 아님. 보고서 `docs/rtmo_v1.md`.
- 새 도구 `rtmo_probe.py`, 테스트10개. 3+3+3 재개 및 `rtmo_v1/rtmo_probe.py` 완료 코드 무추론 무결성 확인, 전체293테스트(240+53) 통과. raw배열/입력PNG/모델 receipt/코드/해시 보존. 기존 참조 evaluation_plan·주석·UI·패키지 변경 없음. RTMO는 persistent ID 없음, 측정=null, BJJ optimizer0. 새 모델 archive/추출 파일은 이미 있으므로 재다운로드 금지.
- 최신 평가 준비: `pose_reference_evaluation.py`, `config/pose_evaluation_pilot_v1.json`, 신규26테스트. 기존 RTMPose + MaskPose(no_mask/sam2_unverified/developer_coarse)의 30/120/180, 24포즈144raw좌표 고정. `pose_reference_eval_v1` prepare 및 동일 재실행 완료. 실제 주석 미완료라 reference_metrics=null, `pose_reference_eval_blocked_v1` score 거부 검증. 전체283테스트(230+53) 통과. `docs/pose_reference_evaluation_v1.md`, `docs/expert_review_three_frames_v1.md` 참고. 실모델 재추론/학습0, 전문가 입력 대필 없음.
- 검토 UI 복구: 죽은 PID4820의 lock만 확인 후 제거, 원래 저장소로 재시작. 확인 당시 PID40368/8765. API 양쪽 응답 및 head hash 불변 확인. UI 코드는 수정하지 않았음. 전문가 한 명당 우선3프레임72항목, 공통 body 평가 대상은 최대36점. 사용자 완료 연락 전에는 다시 같은 실험을 돌려 개선으로 보고하지 않는다.
- 최신 주석 연결: `bjj_review_export.py` 및 신규25테스트. 기존 review UI의 저장 revision을 읽기 전용으로 고정하고 검토자 차이 보고, 명시적 선택/최종 승인, COCO17 중 하지6점 변환, source/전역 선수/경기 그룹 분할 검사를 연결했다. `review_bridge_v1` prepare/동일 재실행 완료. 실제7프레임14표본의 비교168항목 전부 미검토, 내보내기 가능0행. `review_bridge_rejected_v1` 실제 export 거부, 학습 manifest 없음. 전문가 head/revision/원본 변경 없음. 전체257테스트(204+53) 통과. `docs/review_bridge_v1.md` 참고. 실제 BJJ 학습0/인식 개선 미측정.
- 최신 학습 인프라: `bjj_training_data.py`, `bjj_head_train.py`, `bjj_training_audit.py` 및 신규30테스트. 공식 MaskPose head-only/no-mask/visible COCO17 경로, backbone/BN통계 고정. `training_smoke_v1` 합성2+2, `training_smoke_direct_v1` 합성4 각각완료. head/optimizer/RNG/history가 정확히 일치하며 실제 head 변경/고정 backbone 유지 확인. 보고서 `docs/bjj_training_infra_v1.md`.
- 합성 optimizer 호출은 총8회이고 BJJ 학습은0회. 실제 미검토 candidates는 reviewed 경로에서 모델 생성 전 거부, `training_rejected_candidates_v1`은 빈 폴더. 공개12이미지 readiness0개. `training_infra_audit_v1/audit.json` 보존. 두 완료 snapshot 무최적화 검증, 전체232테스트(179+53) 통과. 합성 가중치를 기존 추론 모델에 적용하지 않았음. 신규 empty template `config/bjj_head_manifest_template_v1.json`은 rows=[]로 아직 학습 불가.
- 최신 `mask_strength_v1`: 양성점 보조 마스크를 고정하고 alpha .25/.75/1.00, 6/6프레임 완료. 36포즈(기존조건 재현12+강한조건24), 실제 RGB PNG36개/정규화 텐서18묶음 저장. 기준 좌표와 확률 필드는 이전 대비 최대차0. 강한 입력에서도 하지 소유권/부위 혼동 지속, 개선 미입증. 기본 alpha는 유지. `docs/mask_strength_v1.md` 참조.
- 1+2+2+1 재개, 모든 입력/포즈 비교 그림 검토, 보존 코드 무추론 검증 및 전체202테스트(149+53) 통과. 플래그 .25=31/.75=32/1.00=47(각72점)은 정확도 아님. 모델/원본/기존 가상환경/전문가 주석 변경 없음. 새 도구 `mask_strength_probe.py`, 테스트12개. 측정 승인0/학습 step0 유지.
- 최신 입력점 대조: `ownership_positive_v1`, `ownership_positive_negative_v1`의 sam/pose 네 단계 각각6/6 완료. AI 개발자가 원본을 보고 지정한 영역점36개, 선택1회/62초(AI 도구 지연 포함, 인간 주석 시간 아님), 전문가 GT 아님. 새 마스크24개/재분석24포즈. 입력 설정 `config/ownership_prompts_v1.json`. 결과 후 점 변경 없음. 보고서 `docs/ownership_prompt_ablation_v1.md`.
- goucy169에서 양성점 조건 마스크 간 IoU0(자동0.684317)로 분리돼도 A 하지 혼동 지속. 마스크끼리 IoU는 정확도 아님. 음성점 추가는 일부 상대/배경 조각 포함 증가, 기본값 채택 안 함. 플래그 자동35/양성31/양성+음성35(각72점)는 정확도 아님. 전부 측정 보류/학습 step0. 네 단계2+2+2 재개 및 보존 코드/입력 스냅샷 무추론 검증, 전체190테스트(137+53) 통과.
- 최신 논문 기반 단계: `pmpose_v1` 6/6, 두 조건24포즈 완료. `pose_mask_refine_v3/sam` 6/6 마스크12개 및 `/pose` 6/6 재분석12포즈 완료. 중단됐던 pose2/6에서 2+2로 이어 완료, 모든 재분석/마스크 그림 검토. 보고서 `docs/paper_guided_refinement_v1.md`. SAM/pose 보존 코드 무추론 재검증 및 전체180테스트(127+53) 통과. PMPose 무추론 검증도 통과. 모델/원본 재다운로드나 완료 결과 재추론 불필요.
- PMPose-S + SAM-pose2seg 구성요소 실행이며 개발자 고정 박스/독립 겹침 마스크/1회 재분석으로 전체 BMPv2 재현이나 자동 추적이 아님. goucy169에서 A 입력점이 B 등에 놓이고 A 마스크가 두 선수를 포함, 재분석에서도 혼합 포즈 지속. 인식 개선 미입증. no_mask/개발 마스크/SAM 재분석 플래그35/33/35(각72점)는 정확도가 아님. 모든 측정 보류, 학습 step0, 발가락/뒤꿈치 없음.
- 해석 보완: 아래 과거 기록의 '무릎-상체 혼동'은 위치만으로 오류 확정 불가. 깊은 굴곡에서 가까울 수 있으므로 독립 해부학적 주석 전에는 개발자 의심 사례로 취급한다.
- 최신 `cross_video_mask_v1`: 직전 고정 6장/박스/모델에 개발자 거친 마스크12개를 추가해 12포즈 실행. 공식 alpha=.25, 마스크 밖 밝기75% 유지. 기존 no_mask 결과를 재사용했으며 재추론/수정 없음. 일부 후보 이동에도 무릎-상체/선수 간 하지 혼동 지속, 성공 미입증. raw 좌표 조건 차이 중앙값3.80px/최대392.11px는 정확도 아님. 기준 결과를 본 뒤 작성한 비블라인드 마스크임. 3+3 재개/완료 스냅샷 무추론 검증, 전체165테스트(112+53) 통과. 보고서 `docs/cross_video_mask_v1.md`. 모든 측정 보류, 학습 step0.
- 최신 `cross_video_pose_v1`: msa 51/204/434, goucy 42/169/359의 6장에 고정 MaskPose-s no_mask 조건과 개발자 박스로 12포즈 실제 실행. 자동 추적 아님. 덜 겹친 앉은 자세의 무릎-상체 혼동과 심한 가림의 선수 간 하지 혼동 확인. 전체158테스트(105+53), 3+3 재개 및 완료 스냅샷 무추론 재검증 통과. `docs/cross_video_pose_v1.md` 참조. 모든 소유권/측정 미승인, 학습 step0.
- 최신 `video_batch_v1` 및 `data/external/vicos_bjj_v1/subset_v1`: 사용자가 보낸 6개 링크를 모두 로컬 준비. 신규 5개/기존 1개 재사용, 전체 5,496프레임 decode/PTS 일치, 원본 표본 36장. 개발자 겹침 분류 3분리/10부분/22심함/1평가곤란. 전문가/관절 정답 아님.
- 공식 ViCoS BJJ 주석 120,279행을 읽고 이미지12장/포즈후보24개를 확보. 10GB ZIP 전체 대신 Range 약11.62MB만 전송. 408점 화면 범위 검사, COCO17→MaskPose23 후보 연결/추가6점null, 발·마스크 없음. 자동 후보를 GT로 승격하지 않음.
- Harmony4D 고정 revision train 목록 확인, 그래플링 archive44.07GB/16.95GB는 미다운로드. `config/adaptation_draft_v1.json`은 학습 설계이지 실행 trainer가 아님. 학습 step0/학습 준비 상태 통과0개. 사용조건·그룹·주석·마스크 검토 대기.
- 준비 도구/누수 검사/통합 audit 및 전체152테스트(99+53) 통과. 완료 스냅샷 무다운로드 재검증. 최신 보고서 `docs/data_preparation_v1.md`. 기존 환경/원래 전문가 작업/공식 source 목록 변경 없음.
- 최신 `maskpose_v1`: MaskPose-s 1.1.0 공식 모델을 별도 `.venv-maskpose` CPU 환경에서 실행. 30/120/180, A/B 고정 박스, 무마스크/기존 SAM/개발용 거친 영역의 18포즈 완료. 새 모델의 23점은 body이며 발가락/뒤꿈치가 아님. 하지 6점만 진단, foot=null.
- 마스크 조건에서 180프레임 A 출력이 배경에서 선수 쪽으로 옮겨지는 양상이나 팔/다리 혼동 지속. 인식 개선 입증 아님. `docs/maskpose_v1.md`, `maskpose_audit_v1/audit.json` 참조. 독립 주석/자동 A/B 복구/관절 측정 없음.
- MaskPose 1+1+1 체크포인트 및 스냅샷 무추론 검증 완료. raw 마스크와 실제 affine 입력 RGB까지 보존. 공식 alpha=.25의 foreground 유지/background 75% 유지/누락 마스크 오류 확인. 전체 테스트 138개(85+53), pip check 통과. vendor 원본 및 기존 환경 변경 없음.
- 최신 `rtmw_rotation_v1`: 논문 조사 후 RTMW 384x288 모델로 동일 30/120/180 및 개발 박스 6개, 0/90/180/270도 입력 비교 24포즈 완료. 1+1+1 재개 및 스냅샷 무추론 검증 통과. 테스트 총 129개(76+53).
- 인식 개선 입증 실패: 180프레임 A 손/팔-하지 혼동 지속, 120프레임 회전 간 같은 이름 좌표 차이 중앙값 59.45px/최대 362.05px. 정답 오차가 아님. RTMW raw score 0.522~6.778이므로 기존 0.3 표시점 개수와 성능 비교 금지. 모든 소유권/관절 측정 미승인.
- 최신 보고서 `docs/rtmw_rotation_v1.md`, 모델 출처 `data/derived/two_athlete/rtmw_setup.json`. `.venv-topdown`/기존 rtmlib 재사용. metadata의 오래된 192x256 필드 대신 실제 graph 288x384를 확인해 실행. 기존 결과/전문가 주석은 변경하지 않음.
- `sam2_nonoverlap_only`: 최초 지정 후 자동 전파에서 선수/배경 혼동 실패 확인.
- `sam2_ownership_gate_v1`: 보류 검사 구현. 마스크 자체는 개선되지 않음. A 2,052/2,418프레임 보류, B 전부 보류. 색상만으로 B를 검증하지 못함.
- `recovery_texture_v1`: SIFT 텍스처 재탐색 기준 실험 6/6 표본 완료. 둘 모두 먼 시점 후보 확보 실패. 자동 복구 연결하지 않음.
- 대조: 원본 0·1·2번 프레임 동일. 실제 다른 3번 프레임에서 B 미검증 후보, A는 기하 지지 비율 부족으로 보류.
- 프레임별 원자적 체크포인트, 코드/입력/결과 해시 검증, 2개씩 이어 실행 및 완료 결과 재계산 방지 확인.
- `temporal_flow_v1`: 첫 181프레임의 인접 광류 연결까지 완료. 최초 A/B 각 80점에서 A는 52프레임, B는 82프레임에 0점이 됨. 자동 참조 갱신/재지정 없음.
- 광류를 나누어 재개한 결과가 `temporal_flow_direct_v1`의 일괄 실행과 181프레임 전부 일치. 실행 코드와 helper를 결과 폴더에 보존.
- `cotracker3_short_v1`: CoTracker3 offline 실제 추론 61프레임 완료. 같은 초기 점 A/B 각 16개. 2초에서 모델 가시·화면 내 A3/B6, 동일 점 LK 생존 A0/B1. 두 상태의 의미/미래 정보 사용 조건이 달라 정확도 향상률로 해석 금지.
- CoTracker 단계별 prepared/predicted/complete 저장 및 예측 배열만으로 출력 재개 검증 완료. GPU 추론 약 2.27초(전처리/모델 생성 포함), 최대 할당 약 1.43GiB.
- `cotracker3_six_second_v1` 및 `cotracker3_six_second_diagnostics_v1`: 같은 초기 32점으로 181프레임 완료. 마지막 6.006초 모델 가시점 A0/B0. raw 가시성 저장을 추가해도 좌표와 boolean 결과는 원래 6초 실행과 완전히 동일.
- `cotracker3_six_second_audit_v1`: 초기/6초 원본 패치 비교와 길이 민감도 분석 완료. A-000이 B 상체로, B-040이 A 머리로 이동한 사례를 개발자 시각 검토로 확인. 두 점 모두 model_visible=false이며, 독립 전문가 정답이 아님.
- 2초/6초 실행의 공통 60프레임 좌표 차이 중앙값 2.54px, 최대 200.64px. 이는 정답 대비 오차가 아니라 offline 문맥 길이 민감도임.
- 6초 출력 181프레임/32점, 원시 가시성 임계값 계약, 스냅샷 검증 완료. 완료 작업 재실행 시 GPU/렌더링 없이 무결성 확인 후 종료함.
- `pose_reacquisition_v1`: 동일 첫 6초의 7표본에서 YOLO11x-pose 전체 화면/개발자 고정 pair ROI 비교 14회 완료. 관중 검출 지속, 프레임 120에서 선수별 포즈 분리 실패 관찰. 검출 후보를 A/B로 자동 지정하지 않았음.
- 재검출 실험을 2+2+2+1 표본으로 이어 실행하고 완료 스냅샷 재실행 시 추론 없이 검증 종료 확인. 원본/결과/비교 그림/코드 해시 보존.
- `pose_reacquisition_v1/raw_review`: 독립 검토자 2명의 빈 7프레임 작업 파일. small_toe 포함 선수당 12점, 검토자당 168개 미검토 항목. 모델 후보 검토 파일은 별도이며 전부 미작성.
- `topdown_pose_v1`: 개발용 선수별 박스 6개로 30/120/180프레임의 검출기 없는 Whole-Body 포즈 추론 완료. 새 모델 RTMPose-l/DWPose, 133점 중 하지/발 12점 후보 저장. 실제 affine 입력도 저장. 전문가 박스 정답이 아님.
- top-down 출력 표시점 A/B는 30:12/12, 120:11/2, 180:9/12. 실제 가시성/정확도가 아니며 겹침과 신체 부위 혼동이 남음. 출력 소유권/관절 측정은 모두 미승인.
- 별도 `.venv-topdown` CPU 환경, 고정 vendor/모델 해시 보존. 1+1+1 표본 실행과 완료 스냅샷 무추론 재검증 통과. 기존 CUDA 환경 변경 없음.
- 랜드마크 검토 UI v1 완료. `tools/two_athlete/review_app`에 Python 표준 라이브러리 서버와 로컬 UI. 원본/직접 입력 좌표만 표시하며 예측은 포함하지 않음.
- 실제 독립 작업 복사본은 `data/annotations/landmark_review_v1/reviewer_1`, `reviewer_2`. 내용 해시 revision/원자적 head 갱신, 저장 충돌 방지, 로컬 초안 복구 구현. 기존 raw_review 주석/공식 pilot 파일을 덮어쓰지 않음.
- 별도 QA 저장소에서 Playwright 브라우저 검증 완료. 데스크톱/모바일, 좌표/확대, undo/redo, 저장/초안 복구, 영상, 검토자 분리, Origin 및 충돌 차단 확인. 실제 두 작업은 각각 168점 미검토/좌표 0개.
- 테스트 119개 통과(추적·주석 66, 데이터 도구 53). 이 수치는 연구 정확도가 아님.

## 먼저 읽을 파일

현재 최우선: `docs/expanded_weak_v2.md`, `config/weak_expansion_review_v2.json`, `data/derived/two_athlete/expanded_weak_v2/summary.json`. 완료 최종본은v2다. v1은확대입력검토전24회시행이므로재개금지. 아래단계보다이항목을우선한다.

현재 최우선: `docs/weak_adaptation_v1.md`, `config/weak_training_scope_v1.json`, `data/derived/two_athlete/weak_adaptation_v1/summary.json`. 아래 기록보다 이 최신 단계를 우선한다. loader 준비 및 실제 공개 weak 학습은 이제 완료됐지만 인식 개선은 미입증이다.

현재 최우선: `docs/ground_screening_v1.md`, `docs/publisher_supervision_contract_v1.md`, `config/ground_screen_review_v1.json`, `data/derived/two_athlete/ground_candidates_v1/candidates.json`. 아래는 과거 단계 기록이다. Harmony 추가42장 확인과 실제 바닥ViCoS5장 후보 선별까지 완료했다.

최신: `docs/harmony_preparation_v1.md`, `data/external/harmony4d_v1/subset_v1/summary.json`, `data/derived/two_athlete/harmony_audit_v1/audit.json`. 아래 과거기록의Harmonyarchive미다운로드는전체에대해여전히참이지만이제소량표본은확보했다. 현재6장standing이므로바닥HeelHook용으로곧바로학습하지않는다.

최신: `docs/pave_detrpose_v1.md`, `data/derived/two_athlete/pave_preflight_v1/audit.json`, `detrpose_v2/summary.json` 및 `checkpoint.json`(후자둘도two_athlete아래). 다음 단일 프레임 모델 추가를 반복하지 말고 접촉 데이터 적응 준비를 우선한다. 아래 PAVE 우선 계획은 실행 조건 확인/대안 비교까지 이번에 진행됐으며 legacy build 자체는 미완료다.

현재 최우선: `docs/method_search_v1.md`, `docs/rtmo_v1.md`, `data/derived/two_athlete/rtmo_v1/summary.json` 및 `checkpoint.json`. 현재 단계는 방법 탐색과 RTMO 구조 대조 완료다. 아래 이전 단계의 '주석만 대기'는 기존 고정 참조 평가에 한정하며, 전체 연구가 주석 외에는 진행 불가라는 뜻이 아니다.

가장 최신: `docs/pose_reference_evaluation_v1.md`, `docs/expert_review_three_frames_v1.md`, `data/derived/two_athlete/pose_reference_eval_v1/evaluation_plan.json` 및 `report.json`. 모델 출력은 고정됐고 주석만 대기한다. 평가 plan에는 모델 좌표가 포함되므로 독립 검토자에게 보여주지 말고 review_queue/원본 UI만 안내한다. 평가 score는 새로운 주석 revision을 허용해 사용한 revision을 결과에 기록한다. 아래 학습 exporter는 별도 최종 승인 계획이므로 주석 변경 시 다시 prepare해야 하는 차이에 유의한다.

가장 최신: `docs/review_bridge_v1.md`, `data/derived/two_athlete/review_bridge_v1/audit.json`, `decisions_draft.json`(같은 폴더). 초안에는 승인/좌표 선택/박스/분할을 자동 입력하지 않았다. 기존 주석이 바뀌면 이전 결정을 재사용하지 말고 새 prepare로 revision을 고정해야 한다. 실제 미검토0행 상태는 모델 실패/완료된 학습이 아니라 주석 미완료 상태다. 아래 학습기 연결 제안은 이번에 exporter까지 완료했다.

가장 최신: `docs/bjj_training_infra_v1.md`, `data/derived/two_athlete/training_infra_audit_v1/audit.json`, `training_smoke_v1/progress.json`, `training_smoke_direct_v1/progress.json`(후자 둘도 two_athlete 아래). 두 optimizer run은 complete4/4. 완료 코드를 다시 학습하지 말고 보존 snapshot으로 무최적화 검증한다. 실제 BJJ 학습/GT 검토는 미완료.

가장 최신: `docs/mask_strength_v1.md`, `data/derived/two_athlete/mask_strength_v1/checkpoint.json` 및 `summary.json`. complete6/6. 원본/모델/마스크 재생성이나 같은 조건 재추론 불필요. 실제 입력 미리보기 `inputs_*.jpg`, 원시PNG `input_*.png`, 정규화 입력 `tensor_*.npz`. 이전 단계의 마스크 강도 제안은 이제 완료했다.

가장 최신: `docs/ownership_prompt_ablation_v1.md`, `config/ownership_prompts_v1.json`, `data/derived/two_athlete/ownership_{positive,positive_negative}_v1/{sam,pose}/checkpoint.json`. 네 단계 모두 complete. 최신 runner에 선택형 프롬프트 기능을 추가했으므로 이전 `pose_mask_refine_v3` 검증은 반드시 해당 폴더의 이전 스냅샷을 사용한다. 모델/원본 재다운로드, 완료 실험 재추론 불필요.

가장 최신: `docs/paper_guided_refinement_v1.md`, `data/derived/two_athlete/pmpose_v1/checkpoint.json`, `data/derived/two_athlete/pose_mask_refine_v3/{sam,pose}/checkpoint.json`. 두 단계 모두 complete다. 이전 v1/v2 refinement는 호환 문제의 초기 중단 기록이며 삭제/결과 합산하지 않는다.

최신: `docs/cross_video_mask_v1.md`, `data/derived/two_athlete/cross_video_mask_v1/checkpoint.json`. 두 새 영상의 6표본에서 마스크 유무 비교까지 완료, 학습은 미실행. 기준은 `docs/cross_video_pose_v1.md`. 자료 준비 근거는 `docs/data_preparation_v1.md`, `data/derived/video_batch_v1/preparation_audit.json`, `config/adaptation_draft_v1.json`.

최신: `docs/maskpose_v1.md` 및 `data/derived/two_athlete/maskpose_setup.json`. 아래 RTMW 계획의 MaskPose 실행은 이제 완료됐다.

0. `docs/rtmw_rotation_v1.md`: 최신 논문 근거, 실제 RTMW 실패 분석, 다음 마스크 조건부 포즈 실험 방향.
1. `docs/landmark_review_app_v1.md`: 최신 주석 UI 사용/저장/복구 및 검증 범위.
2. `data/annotations/landmark_review_v1/server_state.json`: 현재 실제 서버 주소/PID. 모델 실험 맥락은 `docs/topdown_pose_v1.md`, 이전 주석 양식은 `docs/pose_reacquisition_v1.md` 참조.
3. `docs/temporal_flow_v1.md`: 기존 광류 6초 실패와 재개 검증.
4. `docs/recovery_texture_v1.md`: 첫 프레임 직접 매칭 실패와 대조 조건.
5. `docs/ownership_gate_v1.md`: 소유권 보류 계약과 한계.
6. `docs/tracking_reference_packet.md`: 전문가 주석 지침. 실제 정답 미완료.

## 다음 미완료 작업

사용자 다음 단계 승인 후 상체 영역의 순도·부위 변화와 외형 표현 개선을 우선한다. 이번42시점에서광류+HSV와짧은Kalman보완까지실행했지만초기피부패치가옷으로바뀌면동일선수도거부됐다. 한좁은포즈다각형을의상으로간주하지말고상대팔/피부/배경혼입과영역품질을먼저확인한다. 복수부위특징/공개사전학습ReID임베딩은후보이며미실행. 초기잘못된참조문제는강한외형모델로자동해결된다고가정하지않는다. 임계값완화/무조건템플릿갱신/새범용포즈모델추가만반복하지않는다. 완료관측42/기존실험재추론불필요. 기존SAM2/광류/CoTracker/PAF실패기록참고. 독립평가별도병행,단일카메라가림의확정복원약속금지,논문/PPT보류,SAM3DBody승인없음. 아래는과거계획이다.

별도 평가 트랙: 우선3프레임(30/120/180)을 두 전문가가 각각 검토한 뒤 기존 evaluation_plan으로 score한다. 현재 선택3장은 각 검토자0/72검토, 따라서 아직 수치 평가를 실행할 수 없다. 이 고정 평가에는 추가 모델/가중치 다운로드나 재추론이 필요 없다. 완료 시 새 출력 `pose_reference_scored_v1`을 사용한다(아직 존재하지 않음). 결과는 검토자별 개발 참조 오차이지 합의 GT 정확도/ID switch/임상 위험이 아니다. 실제 annotation 내용이 그대로라면 같은 보류 보고서를 반복 생성하지 않는다. 전문가 답안을 대신 채우거나 개발용 표본을 held-out test로 바꾸지 않는다.

trainer/checkpoint/resume 및 주석->reviewed_bjj exporter까지 완료했다. 사용자 다음 단계 승인을 기다린다. 지금 필요한 것은 실제 독립 전문가 주석과 별도 경기/선수 validation packet이다. 기존7장 packet은 미검토이며 개발용이므로 test로 승격할 수 없다. exporter는 사람이 작성한 별도 결정 JSON(검토자 선택/박스/승인/이용근거/전역 선수 ID/그룹/split)을 요구하며 UI의 최종 승인/박스 입력 확장은 아직 없다. 두 리뷰가 모두 틀리면 자동 평균내지 말고 원본 주석을 수정한 뒤 새 revision 계획을 준비한다. 이용조건/소유권·가시성/그룹 검사를 통과한 데이터로만 학습한다. 현재 BJJ학습0/독립 GT 미완료로 인식 개선을 주장할 수 없다. trainer는 MaskPose head-only/no-mask이고 PMPose/full-backbone/GPU 학습은 미구현이다. 모든 원본/모델/완료 결과는 재사용한다.

ViCoS 자료는 자동 포즈 후보라 독립 정답이 아니며, 아직 실제 trainer를 실행하지 않았다. 공개12장과 사용자36장은 모두 이미 개발자 검토에 사용한 자료로 held-out test가 아니다. 학습 전 이미지-관절 대응/소유권, 이용 조건, 경기/선수/동기화 카메라/리플레이 그룹을 확인해야 한다. Harmony4D 대용량 archive를 자동으로 통째로 받지 않는다. 새 설정은 새 출력 폴더로 실행하고 이전 결과를 덮어쓰지 않는다.

사용자가 승인한 MaskPose 단계는 실제 실행까지 완료했다. 다음은 현재 모델을 기준으로 독립 BJJ 정답에 대한 평가 및 도메인 적응 준비다. 고정 세 개발 프레임만으로 학습/일반화 성능을 주장하지 않는다. 전문가 검토 및 별도 경기/선수 영상이 필요하다. 추가 모델 크기/회전/학습 실험은 검증셋과 비교 기준을 먼저 고정한다. UI만 더 만드는 것으로 인식 개선을 대체하지 않는다.

MaskPose/PMPose는 body 모델이며 foot head가 없다. 공개 코드 23점을 RTMW의 23번째까지와 혼동하지 않는다. `.venv-maskpose`는 전용 CPU 환경이며 기존 `.venv-tracking`이나 `.venv-topdown`에 구버전 Torch/MMCV를 설치하지 않는다. PMPose 및 SAM-pose2seg 1회 재분석은 완료했고 전체 BMP 반복은 미실행이다. SAM은 기존 CUDA 환경과 별도 `runtime/sam_pose2seg_v1` 의존성을 사용한다. 코드/모델은 보고서의 고정 해시를 유지한다. 같은 완료 실험은 재추론하지 않는다.

독립 검수 UI는 준비되어 있다. 전문가가 소수 프레임의 소유권·해부학적 좌우·보이는 점을 독립 검토해야 정확도 향상을 측정할 수 있다. 우선 30/120/180이면 검토자당 72항목이다. 전문가 답안이나 합의를 AI가 대신 채우지 않는다. 검수 도구만 추가하며 인식 개선을 대체하지 않는다. 관절각은 검증된 관측점 확보 후 진행한다.

실제 UI는 http://127.0.0.1:8765 로 실행했다. 실제 포트/PID는 server_state.json으로 확인한다. 서버는 사용자가 열어볼 수 있도록 남겼으며 중복 시작하지 않는다. 종료됐다면 PID 상태를 확인한 뒤 남은 .server.lock만 정리하고 launch_review.py로 재시작한다. 원본/주석 revisions/head는 삭제하지 않는다. 브라우저 테스트는 별도 QA 저장소였고 합성 점을 실제 파일에 넣지 않았다.

최신 top-down 도구는 30/120/180 세 표본으로 고정돼 있다. 설정/박스/모델 변경은 새 폴더에서 수행한다. `.venv-topdown`, vendor/rtmlib, models/rtmpose_dw_l_256x192를 사용하며 다시 설치/다운로드하지 않는다. setup 출처는 `data/derived/two_athlete/topdown_setup.json`, 버전은 `tools/two_athlete/requirements-topdown.txt`. RGB 입력 조건과 padding/원본 좌표 복원은 보고서 참조.

현재 재검출 도구는 7개 고정 표본용이며 기본 2표본씩 처리한다. 동일 결과는 완료 상태이므로 반복 추론하지 않는다. 새 ROI/모델/코드라면 새 결과 폴더가 필요하다. landmark_review.py는 좌표/가림/소유권 입력 계약만 검사하고 정답을 승인하지 않는다. 기존 120프레임 주석 패킷은 변경하지 않았다.

현재 cotracker_probe.py는 기본 61, 최대 181프레임이다. 기존 2초/6초 결과를 덮어쓰지 않는다. offline 미래 문맥 사용과 길이에 따른 앞부분 예측 변화에 주의한다. 20초 이후 문제/관절 추적/SAM 자동 복구는 아직 해결되지 않았다. 실제 전문가 검토 양식은 비어 있고 개발자 관찰 2건을 독립 정답으로 등록하지 않았다.

공식 코드는 이미 vendor/co-tracker에 있고 commit은 82e02e8029753ad4ef13cf06be7f4fc5facdda4d다. scaled_offline 가중치도 다운로드 완료. 출처/해시는 data/derived/two_athlete/cotracker3_setup.json 참고. 기존 .venv-tracking에서 vendor를 직접 import하며 pip 환경은 변경하지 않았다. 라이선스는 CC-BY-NC-4.0로 비상업 연구 실험에 한정하고 상용 배포용으로 취급하지 않는다.

SIFT 6표본과 광류 181프레임은 이미 완료됐다. 새 설정/프레임 목록이면 새 출력 폴더가 필요하다. 코드가 바뀐 뒤 과거 작업을 재개하려면 해당 runner_snapshot.py를 사용하고 광류는 함께 보존한 recovery_probe.py도 필요하다. 기존 결과, 빈 전문가 작업 파일, 공식 source/annotation 목록을 덮어쓰지 않는다.

## 환경 및 주의

- Python: `.venv-tracking\Scripts\python.exe`, CUDA 환경 유지. SIFT 실험은 CPU로 실행.
- Whole-Body top-down: `.venv-topdown\Scripts\python.exe`, CPU ONNXRuntime. 모델/코드 및 박스 고정. 원본 주석 파일은 여전히 미작성.
- CoTracker: `data/derived/two_athlete/vendor/co-tracker`, 모델 `data/derived/two_athlete/models/cotracker3_scaled_offline.pth`. 새로 다운로드하지 말고 고정 commit/해시를 먼저 확인.
- 원본: `data/derived/youtube_smoke/hC6CdluNUy8/source.mp4`, 1280x720, 2,418프레임.
- 원본 SHA256: `eca483a2e80749f8e07fe5554d12f7c671a5298174dbb59e5dc33ded1940fd75`.
- 현재 독립 전문가 정답 0개, 공식 source 목록 비어 있음. 개발용 영상은 이미 설정 검토에 사용했으므로 held-out test가 아님.
- 관절각/부상 위험 점수 없음. 후보 특징점은 관절점이 아님.
- 강제 종료로 `.running.lock`이 남으면 해당 실행 프로세스가 끝났는지 확인한 뒤 그 파일만 정리한다. 정상 완료 후 lock은 제거됨.
- 모델 추론은 실행 중이지 않다. 사용자가 쓸 실제 로컬 주석 서버만 실행 상태로 남겼다. SAM 자동 재연결/추적 복구는 아직 구현되지 않음.
