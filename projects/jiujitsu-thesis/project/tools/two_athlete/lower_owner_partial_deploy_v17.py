"""Install isolated partial-observation comparison and preserve the human reference."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

FILES=('lower_owner_partial_v17.py','lower_owner_partial_infer_v17.py','lower_owner_partial_analyze_v17.py',
       'lower_owner_partial_report_v17.py','lower_owner_partial_deploy_v17.py','test_lower_owner_partial_v17.py')


def install():
    stage=Path(__file__).parent.resolve();root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/lower_owner_partial_v17_verified';output=root/'data/derived/two_athlete/lower_owner_partial_v17'
    if (output/'deployment_receipt.json').exists():raise ValueError('Completed phase exists')
    plan=read(source/'plan.json');protected=dict(plan['protected'])
    for p in (root/'data/annotations').rglob('head.json'):protected[str(p)]=sha(p)
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Protected previous artifact changed')
    if any(sha(stage/n)!=h for n,h in plan['code_sha256'].items()):raise ValueError('Sealed code changed')
    old=(root/'RESUME.md').read_bytes();old_sha=sha(root/'RESUME.md');copied={}
    def copy(p,target):
        copy_checked(p,target);copied[str(target.relative_to(root))]=sha(target)
    for n in FILES:copy(stage/n,tools/n)
    for p in sorted(source.rglob('*')):
        if p.is_file():
            if p.suffix in ('.lock','.partial','.tmp'):raise ValueError('Incomplete inference')
            copy(p,output/p.relative_to(source))
    copy(stage/'output/lower_owner_partial_v17/plan.json',output/'initial_failed_preflight/plan.json')
    copy(stage/'output/lower_owner_partial_v17_initial_failure.md',output/'initial_failed_preflight/failure.md')
    copy(stage/'lower_owner_partial_visual_v17.md',output/'report/visual_notes.md')
    copy(stage/'lower_owner_partial_visual_v17.md',root/'docs/lower_owner_partial_visual_v17.md')
    copy(source/'report/report.md',root/'docs/lower_owner_partial_v17.md')
    python=root/'.venv-maskpose/Scripts/python.exe';topdown=root/'.venv-topdown/Scripts/python.exe'
    for label,cwd in (('C',stage),('D',tools)):
        text=run([python,'-B','-m','unittest','test_lower_owner_reference_v15','test_lower_owner_server_v15',
                 'test_small_expert_review_v1','test_small_expert_review_result_v1','test_lower_owner_evaluate_v16',
                 'test_lower_owner_partial_v17'],cwd,output/f'tests_{label}.txt')
        if 'Ran 120 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Regression failure')
    text=run([topdown,'-B',tools/'lower_owner_partial_infer_v17.py','--phase',output],tools,output/'inference_replay_D.txt')
    if "'new_rtmw_calls_this_run': 0" not in text:raise ValueError('Cache replay repeated model calls')
    run([python,'-B',tools/'lower_owner_partial_analyze_v17.py','--phase',output],tools,output/'analysis_replay_D.txt')
    run([topdown,'-B',tools/'lower_owner_partial_report_v17.py','--phase',output],tools,output/'report_replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copied/replayed bytes differ')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Original human/model/caches changed')
    if sha(root/'RESUME.md')!=old_sha:raise ValueError('Concurrent resume edit')
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not old.startswith(marker):raise ValueError('Resume marker mismatch')
    summary=read(source/'analysis/summary.json')
    entry='''## 2026-10-06: 단일관측 보존형 하체 위치 복구 v17

사용자 해봐 승인. lower_owner_partial_v17 설치. v16미출력4장모두rawRTMO1/retained1→쌍선택unknowncount;중복제거삭제나여러쌍경쟁실패X. v16RTMW8primary쌍출력/평가exact보존,scopeunknown+native1관측에만current자동bbox RTMW133추론. 실제신규RTMW4/RTMO0/학습0/영상0/수동crop0. currentCOCO어깨·hip조건새생성X/2명강제X/좌표fusionX. 모델SHA bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054,rtmlibcommit원본확인/CPU4thread/RGB288x384.

single16하체후보frame별aux_single namespace/ownerNone/identityFalse/measurementFalse/velocityNone. 기본RTMW64후보+single16=80. bodymissingGT없음을추정으로채우지않음. singleposecrop두사람포함·modeltarget변경가능이라primaryID귀속금지. 기본UI/운영경고/측정변경0. 기존GTsingle review revision9ed02ec8... 그대로/합의·독립GTX.

같은26위치10px기준 baseline10/26→+native16/26→+singleRTMW19/26. 20px11→17→21. primaryowner10점3/10모두동일/새verifiedowner0/두선수복구0. 이전미출력12GT중native6/RTMW9위치일치: case02sample1 4/6 vs4/6;case02sample2 0/4 vs3/4;case05sample1 0GT;case05sample2 2/2 vs2/2. 출력있는frame8→12는후보증가not2선수검출률. 기존paired8좌표·matchingexact/기존hit10ref목록보존.

후보budget64→80/추가추론4로다른compute/coverage조건. precision/FPRnull,미주석추가후보FP단정X. 19/26=owner무시위치일치/not73.1%선수별인식률. 단일한개검출의관절위치복구효용확인only/소유권·각도·그립·탭·부상위험미검증. 전체새분류기학습X/최선모델/SOTA승격X. RTMO CVPR2024/RTMW공개model사용/논문APFPS차용X.

4그림/비교report docs/lower_owner_partial_v17.md,visual.md. case02sample2실제RTMO상대상부발후보→RTMW서있는사람하체로target바뀔가능성시각확인/별도GTX;case05sample2visible2일치 but소유미검증. 최초topdownimport SciPy오류모델0(4관절상수import때평가모듈연결) failedplan보존/상수분리후verified새plan4forward;기존venv추가설치0. C/D각120review/partialtests(skip0),D캐시추가call0/analysis+4png bytesexact. 기존humanheads·v16/model/이미지SHA보호. 아래이력보존.

다음은primary RTMW잘찍지만상대선수로연결되는3개개발사례의현재RGB소유권근거비교. partial좌표를자동A/B승격X/사용자검토2강요X/이답지학습과최종평가겸용X. 사용자다음승인후.

'''
    (root/'RESUME.md').write_bytes(marker+b'\n\n'+entry.encode('utf-8')+old[len(marker):].lstrip(b'\r\n'))
    write(output/'deployment_receipt.json',dict(status='partial_location_recovery_without_verified_athlete_ownership',
        tests_C=120,tests_D=120,original_actual_rtmw_calls=4,cached_new_rtmw_calls=0,new_training_steps=0,
        methods=summary['methods'],paired_frames_preserved_exact=8,physical_two_athlete_recoveries=0,
        auxiliary_verified_owners=0,primary_model_promoted=False,production_alerts=0,
        copied_replay_exact=True,copied=copied,protected_unchanged=protected,resume_history_preserved=True))
    print(dict(installed=True,tests_C=120,tests_D=120,location_hits='10/26 -> 19/26',owner_hits='3/10 unchanged',actual_new_rtmw_calls=4))


if __name__=='__main__':install()
