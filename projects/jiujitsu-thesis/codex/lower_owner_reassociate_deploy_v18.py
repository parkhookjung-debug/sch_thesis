"""Install a failed-policy comparison without promoting it or changing labels."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

FILES=('lower_owner_reassociate_v18.py','lower_owner_reassociate_run_v18.py',
       'lower_owner_reassociate_report_v18.py','lower_owner_reassociate_deploy_v18.py',
       'test_lower_owner_reassociate_v18.py')


def install():
    stage=Path(__file__).parent.resolve();root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/lower_owner_reassociate_v18_verified';output=root/'data/derived/two_athlete/lower_owner_reassociate_v18'
    if (output/'deployment_receipt.json').exists():raise ValueError('Completed phase already exists')
    plan=read(source/'plan.json');protected=plan['protected'];old=(root/'RESUME.md').read_bytes();old_sha=sha(root/'RESUME.md')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Protected artifact changed')
    if any(sha(stage/n)!=h for n,h in plan['code_sha256'].items()):raise ValueError('Sealed algorithm changed')
    copied={}
    def copy(p,target):
        copy_checked(p,target);copied[str(target.relative_to(root))]=sha(target)
    for n in FILES:copy(stage/n,tools/n)
    for p in sorted(source.rglob('*')):
        if p.is_file():
            if p.suffix in ('.lock','.partial','.tmp'):raise ValueError('Incomplete artifact')
            copy(p,output/p.relative_to(source))
    copy(stage/'output/lower_owner_reassociate_v18/plan.json',output/'initial_failed_preflight/plan.json')
    copy(stage/'output/lower_owner_reassociate_v18_initial_failure.md',output/'initial_failed_preflight/failure.md')
    copy(stage/'lower_owner_reassociate_visual_v18.md',output/'report_readable/visual_notes.md')
    copy(stage/'lower_owner_reassociate_visual_v18.md',root/'docs/lower_owner_reassociate_visual_v18.md')
    copy(source/'report_readable/report.md',root/'docs/lower_owner_reassociate_v18.md')
    python=root/'.venv-maskpose/Scripts/python.exe';topdown=root/'.venv-topdown/Scripts/python.exe'
    for label,cwd in (('C',stage),('D',tools)):
        text=run([python,'-B','-m','unittest','test_lower_owner_reference_v15','test_lower_owner_server_v15',
            'test_small_expert_review_v1','test_small_expert_review_result_v1','test_lower_owner_evaluate_v16',
            'test_lower_owner_partial_v17','test_lower_owner_reassociate_v18'],cwd,output/f'tests_{label}.txt')
        if 'Ran 142 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Regression failure')
    run([python,'-B',tools/'lower_owner_reassociate_run_v18.py','--phase',output],tools,output/'analysis_replay_D.txt')
    run([topdown,'-B',tools/'lower_owner_reassociate_report_v18.py','--phase',output],tools,output/'report_replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copied/replayed bytes differ')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Human/cache/model artifact changed')
    if sha(root/'RESUME.md')!=old_sha:raise ValueError('Concurrent resume change')
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not old.startswith(marker):raise ValueError('Resume marker mismatch')
    entry='''## 2026-10-06: 선수 소유권 재연결 대조 v18 (개선 없음)

사용자 해봐 승인. lower_owner_reassociate_v18 독립 단계 설치. v17 전체12장/26visible하체/80후보를 보존하고 RTMO 입력 상체와 RTMW 출력 상체로 전체pose 및 hip-chain 재귀속 비교. 신규모델0/학습0/새영상0/답지변경0. 기존 검토자1 revision9ed02ec8... 단일 개발자료, primary4장10ownerGT, 독립평가X. auxiliary16점 ownerunknown/measurementFalse 그대로. 하체GT에 가까운 슬롯 선택X/좌표변경X/후보추가X.

전체pose named공통upper최소3/어깨hip각포함/RTMOtorso median scale min20px; cost<=.75/행열margin>=.15. hip sidefree 최근접/<=.5/margin>=.15; owner로3+chain충돌시전부보류. 모든threshold 평가전sealed/기존개발결과후설계/notpreregister. 입력RTMO->human몸통60px mapping/10pxsidefreematching exact유지.

input_slot,whole_supported,whole_selective,hip_selective 위치모두19/26(20px21/26)/후보80 exact; 소유권3/10,3/10,1/10,1/10(20px4,4,1,1). slot재귀속0; 소유권보류0,0,24,26. whole supported_same5/ambiguous3/no_pair4. primary4중3whole모호. hip ownercapacity case03sample2 4chain,case04sample1 3chain,case04sample2 3chain 충돌. 가까운hip 및wholepose교환만으로 mixed 하체 귀속개선못함. 감소후보/보류를precision상승으로주장X. 새정책운영채택X/경고0/각도ROM그립탭부상평가X.

초기cache wholebody=null adapter TypeError, 결과저장0/threshold변경0; failedplan보존후empty출력adapter수정 verifiedplan별도. 처음 report그림 label밀집, 원본report보존하고 report_readable에leaderline label배치만개선. leaderline은 label연결/not해부학chain. 4비교그림/단일검토자GT/상체anchor/baseline/whole지원/whole보류/hip보류. docs/lower_owner_reassociate_v18.md 및visual. C/D각142review/eval/partial/reassociate tests(skip0),D분석+4읽기쉬운PNG exactreplay. protectedhumanheads/v16/v17/cache/model SHA불변, 기존이력보존.

문헌 PAF arxiv1611.08050/BUCTD2306.07879 원문확인. PAF재현X/BUCTD새학습X. 다음은박스slot근접추가튜닝보다 실제RGB관절/다리별ownership+시간연결의독립대조. 기존point owner정답에는hip/좌우/다리pairingGT없음; 보이지않는관절추정답지/평가답지학습후동일평가X. 새로운개발학습자료와원본/선수세션분리시험 필요. 사용자다음승인후.

'''
    (root/'RESUME.md').write_bytes(marker+b'\n\n'+entry.encode('utf-8')+old[len(marker):].lstrip(b'\r\n'))
    summary=read(source/'analysis/summary.json')
    write(output/'deployment_receipt.json',dict(status='no_ownership_improvement_no_promotion',tests_C=142,tests_D=142,
        methods=summary['methods'],new_model_calls=0,new_training_steps=0,coordinate_changes=0,
        production_alerts=0,model_promoted=False,copied_replay_exact=True,copied=copied,
        protected_unchanged=protected,resume_history_preserved=True))
    print(dict(installed=True,tests_C=142,tests_D=142,owner_improvement=False,model_promoted=False))


if __name__=='__main__':install()
