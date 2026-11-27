"""Install frozen single-review baseline comparison without changing annotations."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

FILES=('lower_owner_evaluate_v16.py','lower_owner_compare_v16.py','lower_owner_report_v16.py',
       'lower_owner_deploy_v16.py','test_lower_owner_evaluate_v16.py')


def install():
    stage=Path(__file__).parent.resolve();root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/lower_owner_compare_v16';output=root/'data/derived/two_athlete/lower_owner_compare_v16'
    if (output/'deployment_receipt.json').exists():raise ValueError('Completed comparison exists')
    plan=read(source/'plan.json');protected=dict(plan['protected'])
    for p in (root/'data/annotations').rglob('head.json'):protected[str(p)]=sha(p)
    for p,h in protected.items():
        if sha(Path(p))!=h:raise ValueError('Protected human/source changed')
    if any(sha(stage/n)!=h for n,h in plan['code_sha256'].items()):raise ValueError('Sealed evaluator changed')
    previous=(root/'RESUME.md').read_bytes();resume_sha=sha(root/'RESUME.md');copied={}
    def copy(p,target):
        copy_checked(p,target);copied[str(target.relative_to(root))]=sha(target)
    for n in FILES:copy(stage/n,tools/n)
    for p in sorted(source.rglob('*')):
        if p.is_file():copy(p,output/p.relative_to(source))
    copy(source/'report/report.md',root/'docs/lower_owner_compare_v16.md')
    copy(stage/'lower_owner_visual_v16.md',root/'docs/lower_owner_visual_v16.md')
    copy(stage/'lower_owner_visual_v16.md',output/'report/visual_notes.md')
    python=root/'.venv-maskpose/Scripts/python.exe';topdown=root/'.venv-topdown/Scripts/python.exe'
    for label,cwd in (('C',stage),('D',tools)):
        text=run([python,'-B','-m','unittest','test_lower_owner_reference_v15','test_lower_owner_server_v15',
           'test_small_expert_review_v1','test_small_expert_review_result_v1','test_lower_owner_evaluate_v16'],cwd,output/f'tests_{label}.txt')
        if 'Ran 100 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Review/evaluation regression failed')
    run([python,'-B',tools/'lower_owner_compare_v16.py','--phase',output],tools,output/'analysis_replay_D.txt')
    run([topdown,'-B',tools/'lower_owner_report_v16.py','--phase',output],tools,output/'report_replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copied/replayed bytes differ')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Prior reference changed')
    if sha(root/'RESUME.md')!=resume_sha:raise ValueError('Concurrent resume edit')
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not previous.startswith(marker):raise ValueError('Resume marker mismatch')
    summary=read(source/'analysis/summary.json')
    entry='''## 2026-10-06: 검토자1 답지 기준 선수별 하체 비교 v16

사용자 검토자2못구함/1로진행 요청. reviewer1 submitted revision9ed02ec8ed557cb1f604005a41b63a34b5e44859824bc33688d5695ecfd12b8c 고정private snapshot,원humanhead·좌표·상태·이름불변. 120항목=visible37(몸통11+하체26)/occluded48/ownerunknown35. 새라벨·학습·모델추론0. 단일자기보고전문가/기존개발6clip5source/not독립·합의GT. 새분류기학습X,현재고정baseline평가.

owner/kind sidefree와위치비교분리. 양human몸통있는case03/04각2장=4장/10하체점을primary소유권분모. 나머지16은위치참고만/숨은몸통생성X. 공통v12선택RTMO 어깨mean-골반mean중앙점→human몸통양방향margin12px/max60px대응. 모든모델입력slotmapping같음/하체GT로owner결정X,modelunmapped미일치분모유지. sensitivity40/60/80별도/튜닝X. 지도대조이전에코드/settingsseal butlabels가용성확인후/공개사전등록X.

전체26위치10px일치(선수무시)RTMO3/RTMW10/preNet4/CoAM1. owner+kind+위치10px일치/10은1/3/1/1,20px는2/4/1/2. primaryRTMW3/10=개발부분집합30%not일반인식률. 상체대응안되는humanframe모델소유gray/unmapped. 모델positive-response 유한영상내좌표raw진단/가시성threshold·확률보정X. kind별max2/slot동일예산. scipyLSAdummy+maxhit/min거리,중복대응X/미예측미일치유지.

12장중4nopair,그안visible12점이라선택쌍파이프라인출력없음. 원rawRTMO완전미검출과선택기거부구분추후/RTMW자체미검출12개로주장X. owner4장RTMW위치6/10 vsowner3/10,공간매칭상대slot3(전체IDerror율X). v14single_regiongate좌표정제X/originalargmax유지: preNet후보64→47/CoAM64→41,일치수원본동일. 제거모두FP단정X/precision·FPRnull/정확도상승X. RTMW현재자료최다일치not새SOTA/운영모델교체X.

12frame모두human/RTMO/RTMW/preNet/CoAM6panel 그림보존. case03sample1및case02sample1/2 개발시각확인/별도GTX. docs/lower_owner_compare_v16.md/visual.md. C/D각100review/evaltests skip0, analysis/report12png byte재현. 사람답안헤드/영상/기존모델cache SHA보호. 기본UI·모델·그립탭·부상경고0,좌우/다리pairing/시간ID없음. 원검토자2빈상태유지/사용자재답지강요X.

다음은기준선RTMW유지하며선택쌍실패12점과소유권연결오류분리대조. 원개발답지평가용으로유지/여기학습·문턱튜닝하면개발적응으로기록하고별도heldout자료확보. 기존weak최적화무작정반복X. 사용자다음승인후.

'''
    (root/'RESUME.md').write_bytes(marker+b'\n\n'+entry.encode('utf-8')+previous[len(marker):].lstrip(b'\r\n'))
    write(output/'deployment_receipt.json',dict(status='single_review_frozen_owner_baseline_not_final_accuracy',
        tests_C=100,tests_D=100,review_revision=plan['review_revision'],copied=copied,protected_unchanged=protected,
        replay_exact=True,frames=12,visible_lower_points=26,owner_reference_frames=4,owner_reference_points=10,
        methods=summary['methods'],new_training_steps=0,new_model_forwards=0,independent_test=False,
        primary_model_promoted=False,production_alerts=0,resume_history_preserved=True))
    print(dict(installed=True,tests_C=100,tests_D=100,source_labels_unchanged=True,
         report=str(root/'docs/lower_owner_compare_v16.md'),rtmw_owner_hits='3/10',rtmw_geometry_hits='10/26'))


if __name__=='__main__':install()
