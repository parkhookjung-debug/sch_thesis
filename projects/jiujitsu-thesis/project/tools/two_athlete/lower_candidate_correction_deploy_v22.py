"""Install correction workflow and copy existing human work without rewriting it."""
import copy
from pathlib import Path

from heel_setup_geometry_probe_v1 import read,sha,write
from lower_candidate_review_app_v21.server import Store
from lower_candidate_review_v21 import blank
from lower_candidate_deploy_v21 import TESTS
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run


def migrate(old_packet,old_answers,new_packet,new_answers):
    packet=read(new_packet/'packet.json');previous=read(old_packet/'packet.json')
    store=Store(new_packet,new_answers,False);records={}
    for slot in ('1','2'):
        h=read(old_answers/('reviewer_'+slot)/'head.json')['revision']
        path=old_answers/('reviewer_'+slot)/'revisions'/(h+'.json')
        if sha(path)!=h:raise ValueError('Original human revision changed')
        original=read(path)['review']
        if original['annotation_source']!='human_model_assisted' or original['packet_id']!=previous['packet_id']:
            raise ValueError('Original provenance')
        migrated=blank(packet,slot);migrated['descriptors']=copy.deepcopy(original['descriptors'])
        for f in packet['frames']:
            before=next(ff for ff in previous['frames'] if ff['key']==f['key'])
            if f['image_sha256']!=before['image_sha256']:raise ValueError('Migration image mismatch')
            old=original['frames'][f['key']];target=migrated['frames'][f['key']]
            target['scope']=old['scope'];target['extra']=copy.deepcopy(old['extra'])
            for p in f['proposals']:
                prior=next(pp for pp in before['proposals'] if pp['id']==p['id'])
                if p['xy']!=prior['xy']:raise ValueError('Migration original point mismatch')
                target['labels'][p['id']]=copy.deepcopy(old['labels'][p['id']])
            for p in before['proposals']:
                if p['id'] in target['labels']:continue
                label=old['labels'][p['id']]
                if label['kind']!='unreviewed' or label['xy']!=p['xy']:
                    target['extra'].append(dict(id='manual_v21_'+p['id'],**copy.deepcopy(label)))
        old_state=store.load(slot)
        if migrated!=old_state['review']:store.save(slot,migrated,old_state['revision'])
        records[slot]=dict(source_revision=h,source_revision_sha256=sha(path),
            target_revision=store.load(slot)['revision'],submitted_reset=False,
            automatic_new_answers=0,source_packet_id=previous['packet_id'])
    write(new_answers/'migration.json',dict(records=records,old_answers_preserved=True,
        later_old_server_edits_not_auto_synced=True))
    return records


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/lower_candidate_correction_v22';output=root/'data/derived/two_athlete/lower_candidate_correction_v22'
    if (output/'deployment_receipt.json').exists():raise ValueError('Already installed')
    protected=read(source/'packet/preparation_receipt.json')['protected']
    old_answers=root/'data/annotations/lower_candidate_v21'
    for p in old_answers.glob('reviewer_*/head.json'):protected[str(p)]=sha(p)
    for p,h in protected.items():
        if sha(Path(p))!=h:raise ValueError('Protected source changed')
    copied={}
    def cp(p,dest):copy_checked(p,dest);copied[str(dest.relative_to(root))]=sha(dest)
    for n in ('lower_candidate_correction_prepare_v22.py','lower_candidate_correction_export_v22.py',
        'lower_candidate_correction_launch_v22.py','lower_candidate_correction_deploy_v22.py',
        'test_lower_candidate_correction_v22.py','lower_candidate_correction_qa_v22.cjs'):
        cp(stage/n,tools/n)
    for p in (stage/'lower_candidate_review_app_v22').glob('*'):
        if p.is_file():cp(p,tools/'lower_candidate_review_app_v22'/p.name)
    for p in source.rglob('*'):
        if p.is_file():cp(p,output/p.relative_to(source))
    qa=stage/'output/lower_candidate_correction_qa_v22'
    for p in qa.rglob('*'):
        if p.is_file() and p.name not in ('access.json','server_state.json'):
            cp(p,output/'qa'/p.relative_to(qa))
    cp(stage/'lower_candidate_correction_v22.md',root/'docs/lower_candidate_correction_v22.md')
    for label,cwd in (('C',stage),('D',tools)):
        text=run([root/'.venv-maskpose/Scripts/python.exe','-B','-m','unittest',*TESTS,'test_lower_candidate_correction_v22'],
            cwd,output/f'tests_{label}.txt')
        if 'Ran 242 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Tests failed')
    run([root/'.venv-maskpose/Scripts/python.exe','-B',tools/'lower_candidate_correction_prepare_v22.py',
        '--source',root/'data/derived/two_athlete/lower_candidate_v21','--output',output/'packet'],tools,output/'replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copy/replay changed')
    migration=migrate(root/'data/derived/two_athlete/lower_candidate_v21/packet',old_answers,output/'packet',
        root/'data/annotations/lower_candidate_correction_v22')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Old human/source changed')
    prior=(root/'RESUME.md').read_bytes();marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not prior.startswith(marker):raise ValueError('Resume format')
    entry=('## 2026-10-06: AI 초안 수정형 하체 검토 v22\n\n'
        '사용자 AI가인식한것을수정만요청. v21 원cacheRTMO/RTMW만재사용, '
        '6frames52주후보(RTMW40/RTMO12), 보조23점화면제외/notFP·음성. 원v21답지출력SHA보존. '
        '상체RGB4patchsqrt hist/Hellinger첫화면좌A우B reference appearance draft, '
        '.85distance/.08margin/unknown유지; 실제owner정답·연속physicalIDX.\n\n'
        'lower_candidate_review_app_v22: 초기kind/owner/xy점선AI표시, 조회시저장0/사람확정0. '
        'drag만으로수정저장/종류·owner단독수정/프레임A/B교환/제외보류·명시nonjoint/추가점/undo/redo. '
        '이화면확인버튼한번으로기존수정유지+남은AI수용+다음, 마지막전체완료. '
        'A/B초안·선수기준도사람프레임확인시수용/not모든화면자동완료. '
        'export accepted_ai_draft/corrected_ai_draft/manual_added와AI원본보존/독립GTX.\n\n'
        '별도v22답지저장소에v21원본리비전스냅샷기록해기존사람작업migration, '
        '제외된old후보에human판정있으면manual점보존. old서버나중편집자동동기화X. '
        'C/D242unit각(skip0)/새17, QA25checks/errors0/mobileoverflow0/캔버스nonblank. '
        'D초안재생성bytesexact/추가NN0·학습0·새영상0·새사람답지0/인식률개선주장X. '
        'docs/lower_candidate_correction_v22.md. 서버8822기본/자유포트선택별도; v21서버중단삭제X. '
        '권한미확인/optimizerFalse/임상경고X. 사용자검토후다음단계승인대기.\n\n').encode('utf-8')
    (root/'RESUME.md').write_bytes(marker+b'\n\n'+entry+prior[len(marker):].lstrip(b'\r\n'))
    write(output/'deployment_receipt.json',dict(installed=True,tests_C=242,tests_D=242,qa_checks=25,
        source_protected=protected,copied=copied,migration=migration,model_calls=0,training_steps=0,
        new_human_labels=0,production_promoted=False,owner_verified=False,independent_accuracy=None,replay_exact=True))
    print(dict(installed=True,tests_C=242,tests_D=242,qa_checks=25,proposals=52))


if __name__=='__main__':install()
