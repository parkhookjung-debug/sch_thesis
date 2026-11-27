"""Install a new blank human review; QA labels stay in a separate derived folder."""
from pathlib import Path
import re
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run
from lower_owner_launch_v15 import launch

FILES=('lower_owner_reference_v15.py','lower_owner_prepare_v15.py','lower_owner_launch_v15.py',
       'lower_owner_deploy_v15.py','test_lower_owner_reference_v15.py','test_lower_owner_server_v15.py',
       'lower_owner_review_qa_v15.cjs','start_lower_owner_review_v15.cmd')


def install():
    stage=Path(__file__).parent.resolve();root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    packet=stage/'output/lower_owner_packet_v15';output=root/'data/derived/two_athlete/lower_owner_packet_v15'
    if (output/'deployment_receipt.json').exists():raise ValueError('Completed phase exists; preserve answers')
    qa=stage/'output/lower_owner_qa_v15_verified';verification=read(qa/'verification.json')
    if verification['count']!=24 or verification['errors'] or not verification['qa_only']:raise ValueError('Browser QA incomplete')
    protected=read(packet/'selection_receipt.json')['protected']
    for p in (root/'data/annotations').rglob('head.json'):protected[str(p)]=sha(p)
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Existing human/source artifact changed')
    old=(root/'RESUME.md').read_bytes();oldsha=sha(root/'RESUME.md');copied={}
    def copy(p,target):
        copy_checked(p,target);copied[str(target.relative_to(root))]=sha(target)
    for n in FILES:copy(stage/n,tools/n)
    for n in ('index.html','app.js','style.css','lucide.js','server.py'):
        copy(stage/'lower_owner_review_app_v15'/n,tools/'lower_owner_review_app_v15'/n)
    for p in sorted(packet.rglob('*')):
        if p.is_file():copy(p,output/p.relative_to(packet))
    copy(stage/'lower_owner_reference_v15.md',root/'docs/lower_owner_reference_v15.md')
    qadir=root/'data/derived/two_athlete/lower_owner_review_qa_v15';qadir.mkdir(parents=True,exist_ok=True)
    for n in ('verification.json','desktop_guide.png','desktop_raw.png','mobile_guide.png','mobile_raw.png','QA_export.json'):
        copy(qa/n,qadir/n)
    testcounts={};python=root/'.venv-maskpose/Scripts/python.exe'
    for label,cwd in (('C',stage),('D',tools)):
        text=run([python,'-B','-m','unittest','test_lower_owner_reference_v15','test_lower_owner_server_v15',
                  'test_small_expert_review_v1','test_small_expert_review_result_v1'],cwd,qadir/f'tests_{label}.txt')
        match=re.search(r'Ran (\d+) tests',text)
        if not match or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Review regression failed')
        testcounts[label]=int(match[1])
    if testcounts['C']!=testcounts['D']:raise ValueError('C/D test count mismatch')
    state=launch(tools/'lower_owner_review_app_v15/server.py',python,output,root/'data/annotations/lower_owner_v15')
    from urllib.request import Request,urlopen
    for s in ('1','2'):
        token=state['urls'][s].split('#access=')[1]
        with urlopen(Request(f"http://127.0.0.1:{state['port']}/api/session",headers={'X-Review-Slot':s,'X-Review-Access':token}),timeout=3) as r:
            import json
            data=json.loads(r.read())
        if data['review']['annotation_source']!='human' or data['validation']['reviewed']!=0 or data['review']['submitted']:
            raise ValueError('New human store must be completely blank')
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copied files changed')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Existing annotation changed')
    if sha(root/'RESUME.md')!=oldsha:raise ValueError('Concurrent resume edit')
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not old.startswith(marker):raise ValueError('Resume header mismatch')
    entry=f'''## 2026-10-06: 간편 하체 소유권 원본 답지 v15

사용자 답지부터 시작 요청. lower_owner_reference_v15 설치/서버 {state['port']} 실행. 원본6case/5group에서 modelscore·검출성공여부 읽지 않고 task시간1/3·2/3 총12장 선택(case02실패포함), 기존development/notindependent/새촬영X. 각선수몸통1+무릎2+발목2 최대120항목. sidefree/kind-owner 목표,번호는좌우·같은다리pairing·시간ID아님. 모든초기좌표null/실제두검토자0/120 확인. source images/media이전SHA보존, 기존humanheads불변. AI점표시/모델학습0.

사용자편의: 예시도식·저장안되는연습click,case별A/B옷설명,전후영상,클릭자동다음,점끌기/zoom/pan/undo/redo,가림·화면밖·ownerunknown좌표null,전체불확실입력,autosave+localdraft/append-onlyrevision/conflict409,역할별token분리/CSRF/host검사,exportJSON. 비전문가/기존AI노출도기록가능 but맹검독립GT승격X. 사람답지purpose development_evaluation_not_training,학습자동사용X. single검토임시기준후합의/조정필요.

예시desktop/mobile확인, QA24checks/errors0/networkexternal0. QA는C/Dderived별도annotation_source=qa/실제human변환거부. C/D각{testcounts['C']}reviewtests(skip0). 초기CSPblob영상차단수정, QA상대output 절대경로수정,Windows포트중복bind SO_EXCLUSIVEADDRUSE수정. 실패로그보존. 사용자서버이전답안/포트임의종료X/미확정좌표자동생성X. 시작cmd tools/two_athlete/start_lower_owner_review_v15.cmd. docs/lower_owner_reference_v15.md.

다음은사용자가답지를만든뒤 기준완성·두검토일치/중복/가시성 검증→선수별무릎발목owner/kind 분류·고정모델위치비교부터. 이12장을학습과최종평가에동시사용X/좌우다리·각도·부상·힐그립추정GT승격X. 독립새촬영평가 별도. 사용자입력기다림.

'''
    (root/'RESUME.md').write_bytes(marker+b'\n\n'+entry.encode('utf-8')+old[len(marker):].lstrip(b'\r\n'))
    write(output/'deployment_receipt.json',dict(status='blank_human_sidefree_reference_ready',review_tests=testcounts,
          browser_checks=24,blank_human_reviewers=2,blank_points_per_reviewer=120,frames=12,source_groups=5,
          primary_model_changed=False,new_training_steps=0,independent_test=False,training_approved=False,
          protected_unchanged=protected,copied=copied,server_port=state['port'],resume_history_preserved=True))
    print(dict(installed=True,tests=testcounts,browser_checks=24,urls=state['urls'],human_points_prefilled=0))


if __name__=='__main__':install()
