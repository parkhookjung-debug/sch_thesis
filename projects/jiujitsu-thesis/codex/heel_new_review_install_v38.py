"""Install four raw candidates and a separate editable-proposal review store."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from heel_comparison_deploy_v30 import MODULES
from heel_new_review_launch_v38 import start
from youtube_event_deploy_v1 import run


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/heel_new_review_v38';out=root/'data/derived/two_athlete/heel_new_review_v38'
    qa=stage/'output/heel_new_review_qa_v38';qa_receipt=read(qa/'qa_receipt.json')
    if (out/'deployment_receipt.json').exists():raise ValueError('Already installed')
    if qa_receipt['errors'] or qa_receipt['qa_fixture'] is not True:raise ValueError('QA must pass separately')
    for name,h in qa_receipt['asset_sha256'].items():
        if sha(stage/'heel_new_review_app_v38'/name)!=h:raise ValueError('Assets changed after QA')
    prepared=read(source/'preparation_receipt.json')
    if prepared['clips']!=4 or prepared['proposed_segments']!=8 or prepared['human_confirmed_segments']!=0:
        raise ValueError('Written review note does not match current packet')
    protected=dict(read(source/'data_plan.json')['protected'])
    for p in (root/'data/annotations/heel_semantic_v34/reviewer_1/head.json',
              root/'data/annotations/heel_interval_v26/reviewer_1/head.json',
              root/'data/derived/two_athlete/heel_youtube_cycle_v37/deployment_receipt.json'):
        protected[str(p)]=sha(p)
    tests=(*MODULES,'test_heel_review_result_v31','test_heel_sensitivity_v33','test_heel_semantic_v34',
        'test_heel_semantic_result_v35','test_heel_binary_core_v36','test_heel_balanced_repeat_v37','test_heel_new_review_v38')
    text=run([root/'.venv-maskpose/Scripts/python.exe','-B','-m','unittest',*tests],stage,source/'tests_C.txt')
    if 'Ran 435 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Stage regression failed')
    copied={}
    def cp(p,d):
        copy_checked(p,d);copied[str(d.relative_to(root))]=sha(d)
    for name in ('heel_new_review_v38.py','test_heel_new_review_v38.py','heel_new_review_launch_v38.py',
                 'heel_new_review_qa_v38.cjs','heel_new_review_readonly_v38.cjs','heel_new_review_install_v38.py'):
        cp(stage/name,tools/name)
    for name in qa_receipt['asset_sha256']:
        cp(stage/'heel_new_review_app_v38'/name,tools/'heel_new_review_app_v38'/name)
    for p in sorted(source.rglob('*')):
        if p.is_file():cp(p,out/p.relative_to(source))
    cp(stage/'heel_new_review_v38.md',root/'docs/heel_new_review_v38.md')
    for name in ('qa_receipt.json','desktop.png','mobile.png'):cp(qa/name,out/'qa_ui'/name)
    run([root/'.venv-maskpose/Scripts/python.exe','-B',tools/'heel_new_review_v38.py','--action','propose','--output',out],
        tools,out/'proposal_replay_D.txt')
    text=run([root/'.venv-maskpose/Scripts/python.exe','-B','-m','unittest',*tests],tools,out/'tests_D.txt')
    if 'Ran 435 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Project regression failed')
    state=start(False)
    node=Path('C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe')
    run([node,tools/'heel_new_review_readonly_v38.cjs',root/'data/annotations/heel_new_review_v38',out/'readonly_live'],
        tools,out/'readonly_live_log.txt')
    live=read(out/'readonly_live/receipt.json')
    if live['save_requests'] or live['confirmed_segments'] or live['playable_clips']!=4:raise ValueError('Live human store must remain blank')
    if any(sha(root/p)!=h for p,h in copied.items()) or any(sha(Path(p))!=h for p,h in protected.items()):
        raise ValueError('Copied artifact or original human/source input changed')
    write(out/'deployment_receipt.json',dict(installed=True,tests_C=435,tests_D=435,ui_checks=qa_receipt['checks'],
        copied=copied,protected=protected,old_annotation_writes=0,new_confirmed_segments=0,
        proposal_optimizer_steps=100,new_video_supervised_steps=0,independent_test=False,port=state['port']))
    print(dict(installed=True,tests=435,clips=4,seconds=prepared['seconds'],segments=8,url=live['url']))


if __name__=='__main__':install()
