"""Scoped v67 installation with frozen teacher and zero-update replay checks."""
from pathlib import Path
from heel_wholebody_install_v66 import TESTS as BASE_TESTS
from heel_interaction_compare_v67 import check
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS=(*BASE_TESTS,'test_heel_interaction_v67')


def install():
    stage=Path(__file__).resolve().parent; root=Path('D:/Assign/JIUJITSU'); tools=root/'tools/two_athlete'
    source=stage/'output/heel_interaction_v67'; check(source)
    for n,h in read(source/'result_receipt.json')['outputs'].items():
        if sha(source/n)!=h: raise ValueError('Frozen result differs')
    out=root/'data/derived/two_athlete/heel_interaction_v67'
    if (out/'deployment_receipt.json').exists(): raise ValueError('Phase already deployed')
    cpu=root/'.venv-maskpose/Scripts/python.exe'
    text=run([cpu,'-X','utf8','-B','-m','unittest',*TESTS],stage,source/'tests_C.txt')
    if 'Ran 985 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Stage tests failed')
    copied={}
    def cp(p,target):
        copy_checked(p,target); copied[str(target.relative_to(root))]=sha(target)
    for n in ('heel_interaction_features_v67.py','heel_interaction_compare_v67.py','test_heel_interaction_v67.py','heel_interaction_install_v67.py'):
        cp(stage/n,tools/n)
    for p in sorted(source.rglob('*')):
        if p.is_file(): cp(p,out/p.relative_to(source))
    cp(source/'report.md',root/'docs/heel_interaction_comparison_v67.md')
    cp(stage/'heel_interaction_findings_v67.md',root/'docs/heel_interaction_findings_v67.md')
    text=run([cpu,'-X','utf8','-B',tools/'heel_interaction_compare_v67.py','--action','run','--output',out],tools,out/'head_replay_D.txt')
    if "'optimizer_steps_this_run': 0" not in text: raise ValueError('Replay trained')
    run([cpu,'-X','utf8','-B',tools/'heel_interaction_compare_v67.py','--action','report','--output',out],tools,out/'report_replay_D.txt')
    text=run([cpu,'-X','utf8','-B','-m','unittest',*TESTS],tools,out/'tests_D.txt')
    if 'Ran 985 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Project tests failed')
    check(source); check(out)
    if any(sha(root/p)!=h for p,h in copied.items()): raise ValueError('Installed artifacts changed')
    write(out/'deployment_receipt.json',dict(copied=copied,tests_C=985,tests_D=985,
        new_auxiliaries=96,reused_teachers=48,scored_jobs=144,optimizer_steps_total=9600,replay_optimizer_steps=0,
        teacher_updates=0,encoder_updates=0,new_pose_examples=0,annotation_writes=0,production_model_modified=False,
        independent_test=False,athlete_ids_verified=False,clinical_results=None))
    print(dict(installed=True,tests_C=985,tests_D=985,replay_optimizer_steps=0,production_model_modified=False),flush=True)


if __name__=='__main__': install()
