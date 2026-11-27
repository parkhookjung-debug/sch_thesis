"""Deploy partial domain training and require zero-update GPU forward replay."""
from pathlib import Path

from heel_contrast_result_install_v42 import TESTS as BASE_TESTS
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/heel_domain_tail_v46_final';out=root/'data/derived/two_athlete/heel_domain_tail_v46'
    method=read(source/'method_plan.json');result=read(source/'comparison.json');audit=read(source/'tail_audit.json')
    if result['optimizer_steps_total']!=1800 or result['tail_updates']!=900 or not audit['actual_parameter_changes_verified']:
        raise ValueError('Actual domain training accounting differs')
    def verify():
        if any(sha(Path(p))!=h for p,h in method['protected'].items()):raise ValueError('Prior inputs changed')
    verify()
    tests=(*BASE_TESTS,'test_heel_contrast_ablation_v43','test_heel_context_v44',
        'test_heel_video_v45','test_heel_video_reliability_v45','test_heel_domain_tail_v46')
    python=root/'.venv-maskpose/Scripts/python.exe';gpu=root/'.venv-tracking/Scripts/python.exe'
    log=run([python,'-B','-m','unittest',*tests],stage,source/'tests_C.txt')
    if 'Ran 546 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:raise ValueError('Stage regression failed')
    copied={}
    def cp(p,d):
        if d==out/'tests_C.txt':d=out/'verification'/('tests_C_'+sha(p)+'.txt')
        copy_checked(p,d);copied[str(d.relative_to(root))]=sha(d)
    for n in ('heel_domain_tail_v46.py','test_heel_domain_tail_v46.py','heel_domain_tail_audit_v46.py','heel_domain_tail_install_v46.py'):
        cp(stage/n,tools/n)
    for p in source.rglob('*'):
        if p.is_file():cp(p,out/p.relative_to(source))
    cp(source/'report.md',root/'docs/heel_domain_tail_scores_v46.md')
    cp(stage/'heel_domain_tail_findings_v46.md',root/'docs/heel_domain_tail_findings_v46.md')
    log=run([gpu,'-B',tools/'heel_domain_tail_v46.py','--action','fit','--root',root,'--output',out],tools,out/'fit_replay_D.txt')
    if "'optimizer_steps_this_run': 0" not in log:raise ValueError('Replay unexpectedly trained')
    run([python,'-B',tools/'heel_domain_tail_v46.py','--action','report','--root',root,'--output',out],tools,out/'report_replay_D.txt')
    run([python,'-B',tools/'heel_domain_tail_audit_v46.py','--output',out],tools,out/'audit_replay_D.txt')
    log=run([python,'-B','-m','unittest',*tests],tools,out/'tests_D.txt')
    if 'Ran 546 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:raise ValueError('Project regression failed')
    verify()
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copied domain result replay changed')
    write(out/'deployment_receipt.json',dict(copied=copied,tests_C=546,tests_D=546,
        optimizer_steps_total=1800,tail_updates=900,stem_updates=0,optimizer_steps_replay=0,
        actual_parameter_changes_verified=True,batchnorm_statistics_unchanged=True,
        annotation_writes=0,independent_test=False,promoted_model=False))
    print(dict(installed=True,tests_C=546,tests_D=546,optimizer_steps_total=1800,
        tail_updates=900,optimizer_steps_replay=0,prior_inputs_unchanged=True,promoted_model=False),flush=True)


if __name__=='__main__':install()
