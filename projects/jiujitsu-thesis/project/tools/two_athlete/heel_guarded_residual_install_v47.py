"""Deploy guarded sidecar experiment with exact no-update replay."""
from pathlib import Path
import shutil

from heel_contrast_result_install_v42 import TESTS as BASE_TESTS
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/heel_guarded_residual_v47';out=root/'data/derived/two_athlete/heel_guarded_residual_v47'
    plan=read(source/'data_plan.json');result=read(source/'comparison.json');audit=read(source/'preservation_audit.json')
    if result['optimizer_steps_total']!=2700 or audit['total_new_optimizer_steps']!=3600:
        raise ValueError('Actual sidecar accounting differs')
    def verify():
        if any(sha(Path(p))!=h for p,h in plan['protected'].items()):raise ValueError('Prior inputs changed')
    verify()
    failure=out/'replay_D.txt'
    if failure.exists() and 'Saved residual forward replay differs' in failure.read_text(encoding='utf-8'):
        copy_checked(failure,out/'replay_first_failure_D.txt')
    tests=(*BASE_TESTS,'test_heel_contrast_ablation_v43','test_heel_context_v44',
        'test_heel_video_v45','test_heel_video_reliability_v45','test_heel_domain_tail_v46',
        'test_heel_guarded_residual_v47','test_heel_residual_bias_control_v47')
    python=root/'.venv-maskpose/Scripts/python.exe'
    log=run([python,'-B','-m','unittest',*tests],stage,source/'tests_C.txt')
    if 'Ran 567 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:raise ValueError('Stage regression failed')
    copied={}
    def cp(p,d):
        if d==out/'tests_C.txt':d=out/'verification'/('tests_C_'+sha(p)+'.txt')
        if d==tools/'heel_guarded_residual_install_v47.py' and d.exists() and sha(d)!=sha(p):
            if sha(d)!='874c46fe57471bf53c2984d155a6075bcc3dcbc7c5bb38022bb79254461d70e8':raise ValueError('Installer changed outside this failed attempt')
            shutil.copy2(p,d)
        copy_checked(p,d);copied[str(d.relative_to(root))]=sha(d)
    for n in ('heel_guarded_residual_v47.py','test_heel_guarded_residual_v47.py',
        'heel_residual_bias_control_v47.py','test_heel_residual_bias_control_v47.py',
        'heel_residual_audit_v47.py','heel_guarded_residual_install_v47.py','heel_residual_replay_v47.py'):
        cp(stage/n,tools/n)
    for p in source.rglob('*'):
        if p.is_file():cp(p,out/p.relative_to(source))
    cp(source/'report.md',root/'docs/heel_guarded_residual_scores_v47.md')
    cp(stage/'heel_guarded_residual_findings_v47.md',root/'docs/heel_guarded_residual_findings_v47.md')
    cp(stage/'heel_residual_replay_note_v47.md',root/'docs/heel_residual_replay_note_v47.md')
    log=run([python,'-B',tools/'heel_residual_replay_v47.py','--root',root,'--output',out],tools,out/'replay_D.txt')
    if "'optimizer_steps_this_run': 0" not in log:raise ValueError('Replay unexpectedly fitted adapters')
    run([python,'-B',tools/'heel_guarded_residual_v47.py','--action','report','--output',out],tools,out/'report_replay_D.txt')
    log=run([python,'-B',tools/'heel_residual_bias_control_v47.py','--root',root,'--output',out],tools,out/'bias_replay_D.txt')
    if "'optimizer_steps_this_run': 0" not in log:raise ValueError('Replay unexpectedly fitted biases')
    run([python,'-B',tools/'heel_residual_audit_v47.py','--output',out],tools,out/'audit_replay_D.txt')
    log=run([python,'-B','-m','unittest',*tests],tools,out/'tests_D.txt')
    if 'Ran 567 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:raise ValueError('Project regression failed')
    verify()
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copied sidecar outputs changed')
    write(out/'deployment_receipt.json',dict(copied=copied,tests_C=567,tests_D=567,
        optimizer_steps_main=2700,optimizer_steps_control=900,optimizer_steps_total=3600,
        optimizer_steps_replay=0,teacher_updates=0,encoder_updates=0,annotation_writes=0,
        CPU_replay_threads=1,exact_logit_replay=True,
        large_margin_decisions_preserved=True,independent_test=False,promoted_model=False))
    print(dict(installed=True,tests_C=567,tests_D=567,optimizer_steps_total=3600,
        optimizer_steps_replay=0,prior_models_unchanged=True,promoted_model=False),flush=True)


if __name__=='__main__':install()
