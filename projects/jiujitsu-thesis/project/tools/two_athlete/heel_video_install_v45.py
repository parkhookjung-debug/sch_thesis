"""Deploy video experiments, preserve old truth, require zero-update replay."""
from pathlib import Path

from heel_contrast_result_install_v42 import TESTS as BASE_TESTS
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/heel_video_v45';out=root/'data/derived/two_athlete/heel_video_v45'
    method=read(source/'method_plan.json');comparison=read(source/'comparison.json')
    if comparison['optimizer_steps_total']!=3600 or comparison['trained_heads']!=36:raise ValueError('Accounting differs')
    def verify():
        if any(sha(Path(p))!=h for p,h in method['protected'].items()):raise ValueError('Prior inputs changed')
    verify()
    tests=(*BASE_TESTS,'test_heel_contrast_ablation_v43','test_heel_context_v44','test_heel_video_v45','test_heel_video_reliability_v45')
    python=root/'.venv-maskpose/Scripts/python.exe'
    log=run([python,'-B','-m','unittest',*tests],stage,source/'tests_C.txt')
    if 'Ran 540 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:raise ValueError('Stage regression failed')
    copied={}
    def cp(p,d):
        if d==out/'tests_C.txt':d=out/'verification'/('tests_C_'+sha(p)+'.txt')
        copy_checked(p,d);copied[str(d.relative_to(root))]=sha(d)
    for n in ('heel_video_prepare_v45.py','heel_video_infer_v45.py','heel_video_compare_v45.py',
        'heel_video_reliability_v45.py','test_heel_video_v45.py','test_heel_video_reliability_v45.py','heel_video_install_v45.py'):
        cp(stage/n,tools/n)
    for p in source.rglob('*'):
        if p.is_file():cp(p,out/p.relative_to(source))
    cp(source/'report.md',root/'docs/heel_video_scores_v45.md')
    cp(source/'agreement_report.md',root/'docs/heel_video_agreement_v45.md')
    cp(stage/'heel_video_findings_v45.md',root/'docs/heel_video_findings_v45.md')
    log=run([root/'.venv-tracking/Scripts/python.exe','-B',tools/'heel_video_infer_v45.py','--output',out],tools,out/'feature_replay_D.txt')
    if "'encoder_examples_this_run': 0" not in log:raise ValueError('Replay unexpectedly inferred examples')
    log=run([python,'-B',tools/'heel_video_compare_v45.py','--action','run','--root',root,'--output',out],tools,out/'comparison_replay_D.txt')
    if "'optimizer_steps_this_run': 0" not in log:raise ValueError('Replay unexpectedly fitted heads')
    run([python,'-B',tools/'heel_video_compare_v45.py','--action','report','--output',out],tools,out/'report_replay_D.txt')
    run([python,'-B',tools/'heel_video_reliability_v45.py','--action','run','--output',out],tools,out/'agreement_replay_D.txt')
    log=run([python,'-B','-m','unittest',*tests],tools,out/'tests_D.txt')
    if 'Ran 540 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:raise ValueError('Project regression failed')
    verify()
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copied result replay changed')
    write(out/'deployment_receipt.json',dict(copied=copied,tests_C=540,tests_D=540,
        optimizer_steps_total=3600,optimizer_steps_replay=0,encoder_updates=0,encoder_examples=872,
        encoder_examples_replay=0,annotation_writes=0,independent_test=False,promoted_model=False))
    print(dict(installed=True,tests_C=540,tests_D=540,optimizer_steps_total=3600,
        optimizer_steps_replay=0,prior_inputs_unchanged=True,promoted_model=False),flush=True)


if __name__=='__main__':install()
