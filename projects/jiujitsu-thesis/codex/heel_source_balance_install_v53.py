"""Add v53 artifacts only, preserve references and replay without updates."""
from pathlib import Path
from heel_source_ablation_install_v52 import TESTS as BASE_TESTS
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_data_ablation_v40 import verify
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS=(*BASE_TESTS,'test_heel_source_balance_v53')


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/heel_source_balance_v53';experiment=source/'experiment'
    out=root/'data/derived/two_athlete/heel_source_balance_v53'
    if (out/'deployment_receipt.json').exists():raise ValueError('Phase already deployed')
    plan=read(experiment/'data_plan.json');verify(plan['protected'])
    for n,h in read(experiment/'result_receipt.json')['outputs'].items():
        if sha(experiment/n)!=h:raise ValueError('Result changed')
    python=root/'.venv-maskpose/Scripts/python.exe'
    text=run([python,'-X','utf8','-B','-m','unittest',*TESTS],stage,source/'tests_C.txt')
    if 'Ran 667 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Stage tests failed')
    copied={}
    def cp(p,d):
        copy_checked(p,d);copied[str(d.relative_to(root))]=sha(d)
    for n in ('heel_source_balance_v53.py','test_heel_source_balance_v53.py','heel_source_balance_install_v53.py'):
        cp(stage/n,tools/n)
    for p in experiment.rglob('*'):
        if p.is_file():cp(p,out/'experiment'/p.relative_to(experiment))
    cp(source/'tests_C.txt',out/'verification/tests_C.txt')
    cp(experiment/'report.md',root/'docs/heel_source_balance_v53.md')
    cp(stage/'heel_source_findings_v53.md',root/'docs/heel_source_findings_v53.md')
    text=run([python,'-X','utf8','-B',tools/'heel_source_balance_v53.py','--root',root,
        '--output',out/'experiment','--action','run'],tools,out/'replay_D.txt')
    if "'optimizer_steps_this_run': 0" not in text:raise ValueError('Replay trained unexpectedly')
    run([python,'-X','utf8','-B',tools/'heel_source_balance_v53.py','--output',out/'experiment',
        '--action','report'],tools,out/'report_replay_D.txt')
    text=run([python,'-X','utf8','-B','-m','unittest',*TESTS],tools,out/'tests_D.txt')
    if 'Ran 667 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Project tests failed')
    verify(plan['protected'])
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copy/replay changed artifact')
    write(out/'deployment_receipt.json',dict(copied=copied,revision=plan['revision'],tests_C=667,tests_D=667,
        new_heads=48,reused_heads=24,scored_jobs=72,optimizer_steps_total=4800,replay_optimizer_steps=0,
        encoder_updates=0,annotation_writes=0,exact_checkpoint_replay=True,independent_test=False,
        new_domain_is_provisional=True,source_independence_verified=False,production_model_modified=False))
    print(dict(installed=True,tests_C=667,tests_D=667,new_heads=48,optimizer_steps_total=4800,
        replay_optimizer_steps=0,production_model_modified=False),flush=True)


if __name__=='__main__':install()
