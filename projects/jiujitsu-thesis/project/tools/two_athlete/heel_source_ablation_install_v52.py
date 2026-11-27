"""Deploy immutable exploratory comparison; replay performs no optimizer updates."""
from pathlib import Path
from heel_contrast_result_install_v42 import TESTS as BASE_TESTS
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from heel_data_ablation_v40 import verify
from youtube_event_deploy_v1 import run

TESTS=(*BASE_TESTS,'test_heel_contrast_ablation_v43','test_heel_context_v44',
    'test_heel_video_v45','test_heel_video_reliability_v45','test_heel_domain_tail_v46',
    'test_heel_guarded_residual_v47','test_heel_residual_bias_control_v47','test_heel_selective_v48',
    'test_heel_source_search_v49','test_heel_source_catalog_v49','test_heel_source_packet_v50',
    'test_heel_source_result_v51','test_heel_source_ablation_v52')


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/heel_source_ablation_v52';out=root/'data/derived/two_athlete/heel_source_ablation_v52'
    experiment=source/'experiment';plan=read(experiment/'data_plan.json')
    if (out/'deployment_receipt.json').exists():raise ValueError('Completed phase already deployed')
    verify(plan['protected'])
    audit=read(source/'audit/receipt.json')
    for n,h in audit['sheets'].items():
        if sha(source/'audit'/n)!=h:raise ValueError('Audit sheet changed')
    if audit['revision']!=plan['revision']:raise ValueError('Audit revision differs')
    for n,h in read(experiment/'result_receipt.json')['outputs'].items():
        if sha(experiment/n)!=h:raise ValueError('Result changed')
    python=root/'.venv-maskpose/Scripts/python.exe'
    log=run([python,'-X','utf8','-B','-m','unittest',*TESTS],stage,source/'tests_C.txt')
    if 'Ran 647 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:raise ValueError('Stage tests failed')
    copied={}
    def cp(p,d):
        copy_checked(p,d);copied[str(d.relative_to(root))]=sha(d)
    for n in ('heel_source_audit_v52.py','heel_source_ablation_v52.py','test_heel_source_ablation_v52.py','heel_source_ablation_install_v52.py'):
        cp(stage/n,tools/n)
    for folder in ('audit','experiment'):
        for p in (source/folder).rglob('*'):
            if p.is_file():cp(p,out/p.relative_to(source))
    cp(source/'tests_C.txt',out/'verification/tests_C.txt')
    cp(experiment/'report.md',root/'docs/heel_source_ablation_v52.md')
    cp(stage/'heel_source_findings_v52.md',root/'docs/heel_source_findings_v52.md')
    replay=run([python,'-X','utf8','-B',tools/'heel_source_ablation_v52.py','--root',root,
        '--output',out/'experiment','--action','run'],tools,out/'replay_D.txt')
    if "'optimizer_steps_this_run': 0" not in replay:raise ValueError('Replay unexpectedly trained')
    run([python,'-X','utf8','-B',tools/'heel_source_ablation_v52.py','--output',out/'experiment',
        '--action','report'],tools,out/'report_replay_D.txt')
    log=run([python,'-X','utf8','-B','-m','unittest',*TESTS],tools,out/'tests_D.txt')
    if 'Ran 647 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:raise ValueError('Project tests failed')
    verify(plan['protected'])
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copy/replay changed result')
    write(out/'deployment_receipt.json',dict(copied=copied,revision=plan['revision'],tests_C=647,tests_D=647,
        optimizer_steps_total=2700,replay_optimizer_steps=0,new_heads=27,scored_jobs=48,
        exact_checkpoint_replay=True,annotation_writes=0,encoder_updates=0,independent_test=False,
        new_domain_is_provisional=True,source_independence_verified=False,production_model_modified=False))
    print(dict(installed=True,tests_C=647,tests_D=647,new_heads=27,optimizer_steps_total=2700,
        replay_optimizer_steps=0,annotation_writes=0,production_model_modified=False),flush=True)


if __name__=='__main__':install()
