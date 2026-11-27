"""Deploy frozen-video ablation, retain failed load and perform zero-update replay."""
from pathlib import Path
from heel_source_balance_install_v53 import TESTS as BASE_TESTS
from heel_data_ablation_v40 import verify
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS=(*BASE_TESTS,'test_heel_videomae_v54')


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    features=stage/'output/heel_videomae_v54_compat';experiment=stage/'output/heel_videomae_comparison_v54'
    out=root/'data/derived/two_athlete/heel_videomae_v54'
    if (out/'deployment_receipt.json').exists():raise ValueError('Completed phase already deployed')
    plan=read(experiment/'data_plan.json');verify(plan['protected'])
    for n,h in read(experiment/'result_receipt.json')['outputs'].items():
        if sha(experiment/n)!=h:raise ValueError('Frozen comparison changed')
    cpu=root/'.venv-maskpose/Scripts/python.exe';gpu=root/'.venv-tracking/Scripts/python.exe'
    text=run([cpu,'-X','utf8','-B','-m','unittest',*TESTS],stage,experiment/'tests_C.txt')
    if 'Ran 687 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Stage tests failed')
    copied={}
    def cp(p,d):
        copy_checked(p,d);copied[str(d.relative_to(root))]=sha(d)
    for n in ('heel_videomae_prepare_v54.py','heel_videomae_infer_v54.py','heel_videomae_checkpoint_v54.py',
        'heel_videomae_compare_v54.py','test_heel_videomae_v54.py','heel_videomae_install_v54.py'):
        cp(stage/n,tools/n)
    for p in features.rglob('*'):
        if p.is_file():cp(p,out/'features'/p.relative_to(features))
    for p in experiment.rglob('*'):
        if p.is_file():cp(p,out/'comparison'/p.relative_to(experiment))
    first=stage/'output/heel_videomae_v54'
    for n in ('method_plan.json','first_infer_v54.py','first_prepare_v54.py','first_attempt.md'):
        cp(first/n,out/'first_attempt'/n)
    cp(experiment/'report.md',root/'docs/heel_videomae_comparison_v54.md')
    cp(stage/'heel_videomae_findings_v54.md',root/'docs/heel_videomae_findings_v54.md')
    text=run([gpu,'-X','utf8','-B',tools/'heel_videomae_infer_v54.py','--output',out/'features'],tools,out/'cache_replay_D.txt')
    if "'encoder_examples_this_run': 0" not in text:raise ValueError('Cache replay unexpectedly inferred new features')
    text=run([cpu,'-X','utf8','-B',tools/'heel_videomae_compare_v54.py','--root',root,'--features',out/'features',
        '--output',out/'comparison','--action','run'],tools,out/'head_replay_D.txt')
    if "'optimizer_steps_this_run': 0" not in text:raise ValueError('Replay unexpectedly trained')
    run([cpu,'-X','utf8','-B',tools/'heel_videomae_compare_v54.py','--features',out/'features',
        '--output',out/'comparison','--action','report'],tools,out/'report_replay_D.txt')
    text=run([cpu,'-X','utf8','-B','-m','unittest',*TESTS],tools,out/'tests_D.txt')
    if 'Ran 687 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Project tests failed')
    verify(plan['protected'])
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copied/replayed result changed')
    write(out/'deployment_receipt.json',dict(copied=copied,revision=plan['revision'],tests_C=687,tests_D=687,
        optimizer_steps_total=4800,new_heads=48,reused_heads=24,scored_jobs=72,
        original_encoder_examples=1132,verification_encoder_examples=4,replay_encoder_examples=0,replay_optimizer_steps=0,
        encoder_updates=0,annotation_writes=0,cache_assembly_exact_replay=True,head_logits_exact_replay=True,
        strict_checkpoint_load=True,value_preserving_bias_rename=True,failed_attempt_preserved=True,
        independent_test=False,new_domain_is_provisional=True,production_model_modified=False,
        external_C_runtime_dependency=str(read(features/'method_plan.json')['runtime'])))
    print(dict(installed=True,tests_C=687,tests_D=687,optimizer_steps_total=4800,
        replay_optimizer_steps=0,replay_encoder_examples=0,production_model_modified=False),flush=True)


if __name__=='__main__':install()
