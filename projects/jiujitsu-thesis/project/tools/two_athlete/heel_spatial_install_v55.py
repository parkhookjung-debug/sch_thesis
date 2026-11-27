"""Deploy spatial trial and a separate short human recheck, with zero-update replay."""
from pathlib import Path
from heel_videomae_install_v54 import TESTS as BASE_TESTS
from heel_data_ablation_v40 import verify
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS=(*BASE_TESTS,'test_heel_spatial_attention_v55','test_heel_semantic_recheck_v55')


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    tokens=stage/'output/heel_spatial_tokens_v55';comparison=stage/'output/heel_spatial_comparison_v55'
    review=stage/'output/heel_semantic_recheck_v55';out=root/'data/derived/two_athlete/heel_spatial_v55'
    review_out=root/'data/derived/two_athlete/heel_semantic_recheck_v55'
    if (out/'deployment_receipt.json').exists():raise ValueError('Completed phase already deployed')
    plan=read(comparison/'data_plan.json');verify(plan['protected'])
    review_record=read(review/'receipt.json');verify(review_record['protected'])
    for n,h in read(comparison/'result_receipt.json')['outputs'].items():
        if sha(comparison/n)!=h:raise ValueError('Frozen comparison changed')
    qa=read(review/'qa_ui_native/receipt.json')
    if not qa['qa_fixture'] or qa['errors'] or qa['playable_clips']!=3:raise ValueError('Native QA review checks required')
    cpu=root/'.venv-maskpose/Scripts/python.exe';gpu=root/'.venv-tracking/Scripts/python.exe'
    text=run([cpu,'-X','utf8','-B','-m','unittest',*TESTS],stage,comparison/'tests_C.txt')
    if 'Ran 715 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Stage tests failed')
    copied={}
    def cp(p,d):
        copy_checked(p,d);copied[str(d.relative_to(root))]=sha(d)
    for n in ('heel_spatial_tokens_v55.py','heel_spatial_attention_v55.py','heel_spatial_diagnostic_v55.py',
        'heel_semantic_recheck_v55.py','heel_semantic_recheck_check_v55.cjs','test_heel_spatial_attention_v55.py',
        'test_heel_semantic_recheck_v55.py','heel_spatial_install_v55.py'):
        cp(stage/n,tools/n)
    for p in (stage/'heel_semantic_recheck_app_v55').rglob('*'):
        if p.is_file():cp(p,tools/'heel_semantic_recheck_app_v55'/p.relative_to(stage/'heel_semantic_recheck_app_v55'))
    for source,name in ((tokens,'tokens'),(comparison,'comparison'),(stage/'output/heel_spatial_diagnostic_v55','diagnostic')):
        for p in source.rglob('*'):
            if p.is_file():cp(p,out/name/p.relative_to(source))
    for folder in ('packet','qa_ui_native'):
        for p in (review/folder).rglob('*'):
            if p.is_file():cp(p,review_out/folder/p.relative_to(review/folder))
    cp(review/'receipt.json',review_out/'receipt.json')
    cp(comparison/'report.md',root/'docs/heel_spatial_comparison_v55.md')
    cp(stage/'heel_spatial_findings_v55.md',root/'docs/heel_spatial_findings_v55.md')
    text=run([gpu,'-X','utf8','-B',tools/'heel_spatial_tokens_v55.py','--action','infer','--output',out/'tokens'],tools,out/'token_cache_replay_D.txt')
    if "'encoder_examples_this_run': 0" not in text:raise ValueError('Token cache replay inferred unexpectedly')
    text=run([cpu,'-X','utf8','-B',tools/'heel_spatial_attention_v55.py','--root',root,'--tokens',out/'tokens',
        '--output',out/'comparison','--action','run'],tools,out/'head_replay_D.txt')
    if "'optimizer_steps_this_run': 0" not in text:raise ValueError('Replay trained unexpectedly')
    run([cpu,'-X','utf8','-B',tools/'heel_spatial_attention_v55.py','--tokens',out/'tokens',
        '--output',out/'comparison','--action','report'],tools,out/'report_replay_D.txt')
    run([cpu,'-X','utf8','-B',tools/'heel_spatial_diagnostic_v55.py','--tokens',out/'tokens',
        '--comparison',out/'comparison','--output',out/'diagnostic'],tools,out/'diagnostic_replay_D.txt')
    run([cpu,'-X','utf8','-B',tools/'heel_semantic_recheck_v55.py','--action','start'],tools,review_out/'launch_D.txt')
    node=Path('C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe')
    store=root/'data/annotations/heel_semantic_recheck_v55'
    run([node,tools/'heel_semantic_recheck_check_v55.cjs',store,review_out/'real_ui_check_D'],tools,review_out/'real_ui_check_D.txt')
    real=read(review_out/'real_ui_check_D/receipt.json')
    if real['qa_fixture'] or real['errors'] or real['save_requests']!=0:raise ValueError('Real UI modified answers or failed')
    text=run([cpu,'-X','utf8','-B','-m','unittest',*TESTS],tools,out/'tests_D.txt')
    if 'Ran 715 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Project tests failed')
    verify(plan['protected']);verify(review_record['protected'])
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copy/replay changed result')
    write(out/'deployment_receipt.json',dict(copied=copied,revision=plan['revision'],tests_C=715,tests_D=715,
        new_heads=72,reused_heads=24,scored_jobs=96,optimizer_steps_total=7200,replay_optimizer_steps=0,
        original_encoder_examples=566,verification_encoder_examples=2,replay_encoder_examples=0,encoder_updates=0,
        old_annotation_writes=0,new_human_confirmed_segments=0,new_recheck_used_for_training=False,
        exact_head_and_attention_replay=True,qa_ui_checks=qa['checks'],real_ui_checks=real['checks'],real_ui_save_requests=0,
        recheck_clips=3,recheck_segments=9,recheck_seconds=review_record['seconds'],
        independent_test=False,new_domain_is_provisional=True,production_model_modified=False))
    print(dict(installed=True,tests_C=715,tests_D=715,new_heads=72,optimizer_steps_total=7200,
        replay_optimizer_steps=0,real_ui_save_requests=0,review_port=read(store/'server_state.json')['port']),flush=True)


if __name__=='__main__':install()
