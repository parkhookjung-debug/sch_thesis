"""Deploy new source review without overwriting human answers or model weights."""
from pathlib import Path
import shutil
from heel_contrast_result_install_v42 import TESTS as BASE_TESTS
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run
from heel_source_review_launch_v50 import start


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/heel_source_review_v50';out=root/'data/derived/two_athlete/heel_source_review_v50'
    if (out/'deployment_receipt.json').exists():raise ValueError('Already deployed; do not reset review')
    plan=read(source/'review/data_plan.json');prepared=read(source/'review/preparation_receipt.json')
    qa=read(source/'qa_ui_native/receipt.json')
    if not qa['qa_fixture'] or qa['errors'] or qa['playable_clips']!=10 or qa['checks']!=28:
        raise ValueError('Separate UI QA failed')
    if prepared['clips']!=10 or prepared['draft_segments']!=33 or prepared['optimizer_steps'] or prepared['human_confirmed_segments']:
        raise ValueError('Prepared review accounting differs')
    def verify():
        if any(sha(Path(p))!=h for p,h in plan['protected'].items()):raise ValueError('Old answers/source/model changed')
    verify()
    # Reuse the already-tested app byte-for-byte, without touching its old stores.
    assets={}
    for p in (stage/'heel_contrast_review_app_v41').glob('*'):
        if p.is_file():
            if sha(p)!=sha(tools/'heel_contrast_review_app_v41'/p.name):raise ValueError('Existing UI differs')
            assets[p.name]=sha(p)
    tests=(*BASE_TESTS,'test_heel_contrast_ablation_v43','test_heel_context_v44',
        'test_heel_video_v45','test_heel_video_reliability_v45','test_heel_domain_tail_v46',
        'test_heel_guarded_residual_v47','test_heel_residual_bias_control_v47','test_heel_selective_v48',
        'test_heel_source_search_v49','test_heel_source_catalog_v49','test_heel_source_packet_v50')
    python=root/'.venv-maskpose/Scripts/python.exe'
    log=run([python,'-X','utf8','-B','-m','unittest',*tests],stage,source/'tests_C.txt')
    if 'Ran 616 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:raise ValueError('Stage regression failed')
    copied={}
    def cp(p,d):
        if d==tools/'heel_source_review_install_v50.py' and d.exists() and sha(d)!=sha(p):
            if sha(d)!='8735bb6776d229282043850d1a6aa53bef588147a9459fcf8f8e00256a8cc411':raise ValueError('Partial installer changed outside this failed attempt')
            copy_checked(d,out/'first_attempt_install_v50.py');shutil.copy2(p,d)
        copy_checked(p,d);copied[str(d.relative_to(root))]=sha(d)
    for name in ('heel_source_screen_v50.py','heel_source_packet_v50.py','test_heel_source_packet_v50.py',
        'heel_source_review_launch_v50.py','heel_source_review_check_v50.cjs','heel_source_review_install_v50.py'):
        cp(stage/name,tools/name)
    for folder in ('screen','review','qa_ui_native'):
        for p in (source/folder).rglob('*'):
            if p.is_file():cp(p,out/folder/p.relative_to(source/folder))
    cp(source/'tests_C.txt',out/'verification'/('tests_C_'+sha(source/'tests_C.txt')+'.txt'))
    cp(stage/'heel_source_review_v50.md',root/'docs/heel_source_review_v50.md')
    previous_log=out/'proposal_replay_D.txt'
    if previous_log.exists() and 'FileNotFoundError' in previous_log.read_text(encoding='utf-8'):
        copy_checked(previous_log,out/'proposal_first_failure_D.txt')
    # One sealed input key is relative to the original preparation workspace.
    log=run([python,'-X','utf8','-B',tools/'heel_source_packet_v50.py','--action','propose','--output',out/'review'],
        stage,out/'proposal_replay_D.txt')
    if "'optimizer_steps': 0" not in log:raise ValueError('Unexpected fitting in replay')
    log=run([python,'-X','utf8','-B','-m','unittest',*tests],tools,out/'tests_D.txt')
    if 'Ran 616 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:raise ValueError('Project regression failed')
    state=start(False)
    store=root/'data/annotations/heel_source_review_v50'
    node=Path('C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe')
    run([node,tools/'heel_source_review_check_v50.cjs',store,out/'readonly_live'],tools,out/'readonly_live_log.txt')
    live=read(out/'readonly_live/receipt.json')
    if live['qa_fixture'] or live['save_requests'] or live['human_confirmed_segments'] or live['errors'] or live['playable_clips']!=10:
        raise ValueError('Real user store must remain blank during verification')
    verify()
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Deployed copy changed')
    write(out/'deployment_receipt.json',dict(copied=copied,protected=plan['protected'],ui_asset_sha256=assets,
        tests_C=616,tests_D=616,qa_checks=28,real_readonly_checks=live['checks'],port=state['port'],
        clips=10,seconds=prepared['seconds'],draft_segments=33,positive_suggested_blocks=18,
        native_centers=350,feature_frames=1522,actual_encoder_examples=1554,
        optimizer_steps=0,encoder_updates=0,human_confirmed_segments=0,old_annotation_writes=0,
        independent_test=False,source_groups_verified=0,clinical_results=None,
        replay_working_directory=str(stage),staging_input_provenance_preserved=True))
    print(dict(installed=True,tests_C=616,tests_D=616,clips=10,segments=33,
        optimizer_steps=0,human_confirmed_segments=0,url=state['urls']['1']),flush=True)


if __name__=='__main__':install()
