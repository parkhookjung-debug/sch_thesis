"""Deploy contrast review and geometric feasibility artifacts without old-answer writes."""
from pathlib import Path

from heel_comparison_deploy_v30 import MODULES
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from lower_owner_launch_v15 import launch
from youtube_event_deploy_v1 import run


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/heel_hard_negative_v41';out=root/'data/derived/two_athlete/heel_hard_negative_v41'
    qa=stage/'output/heel_contrast_qa_v41_b';qa_receipt=read(qa/'qa_receipt.json')
    if qa_receipt['errors'] or qa_receipt['qa_fixture'] is not True:raise ValueError('Separate UI QA required')
    for name,h in qa_receipt['asset_sha256'].items():
        if sha(stage/'heel_contrast_review_app_v41'/name)!=h:raise ValueError('Assets changed after QA')
    prepared=read(source/'review/preparation_receipt.json');blocks=read(source/'review/balanced_review_block_receipt.json')
    if prepared['clips']!=5 or blocks['segments']!=17 or prepared['human_confirmed_segments']:
        raise ValueError('Review note must match actual packet')
    protected=dict(read(source/'review/data_plan.json')['protected'])
    for name in ('heel_data_ablation_v40/comparison.json','heel_data_ablation_v40/failure_diagnostic.json',
                 'heel_new_result_v39/deployment_receipt.json'):
        p=root/'data/derived/two_athlete'/name;protected[str(p)]=sha(p)
    tests=(*MODULES,'test_heel_review_result_v31','test_heel_sensitivity_v33','test_heel_semantic_v34',
        'test_heel_semantic_result_v35','test_heel_binary_core_v36','test_heel_balanced_repeat_v37',
        'test_heel_new_review_v38','test_heel_new_result_v39','test_heel_data_ablation_v40',
        'test_heel_ablation_diagnostic_v40','test_heel_interaction_roi_v41',
        'test_heel_contrast_packet_v41','test_heel_contrast_clock_v41')
    python=root/'.venv-maskpose/Scripts/python.exe'
    log=run([python,'-B','-m','unittest',*tests],stage,source/'tests_C.txt')
    if 'Ran 485 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:raise ValueError('Stage regression failed')
    copied={}
    def cp(p,d):
        copy_checked(p,d);copied[str(d.relative_to(root))]=sha(d)
    for name in ('heel_hard_negative_search_v41.py','heel_hard_negative_intake_v41.py','heel_interaction_roi_v41.py',
        'heel_contrast_packet_v41.py','heel_contrast_refinement_v41.py','heel_contrast_center_fix_v41.py',
        'test_heel_interaction_roi_v41.py','test_heel_contrast_packet_v41.py','test_heel_contrast_clock_v41.py',
        'heel_contrast_qa_v41.cjs','heel_contrast_readonly_v41.cjs','heel_hard_negative_install_v41.py'):
        cp(stage/name,tools/name)
    for name in qa_receipt['asset_sha256']:cp(stage/'heel_contrast_review_app_v41'/name,tools/'heel_contrast_review_app_v41'/name)
    for p in source.rglob('*'):
        if p.is_file():cp(p,out/p.relative_to(source))
    cp(stage/'heel_hard_negative_v41.md',root/'docs/heel_hard_negative_v41.md')
    for name in ('qa_receipt.json','desktop.png','mobile.png'):cp(qa/name,out/'qa_ui'/name)
    log=run([python,'-B','-m','unittest',*tests],tools,out/'tests_D.txt')
    if 'Ran 485 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:raise ValueError('Project regression failed')
    store=root/'data/annotations/heel_contrast_v41'
    state=launch(tools/'heel_contrast_review_app_v41/server.py',python,out/'review/balanced_review_packet',store,8841,False)
    node=Path('C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe')
    run([node,tools/'heel_contrast_readonly_v41.cjs',store,out/'readonly_live'],tools,out/'readonly_log.txt')
    live=read(out/'readonly_live/receipt.json')
    if live['save_requests'] or live['human_confirmed_segments'] or live['playable_clips']!=5:
        raise ValueError('Live human answer store must remain unconfirmed')
    if any(sha(root/p)!=h for p,h in copied.items()) or any(sha(Path(p))!=h for p,h in protected.items()):
        raise ValueError('Copied or protected artifact changed')
    write(out/'deployment_receipt.json',dict(copied=copied,protected=protected,tests_C=485,tests_D=485,
        ui_checks=qa_receipt['checks'],clips=5,seconds=48.024,draft_segments=17,
        roi_samples=24,roi_hypotheses=5,roi_accuracy=None,optimizer_steps=0,encoder_updates=0,
        human_confirmed_segments=0,old_annotation_writes=0,independent_test=False,port=state['port']))
    print(dict(installed=True,tests_C=485,tests_D=485,ui_checks=qa_receipt['checks'],clips=5,
        human_confirmed_segments=0,optimizer_steps=0,url=state['urls']['1']))


if __name__=='__main__':install()
