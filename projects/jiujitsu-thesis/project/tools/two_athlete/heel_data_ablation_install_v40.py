"""Install completed development ablation and verify zero-update replay."""
from pathlib import Path

from heel_comparison_deploy_v30 import MODULES
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run


def install():
    stage=Path(__file__).resolve().parent; root=Path('D:/Assign/JIUJITSU')
    tools=root/'tools/two_athlete'; source=stage/'output/heel_data_ablation_v40'
    out=root/'data/derived/two_athlete/heel_data_ablation_v40'
    result=read(source/'comparison.json'); protected=read(source/'data_plan.json')['protected']
    tests=(*MODULES,'test_heel_review_result_v31','test_heel_sensitivity_v33','test_heel_semantic_v34',
        'test_heel_semantic_result_v35','test_heel_binary_core_v36','test_heel_balanced_repeat_v37',
        'test_heel_new_review_v38','test_heel_new_result_v39','test_heel_data_ablation_v40',
        'test_heel_ablation_diagnostic_v40')
    if result['optimizer_steps_total']!=1800 or result['trained_heads']!=18 or result['reused_heads']!=18:
        raise ValueError('Actual bounded optimizer accounting required')
    if not read(source/'failure_diagnostic.json')['all_combined_models_collapsed']:
        raise ValueError('Written failure interpretation must match actual results')
    def verify():
        if any(sha(Path(p))!=h for p,h in protected.items()): raise ValueError('Protected inputs changed')
    verify(); python=root/'.venv-maskpose/Scripts/python.exe'
    log=run([python,'-B','-m','unittest',*tests],stage,source/'tests_C.txt')
    if 'Ran 463 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:
        raise ValueError('Stage regression failed')
    copied={}
    def cp(p,d):
        copy_checked(p,d); copied[str(d.relative_to(root))]=sha(d)
    for name in ('heel_data_ablation_v40.py','heel_ablation_diagnostic_v40.py','heel_ablation_figure_v40.py',
                 'test_heel_data_ablation_v40.py','test_heel_ablation_diagnostic_v40.py','heel_data_ablation_install_v40.py'):
        cp(stage/name,tools/name)
    for p in source.rglob('*'):
        if p.is_file(): cp(p,out/p.relative_to(source))
    cp(source/'failure_report.md',root/'docs/heel_data_ablation_v40.md')
    cp(source/'report.md',root/'docs/heel_data_ablation_scores_v40.md')
    log=run([python,'-B',tools/'heel_data_ablation_v40.py','--action','run','--root',root,'--output',out],tools,out/'replay_D.txt')
    if "'new_optimizer_steps_this_run': 0" not in log: raise ValueError('Replay unexpectedly optimized')
    run([python,'-B',tools/'heel_data_ablation_v40.py','--action','report','--output',out],tools,out/'report_replay_D.txt')
    run([python,'-B',tools/'heel_ablation_diagnostic_v40.py','--output',out],tools,out/'diagnostic_replay_D.txt')
    log=run([python,'-B','-m','unittest',*tests],tools,out/'tests_D.txt')
    if 'Ran 463 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:
        raise ValueError('Project regression failed')
    verify()
    if any(sha(root/p)!=h for p,h in copied.items()): raise ValueError('Copied result changed on replay')
    write(out/'deployment_receipt.json',dict(installed=True,copied=copied,tests_C=463,tests_D=463,
        optimizer_steps_actual_study=1800,optimizer_steps_replay=0,annotation_writes=0,
        encoder_updates=0,new_human_revision=result['new_revision'],
        independent_test=False,clinical_results=None,model_promoted=False))
    print(dict(installed=True,tests_C=463,tests_D=463,actual_new_optimizer_steps=1800,
        replay_optimizer_steps=0,model_promoted=False,annotation_writes=0))


if __name__=='__main__': install()
