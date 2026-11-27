"""Deploy isolated matched crop controls and zero-training exact replays."""
from pathlib import Path
from heel_contact_install_v64 import TESTS as BASE_TESTS
from heel_data_ablation_v40 import verify
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS=(*BASE_TESTS,'test_heel_contact_controls_v65')


def install():
    stage=Path(__file__).resolve().parent; root=Path('D:/Assign/JIUJITSU'); tools=root/'tools/two_athlete'
    features=stage/'output/heel_contact_control_features_v65'; comparison=stage/'output/heel_contact_control_comparison_v65'
    out=root/'data/derived/two_athlete/heel_contact_controls_v65'
    if (out/'deployment_receipt.json').exists(): raise ValueError('Completed phase already deployed')
    plan=read(comparison/'plan.json'); verify(plan['protected'])
    for n,h in read(comparison/'result_receipt.json')['outputs'].items():
        if sha(comparison/n)!=h: raise ValueError('Frozen comparison differs')
    if read(comparison/'sensitivity.json')['comparison_sha256']!=sha(comparison/'comparison.json'):
        raise ValueError('Posthoc sensitivity refers to a different comparison')
    cpu=root/'.venv-maskpose/Scripts/python.exe'; gpu=root/'.venv-tracking/Scripts/python.exe'
    text=run([cpu,'-X','utf8','-B','-m','unittest',*TESTS],stage,comparison/'tests_C.txt')
    if 'Ran 929 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Stage tests failed')
    copied={}
    def cp(p,target):
        copy_checked(p,target); copied[str(target.relative_to(root))]=sha(target)
    for n in ('heel_contact_controls_v65.py','heel_contact_control_compare_v65.py','test_heel_contact_controls_v65.py','heel_contact_controls_install_v65.py'):
        cp(stage/n,tools/n)
    for folder,name in ((features,'features'),(comparison,'comparison')):
        for p in folder.rglob('*'):
            if p.is_file(): cp(p,out/name/p.relative_to(folder))
    cp(comparison/'report.md',root/'docs/heel_contact_controls_comparison_v65.md')
    cp(stage/'heel_contact_controls_findings_v65.md',root/'docs/heel_contact_controls_findings_v65.md')
    text=run([gpu,'-X','utf8','-B',tools/'heel_contact_controls_v65.py','--action','infer','--output',out/'features'],tools,out/'encoder_replay_D.txt')
    if "'encoder_examples_this_run': 0" not in text: raise ValueError('Replay inferred unexpectedly')
    text=run([cpu,'-X','utf8','-B',tools/'heel_contact_control_compare_v65.py','--action','run','--features',out/'features','--output',out/'comparison'],tools,out/'head_replay_D.txt')
    if "'optimizer_steps_this_run': 0" not in text: raise ValueError('Replay trained unexpectedly')
    run([cpu,'-X','utf8','-B',tools/'heel_contact_control_compare_v65.py','--action','report','--features',out/'features','--output',out/'comparison'],tools,out/'report_replay_D.txt')
    text=run([cpu,'-X','utf8','-B','-m','unittest',*TESTS],tools,out/'tests_D.txt')
    if 'Ran 929 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Project tests failed')
    verify(plan['protected'])
    if any(sha(root/p)!=h for p,h in copied.items()): raise ValueError('Frozen artifacts changed')
    write(out/'deployment_receipt.json',dict(copied=copied,tests_C=929,tests_D=929,new_heads=96,reused_heads=72,
        scored_jobs=168,optimizer_steps_total=9600,replay_optimizer_steps=0,replay_encoder_examples=0,
        original_encoder_examples=352,verification_encoder_examples=4,encoder_updates=0,new_pose_frames=0,
        annotation_writes=0,production_model_modified=False,independent_test=False,negative_region_truth=False))
    print(dict(installed=True,tests_C=929,tests_D=929,replay_optimizer_steps=0,production_model_modified=False),flush=True)


if __name__=='__main__': install()
