"""Preserve temporal ROI geometry, video features, comparison and exact replays."""
from pathlib import Path
from heel_feature_scale_install_v63 import TESTS as BASE_TESTS
from heel_data_ablation_v40 import verify
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS = (*BASE_TESTS, 'test_heel_contact_v64')


def install():
    stage=Path(__file__).resolve().parent; root=Path('D:/Assign/JIUJITSU'); tools=root/'tools/two_athlete'
    features=stage/'output/heel_contact_features_v64'; comparison=stage/'output/heel_contact_comparison_v64'
    out=root/'data/derived/two_athlete/heel_contact_v64'
    if (out/'deployment_receipt.json').exists(): raise ValueError('Completed phase already deployed')
    plan=read(comparison/'plan.json'); verify(plan['protected'])
    for n,h in read(comparison/'result_receipt.json')['outputs'].items():
        if sha(comparison/n)!=h: raise ValueError('Frozen comparison differs')
    cpu=root/'.venv-maskpose/Scripts/python.exe'; gpu=root/'.venv-tracking/Scripts/python.exe'; pose_python=root/'.venv-topdown/Scripts/python.exe'
    text=run([cpu,'-X','utf8','-B','-m','unittest',*TESTS],stage,comparison/'tests_C.txt')
    if 'Ran 907 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Stage tests failed')
    copied={}
    def cp(p,target):
        copy_checked(p,target); copied[str(target.relative_to(root))]=sha(target)
    for n in ('heel_contact_views_v64.py','heel_contact_infer_v64.py','heel_contact_compare_v64.py','test_heel_contact_v64.py','heel_contact_install_v64.py'):
        cp(stage/n,tools/n)
    for folder,name in ((features,'features'),(comparison,'comparison')):
        for p in folder.rglob('*'):
            if p.is_file(): cp(p,out/name/p.relative_to(folder))
    cp(comparison/'report.md',root/'docs/heel_contact_comparison_v64.md')
    cp(stage/'heel_contact_findings_v64.md',root/'docs/heel_contact_findings_v64.md')
    text=run([pose_python,'-X','utf8','-B',tools/'heel_contact_views_v64.py','--action','pose','--output',out/'features'],tools,out/'pose_replay_D.txt')
    if "'new_pose_frames_this_run': 0" not in text: raise ValueError('Pose replay inferred unexpectedly')
    text=run([gpu,'-X','utf8','-B',tools/'heel_contact_infer_v64.py','--output',out/'features'],tools,out/'encoder_replay_D.txt')
    if "'encoder_examples_this_run': 0" not in text: raise ValueError('Encoder replay inferred unexpectedly')
    text=run([cpu,'-X','utf8','-B',tools/'heel_contact_compare_v64.py','--action','run','--features',out/'features','--output',out/'comparison'],tools,out/'head_replay_D.txt')
    if "'optimizer_steps_this_run': 0" not in text: raise ValueError('Head replay trained unexpectedly')
    run([cpu,'-X','utf8','-B',tools/'heel_contact_compare_v64.py','--action','report','--features',out/'features','--output',out/'comparison'],tools,out/'report_replay_D.txt')
    text=run([cpu,'-X','utf8','-B','-m','unittest',*TESTS],tools,out/'tests_D.txt')
    if 'Ran 907 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Project tests failed')
    verify(plan['protected'])
    if any(sha(root/p)!=h for p,h in copied.items()): raise ValueError('Frozen artifacts changed')
    feature_record=read(features/'feature_receipt.json'); pose_record=read(features/'pose_receipt.json')
    write(out/'deployment_receipt.json',dict(copied=copied,tests_C=907,tests_D=907,
        new_heads=48,reused_heads=24,scored_jobs=72,optimizer_steps_total=4800,
        replay_optimizer_steps=0,replay_pose_frames=0,replay_encoder_examples=0,encoder_updates=0,
        unique_pose_frames=pose_record['frames'],original_new_pose_frames=pose_record['new_original_pose_frames'],
        available_windows=pose_record['available_windows'],original_crop_encoder_examples=feature_record['original_encoder_examples'],
        verification_encoder_examples=feature_record['verification_examples'],contact_accuracy=None,owner_accuracy=None,
        annotation_writes=0,production_model_modified=False,independent_test=False))
    print(dict(installed=True,tests_C=907,tests_D=907,replay_optimizer_steps=0,production_model_modified=False),flush=True)


if __name__=='__main__': install()
