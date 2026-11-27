"""Scoped prototype installation; cache replay must add zero optimizer updates."""
from pathlib import Path
from heel_instance_masks_install_v70 import TESTS as BASE_TESTS
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_pose_refiner_probe_v72 import plan
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS = (*BASE_TESTS, 'test_heel_pose_refiner_v72')
FOCUSED = ('test_heel_pose_refiner_v72','test_heel_instance_masks_v70','test_heel_instance_masks_diagnostic_v70')


def install():
    stage=Path(__file__).resolve().parent; root=Path('D:/Assign/JIUJITSU'); tools=root/'tools/two_athlete'
    source=stage/'output/heel_pose_refiner_v72'; out=root/'data/derived/two_athlete/heel_pose_refiner_v72'
    if (out/'deployment_receipt.json').exists(): raise ValueError('Already installed')
    plan(source)
    for n,h in read(source/'result_receipt.json')['files'].items():
        if sha(source/n)!=h: raise ValueError('Result changed')
    cpu=root/'.venv-maskpose/Scripts/python.exe'
    log=run([cpu,'-X','utf8','-B','-m','unittest',*FOCUSED],stage,source/'tests_C.txt')
    if 'Ran 70 tests' not in log or '\nOK\n' not in log: raise ValueError('Focused stage tests failed')
    copied={}
    def cp(p,target):
        copy_checked(p,target); copied[str(target.relative_to(root))]=sha(target)
    for n in ('heel_pose_refiner_v72.py','heel_pose_refiner_data_v72.py','heel_pose_refiner_probe_v72.py',
              'heel_pose_refiner_score_v72.py','heel_pose_refiner_install_v72.py','test_heel_pose_refiner_v72.py',
              'heel_research_evidence_v71.json'):
        cp(stage/n,tools/n)
    for p in sorted(source.rglob('*')):
        if p.is_file(): cp(p,out/p.relative_to(source))
    cp(source/'report.md',root/'docs/heel_pose_refiner_comparison_v72.md')
    cp(stage/'heel_pose_refiner_findings_v72.md',root/'docs/heel_pose_refiner_findings_v72.md')
    replay=run([cpu,'-X','utf8','-B',tools/'heel_pose_refiner_probe_v72.py','--output',out,'--action','train','--limit','240'],tools,out/'training_replay_D.txt')
    if "'new_optimizer_steps': 0" not in replay or "'weight_changed': False" not in replay:
        raise ValueError('Deployment retrained model')
    run([cpu,'-X','utf8','-B',tools/'heel_pose_refiner_score_v72.py','--output',out],tools,out/'scoring_replay_D.txt')
    log=run([cpu,'-X','utf8','-B','-m','unittest',*FOCUSED],tools,out/'tests_D.txt')
    if 'Ran 70 tests' not in log or '\nOK\n' not in log: raise ValueError('Focused project tests failed')
    plan(source); plan(out)
    if any(sha(root/n)!=h for n,h in copied.items()): raise ValueError('Installed artifact mismatch')
    receipt=read(out/'result_receipt.json')
    if any(sha(out/n)!=h or sha(source/n)!=h for n,h in receipt['files'].items()):
        raise ValueError('Scoring replay changed output')
    write(out/'deployment_receipt.json',dict(copied=copied,focused_tests_C=70,focused_tests_D=70,
          new_tests=32,full_project_suite_rerun=False,actual_optimizer_steps=240,
          train_photos=32,validation_photos=16,replay_optimizer_steps=0,
          scoring_replay_pose_examples=80,result_hashes_exact=True,preview_pages_inspected=2,
          historical_failures_preserved=True,prior_research_hashes_verified=8,
          BJJ_training_steps=0,independent_test=False,persistent_ID_validated=False,
          annotations_rewritten=False,production_model_changed=False,model_promoted=False,clinical_results=None))
    print(dict(installed=True,focused_tests_C=70,focused_tests_D=70,replay_optimizer_steps=0,
               result_hashes_exact=True,model_promoted=False),flush=True)


if __name__=='__main__': install()
