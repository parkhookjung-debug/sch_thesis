"""Add v69 without replacing old models, labels or experiment artifacts."""
from pathlib import Path
from heel_dense_owner_install_v68 import TESTS as BASE_TESTS
from heel_mask_candidates_probe_v69 import check
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS=(*BASE_TESTS,'test_heel_mask_candidates_v69')


def install():
    stage=Path(__file__).resolve().parent; root=Path('D:/Assign/JIUJITSU')
    tools=root/'tools/two_athlete'; source=stage/'output/heel_mask_candidates_v69'
    out=root/'data/derived/two_athlete/heel_mask_candidates_v69'; check(source)
    if (out/'deployment_receipt.json').exists(): raise ValueError('Phase already installed')
    for n,h in read(source/'result_receipt.json')['outputs'].items():
        if sha(source/n)!=h: raise ValueError('Frozen results changed')
    for n,h in read(source/'preview_receipt.json')['outputs'].items():
        if sha(source/n)!=h: raise ValueError('Preview changed')
    for n,h in read(source/'diagnostic.json')['protected_outputs'].items():
        if sha(source/n)!=h: raise ValueError('Post-hoc diagnostic input changed')
    cpu=root/'.venv-maskpose/Scripts/python.exe'
    text=run([cpu,'-X','utf8','-B','-m','unittest',*TESTS],stage,source/'tests_C.txt')
    if 'Ran 1033 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Stage tests failed')
    copied={}
    def cp(path,target):
        copy_checked(path,target); copied[str(target.relative_to(root))]=sha(target)
    for name in ('heel_mask_candidates_v69.py','heel_mask_candidates_probe_v69.py',
        'heel_mask_candidates_diagnostic_v69.py','test_heel_mask_candidates_v69.py','heel_mask_candidates_install_v69.py'):
        cp(stage/name,tools/name)
    for path in sorted(source.rglob('*')):
        if path.is_file(): cp(path,out/path.relative_to(source))
    cp(source/'report.md',root/'docs/heel_mask_candidates_comparison_v69.md')
    cp(stage/'heel_mask_candidates_findings_v69.md',root/'docs/heel_mask_candidates_findings_v69.md')
    text=run([cpu,'-X','utf8','-B',tools/'heel_mask_candidates_probe_v69.py',
        '--action','infer','--output',out],tools,out/'inference_replay_D.txt')
    if "'complete': True, 'new_pose_examples_this_run': 0" not in text: raise ValueError('Replay ran new poses')
    for action in ('predict','score','report'):
        run([cpu,'-X','utf8','-B',tools/'heel_mask_candidates_probe_v69.py',
            '--action',action,'--output',out],tools,out/(action+'_replay_D.txt'))
    run([cpu,'-X','utf8','-B',tools/'heel_mask_candidates_diagnostic_v69.py',
        '--output',out],tools,out/'diagnostic_replay_D.txt')
    text=run([cpu,'-X','utf8','-B','-m','unittest',*TESTS],tools,out/'tests_D.txt')
    if 'Ran 1033 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Project tests failed')
    check(source); check(out)
    if any(sha(root/p)!=h for p,h in copied.items()): raise ValueError('Installed artifact changed')
    write(out/'deployment_receipt.json',dict(copied=copied,tests_C=1033,tests_D=1033,new_tests=24,
        conditions=6,pair_frames=8,original_pose_examples=96,repeat_pose_examples=2,
        flip_test_backbone_examples=196,replay_pose_examples=0,training_steps=0,
        new_dino_examples=0,annotation_writes=0,production_model_modified=False,
        independent_test=False,persistent_athlete_ids_validated=False,model_promoted=False,clinical_results=None))
    print(dict(installed=True,tests_C=1033,tests_D=1033,replay_pose_examples=0,model_promoted=False),flush=True)


if __name__=='__main__': install()
