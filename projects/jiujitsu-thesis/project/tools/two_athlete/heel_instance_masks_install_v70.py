"""Scoped installation including failed protocols; all inference replay is cache-only."""
from pathlib import Path
from heel_mask_candidates_install_v69 import TESTS as BASE_TESTS
from heel_instance_masks_probe_v70 import check
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS=(*BASE_TESTS,'test_heel_instance_masks_v70','test_heel_instance_masks_diagnostic_v70')


def install():
    stage=Path(__file__).resolve().parent; root=Path('D:/Assign/JIUJITSU'); tools=root/'tools/two_athlete'
    source=stage/'output/heel_instance_masks_v70_r2'; out=root/'data/derived/two_athlete/heel_instance_masks_v70'
    check(source)
    if (out/'deployment_receipt.json').exists(): raise ValueError('Phase already installed')
    for n,h in read(source/'result_receipt.json')['outputs'].items():
        if sha(source/n)!=h: raise ValueError('Frozen result changed')
    for n,h in read(source/'preview_receipt.json')['outputs'].items():
        if sha(source/n)!=h: raise ValueError('Preview changed')
    for n,h in read(source/'diagnostic.json')['protected_outputs'].items():
        if sha(source/n)!=h: raise ValueError('Post-hoc diagnostic source changed')
    cpu=root/'.venv-maskpose/Scripts/python.exe'
    text=run([cpu,'-X','utf8','-B','-m','unittest',*TESTS],stage,source/'tests_C.txt')
    if 'Ran 1071 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Stage tests failed')
    copied={}
    def cp(path,target):
        copy_checked(path,target); copied[str(target.relative_to(root))]=sha(target)
    for n in ('heel_instance_masks_v70.py','heel_instance_masks_probe_v70.py','heel_instance_masks_diagnostic_v70.py',
        'test_heel_instance_masks_v70.py','test_heel_instance_masks_diagnostic_v70.py','heel_instance_masks_install_v70.py'):
        cp(stage/n,tools/n)
    for p in sorted(source.rglob('*')):
        if p.is_file(): cp(p,out/p.relative_to(source))
    for name in ('heel_instance_masks_v70','heel_instance_masks_v70_r1'):
        for p in sorted((stage/'output'/name).rglob('*')):
            if p.is_file(): cp(p,out/'protocol_history'/name/p.relative_to(stage/'output'/name))
    cp(source/'report.md',root/'docs/heel_instance_masks_comparison_v70.md')
    cp(stage/'heel_instance_masks_findings_v70.md',root/'docs/heel_instance_masks_findings_v70.md')
    for action in ('pmpose','segment','pose','predict','score','report'):
        text=run([cpu,'-X','utf8','-B',tools/'heel_instance_masks_probe_v70.py','--action',action,'--output',out],tools,out/(action+'_replay_D.txt'))
        if action in ('pmpose','pose') and "'complete': True, 'new_pose_examples_this_run': 0" not in text:
            raise ValueError('Replay inferred new poses')
        if action=='segment' and "'complete': True, 'new_encoder_examples_this_run': 0, 'new_decoder_queries_this_run': 0" not in text:
            raise ValueError('Replay ran new SAM inference')
    run([cpu,'-X','utf8','-B',tools/'heel_instance_masks_diagnostic_v70.py','--output',out],tools,out/'diagnostic_replay_D.txt')
    text=run([cpu,'-X','utf8','-B','-m','unittest',*TESTS],tools,out/'tests_D.txt')
    if 'Ran 1071 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Project tests failed')
    check(source); check(out)
    if any(sha(root/p)!=h for p,h in copied.items()): raise ValueError('Installed artifact changed')
    pm=read(out/'pmpose_receipt.json'); sam=read(out/'segment_receipt.json'); mask=read(out/'pose_receipt.json')
    write(out/'deployment_receipt.json',dict(copied=copied,tests_C=1071,tests_D=1071,new_tests=38,
        executed_protocol='heel-instance-mask-v70-r2',pmpose_original_examples=pm['original_pose_examples'],pmpose_repeats=pm['repeat_pose_examples'],
        sam_original_encoder_examples=sam['original_encoder_examples'],sam_encoder_repeats=sam['repeat_encoder_examples'],
        sam_original_decoder_queries=sam['original_decoder_queries'],sam_decoder_repeats=sam['repeat_decoder_queries'],
        maskpose_original_examples=mask['original_pose_examples'],maskpose_repeats=mask['repeat_pose_examples'],
        replay_pose_examples=0,replay_sam_encoder_examples=0,replay_sam_decoder_queries=0,
        failed_protocols_preserved=True,training_steps=0,annotation_writes=0,production_model_modified=False,
        new_dino_examples=0,independent_test=False,persistent_athlete_ids_validated=False,model_promoted=False,clinical_results=None))
    print(dict(installed=True,tests_C=1071,tests_D=1071,replay_pose_examples=0,replay_sam_examples=0,model_promoted=False),flush=True)


if __name__=='__main__': install()
