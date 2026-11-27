"""Install and replay the context experiment without new fitting or answer writes."""
from pathlib import Path
import shutil

from heel_contrast_result_install_v42 import TESTS as BASE_TESTS
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/heel_context_v44_final';out=root/'data/derived/two_athlete/heel_context_v44'
    method=read(source/'method_plan.json');result=read(source/'comparison.json')
    if result['optimizer_steps_total']!=3600 or result['crop_units']!=65:raise ValueError('Result accounting differs')
    def verify():
        if any(sha(Path(p))!=h for p,h in method['protected'].items()):raise ValueError('Prior inputs changed')
    verify()
    failure=out/'pose_replay_D.txt'
    if failure.exists() and failure.read_text(encoding='utf-8').startswith('Traceback'):
        copy_checked(failure,out/'pose_replay_first_failure_D.txt')
    tests=(*BASE_TESTS,'test_heel_contrast_ablation_v43','test_heel_context_v44')
    python=root/'.venv-maskpose/Scripts/python.exe'
    log=run([python,'-B','-m','unittest',*tests],stage,source/'tests_C.txt')
    if 'Ran 521 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:raise ValueError('Stage regression failed')
    copied={}
    def cp(p,d):
        if d==out/'tests_C.txt':
            d=out/'verification'/('tests_C_'+sha(p)+'.txt')
        if d==tools/'heel_context_install_v44.py' and d.exists() and sha(d)!=sha(p):
            if sha(d) not in ('90a1b3cde4210254eb77c0afbca3be370ad3376cbf3cedda199331442aa604a8',
                              'cc5f109976eba4061d99f28b3aa974fdd367bba09c4672365782d96d29160f90'):
                raise ValueError('Installer changed outside this failed deployment')
            shutil.copy2(p,d)
        copy_checked(p,d);copied[str(d.relative_to(root))]=sha(d)
    for name in ('heel_context_prepare_v44.py','heel_context_pose_v44.py','heel_context_infer_v44.py',
        'heel_context_compare_v44.py','heel_context_preview_v44.py','test_heel_context_v44.py','heel_context_install_v44.py',
        'heel_frame_infer_v27.py'):
        cp(stage/name,tools/name)
    for p in source.rglob('*'):
        if p.is_file():cp(p,out/p.relative_to(source))
    cp(source/'report.md',root/'docs/heel_context_scores_v44.md')
    cp(stage/'heel_context_findings_v44.md',root/'docs/heel_context_findings_v44.md')
    log=run([root/'.venv-topdown/Scripts/python.exe','-B',tools/'heel_context_pose_v44.py','--root',root,
        '--output',out],tools,out/'pose_replay_D.txt')
    if "'new_pose_frames_this_run': 0" not in log:raise ValueError('Replay unexpectedly inferred new poses')
    log=run([python,'-B',tools/'heel_context_compare_v44.py','--action','run','--root',root,'--output',out],
        tools,out/'comparison_replay_D.txt')
    if "'optimizer_steps_this_run': 0" not in log:raise ValueError('Replay unexpectedly fitted heads')
    run([python,'-B',tools/'heel_context_compare_v44.py','--action','report','--output',out],tools,out/'report_replay_D.txt')
    run([python,'-B',tools/'heel_context_preview_v44.py','--output',out],tools,out/'preview_replay_D.txt')
    log=run([python,'-B','-m','unittest',*tests],tools,out/'tests_D.txt')
    if 'Ran 521 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:raise ValueError('Project regression failed')
    verify()
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copied results changed during replay')
    write(out/'deployment_receipt.json',dict(copied=copied,tests_C=521,tests_D=521,BJJ_centers=216,
        effective_crops=65,full_scene_fallbacks=151,contact_accuracy=None,ownership_accuracy=None,
        crop_encoder_examples=1072,encoder_updates=0,optimizer_steps_total=3600,
        optimizer_steps_replay=0,pose_inferences_replay=0,annotation_writes=0,
        independent_test=False,promoted_model=False))
    print(dict(installed=True,tests_C=521,tests_D=521,optimizer_steps_total=3600,
        optimizer_steps_replay=0,prior_inputs_unchanged=True,promoted_model=False),flush=True)


if __name__=='__main__':install()
