"""Package the completed review's results; preserve all earlier results."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run
from heel_comparison_deploy_v30 import MODULES


def install():
    stage=Path(__file__).resolve().parent; root=Path('D:/Assign/JIUJITSU'); tools=root/'tools/two_athlete'
    source=stage/'output/heel_comparison_full_review_v32'; out=root/'data/derived/two_athlete/heel_comparison_full_review_v32'
    if (out/'deployment_receipt.json').exists(): raise ValueError('This results package already exists')
    revision=read(source/'submitted_reference/receipt.json')['revision']
    result=read(source/'scored'/revision/'result.json')
    if not result['full_review_submitted'] or result['included_clips']!=['case01','case02','case03','case04','case06']:
        raise ValueError('Written result note must be updated for different review scope')
    methods={m['arm']:m for m in result['methods']}
    if methods['weak_raw']['aggregate']['event_f1']!=.25 or methods['weak_temporal_mean3']['aggregate']['event_f1']!=.4:
        raise ValueError('Written result note differs from computed metrics')
    human=root/'data/annotations/heel_interval_v26/reviewer_1/revisions'/(revision+'.json')
    protected={str(human):revision}
    for p in (root/'RESUME.md',root/'docs/heel_hook_manuscript_v29.md',
        root/'data/derived/two_athlete/heel_comparison_results_v31/deployment_receipt.json',
        root/'data/derived/two_athlete/heel_comparison_v30/input_seal.json'):
        protected[str(p)]=sha(p)
    if any(sha(Path(p))!=h for p,h in protected.items()): raise ValueError('Old artifact or human revision differs')
    readiness=root/'data/derived/two_athlete/heel_comparison_v30/runs'/revision/'no-approvals/readiness.json'
    ready=read(readiness)
    if ready['known_centers']!=90 or ready['blockers']!=['source_optimizer_usage_not_approved']:
        raise ValueError('Written readiness note differs from current snapshot')
    copy_checked(readiness,source/'training_readiness.json')
    tests=(*MODULES,'test_heel_review_result_v31')
    for label,cwd in (('C',stage),('D',tools)):
        text=run([root/'.venv-maskpose/Scripts/python.exe','-B','-m','unittest',*tests],cwd,source/f'tests_{label}.txt')
        if 'Ran 389 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Regression failed')
    copied={}
    def cp(p,d):
        copy_checked(p,d); copied[str(d.relative_to(root))]=sha(d)
    cp(stage/'paper_result_note_v32.md',root/'docs/paper_result_note_v32.md')
    cp(Path(__file__),tools/'heel_full_review_install_v32.py')
    for p in sorted(source.rglob('*')):
        if p.is_file(): cp(p,out/p.relative_to(source))
    run([root/'.venv-maskpose/Scripts/python.exe','-B',tools/'heel_review_result_v31.py',
        '--prepared',root/'data/derived/two_athlete/heel_comparison_v30',
        '--answers',root/'data/annotations/heel_interval_v26',
        '--preview',root/'data/derived/two_athlete/heel_comparison_results_v31/inference_baseline/preview.json',
        '--output',out/'scored'],tools,out/'replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()) or any(sha(Path(p))!=h for p,h in protected.items()):
        raise ValueError('Copied result or protected old artifact differs')
    write(out/'deployment_receipt.json',dict(installed=True,revision=revision,tests_C=389,tests_D=389,
        copied=copied,protected=protected,old_results_preserved=True,annotation_writes=0,
        full_submission=True,scored_clips=5,excluded_clips=['case05'],original_groups=4,
        known_window_centers=90,real_bjj_training_steps=0,clinical_results=None,independent_test=False))
    print(dict(installed=True,full_submission=True,scored_clips=5,real_training_steps=0))


if __name__=='__main__': install()
