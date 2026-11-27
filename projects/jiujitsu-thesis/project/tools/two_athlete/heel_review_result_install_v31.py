"""Install real review scoring without modifying annotations or old experiments."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run
from heel_comparison_deploy_v30 import MODULES


def install():
    stage=Path(__file__).resolve().parent; root=Path('D:/Assign/JIUJITSU'); tools=root/'tools/two_athlete'
    source=stage/'output/heel_comparison_results_v31'; out=root/'data/derived/two_athlete/heel_comparison_results_v31'
    if (out/'deployment_receipt.json').exists(): raise ValueError('Results phase already installed')
    protected={str(p):sha(p) for p in (root/'RESUME.md',root/'docs/heel_hook_manuscript_v29.md',
        root/'data/derived/two_athlete/heel_comparison_v30/input_seal.json',
        root/'data/derived/two_athlete/heel_comparison_v30/frame_features.npy')}
    for path in (source/'scored').glob('*/receipt.json'):
        revision=read(path)['revision']; human=root/'data/annotations/heel_interval_v26/reviewer_1/revisions'/(revision+'.json')
        protected[str(human)]=revision
    if any(sha(Path(p))!=h for p,h in protected.items()): raise ValueError('Old input or human revision changed')
    tests=(*MODULES,'test_heel_review_result_v31')
    text=run([root/'.venv-maskpose/Scripts/python.exe','-B','-m','unittest',*tests],stage,source/'tests_C.txt')
    if 'Ran 389 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Regression failed')
    copied={}
    def cp(p,d):
        copy_checked(p,d); copied[str(d.relative_to(root))]=sha(d)
    for name in ('heel_review_result_v31.py','test_heel_review_result_v31.py','heel_review_result_install_v31.py'):
        cp(stage/name,tools/name)
    cp(stage/'paper_result_note_v31.md',root/'docs/paper_result_note_v31.md')
    for p in sorted(source.rglob('*')):
        if p.is_file(): cp(p,out/p.relative_to(source))
    text=run([root/'.venv-maskpose/Scripts/python.exe','-B','-m','unittest',*tests],tools,out/'tests_D.txt')
    if 'Ran 389 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Installed regression failed')
    run([root/'.venv-maskpose/Scripts/python.exe','-B',tools/'heel_review_result_v31.py',
        '--prepared',root/'data/derived/two_athlete/heel_comparison_v30',
        '--answers',root/'data/annotations/heel_interval_v26',
        '--preview',out/'inference_baseline/preview.json','--output',out/'scored'],tools,out/'latest_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()) or any(sha(Path(p))!=h for p,h in protected.items()):
        raise ValueError('Copy or protected artifact changed')
    write(out/'deployment_receipt.json',dict(installed=True,tests_C=389,tests_D=389,new_tests=8,
        copied=copied,protected=protected,old_inputs_unchanged=True,annotation_writes_by_tool=0,
        training_steps=0,clinical_results=None,independent_test=False,
        provisional_subset_export_does_not_submit_review=True))
    print(dict(installed=True,tests_C=389,tests_D=389,annotation_writes_by_tool=0,training_steps=0))


if __name__=='__main__': install()
