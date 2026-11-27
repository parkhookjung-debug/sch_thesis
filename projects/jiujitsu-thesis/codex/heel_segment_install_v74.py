"""Install source-screening evidence without changing prior annotations or models."""
from pathlib import Path

from heel_setup_geometry_probe_v1 import read, sha, write
from heel_youtube_bulk_v73 import check
from heel_youtube_install_v73 import FOCUSED as PREVIOUS_FOCUSED, TESTS as PREVIOUS_TESTS
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

FOCUSED=(*PREVIOUS_FOCUSED,'test_heel_segment_screen_v74')
TESTS=(*PREVIOUS_TESTS,'test_heel_segment_screen_v74')


def install():
    stage=Path(__file__).resolve().parent; root=Path('D:/Assign/JIUJITSU')
    source=stage/'output/heel_segment_screen_v74'
    parent=root/'data/derived/two_athlete/heel_youtube_bulk_v73'
    target=root/'data/derived/two_athlete/heel_segment_screen_v74'
    if (target/'deployment_receipt.json').exists(): raise ValueError('Already installed')
    previous=read(parent/'deployment_receipt.json')
    protected={str(root/n):h for n,h in previous['copied'].items()}
    protected[str(parent/'deployment_receipt.json')]=sha(parent/'deployment_receipt.json')
    protected[str(parent/'local_sources_D.json')]=sha(parent/'local_sources_D.json')
    def verify():
        check(stage/'output/heel_youtube_bulk_v73')
        if any(sha(Path(p))!=h for p,h in protected.items()):
            raise ValueError('Prior research changed')
    verify()
    results=read(source/'results.json')
    if read(source/'dense_receipt.json')['code_sha256']!=sha(stage/'heel_segment_screen_v74.py'):
        raise ValueError('Executed screening code changed')
    if any(sha(source/n)!=h for n,h in results['evidence_sha256'].items()):
        raise ValueError('Screening evidence changed')
    python=root/'.venv-maskpose/Scripts/python.exe'; tools=root/'tools/two_athlete'
    log=run([python,'-X','utf8','-B','-m','unittest',*FOCUSED],stage,source/'tests_C.txt')
    if 'Ran 58 tests' not in log or '\nOK\n' not in log: raise ValueError('Stage tests failed')
    copied={}
    def cp(src,dst):
        copy_checked(src,dst); copied[str(dst.relative_to(root))]=sha(dst)
    for name in ('heel_segment_screen_v74.py','heel_segment_install_v74.py','test_heel_segment_screen_v74.py'):
        cp(stage/name,tools/name)
    for p in sorted(source.rglob('*')):
        if p.is_file(): cp(p,target/p.relative_to(source))
    cp(source/'report.md',root/'docs/heel_segment_screen_v74.md')
    log=run([python,'-X','utf8','-B','-m','unittest',*FOCUSED],tools,target/'tests_D.txt')
    if 'Ran 58 tests' not in log or '\nOK\n' not in log: raise ValueError('Project tests failed')
    verify()
    if any(sha(root/n)!=h for n,h in copied.items()): raise ValueError('Copy changed')
    write(target/'deployment_receipt.json',dict(summary=results['summary'],tests_C=58,tests_D=58,
        new_tests=10,full_project_suite_rerun=False,copied=copied,protected=protected,
        prior_source_files_models_and_answers_preserved=True,
        joint_annotations=0,model_inference_runs=0,optimizer_steps=0))
    print(dict(installed=True,summary=results['summary'],tests_D=58),flush=True)


if __name__=='__main__': install()
