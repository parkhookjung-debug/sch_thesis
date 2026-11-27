"""Deploy the read-only result without touching human stores or older results."""
from pathlib import Path

from heel_comparison_deploy_v30 import MODULES
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run


def install():
    stage = Path(__file__).resolve().parent
    root = Path('D:/Assign/JIUJITSU'); tools = root/'tools/two_athlete'
    source = stage/'output/heel_new_result_v39_final'
    out = root/'data/derived/two_athlete/heel_new_result_v39'
    tests = (*MODULES, 'test_heel_review_result_v31','test_heel_sensitivity_v33','test_heel_semantic_v34',
        'test_heel_semantic_result_v35','test_heel_binary_core_v36','test_heel_balanced_repeat_v37',
        'test_heel_new_review_v38','test_heel_new_result_v39')
    revisions = [p for p in source.iterdir() if p.is_dir() and (p/'receipt.json').exists()]
    if len(revisions) != 1:
        raise ValueError('One frozen submitted snapshot required')
    revision = revisions[0].name; record = read(revisions[0]/'receipt.json')
    if record['optimizer_steps'] or record['annotation_writes'] or record['independent_test']:
        raise ValueError('Read-only development result required')
    def verify():
        if any(sha(Path(p)) != h for p, h in record['protected'].items()):
            raise ValueError('Frozen inputs changed')
    verify()
    python = root/'.venv-maskpose/Scripts/python.exe'
    log = run([python,'-B','-m','unittest',*tests],stage,source/'tests_C.txt')
    if 'Ran 445 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:
        raise ValueError('Stage regression failed')
    copied = {}
    def cp(p,d):
        copy_checked(p,d); copied[str(d.relative_to(root))] = sha(d)
    for name in ('heel_new_result_v39.py','test_heel_new_result_v39.py','heel_new_result_install_v39.py'):
        cp(stage/name, tools/name)
    for p in source.rglob('*'):
        if p.is_file(): cp(p,out/p.relative_to(source))
    cp(revisions[0]/'report.md',root/'docs/heel_new_result_v39.md')
    run([python,'-B',tools/'heel_new_result_v39.py','--root',root,'--output',out],tools,out/'replay_D.txt')
    log = run([python,'-B','-m','unittest',*tests],tools,out/'tests_D.txt')
    if 'Ran 445 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:
        raise ValueError('Project regression failed')
    verify()
    if any(sha(root/p) != h for p,h in copied.items()):
        raise ValueError('Deployed outputs differ')
    write(out/'deployment_receipt.json',dict(revision=revision,copied=copied,
        tests_C=445,tests_D=445,annotation_writes=0,optimizer_steps=0,
        independent_test=False,source_domains_separate=True,reviewer_name_exported=False))
    print(dict(installed=True,revision=revision,tests_C=445,tests_D=445,annotation_writes=0,optimizer_steps=0))


if __name__ == '__main__':
    install()
