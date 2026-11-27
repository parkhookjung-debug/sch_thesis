"""Deploy read-only submitted contrast results with immutable input checks."""
from pathlib import Path
import shutil

from heel_comparison_deploy_v30 import MODULES
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run


TESTS = (*MODULES, 'test_heel_review_result_v31', 'test_heel_sensitivity_v33',
    'test_heel_semantic_v34', 'test_heel_semantic_result_v35', 'test_heel_binary_core_v36',
    'test_heel_balanced_repeat_v37', 'test_heel_new_review_v38', 'test_heel_new_result_v39',
    'test_heel_data_ablation_v40', 'test_heel_ablation_diagnostic_v40',
    'test_heel_interaction_roi_v41', 'test_heel_contrast_packet_v41',
    'test_heel_contrast_clock_v41', 'test_heel_contrast_result_v42')


def install():
    stage = Path(__file__).resolve().parent
    root = Path('D:/Assign/JIUJITSU')
    tools = root/'tools/two_athlete'
    source = stage/'output/heel_contrast_result_v42_final'
    base = root/'data/derived/two_athlete/heel_contrast_result_v42'
    out = base/'finalized'
    revisions = [p for p in source.iterdir() if p.is_dir() and (p/'receipt.json').exists()]
    if len(revisions) != 1:
        raise ValueError('One submitted snapshot required')
    revision = revisions[0].name
    record = read(revisions[0]/'receipt.json')
    def verify():
        if any(sha(Path(p)) != h for p, h in record['protected'].items()):
            raise ValueError('Frozen inputs changed')
    verify()
    python = root/'.venv-maskpose/Scripts/python.exe'
    log = run([python, '-B', '-m', 'unittest', *TESTS], stage, source/'tests_C.txt')
    if 'Ran 498 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:
        raise ValueError('Stage regression failed')
    copied = {}
    def cp(p, d):
        failed_code = {'heel_contrast_result_v42.py':
            '4a9f46643a2790c0376f8e2afdabe264f4884ff627f4e5c31cde658136c48cd1',
            'test_heel_contrast_result_v42.py':
            'f7e036d358da407dcdc0b391e99d679798f979cc25cbebcd721d693e3c423f49',
            'heel_contrast_result_install_v42.py':
            'c72ae8b1ac9014371ae61eecaa8b4bc2a57e473fafd2605ef74c976e2fee5c51'}
        if d.parent == tools and d.name in failed_code and d.exists() and sha(d) != sha(p):
            if sha(d) != failed_code[d.name]:
                raise ValueError('Deployed code changed outside this failed attempt')
            shutil.copy2(p, d)
        copy_checked(p, d)
        copied[str(d.relative_to(root))] = sha(d)
    for name in ('heel_contrast_result_v42.py', 'test_heel_contrast_result_v42.py',
                 'heel_contrast_result_install_v42.py'):
        cp(stage/name, tools/name)
    for p in source.rglob('*'):
        if p.is_file():
            cp(p, out/p.relative_to(source))
    cp(revisions[0]/'report.md', root/'docs/heel_contrast_result_v42.md')
    run([python, '-B', tools/'heel_contrast_result_v42.py', '--root', root,
         '--output', out], tools, out/'replay_D.txt')
    log = run([python, '-B', '-m', 'unittest', *TESTS], tools, out/'tests_D.txt')
    if 'Ran 498 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:
        raise ValueError('Project regression failed')
    verify()
    if any(sha(root/p) != h for p, h in copied.items()):
        raise ValueError('Deployed outputs differ')
    write(base/'deployment_receipt.json', dict(revision=revision, result_subdirectory='finalized', copied=copied,
        tests_C=498, tests_D=498, annotation_writes=0, optimizer_steps=0,
        independent_test=False, source_domains_separate=True, reviewer_name_exported=False))
    print(dict(installed=True, revision=revision, tests_C=498, tests_D=498,
               annotation_writes=0, optimizer_steps=0), flush=True)


if __name__ == '__main__':
    install()
