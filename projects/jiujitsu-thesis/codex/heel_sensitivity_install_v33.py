"""Install new sensitivity artifacts without changing existing labels or seals."""
from pathlib import Path

from heel_comparison_deploy_v30 import MODULES
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run


def install():
    stage = Path(__file__).resolve().parent; root = Path('D:/Assign/JIUJITSU')
    source = stage/'output/heel_sensitivity_v33'
    out = root/'data/derived/two_athlete/heel_sensitivity_v33'; tools = root/'tools/two_athlete'
    if (out/'deployment_receipt.json').exists(): raise ValueError('Already deployed; replay analysis separately')
    protected = read(source/'receipt.json')['protected']
    tests = (*MODULES, 'test_heel_review_result_v31', 'test_heel_sensitivity_v33')
    text = run([root/'.venv-maskpose/Scripts/python.exe', '-B', '-m', 'unittest', *tests], stage, source/'tests_C.txt')
    if 'Ran 399 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Stage regression failed')
    copied = {}
    def cp(p, d):
        copy_checked(p, d); copied[str(d.relative_to(root))] = sha(d)
    for name in ('heel_sensitivity_v33.py', 'test_heel_sensitivity_v33.py', 'heel_sensitivity_install_v33.py'):
        cp(stage/name, tools/name)
    for p in sorted(source.rglob('*')):
        if p.is_file(): cp(p, out/p.relative_to(source))
    cp(source/'report.md', root/'docs/heel_source_sensitivity_v33.md')
    run([root/'.venv-maskpose/Scripts/python.exe', '-B', tools/'heel_sensitivity_v33.py',
         '--root', root, '--output', out], tools, out/'replay_D.txt')
    text = run([root/'.venv-maskpose/Scripts/python.exe', '-B', '-m', 'unittest', *tests], tools, out/'tests_D.txt')
    if 'Ran 399 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Project regression failed')
    if any(sha(Path(p)) != h for p, h in protected.items()) or any(sha(root/p) != h for p, h in copied.items()):
        raise ValueError('Protected input or copied output changed')
    write(out/'deployment_receipt.json', dict(installed=True, tests_C=399, tests_D=399,
        protected=protected, copied=copied, annotation_writes=0, optimizer_steps=0,
        old_results_preserved=True, independent_test=False))
    print(dict(installed=True, tests_C=399, tests_D=399, annotation_writes=0, optimizer_steps=0))


if __name__ == '__main__': install()
