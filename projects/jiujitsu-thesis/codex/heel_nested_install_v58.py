from pathlib import Path
from heel_local_install_v57 import TESTS as BASE_TESTS
from heel_data_ablation_v40 import verify
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS = (*BASE_TESTS, 'test_heel_nested_svm_v58')


def install():
    stage = Path(__file__).resolve().parent; root = Path('D:/Assign/JIUJITSU'); tools = root/'tools/two_athlete'
    source = stage/'output/heel_nested_svm_v58'; out = root/'data/derived/two_athlete/heel_nested_svm_v58'
    if (out/'deployment_receipt.json').exists(): raise ValueError('Completed phase already deployed')
    plan = read(source/'data_plan.json'); verify(plan['protected'])
    for n, h in read(source/'result_receipt.json')['outputs'].items():
        if sha(source/n) != h: raise ValueError('Frozen output changed')
    cpu = root/'.venv-maskpose/Scripts/python.exe'
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], stage, source/'tests_C.txt')
    if 'Ran 781 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Stage tests failed')
    copied = {}
    def cp(p, target):
        copy_checked(p, target); copied[str(target.relative_to(root))] = sha(target)
    for n in ('heel_nested_svm_v58.py', 'test_heel_nested_svm_v58.py', 'heel_nested_install_v58.py'): cp(stage/n, tools/n)
    for p in source.rglob('*'):
        if p.is_file(): cp(p, out/p.relative_to(source))
    cp(source/'report.md', root/'docs/heel_nested_comparison_v58.md')
    cp(stage/'heel_nested_findings_v58.md', root/'docs/heel_nested_findings_v58.md')
    text = run([cpu, '-X', 'utf8', '-B', tools/'heel_nested_svm_v58.py', '--output', out, '--action', 'run'], tools, out/'replay_D.txt')
    if "'svm_fits_this_run': 0" not in text: raise ValueError('Replay trained unexpectedly')
    run([cpu, '-X', 'utf8', '-B', tools/'heel_nested_svm_v58.py', '--output', out, '--action', 'report'], tools, out/'report_D.txt')
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], tools, out/'tests_D.txt')
    if 'Ran 781 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Project tests failed')
    verify(plan['protected'])
    if any(sha(root/p) != h for p, h in copied.items()): raise ValueError('Copy/replay changed results')
    write(out/'deployment_receipt.json', dict(copied=copied, tests_C=781, tests_D=781, inner_fits=2016, outer_fits=24,
        baseline_heads_reused=48, replay_new_fits=0, encoder_updates=0, new_encoder_examples=0,
        annotation_writes=0, production_model_modified=False, independent_test=False,
        runtime_isolated_in_C=True, recheck_revision=plan['recheck_revision']))
    print(dict(installed=True, tests_C=781, tests_D=781, replay_new_fits=0, production_model_modified=False), flush=True)


if __name__ == '__main__': install()
