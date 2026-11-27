"""Preserve read-only diagnostics and run native C/D regression suites."""
from pathlib import Path
from heel_dino_rank_install_v61 import TESTS as BASE_TESTS
from heel_data_ablation_v40 import verify
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS = (*BASE_TESTS, 'test_heel_failure_audit_v62')


def install():
    stage = Path(__file__).resolve().parent; root = Path('D:/Assign/JIUJITSU'); tools = root/'tools/two_athlete'
    source = stage/'output/heel_failure_audit_v62'; out = root/'data/derived/two_athlete/heel_failure_audit_v62'
    if (out/'deployment_receipt.json').exists(): raise ValueError('Completed phase already deployed')
    plan = read(source/'plan.json'); verify(plan['protected'])
    for n, h in read(source/'result_receipt.json')['outputs'].items():
        if sha(source/n) != h: raise ValueError('Frozen diagnostics differ')
    cpu = root/'.venv-maskpose/Scripts/python.exe'
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], stage, source/'tests_C.txt')
    if 'Ran 864 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Stage tests failed')
    copied = {}
    def cp(p, target):
        copy_checked(p, target); copied[str(target.relative_to(root))] = sha(target)
    for n in ('heel_failure_audit_v62.py', 'test_heel_failure_audit_v62.py', 'heel_failure_install_v62.py'):
        cp(stage/n, tools/n)
    for p in source.rglob('*'):
        if p.is_file(): cp(p, out/p.relative_to(source))
    for p in (stage/'output/heel_failure_audit_v62_preparation01').rglob('*'):
        if p.is_file(): cp(p, out/'preparation01'/p.relative_to(stage/'output/heel_failure_audit_v62_preparation01'))
    docs = root/'docs/heel_failure_audit_v62'
    cp(source/'report.md', docs/'report.md')
    for n, h in read(source/'preview_receipt.json')['outputs'].items():
        if sha(source/n) != h: raise ValueError('Preview changed')
        cp(source/n, docs/n)
    cp(stage/'heel_failure_findings_v62.md', docs/'findings.md')
    text = run([cpu, '-X', 'utf8', '-B', tools/'heel_failure_audit_v62.py', '--action', 'run', '--output', out], tools, out/'audit_replay_D.txt')
    if "'new_training_steps': 0" not in text: raise ValueError('Unexpected diagnostic training')
    run([cpu, '-X', 'utf8', '-B', tools/'heel_failure_audit_v62.py', '--action', 'report', '--output', out], tools, out/'report_replay_D.txt')
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], tools, out/'tests_D.txt')
    if 'Ran 864 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Project tests failed')
    verify(plan['protected'])
    if any(sha(root/p) != h for p, h in copied.items()): raise ValueError('Frozen deployment differs')
    write(out/'deployment_receipt.json', dict(copied=copied, tests_C=864, tests_D=864, encoder_updates=0,
        optimizer_steps=0, new_encoder_examples=0, annotation_writes=0, production_model_modified=False,
        exact_diagnostic_replay=True, independent_test=False, reviewer_causal_effect_proven=False,
        visibility_ground_truth=False, label_correctness_adjudicated=False))
    print(dict(installed=True, tests_C=864, tests_D=864, optimizer_steps=0, annotation_writes=0), flush=True)


if __name__ == '__main__': install()
