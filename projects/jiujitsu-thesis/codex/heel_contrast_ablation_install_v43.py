"""Install sealed contrast ablation and require zero-update project replay."""
from pathlib import Path

from heel_contrast_result_install_v42 import TESTS as BASE_TESTS
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run


def install():
    stage = Path(__file__).resolve().parent
    root = Path('D:/Assign/JIUJITSU')
    tools = root/'tools/two_athlete'
    source = stage/'output/heel_contrast_ablation_v43_final'
    out = root/'data/derived/two_athlete/heel_contrast_ablation_v43'
    plan = read(source/'data_plan.json')
    result = read(source/'comparison.json')
    if result['optimizer_steps_total'] != 3600 or result['trained_heads'] != 36 or result['reused_heads'] != 18:
        raise ValueError('Actual accounting differs')
    def verify():
        if any(sha(Path(p)) != h for p,h in plan['protected'].items()):
            raise ValueError('Frozen inputs changed')
    verify()
    tests = (*BASE_TESTS, 'test_heel_contrast_ablation_v43')
    python = root/'.venv-maskpose/Scripts/python.exe'
    log = run([python, '-B', '-m', 'unittest', *tests], stage, source/'tests_C.txt')
    if 'Ran 510 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:
        raise ValueError('Stage regression failed')
    copied = {}
    def cp(p,d):
        copy_checked(p,d)
        copied[str(d.relative_to(root))] = sha(d)
    for name in ('heel_contrast_ablation_v43.py', 'test_heel_contrast_ablation_v43.py',
                 'heel_contrast_ablation_install_v43.py'):
        cp(stage/name, tools/name)
    for p in source.rglob('*'):
        if p.is_file():
            cp(p, out/p.relative_to(source))
    cp(source/'report.md', root/'docs/heel_contrast_ablation_scores_v43.md')
    cp(stage/'heel_contrast_findings_v43.md', root/'docs/heel_contrast_findings_v43.md')
    log = run([python, '-B', tools/'heel_contrast_ablation_v43.py', '--action', 'run',
        '--root', root, '--output', out], tools, out/'replay_D.txt')
    if "'optimizer_steps_this_run': 0" not in log:
        raise ValueError('Replay unexpectedly fitted new models')
    run([python, '-B', tools/'heel_contrast_ablation_v43.py', '--action', 'report',
        '--root', root, '--output', out], tools, out/'report_replay_D.txt')
    log = run([python, '-B', '-m', 'unittest', *tests], tools, out/'tests_D.txt')
    if 'Ran 510 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:
        raise ValueError('Project regression failed')
    verify()
    if any(sha(root/p) != h for p,h in copied.items()):
        raise ValueError('Deployed result replay differs')
    write(out/'deployment_receipt.json', dict(copied=copied, tests_C=510, tests_D=510,
        optimizer_steps_total=3600, optimizer_steps_replay=0, trained_heads=36, reused_heads=18,
        annotation_writes=0, encoder_updates=0, independent_test=False, promoted_model=False,
        source_domains_separate=True, reviewer_name_exported=False))
    print(dict(installed=True, tests_C=510, tests_D=510, optimizer_steps_total=3600,
               optimizer_steps_replay=0, labels_changed=False, promoted_model=False), flush=True)


if __name__=='__main__':
    install()
