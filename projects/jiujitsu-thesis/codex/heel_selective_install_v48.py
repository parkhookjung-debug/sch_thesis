"""Copy only v48 artifacts, verify exact zero-update replay and prior preservation."""
from pathlib import Path

from heel_contrast_result_install_v42 import TESTS as BASE_TESTS
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run


def install():
    stage = Path(__file__).resolve().parent; root = Path('D:/Assign/JIUJITSU')
    tools = root/'tools/two_athlete'; source = stage/'output/heel_selective_v48'
    out = root/'data/derived/two_athlete/heel_selective_v48'; python = root/'.venv-maskpose/Scripts/python.exe'
    plan = read(source/'plan.json'); result = read(source/'comparison.json')
    if result['optimizer_steps_total'] != 900 or result['promoted_model']:
        raise ValueError('Selective diagnosis accounting differs')
    def verify():
        if any(sha(Path(p)) != h for p, h in plan['protected'].items()):
            raise ValueError('Prior answer or model changed')
    verify()
    tests = (*BASE_TESTS, 'test_heel_contrast_ablation_v43', 'test_heel_context_v44',
        'test_heel_video_v45', 'test_heel_video_reliability_v45', 'test_heel_domain_tail_v46',
        'test_heel_guarded_residual_v47', 'test_heel_residual_bias_control_v47', 'test_heel_selective_v48')
    log = run([python, '-B', '-m', 'unittest', *tests], stage, source/'tests_C.txt')
    if 'Ran 587 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:
        raise ValueError('Stage regression failed')
    copied = {}
    def cp(p, d):
        if d == out/'tests_C.txt': d = out/'verification'/('tests_C_'+sha(p)+'.txt')
        copy_checked(p, d); copied[str(d.relative_to(root))] = sha(d)
    for n in ('heel_selective_v48.py', 'test_heel_selective_v48.py', 'heel_selective_install_v48.py'):
        cp(stage/n, tools/n)
    for p in source.rglob('*'):
        if p.is_file(): cp(p, out/p.relative_to(source))
    cp(source/'report.md', root/'docs/heel_selective_scores_v48.md')
    cp(stage/'heel_selective_findings_v48.md', root/'docs/heel_selective_findings_v48.md')
    cp(stage/'heel_source_expansion_plan_v48.json', out/'next_source_plan.json')
    log = run([python, '-B', tools/'heel_selective_v48.py', '--action', 'run', '--root', root, '--output', out],
        tools, out/'replay_D.txt')
    if "'optimizer_steps_this_run': 0" not in log: raise ValueError('Replay fitted new weights')
    run([python, '-B', tools/'heel_selective_v48.py', '--action', 'report', '--output', out], tools, out/'report_replay_D.txt')
    log = run([python, '-B', '-m', 'unittest', *tests], tools, out/'tests_D.txt')
    if 'Ran 587 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:
        raise ValueError('Project regression failed')
    verify()
    if any(sha(root/p) != h for p, h in copied.items()): raise ValueError('Copied outputs changed')
    write(out/'deployment_receipt.json', dict(copied=copied, tests_C=587, tests_D=587,
        new_heads=9, optimizer_steps_total=900, optimizer_steps_replay=0,
        encoder_updates=0, teacher_updates=0, annotation_writes=0, exact_logit_replay=True,
        independent_test=False, promoted_model=False, clinical_results=None))
    print(dict(installed=True, tests_C=587, tests_D=587, optimizer_steps_total=900,
        optimizer_steps_replay=0, prior_models_unchanged=True, promoted_model=False), flush=True)


if __name__ == '__main__': install()
