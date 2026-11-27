"""Deploy fixed conditioning comparison without promoting a production model."""
from pathlib import Path
from heel_failure_install_v62 import TESTS as BASE_TESTS
from heel_data_ablation_v40 import verify
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS = (*BASE_TESTS, 'test_heel_feature_scale_v63')


def install():
    stage = Path(__file__).resolve().parent; root = Path('D:/Assign/JIUJITSU'); tools = root/'tools/two_athlete'
    source = stage/'output/heel_feature_scale_v63'; out = root/'data/derived/two_athlete/heel_feature_scale_v63'
    if (out/'deployment_receipt.json').exists(): raise ValueError('Completed phase already deployed')
    plan = read(source/'plan.json'); verify(plan['protected'])
    for n, h in read(source/'result_receipt.json')['outputs'].items():
        if sha(source/n) != h: raise ValueError('Frozen comparison differs')
    cpu = root/'.venv-maskpose/Scripts/python.exe'
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], stage, source/'tests_C.txt')
    if 'Ran 885 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Stage tests failed')
    copied = {}
    def cp(p, target):
        copy_checked(p, target); copied[str(target.relative_to(root))] = sha(target)
    for n in ('heel_feature_scale_v63.py', 'test_heel_feature_scale_v63.py', 'heel_feature_scale_install_v63.py'):
        cp(stage/n, tools/n)
    for p in source.rglob('*'):
        if p.is_file(): cp(p, out/p.relative_to(source))
    cp(source/'report.md', root/'docs/heel_feature_scale_comparison_v63.md')
    cp(stage/'heel_feature_scale_findings_v63.md', root/'docs/heel_feature_scale_findings_v63.md')
    text = run([cpu, '-X', 'utf8', '-B', tools/'heel_feature_scale_v63.py', '--action', 'run', '--output', out], tools, out/'head_replay_D.txt')
    if "'optimizer_steps_this_run': 0" not in text: raise ValueError('Replay trained unexpectedly')
    run([cpu, '-X', 'utf8', '-B', tools/'heel_feature_scale_v63.py', '--action', 'report', '--output', out], tools, out/'report_replay_D.txt')
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], tools, out/'tests_D.txt')
    if 'Ran 885 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Project tests failed')
    verify(plan['protected'])
    if any(sha(root/p) != h for p, h in copied.items()): raise ValueError('Frozen artifacts changed')
    write(out/'deployment_receipt.json', dict(copied=copied, tests_C=885, tests_D=885,
        new_heads=144, reused_heads=48, scored_jobs=192, optimizer_steps_total=14400,
        replay_optimizer_steps=0, exact_prediction_replay=True, encoder_updates=0, new_encoder_examples=0,
        annotation_writes=0, production_model_modified=False, independent_test=False,
        held_statistics_used_for_transform=False, threshold_tuning=False))
    print(dict(installed=True, tests_C=885, tests_D=885, replay_optimizer_steps=0, production_model_modified=False), flush=True)


if __name__ == '__main__': install()
