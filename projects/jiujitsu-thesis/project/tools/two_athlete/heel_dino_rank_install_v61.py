"""Deploy isolated ranking experiment and verify exact zero-training replay."""
from pathlib import Path
from heel_dino_install_v60 import TESTS as BASE_TESTS
from heel_data_ablation_v40 import verify
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS = (*BASE_TESTS, 'test_heel_dino_rank_v61')


def install():
    stage = Path(__file__).resolve().parent; root = Path('D:/Assign/JIUJITSU')
    tools = root/'tools/two_athlete'; source = stage/'output/heel_dino_rank_v61'
    out = root/'data/derived/two_athlete/heel_dino_rank_v61'
    if (out/'deployment_receipt.json').exists(): raise ValueError('Completed phase already deployed')
    plan = read(source/'data_plan.json'); verify(plan['protected'])
    for n, h in read(source/'result_receipt.json')['outputs'].items():
        if sha(source/n) != h: raise ValueError('Frozen result differs')
    cpu = root/'.venv-maskpose/Scripts/python.exe'
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], stage, source/'tests_C.txt')
    if 'Ran 844 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Stage tests failed')
    copied = {}
    def cp(p, target):
        copy_checked(p, target); copied[str(target.relative_to(root))] = sha(target)
    for n in ('heel_dino_rank_v61.py', 'test_heel_dino_rank_v61.py', 'heel_dino_rank_install_v61.py'):
        cp(stage/n, tools/n)
    for p in source.rglob('*'):
        if p.is_file(): cp(p, out/p.relative_to(source))
    cp(source/'report.md', root/'docs/heel_dino_rank_comparison_v61.md')
    cp(stage/'heel_dino_rank_findings_v61.md', root/'docs/heel_dino_rank_findings_v61.md')
    text = run([cpu, '-X', 'utf8', '-B', tools/'heel_dino_rank_v61.py', '--action', 'run', '--output', out], tools, out/'head_replay_D.txt')
    if "'optimizer_steps_this_run': 0" not in text: raise ValueError('Replay trained unexpectedly')
    run([cpu, '-X', 'utf8', '-B', tools/'heel_dino_rank_v61.py', '--action', 'report', '--output', out], tools, out/'report_replay_D.txt')
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], tools, out/'tests_D.txt')
    if 'Ran 844 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Project tests failed')
    verify(plan['protected'])
    if any(sha(root/p) != h for p, h in copied.items()): raise ValueError('Deployment changed frozen artifacts')
    write(out/'deployment_receipt.json', dict(copied=copied, tests_C=844, tests_D=844,
        new_heads=96, reused_heads=48, scored_jobs=144, optimizer_steps_total=9600,
        new_encoder_examples=0, encoder_updates=0, replay_optimizer_steps=0, exact_prediction_replay=True,
        annotation_writes=0, production_model_modified=False, independent_test=False,
        recheck_revision=plan['recheck_revision']))
    print(dict(installed=True, tests_C=844, tests_D=844, replay_optimizer_steps=0, production_model_modified=False), flush=True)


if __name__ == '__main__': install()
