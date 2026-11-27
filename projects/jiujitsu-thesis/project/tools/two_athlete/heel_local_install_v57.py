"""Install a fixed local-view comparison, retaining failed preparation and all baselines."""
from pathlib import Path

from heel_data_ablation_v40 import verify
from heel_recheck_install_v56 import TESTS as BASE_TESTS
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS = (*BASE_TESTS, 'test_heel_local_v57', 'test_heel_local_audit_v57')


def install():
    stage = Path(__file__).resolve().parent; root = Path('D:/Assign/JIUJITSU'); tools = root/'tools/two_athlete'
    features = stage/'output/heel_local_views_v57_compat'; comparison = stage/'output/heel_local_comparison_v57'
    output = root/'data/derived/two_athlete/heel_local_v57'
    if (output/'deployment_receipt.json').exists(): raise ValueError('Completed phase already deployed')
    plan = read(comparison/'data_plan.json'); verify(plan['protected'])
    for n, digest in read(comparison/'result_receipt.json')['outputs'].items():
        if sha(comparison/n) != digest: raise ValueError('Frozen result changed')
    cpu = root/'.venv-maskpose/Scripts/python.exe'; gpu = root/'.venv-tracking/Scripts/python.exe'
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], stage, comparison/'tests_C.txt')
    if 'Ran 757 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Stage tests failed')
    copied = {}
    def cp(p, destination):
        copy_checked(p, destination); copied[str(destination.relative_to(root))] = sha(destination)
    for name in ('heel_local_views_v57.py', 'heel_local_compare_v57.py', 'test_heel_local_v57.py',
                 'heel_local_preview_v57.py', 'heel_local_install_v57.py', 'heel_local_audit_v57.py', 'test_heel_local_audit_v57.py'):
        cp(stage/name, tools/name)
    for folder, name in ((features, 'features'), (comparison, 'comparison'),
        (stage/'output/heel_local_views_v57', 'first_attempt'), (stage/'output/heel_local_preview_v57', 'preview'),
        (stage/'output/heel_local_audit_v57', 'audit'), (stage/'output/heel_local_validation_v57', 'validation')):
        for p in folder.rglob('*'):
            if p.is_file(): cp(p, output/name/p.relative_to(folder))
    cp(comparison/'report.md', root/'docs/heel_local_comparison_v57.md')
    cp(stage/'heel_local_findings_v57.md', root/'docs/heel_local_findings_v57.md')
    text = run([gpu, '-X', 'utf8', '-B', tools/'heel_local_views_v57.py', '--action', 'infer',
        '--output', output/'features'], tools, output/'feature_cache_replay_D.txt')
    if "'encoder_examples_this_run': 0" not in text: raise ValueError('Cache replay encoded new examples')
    text = run([cpu, '-X', 'utf8', '-B', tools/'heel_local_compare_v57.py', '--action', 'run',
        '--features', output/'features', '--output', output/'comparison'], tools, output/'head_replay_D.txt')
    if "'optimizer_steps_this_run': 0" not in text: raise ValueError('Replay trained unexpectedly')
    run([cpu, '-X', 'utf8', '-B', tools/'heel_local_compare_v57.py', '--action', 'report',
        '--features', output/'features', '--output', output/'comparison'], tools, output/'report_replay_D.txt')
    run([cpu, '-X', 'utf8', '-B', tools/'heel_local_audit_v57.py', '--features', output/'features',
        '--comparison', output/'comparison', '--output', output/'audit'], tools, output/'audit_replay_D.txt')
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], tools, output/'tests_D.txt')
    if 'Ran 757 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Project tests failed')
    verify(plan['protected'])
    if any(sha(root/p) != digest for p, digest in copied.items()): raise ValueError('Copy or replay changed artifacts')
    write(output/'deployment_receipt.json', dict(copied=copied, recheck_revision=plan['recheck_revision'],
        tests_C=757, tests_D=757, new_heads=72, reused_heads=24, scored_jobs=96, optimizer_steps_total=7200,
        original_encoder_examples=1698, verification_encoder_examples=6, replay_encoder_examples=0,
        replay_optimizer_steps=0, encoder_updates=0, annotation_writes=0, production_model_modified=False,
        exact_head_replay=True, independent_test=False, clinical_results=None))
    print(dict(installed=True, tests_C=757, tests_D=757, new_heads=72, replay_optimizer_steps=0,
        replay_encoder_examples=0, production_model_modified=False), flush=True)


if __name__ == '__main__': install()
