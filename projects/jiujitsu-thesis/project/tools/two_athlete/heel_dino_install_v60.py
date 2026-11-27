"""Deploy new frozen-encoder research artifacts and verify zero-update replay."""
from pathlib import Path
from heel_score_fusion_install_v59 import TESTS as BASE_TESTS
from heel_data_ablation_v40 import verify
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS = (*BASE_TESTS, 'test_heel_dino_v60')


def install():
    stage = Path(__file__).resolve().parent; root = Path('D:/Assign/JIUJITSU'); tools = root/'tools/two_athlete'
    features = stage/'output/heel_dino_features_v60'; comparison = stage/'output/heel_dino_comparison_v60'
    out = root/'data/derived/two_athlete/heel_dino_v60'
    if (out/'deployment_receipt.json').exists(): raise ValueError('Completed phase already deployed')
    plan = read(comparison/'data_plan.json'); verify(plan['protected'])
    for n, h in read(comparison/'result_receipt.json')['outputs'].items():
        if sha(comparison/n) != h: raise ValueError('Frozen result changed')
    cpu = root/'.venv-maskpose/Scripts/python.exe'; gpu = root/'.venv-tracking/Scripts/python.exe'
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], stage, comparison/'tests_C.txt')
    if 'Ran 824 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Stage tests failed')
    copied = {}
    def cp(p, target):
        copy_checked(p, target); copied[str(target.relative_to(root))] = sha(target)
    for n in ('heel_dino_features_v60.py', 'heel_dino_compare_v60.py', 'test_heel_dino_v60.py',
              'heel_dino_audit_v60.py', 'heel_dino_preview_v60.py', 'heel_dino_install_v60.py'):
        cp(stage/n, tools/n)
    for folder, name in ((features, 'features'), (comparison, 'comparison'),
        (stage/'output/heel_dino_audit_v60', 'audit'), (stage/'output/heel_dino_preview_v60', 'preview')):
        for p in folder.rglob('*'):
            if p.is_file(): cp(p, out/name/p.relative_to(folder))
    cp(comparison/'report.md', root/'docs/heel_dino_comparison_v60.md')
    cp(stage/'heel_dino_findings_v60.md', root/'docs/heel_dino_findings_v60.md')
    text = run([gpu, '-X', 'utf8', '-B', tools/'heel_dino_features_v60.py', '--action', 'infer', '--output', out/'features'], tools, out/'feature_cache_replay_D.txt')
    if "'encoder_examples_this_run': 0" not in text: raise ValueError('Cache replay inferred unexpectedly')
    text = run([cpu, '-X', 'utf8', '-B', tools/'heel_dino_compare_v60.py', '--action', 'run',
        '--features', out/'features', '--output', out/'comparison'], tools, out/'head_replay_D.txt')
    if "'optimizer_steps_this_run': 0" not in text: raise ValueError('Replay trained unexpectedly')
    run([cpu, '-X', 'utf8', '-B', tools/'heel_dino_compare_v60.py', '--action', 'report',
        '--features', out/'features', '--output', out/'comparison'], tools, out/'report_replay_D.txt')
    run([cpu, '-X', 'utf8', '-B', tools/'heel_dino_audit_v60.py', '--features', out/'features',
        '--comparison', out/'comparison', '--output', out/'audit'], tools, out/'audit_replay_D.txt')
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], tools, out/'tests_D.txt')
    if 'Ran 824 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Project tests failed')
    verify(plan['protected'])
    if any(sha(root/p) != h for p, h in copied.items()): raise ValueError('Copy/replay changed artifacts')
    feature_record = read(features/'feature_receipt.json')
    write(out/'deployment_receipt.json', dict(copied=copied, tests_C=824, tests_D=824,
        unique_native_frames=2502, original_encoder_examples=5004, verification_encoder_examples=16,
        encoder_updates=0, new_heads=120, reused_heads=48, scored_jobs=168, optimizer_steps_total=12000,
        replay_encoder_examples=0, replay_optimizer_steps=0, exact_head_and_attention_replay=True,
        repeat_max_abs_error=feature_record['repeat_max_abs_error'], annotation_writes=0,
        production_model_modified=False, independent_test=False, recheck_revision=plan['recheck_revision']))
    print(dict(installed=True, tests_C=824, tests_D=824, replay_encoder_examples=0,
        replay_optimizer_steps=0, production_model_modified=False), flush=True)


if __name__ == '__main__': install()
