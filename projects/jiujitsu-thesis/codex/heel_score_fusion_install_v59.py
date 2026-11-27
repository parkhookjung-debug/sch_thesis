from pathlib import Path
from heel_nested_install_v58 import TESTS as BASE_TESTS
from heel_data_ablation_v40 import verify
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS = (*BASE_TESTS, 'test_heel_score_fusion_v59')


def install():
    stage = Path(__file__).resolve().parent; root = Path('D:/Assign/JIUJITSU'); tools = root/'tools/two_athlete'
    source = stage/'output/heel_score_fusion_v59_compat'; out = root/'data/derived/two_athlete/heel_score_fusion_v59'
    if (out/'deployment_receipt.json').exists(): raise ValueError('Completed phase already deployed')
    plan = read(source/'data_plan.json'); verify(plan['protected'])
    recovery = read(source/'recovery_receipt.json')
    if recovery['reused_heads'] != 14 or recovery['additional_optimizer_steps'] != 0: raise ValueError('Recovery provenance differs')
    for p in (source/'inner_heads').rglob('receipt.json'):
        record = read(p)
        if 'reuse_source_receipt' in record and sha(Path(record['reuse_source_receipt'])) != record['reuse_source_receipt_sha256']:
            raise ValueError('Original partial attempt changed')
    for n, h in read(source/'result_receipt.json')['outputs'].items():
        if sha(source/n) != h: raise ValueError('Frozen output changed')
    cpu = root/'.venv-maskpose/Scripts/python.exe'
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], stage, source/'tests_C.txt')
    if 'Ran 794 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Stage tests failed')
    copied = {}
    def cp(p, target):
        copy_checked(p, target); copied[str(target.relative_to(root))] = sha(target)
    for n in ('heel_score_fusion_v59.py', 'test_heel_score_fusion_v59.py', 'heel_score_fusion_recover_v59.py', 'heel_score_fusion_install_v59.py'):
        cp(stage/n, tools/n)
    for folder, name in ((source, 'comparison'), (stage/'output/heel_score_fusion_v59', 'first_attempt')):
        for p in folder.rglob('*'):
            if p.is_file(): cp(p, out/name/p.relative_to(folder))
    cp(source/'report.md', root/'docs/heel_score_fusion_comparison_v59.md')
    cp(stage/'heel_score_fusion_findings_v59.md', root/'docs/heel_score_fusion_findings_v59.md')
    text = run([cpu, '-X', 'utf8', '-B', tools/'heel_score_fusion_v59.py', '--output', out/'comparison', '--action', 'run'], tools, out/'replay_D.txt')
    if "'inner_heads_this_run': 0" not in text or "'optimizer_steps_this_run': 0" not in text: raise ValueError('Replay trained unexpectedly')
    run([cpu, '-X', 'utf8', '-B', tools/'heel_score_fusion_v59.py', '--output', out/'comparison', '--action', 'report'], tools, out/'report_D.txt')
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], tools, out/'tests_D.txt')
    if 'Ran 794 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Project tests failed')
    verify(plan['protected'])
    if any(sha(root/p) != h for p, h in copied.items()): raise ValueError('Copy/replay changed result')
    write(out/'deployment_receipt.json', dict(copied=copied, tests_C=794, tests_D=794, unique_inner_heads=168,
        inner_score_jobs=336, optimizer_steps_total=16800, inherited_attempt_heads=14, newly_trained_heads=154,
        outer_heads_reused=48, replay_new_heads=0, replay_optimizer_steps=0, encoder_updates=0, new_encoder_examples=0,
        annotation_writes=0, production_model_modified=False, independent_test=False, recheck_revision=plan['recheck_revision']))
    print(dict(installed=True, tests_C=794, tests_D=794, replay_new_heads=0, production_model_modified=False), flush=True)


if __name__ == '__main__': install()
