"""Scoped dense-owner deployment with immutable caches and full regression."""
from pathlib import Path
from heel_interaction_install_v67 import TESTS as BASE_TESTS
from heel_dense_owner_probe_v68 import check
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS = (*BASE_TESTS, 'test_heel_dense_owner_v68')


def install():
    stage = Path(__file__).resolve().parent
    root = Path('D:/Assign/JIUJITSU')
    tools = root/'tools/two_athlete'
    source = stage/'output/heel_dense_owner_v68'
    check(source)
    for n, h in read(source/'result_receipt.json')['outputs'].items():
        if sha(source/n) != h:
            raise ValueError('Frozen experiment changed')
    for n, h in read(source/'preview_receipt.json')['outputs'].items():
        if sha(source/n) != h:
            raise ValueError('Preview changed')
    for n, h in read(source/'diagnostic.json')['protected_outputs'].items():
        if sha(source/n) != h:
            raise ValueError('Diagnostic source changed')
    out = root/'data/derived/two_athlete/heel_dense_owner_v68'
    if (out/'deployment_receipt.json').exists():
        raise ValueError('Phase already deployed')
    cpu = root/'.venv-maskpose/Scripts/python.exe'
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], stage, source/'tests_C.txt')
    if 'Ran 1009 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
        raise ValueError('Stage tests failed')
    copied = {}

    def cp(p, target):
        copy_checked(p, target)
        copied[str(target.relative_to(root))] = sha(target)

    for n in ('heel_dense_owner_v68.py', 'heel_dense_owner_probe_v68.py',
              'heel_dense_owner_diagnostic_v68.py', 'test_heel_dense_owner_v68.py',
              'heel_dense_owner_install_v68.py'):
        cp(stage/n, tools/n)
    for p in sorted(source.rglob('*')):
        if p.is_file():
            cp(p, out/p.relative_to(source))
    cp(source/'report.md', root/'docs/heel_dense_owner_comparison_v68.md')
    cp(stage/'heel_dense_owner_findings_v68.md', root/'docs/heel_dense_owner_findings_v68.md')
    text = run([cpu, '-X', 'utf8', '-B', tools/'heel_dense_owner_probe_v68.py',
                '--action', 'infer', '--output', out], tools, out/'feature_replay_D.txt')
    if "'complete': True, 'new_encoder_examples_this_run': 0" not in text:
        raise ValueError('Replay performed encoder inference')
    for action in ('predict', 'score', 'report'):
        run([cpu, '-X', 'utf8', '-B', tools/'heel_dense_owner_probe_v68.py',
             '--action', action, '--output', out], tools, out/(action+'_replay_D.txt'))
    run([cpu, '-X', 'utf8', '-B', tools/'heel_dense_owner_diagnostic_v68.py',
         '--output', out], tools, out/'diagnostic_replay_D.txt')
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], tools, out/'tests_D.txt')
    if 'Ran 1009 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
        raise ValueError('Project tests failed')
    check(source)
    check(out)
    if any(sha(root/p) != h for p, h in copied.items()):
        raise ValueError('Installed artifact changed during replay')
    write(out/'deployment_receipt.json',dict(copied=copied,tests_C=1009,tests_D=1009,
        new_tests=24,unique_feature_frames=24,encoder_examples_total=25,
        replay_encoder_examples=0,encoder_updates=0,training_steps=0,new_pose_examples=0,
        annotation_writes=0,production_model_modified=False,independent_test=False,
        persistent_athlete_ids_validated=False,model_promoted=False,clinical_results=None))
    print(dict(installed=True,tests_C=1009,tests_D=1009,replay_encoder_examples=0,
        model_promoted=False),flush=True)


if __name__ == '__main__':
    install()
