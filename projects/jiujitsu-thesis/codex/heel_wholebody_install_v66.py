"""Install isolated feasibility outputs and replay without new inference or fits."""
from pathlib import Path
from heel_contact_controls_install_v65 import TESTS as BASE_TESTS
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run
from heel_wholebody_contact_v66 import check, records

TESTS = (*BASE_TESTS, 'test_heel_wholebody_contact_v66')


def install():
    stage = Path(__file__).resolve().parent; root = Path('D:/Assign/JIUJITSU')
    source = stage/'output/heel_wholebody_probe_v66'; plan = check(source)
    rows = records(source, plan); preview = read(source/'preview_receipt.json')
    if len(rows) != 32 or len(preview['outputs']) != 8: raise ValueError('Feasibility artifacts incomplete')
    for n, h in preview['outputs'].items():
        if sha(source/n) != h: raise ValueError('Preview differs')
    out = root/'data/derived/two_athlete/heel_wholebody_v66'; tools = root/'tools/two_athlete'
    if (out/'deployment_receipt.json').exists(): raise ValueError('Phase already deployed')
    cpu = root/'.venv-maskpose/Scripts/python.exe'; pose = root/'.venv-topdown/Scripts/python.exe'
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], stage, source/'tests_C.txt')
    if 'Ran 953 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Stage tests failed')
    copied = {}
    def cp(p, dest):
        copy_checked(p, dest); copied[str(dest.relative_to(root))] = sha(dest)
    for n in ('heel_wholebody_contact_v66.py','test_heel_wholebody_contact_v66.py','heel_wholebody_install_v66.py'):
        cp(stage/n, tools/n)
    for p in sorted(source.rglob('*')):
        if p.is_file(): cp(p, out/p.relative_to(source))
    cp(stage/'heel_wholebody_findings_v66.md', root/'docs/heel_wholebody_findings_v66.md')
    cp(source/'report.md', root/'docs/heel_wholebody_feasibility_v66.md')
    text = run([pose, '-X', 'utf8', '-B', tools/'heel_wholebody_contact_v66.py', '--action','infer','--output',out], tools, out/'pose_replay_D.txt')
    if "'new_pose_examples_this_run': 0" not in text or 'with onnxruntime backend' in text: raise ValueError('Replay inferred')
    run([cpu, '-X', 'utf8', '-B', tools/'heel_wholebody_contact_v66.py','--action','report','--output',out], tools, out/'report_replay_D.txt')
    text = run([cpu, '-X', 'utf8', '-B', '-m','unittest', *TESTS], tools, out/'tests_D.txt')
    if 'Ran 953 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Project tests failed')
    check(source); check(out)
    if any(sha(root/p) != h for p,h in copied.items()): raise ValueError('Copied artifacts changed')
    write(out/'deployment_receipt.json', dict(copied=copied, tests_C=953, tests_D=953,
        frames=32, original_pose_examples=32, repeated_pose_examples=2, replay_pose_examples=0,
        training_steps=0, annotation_writes=0, production_model_modified=False,
        pose_accuracy=None, ownership_accuracy=None, contact_accuracy=None, classifier_performance=None,
        independent_test=False))
    print(dict(installed=True, tests_C=953, tests_D=953, replay_pose_examples=0, production_model_modified=False), flush=True)


if __name__ == '__main__': install()
