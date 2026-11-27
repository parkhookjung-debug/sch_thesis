"""Install new process analysis without changing labels, models, or old phases."""
from pathlib import Path

from heel_prevention_audit_v28 import snapshot
from heel_setup_geometry_probe_v1 import read, sha, write
from lower_candidate_deploy_v21 import TESTS
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

REGRESSION = (*TESTS, 'test_lower_candidate_correction_v22', 'test_lower_candidate_review_audit_v23',
              'test_lower_candidate_review_revision_v24', 'test_lower_aux_v25', 'test_heel_interval_v26',
              'test_heel_prevention_v28')
FILES = ('heel_prevention_process_v28.py', 'heel_prevention_audit_v28.py',
         'heel_prevention_deploy_v28.py', 'test_heel_prevention_v28.py')


def install():
    stage = Path(__file__).resolve().parent; root = Path('D:/Assign/JIUJITSU')
    tools = root / 'tools/two_athlete'; source = stage / 'output/heel_prevention_v28'
    out = root / 'data/derived/two_athlete/heel_prevention_v28'
    if (out / 'deployment_receipt.json').exists():
        raise ValueError('This frozen phase is already installed')
    packet = root / 'data/derived/two_athlete/heel_interval_task_v26/packet'
    answers = root / 'data/annotations/heel_interval_v26'
    provenance = root / 'data/derived/two_athlete/heel_interval_task_v26/provenance.json'
    head = answers / 'reviewer_1/head.json'; revision = read(head)['revision']
    receipt = read(source / revision / 'receipt.json')
    protected = dict(receipt['protected'])
    for path in (root / 'RESUME.md', root / 'docs/heel_interval_task_v26.md',
                 tools / 'heel_interval_v26.py', tools / 'heel_interval_metrics_v26.py'):
        protected[str(path)] = sha(path)
    for folder in (root / 'data/annotations/lower_candidate_correction_v22',
                   root / 'data/derived/two_athlete/heel_setup_tonon_review_results_v1'):
        for path in folder.rglob('*'):
            if path.is_file():
                protected[str(path)] = sha(path)
    for path in (stage / 'output/heel_frame_comparison_v27').rglob('*'):
        if path.is_file():
            protected[str(path)] = sha(path)
    if any(sha(Path(path)) != digest for path, digest in protected.items()):
        raise ValueError('Existing inputs changed since snapshot')
    source.mkdir(parents=True, exist_ok=True)
    log = run([root / '.venv-maskpose/Scripts/python.exe', '-B', '-m', 'unittest', *REGRESSION],
              stage, source / 'tests_C.txt')
    if 'Ran 348 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:
        raise ValueError('Staging regression failed')
    copied = {}
    def cp(path, destination):
        copy_checked(path, destination); copied[str(destination.relative_to(root))] = sha(destination)
    for name in FILES:
        cp(stage / name, tools / name)
    cp(stage / 'heel_prevention_research_v28.md', root / 'docs/heel_prevention_research_v28.md')
    cp(stage / 'heel_prevention_resume_v28.md', root / 'docs/heel_prevention_resume_v28.md')
    for path in sorted(source.rglob('*')):
        if path.is_file():
            cp(path, out / path.relative_to(source))
    log = run([root / '.venv-maskpose/Scripts/python.exe', '-B', '-m', 'unittest', *REGRESSION],
              tools, out / 'tests_D.txt')
    if 'Ran 348 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:
        raise ValueError('Installed regression failed')
    result, replay = snapshot(packet, answers, provenance, out)
    if replay != receipt:
        raise ValueError('Installed read-only audit differs from staged audit')
    if any(sha(root / path) != digest for path, digest in copied.items()):
        raise ValueError('Installed artifact changed')
    if any(sha(Path(path)) != digest for path, digest in protected.items()):
        raise ValueError('Old answer/model/research artifact changed')
    write(out / 'deployment_receipt.json', dict(schema='heel-prevention-deployment-v28', installed=True,
        tests_C=348, tests_D=348, new_tests=32, copied=copied, protected=protected,
        protected_inputs_unchanged=True, replay_exact=True, human_answers_modified=False,
        model_files_modified=False, previous_resume_modified=False, review_revision=revision,
        new_model_calls=0, training_steps=0, confirmed_segments=sum(
            n for label, n in result['review_status']['counts'].items() if label != 'unreviewed'),
        clinical_results=None, model_accuracy=None, ui_changed=False))
    print(dict(installed=True, tests_C=348, tests_D=348, new_tests=32,
               answers_modified=False, new_model_calls=0, training_steps=0))


if __name__ == '__main__':
    install()
