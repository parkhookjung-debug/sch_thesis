"""Install comparison tools and preserve all previous data and model artifacts."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run
from lower_candidate_deploy_v21 import TESTS

MODULES = (*TESTS, 'test_lower_candidate_correction_v22', 'test_lower_candidate_review_audit_v23',
    'test_lower_candidate_review_revision_v24', 'test_lower_aux_v25', 'test_heel_interval_v26',
    'test_heel_prevention_v28', 'test_heel_comparison_v30', 'test_heel_inference_compare_v30')
FILES = ('heel_comparison_core_v30.py', 'heel_comparison_v30.py', 'heel_inference_compare_v30.py',
         'heel_comparison_deploy_v30.py', 'test_heel_comparison_v30.py', 'test_heel_inference_compare_v30.py')


def install():
    stage = Path(__file__).resolve().parent; root = Path('D:/Assign/JIUJITSU')
    source = stage / 'output/heel_comparison_v30'; out = root / 'data/derived/two_athlete/heel_comparison_v30'
    tools = root / 'tools/two_athlete'
    if (out / 'deployment_receipt.json').exists():
        raise ValueError('Phase already installed')
    adoption = read(source / 'adoption.json'); protected = {}
    for path, digest in adoption['protected'].items():
        path = Path(path); absolute = path if path.is_absolute() else stage / path
        protected[str(absolute.resolve())] = digest
    for path in (root / 'RESUME.md', root / 'docs/heel_prevention_research_v28.md',
                 root / 'docs/heel_hook_manuscript_v29.md',
                 root / 'data/derived/two_athlete/heel_setup_tonon_review_results_v1/summary.json'):
        protected[str(path)] = sha(path)
    if any(sha(Path(p)) != h for p,h in protected.items()):
        raise ValueError('Old frozen model or data changed')
    write(source / 'adoption_path_resolution.json', dict(relative_paths_resolved_against=str(stage), protected=protected))
    sources = read(source / 'sources.json')
    approval = dict(schema='heel-source-approval-v30', qa_fixture=False, approved_by='',
        sources={c['source_group']: dict(source_sha256=c['source_sha256'], optimizer_approved=False,
                    usage_basis='', existing_rights_note=c['rights']) for c in sources})
    write(source / 'source_approval_request.json', approval)
    result = run([root / '.venv-maskpose/Scripts/python.exe', '-B', '-m', 'unittest', *MODULES],
                 stage, source / 'tests_C.txt')
    if 'Ran 381 tests' not in result or '\nOK\n' not in result or 'skipped=' in result:
        raise ValueError('Staging regression failed')
    copied = {}
    def cp(p,d):
        copy_checked(p,d); copied[str(d.relative_to(root))] = sha(d)
    for name in FILES:
        cp(stage/name, tools/name)
    cp(stage/'heel_comparison_v30.md', root/'docs/heel_comparison_v30.md')
    for path in sorted(source.rglob('*')):
        if path.is_file():
            if path.suffix in ('.lock', '.partial', '.tmp'):
                raise ValueError('Unfinished comparison artifact')
            cp(path, out/path.relative_to(source))
    result = run([root / '.venv-maskpose/Scripts/python.exe', '-B', '-m', 'unittest', *MODULES],
                 tools, out/'tests_D.txt')
    if 'Ran 381 tests' not in result or '\nOK\n' not in result or 'skipped=' in result:
        raise ValueError('Installed regression failed')
    run([root / '.venv-maskpose/Scripts/python.exe', '-B', tools/'heel_comparison_v30.py',
        '--action', 'run', '--output', out], tools, out/'readiness_D.txt')
    run([root / '.venv-maskpose/Scripts/python.exe', '-B', tools/'heel_inference_compare_v30.py',
        '--prepared', out, '--output', out/'inference_baseline'], tools, out/'baseline_D.txt')
    if any(sha(root/p) != h for p,h in copied.items()) or any(sha(Path(p)) != h for p,h in protected.items()):
        raise ValueError('Installed comparison or old input changed')
    write(out/'deployment_receipt.json', dict(installed=True, tests_C=381, tests_D=381, new_tests=33,
        copied=copied, protected=protected, source_path_resolution_explicit=True,
        old_frozen_inputs_unchanged=True, annotation_writes_by_tool=0,
        real_bjj_optimizer_steps=0, new_encoder_examples=0, actual_independent_accuracy=None,
        clinical_results=None, primary_comparison='not_run_missing_labels_or_usage_approval',
        supplemental_comparison='weak model raw vs fixed 3-window mean outputs generated',
        synthetic_head_tests_are_not_research_training=True))
    print(dict(installed=True, tests_C=381, tests_D=381, real_bjj_optimizer_steps=0,
               annotation_writes_by_tool=0, independent_accuracy=None))


if __name__ == '__main__': install()
