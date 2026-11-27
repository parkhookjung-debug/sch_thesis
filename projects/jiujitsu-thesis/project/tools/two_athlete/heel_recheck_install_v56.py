"""Deploy only the new recheck freeze, preserving prior stores and models."""
from pathlib import Path

from heel_data_ablation_v40 import verify
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_spatial_install_v55 import TESTS as BASE_TESTS
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS = (*BASE_TESTS, 'test_heel_recheck_result_v56')


def install():
    stage = Path(__file__).resolve().parent
    root = Path('D:/Assign/JIUJITSU')
    tools = root/'tools/two_athlete'
    source = stage/'output/heel_recheck_result_v56'
    revision = read(root/'data/annotations/heel_semantic_recheck_v55/reviewer_1/head.json')['revision']
    folder = source/revision
    receipt = read(folder/'receipt.json')
    output = root/'data/derived/two_athlete/heel_recheck_result_v56'
    if (output/'deployment_receipt.json').exists():
        raise ValueError('Phase already deployed; preserve completed result')
    if receipt['revision'] != revision or receipt['scored_jobs'] != 96 or receipt['optimizer_steps'] != 0:
        raise ValueError('Frozen submitted reference required')
    verify(receipt['protected'])
    if sha(stage/'heel_recheck_result_v56.py') != receipt['code_sha256']:
        raise ValueError('Frozen code changed')
    for name, digest in receipt['outputs'].items():
        if sha(folder/name) != digest:
            raise ValueError('Frozen result changed')
    cpu = root/'.venv-maskpose/Scripts/python.exe'
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], stage, source/'tests_C.txt')
    if 'Ran 731 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
        raise ValueError('Stage regression failed')
    copied = {}
    def cp(p, destination):
        copy_checked(p, destination)
        copied[str(destination.relative_to(root))] = sha(destination)
    for name in ('heel_recheck_result_v56.py', 'test_heel_recheck_result_v56.py', 'heel_recheck_install_v56.py'):
        cp(stage/name, tools/name)
    for p in source.rglob('*'):
        if p.is_file():
            cp(p, output/p.relative_to(source))
    cp(stage/'heel_recheck_findings_v56.md', root/'docs/heel_recheck_findings_v56.md')
    replay_output = output/'replay_D'
    text = run([cpu, '-X', 'utf8', '-B', tools/'heel_recheck_result_v56.py', '--root', root, '--output', replay_output],
        tools, output/'replay_D.txt')
    if "'replayed_jobs': 96" not in text or "'optimizer_steps': 0" not in text:
        raise ValueError('Project replay differs')
    replay_receipt = read(replay_output/revision/'receipt.json')
    if replay_receipt['outputs'] != receipt['outputs']:
        raise ValueError('Fresh C/D reference and score outputs differ')
    verify(replay_receipt['protected'])
    text = run([cpu, '-X', 'utf8', '-B', '-m', 'unittest', *TESTS], tools, output/'tests_D.txt')
    if 'Ran 731 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
        raise ValueError('Project regression failed')
    verify(receipt['protected'])
    if any(sha(root/p) != digest for p, digest in copied.items()):
        raise ValueError('Copied results differ after replay')
    write(output/'deployment_receipt.json', dict(revision=revision, copied=copied,
        tests_C=731, tests_D=731, replayed_jobs=96, exact_inference_and_score_replay=True,
        optimizer_steps=0, encoder_updates=0, annotation_writes=0,
        production_model_modified=False, target_changes=0, new_training_examples=0,
        independent_test=False, reviewer_name_exported=False, access_token_exported=False))
    print(dict(installed=True, submitted=True, clips=3, segments=9, tests_C=731, tests_D=731,
        exact_replay=True, target_changes=0, optimizer_steps=0), flush=True)


if __name__ == '__main__': install()
