"""Deploy semantic review separately and preserve every original human head."""
from pathlib import Path

from heel_comparison_deploy_v30 import MODULES
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run
from heel_semantic_launch_v34 import start


def install():
    stage = Path(__file__).resolve().parent; root = Path('D:/Assign/JIUJITSU')
    source = stage/'output/heel_semantic_v34'; out = root/'data/derived/two_athlete/heel_semantic_v34'
    tools = root/'tools/two_athlete'; qa = stage/'output/heel_semantic_qa_v34_run2'
    if (out/'deployment_receipt.json').exists(): raise ValueError('Already deployed')
    qa_receipt = read(qa/'qa_receipt.json')
    if qa_receipt['errors'] or qa_receipt['external'] or not qa_receipt['qa_fixture']:
        raise ValueError('QA failed or incorrectly scoped')
    for name, expected in qa_receipt['asset_sha256'].items():
        if sha(stage/'heel_semantic_review_app_v34'/name) != expected: raise ValueError('UI changed after QA')
    protected = read(source/'provenance.json')['protected']
    for slot in ('1', '2'):
        head = root/'data/annotations/heel_interval_v26'/('reviewer_'+slot)/'head.json'
        protected[str(head)] = sha(head)
    for path in (root/'data/derived/two_athlete/heel_comparison_v30/input_seal.json',
                 root/'data/derived/two_athlete/heel_sensitivity_v33/deployment_receipt.json'):
        protected[str(path)] = sha(path)
    tests = (*MODULES, 'test_heel_review_result_v31', 'test_heel_sensitivity_v33', 'test_heel_semantic_v34')
    text = run([root/'.venv-maskpose/Scripts/python.exe', '-B', '-m', 'unittest', *tests], stage, source/'tests_C.txt')
    if 'Ran 410 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Stage regression failed')
    copied = {}
    def cp(p, d):
        copy_checked(p, d); copied[str(d.relative_to(root))] = sha(d)
    for name in ('heel_semantic_v34.py', 'heel_semantic_prepare_v34.py', 'test_heel_semantic_v34.py',
                 'heel_semantic_launch_v34.py', 'heel_semantic_install_v34.py',
                 'heel_semantic_qa_v34.cjs', 'heel_semantic_readonly_v34.cjs'):
        cp(stage/name, tools/name)
    for name in ('index.html', 'app.js', 'style.css', 'lucide.js', 'server.py'):
        cp(stage/'heel_semantic_review_app_v34'/name, tools/'heel_semantic_review_app_v34'/name)
    for p in sorted(source.rglob('*')):
        if p.is_file(): cp(p, out/p.relative_to(source))
    cp(stage/'heel_semantic_review_v34.md', root/'docs/heel_semantic_review_v34.md')
    for name in ('qa_receipt.json', 'desktop_semantic.png', 'mobile_semantic.png'):
        cp(qa/name, out/'qa_ui'/name)
    text = run([root/'.venv-maskpose/Scripts/python.exe', '-B', '-m', 'unittest', *tests], tools, out/'tests_D.txt')
    if 'Ran 410 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Project regression failed')
    # The installed launcher resolves production paths, regardless of this installer location.
    state = start(False)
    node = Path('C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe')
    run([node, tools/'heel_semantic_readonly_v34.cjs', root/'data/annotations/heel_semantic_v34',
         out/'readonly_live'], tools, out/'readonly_live_log.txt')
    live = read(out/'readonly_live/receipt.json')
    if live['save_requests'] or live['confirmed_segments'] or live['submitted'] or live['playable_clips'] != 5:
        raise ValueError('Production review must remain blank and playable')
    if any(sha(Path(p)) != h for p, h in protected.items()) or any(sha(root/p) != h for p, h in copied.items()):
        raise ValueError('Old input or installed file changed')
    write(out/'deployment_receipt.json', dict(installed=True, tests_C=410, tests_D=410,
        ui_checks=qa_receipt['checks'], live_save_requests=0, original_annotation_writes=0,
        new_confirmed_segments=0, optimizer_steps=0, independent_test=False,
        protected=protected, copied=copied, port=state['port'], old_human_heads_preserved=True))
    print(dict(installed=True, tests=410, ui_checks=qa_receipt['checks'],
               original_annotation_writes=0, new_confirmed_segments=0, url=live['url']))


if __name__ == '__main__': install()
