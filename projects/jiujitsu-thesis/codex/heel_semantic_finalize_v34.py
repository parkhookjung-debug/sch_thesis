"""Verify a partial installation after replaying the corrected read-only checker."""
from pathlib import Path

from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked


def finalize():
    root = Path('D:/Assign/JIUJITSU'); stage = Path(__file__).resolve().parent
    source = stage/'output/heel_semantic_v34'; out = root/'data/derived/two_athlete/heel_semantic_v34'
    tools = root/'tools/two_athlete'
    if (out/'deployment_receipt.json').exists(): raise ValueError('Already finalized')
    protected = read(source/'provenance.json')['protected']
    protected.update(read(root/'data/derived/two_athlete/heel_sensitivity_v33/receipt.json')['protected'])
    if any(sha(Path(p)) != h for p, h in protected.items()): raise ValueError('Original input changed')
    qa = read(out/'qa_ui/qa_receipt.json'); live = read(out/'readonly_live_verified/receipt.json')
    if qa['errors'] or qa['external'] or not qa['qa_fixture']:
        raise ValueError('UI QA failed')
    if live['save_requests'] or live['confirmed_segments'] or live['submitted'] or live['errors'] or live['playable_clips'] != 5:
        raise ValueError('Production check must be read-only, blank, playable, and error-free')
    if sha(tools/'heel_semantic_readonly_v34.cjs') != live['checker_sha256']:
        raise ValueError('Read-only checker identity differs')
    for name, h in qa['asset_sha256'].items():
        if sha(tools/'heel_semantic_review_app_v34'/name) != h: raise ValueError('Assets changed after QA')
    for name in ('tests_C.txt', 'tests_D.txt'):
        text = (out/name).read_text(encoding='utf-8')
        if 'Ran 410 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
            raise ValueError('Regression failed')
    copied = {}
    def identical(p, dest):
        if sha(p) != sha(dest): raise ValueError('Installed artifact differs: '+str(dest))
        copied[str(dest.relative_to(root))] = sha(dest)
    for p in sorted(source.rglob('*')):
        if p.is_file(): identical(p, out/p.relative_to(source))
    for name in ('heel_semantic_v34.py', 'heel_semantic_prepare_v34.py', 'test_heel_semantic_v34.py',
                 'heel_semantic_launch_v34.py', 'heel_semantic_install_v34.py',
                 'heel_semantic_qa_v34.cjs', 'heel_semantic_readonly_v34.cjs'):
        identical(stage/name, tools/name)
    for name in qa['asset_sha256']:
        identical(stage/'heel_semantic_review_app_v34'/name, tools/'heel_semantic_review_app_v34'/name)
    identical(stage/'heel_semantic_review_v34.md', root/'docs/heel_semantic_review_v34.md')
    copy_checked(Path(__file__), tools/Path(__file__).name)
    copied['tools/two_athlete/'+Path(__file__).name] = sha(tools/Path(__file__).name)
    write(out/'deployment_receipt.json', dict(installed=True, tests_C=410, tests_D=410,
        ui_checks=qa['checks'], live_save_requests=0, playable_clips=5, original_annotation_writes=0,
        new_confirmed_segments=0, optimizer_steps=0, independent_test=False,
        protected=protected, copied=copied, port=live['port'], original_review_preserved=True,
        checker_repair='wait for playback before testing presented video pixels',
        previous_failed_readonly_log_retained=True))
    print(dict(installed=True, tests=410, ui_checks=qa['checks'],
               playable_clips=5, original_annotation_writes=0, url=live['url']))


if __name__ == '__main__': finalize()
