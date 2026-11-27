"""Deploy acquired source files and link inventory without touching training/review."""
from pathlib import Path
from heel_source_search_v49 import verify
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run


def install():
    stage = Path(__file__).resolve().parent; root = Path('D:/Assign/JIUJITSU')
    base = stage/'output/heel_source_search_v49'; source = base/'combined'
    out = root/'data/derived/two_athlete/heel_source_search_v49'; tools = root/'tools/two_athlete'
    for batch in ('finalized', 'cc_filtered', 'gated_acquisition'): verify(base/batch)
    inventory = read(source/'inventory.json'); copied = {}
    if inventory['summary']['new_human_labels'] or inventory['summary']['optimizer_steps']:
        raise ValueError('Acquisition must not claim labels or training')
    python = root/'.venv-maskpose/Scripts/python.exe'
    tests = ['test_heel_source_search_v49', 'test_heel_source_catalog_v49']
    text = run([python, '-B', '-m', 'unittest', *tests], stage, source/'tests_C.txt')
    if 'Ran 19 tests' not in text or '\nOK\n' not in text: raise ValueError('Stage tests failed')
    def cp(p, d):
        if p.name == 'tests_C.txt': d = out/'verification'/('tests_C_'+sha(p)+'.txt')
        copy_checked(p, d); copied[str(d.relative_to(root))] = sha(d)
    for name in ('heel_source_search_v49.py', 'test_heel_source_search_v49.py', 'heel_source_install_v49.py',
        'heel_source_cc_v49.py', 'heel_source_catalog_v49.py', 'heel_source_gate_v49.py', 'test_heel_source_catalog_v49.py',
        'heel_source_health_v49.py'):
        cp(stage/name, tools/name)
    for p in source.rglob('*'):
        if p.is_file(): cp(p, out/p.relative_to(source))
    for batch in ('finalized', 'cc_filtered', 'gated_acquisition'):
        for p in (base/batch).rglob('*'):
            if p.is_file(): cp(p, out/batch/p.relative_to(base/batch))
    cp(stage/'output/heel_source_search_v49/plan.json', out/'first_attempt_plan.json')
    cp(source/'report.md', root/'docs/heel_youtube_sources_v49.md')
    cp(stage/'heel_source_triage_v49.md', root/'docs/heel_source_triage_v49.md')
    deployed = []; total_bytes = 0
    lines = ['# 확보된 유튜브 영상 원본', '',
        '공개 CC 라이선스 표시를 재확인한 영상 파일이다. 단일 카메라, 선수 두 명, 힐훅 존재와 촬영 세션 독립성은 아직 미검토다.',
        '새 답지·학습 자료로 확정한 목록이 아니며 원 게시자의 권리 보유 여부도 별도 확인해야 한다.', '',
        '[라이선스 안내](https://support.google.com/youtube/answer/2797468?hl=en)', '']
    for row in inventory['candidates']:
        for file in row['source_files']:
            p = out/file['relative_path']; receipt = read(p.with_name('receipt.json'))
            if sha(p) != receipt['source_sha256']: raise ValueError('Deployed source differs')
            total_bytes += p.stat().st_size
            deployed.append(dict(video_id=row['id'], local_source=str(p), source_url=row['webpage_url'],
                title=row['title'], channel=row['channel'], source_sha256=sha(p),
                audio_available=receipt['audio_available'], visual_review_complete=False,
                source_group_status='pending_original_session_audit', human_truth=False, used_for_training=False))
            title = str(row['title']).replace('[', '(').replace(']', ')').replace('\n', ' ')
            lines.append(f"- [{title}]({row['webpage_url']}) | {row['channel']} | {row['duration']}초 | [원본 파일](<{p.as_posix()}>) | 음성 {'있음' if receipt['audio_available'] else '없음'}")
    if len(deployed) != inventory['summary']['actual_new_source_files'] or total_bytes != inventory['summary']['new_source_bytes']:
        raise ValueError('Source file accounting differs')
    health = read(source/'health/receipt.json')
    if health['checked_files'] != len(deployed): raise ValueError('Not every acquired file was decoded')
    write(out/'local_sources_D.json', dict(sources=deployed, actual_new_source_files=len(deployed),
        original_staging_inventory_sha256=sha(out/'inventory.json'), source_groups_verified=0,
        annotation_writes=0, optimizer_steps=0))
    report = root/'docs/heel_downloaded_sources_v49.md'; content = '\n'.join(lines)+'\n'
    if report.exists() and report.read_text(encoding='utf-8') != content: raise ValueError('Deployed report differs')
    if not report.exists(): report.write_text(content, encoding='utf-8')
    text = run([python, '-B', '-m', 'unittest', *tests], tools, out/'tests_D.txt')
    if 'Ran 19 tests' not in text or '\nOK\n' not in text: raise ValueError('Project tests failed')
    for batch in ('finalized', 'cc_filtered', 'gated_acquisition'): verify(base/batch)
    if any(sha(root/p) != h for p, h in copied.items()): raise ValueError('Copy hashes differ')
    write(out/'deployment_receipt.json', dict(summary=inventory['summary'], copied=copied,
        actual_source_bytes=total_bytes, tests_C=19, tests_D=19, source_copy_hash_verified=True,
        annotation_writes=0, optimizer_steps=0, old_answers_models_unchanged=True,
        decoded_samples=health['decoded_samples'], checked_files=health['checked_files'],
        inventory_absolute_paths_are_staging_provenance=True,
        project_local_paths='local_sources_D.json', source_groups_verified=0))
    print(dict(installed=True, **inventory['summary']), flush=True)


if __name__ == '__main__': install()
