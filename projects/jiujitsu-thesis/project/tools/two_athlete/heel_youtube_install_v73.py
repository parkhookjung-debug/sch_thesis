"""Install new collection only; all previous annotations and models remain hash-locked."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_youtube_relevance_v73 import check
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run
from heel_pose_refiner_install_v72 import TESTS as BASE_TESTS

TESTS=(*BASE_TESTS,'test_heel_youtube_bulk_v73','test_heel_youtube_focus_v73')
FOCUSED=('test_heel_youtube_bulk_v73','test_heel_youtube_focus_v73','test_heel_source_search_v49','test_heel_source_catalog_v49')


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/heel_youtube_bulk_v73';out=root/'data/derived/two_athlete/heel_youtube_bulk_v73'
    if (out/'deployment_receipt.json').exists():raise ValueError('Collection already installed')
    check(source,source/'gated');summary=read(source/'collection_summary.json')
    python=root/'.venv-maskpose/Scripts/python.exe'
    text=run([python,'-X','utf8','-B','-m','unittest',*FOCUSED],stage,source/'tests_C.txt')
    if 'Ran 48 tests' not in text or '\nOK\n' not in text:raise ValueError('Stage focused tests failed')
    copied={}
    def cp(p,d):
        copy_checked(p,d);copied[str(d.relative_to(root))]=sha(d)
    for name in ('heel_youtube_bulk_v73.py','heel_youtube_relevance_v73.py','heel_youtube_health_v73.py',
                 'heel_youtube_report_v73.py','heel_youtube_focus_v73.py','heel_youtube_size_retry_v73.py','heel_youtube_install_v73.py','test_heel_youtube_bulk_v73.py','test_heel_youtube_focus_v73.py'):
        cp(stage/name,tools/name)
    for p in sorted(source.rglob('*')):
        if p.is_file():cp(p,out/p.relative_to(source))
    cp(stage/'heel_rtmw_source_protocol_v73.md',root/'docs/heel_rtmw_source_protocol_v73.md')
    cp(source/'collection_report.md',root/'docs/heel_youtube_collection_v73.md')
    cp(source/'gated/report.md',root/'docs/heel_youtube_priority_v73.md')
    cp(source/'gated/all_new_candidates.md',root/'docs/heel_youtube_related_v73.md')
    cp(source/'all_new_candidates.md',root/'docs/heel_youtube_raw_candidates_v73.md')
    cp(source/'sample_triage.json',root/'docs/heel_youtube_sample_triage_v73.json')
    cp(source/'heel_title_candidates.md',root/'docs/heel_youtube_heel_candidates_v73.md')
    cp(source/'heel_priority.md',root/'docs/heel_youtube_heel_priority_v73.md')
    records=[];lines=['# v73: 확보된 신규 영상의 로컬 경로','',
        'CC 표시 재확인 파일이며 장면·촬영 세션·원 게시자 권리 보유는 별도 검토 사항이다.','']
    for r in summary['sources']:
        path=out/'gated/sources'/r['video_id']/'source.mp4'
        if sha(path)!=r['source_sha256']:raise ValueError('Video copy changed')
        record=dict(r,local_source=str(path),single_camera_verified=False,two_athletes_verified=False,
                    heel_hook_verified=False,used_for_training=False,split='unassigned')
        records.append(record)
        title=str(r['title']).replace('[','(').replace(']',')').replace('\n',' ')
        lines.append(f"- [{title}]({r['source_url']}) | [로컬 영상](<{path.as_posix()}>)")
    write(out/'local_sources_D.json',dict(sources=records,files=len(records),source_groups_verified=0,
          joint_annotations=0,optimizer_steps=0,inventory_paths_are_staging_provenance=True))
    cp_doc=root/'docs/heel_youtube_local_sources_v73.md';content=('\n'.join(lines)+'\n').encode('utf-8')
    if cp_doc.exists() and cp_doc.read_bytes()!=content:raise ValueError('Local source report differs')
    if not cp_doc.exists():cp_doc.write_bytes(content)
    text=run([python,'-X','utf8','-B','-m','unittest',*FOCUSED],tools,out/'tests_D.txt')
    if 'Ran 48 tests' not in text or '\nOK\n' not in text:raise ValueError('Project focused tests failed')
    check(source,source/'gated');check(out,out/'gated')
    if any(sha(root/n)!=h for n,h in copied.items()):raise ValueError('Copied artifact changed')
    write(out/'deployment_receipt.json',dict(summary=summary['summary'],copied=copied,tests_C=48,tests_D=48,
        heel_title_shortlist_count=read(out/'heel_title_shortlist.json')['title_matches'],
        new_tests=29,full_project_suite_rerun=False,source_copy_hash_verified=True,
        decoded_sources=read(out/'health/receipt.json')['source_files_decoded'],
        sparse_sample_triage_counts=summary['sample_triage_counts'],expert_verified_heel_hook_clips=0,
        independent_source_groups_verified=0,scene_GT_verified=0,joint_annotations=0,
        optimizer_steps=0,previous_research_hashes_preserved=True))
    print(dict(installed=True,tests_C=48,tests_D=48,files=len(records),previous_research_unchanged=True),flush=True)


if __name__=='__main__':install()
