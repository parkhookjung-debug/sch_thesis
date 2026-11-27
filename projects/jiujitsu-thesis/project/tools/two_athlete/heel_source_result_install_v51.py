"""Deploy submitted reference snapshot and exact zero-update diagnostics."""
from pathlib import Path
from heel_contrast_result_install_v42 import TESTS as BASE_TESTS
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/heel_source_result_v51_final';out=root/'data/derived/two_athlete/heel_source_result_v51'
    snapshots=[p for p in source.iterdir() if p.is_dir() and (p/'receipt.json').exists()]
    if len(snapshots)!=1:raise ValueError('Exactly one submitted snapshot required')
    snapshot=snapshots[0];record=read(snapshot/'receipt.json')
    def verify():
        if any(sha(Path(p))!=h for p,h in record['protected'].items()):raise ValueError('Review/model/source changed')
    verify()
    tests=(*BASE_TESTS,'test_heel_contrast_ablation_v43','test_heel_context_v44',
        'test_heel_video_v45','test_heel_video_reliability_v45','test_heel_domain_tail_v46',
        'test_heel_guarded_residual_v47','test_heel_residual_bias_control_v47','test_heel_selective_v48',
        'test_heel_source_search_v49','test_heel_source_catalog_v49','test_heel_source_packet_v50',
        'test_heel_source_result_v51')
    python=root/'.venv-maskpose/Scripts/python.exe'
    log=run([python,'-X','utf8','-B','-m','unittest',*tests],stage,source/'tests_C.txt')
    if 'Ran 632 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:raise ValueError('Stage tests failed')
    copied={}
    def cp(p,d):
        copy_checked(p,d);copied[str(d.relative_to(root))]=sha(d)
    for n in ('heel_source_result_v51.py','test_heel_source_result_v51.py','heel_source_result_install_v51.py'):
        cp(stage/n,tools/n)
    for p in snapshot.rglob('*'):
        if p.is_file():cp(p,out/snapshot.name/p.relative_to(snapshot))
    cp(source/'tests_C.txt',out/'verification'/('tests_C_'+sha(source/'tests_C.txt')+'.txt'))
    cp(snapshot/'report.md',root/'docs/heel_source_result_v51.md')
    run([python,'-X','utf8','-B',tools/'heel_source_result_v51.py','--root',root,'--output',out],tools,out/'replay_D.txt')
    log=run([python,'-X','utf8','-B','-m','unittest',*tests],tools,out/'tests_D.txt')
    if 'Ran 632 tests' not in log or '\nOK\n' not in log or 'skipped=' in log:raise ValueError('Project tests failed')
    verify()
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copy/replay differs')
    write(out/'deployment_receipt.json',dict(revision=record['revision'],copied=copied,tests_C=632,tests_D=632,
        annotation_writes=0,optimizer_steps=0,encoder_updates=0,exact_pre_review_replay=True,
        reviewer_name_exported=False,independent_test=False,domain_is_provisional=True,
        verified_source_groups=0,production_model_modified=False))
    print(dict(installed=True,revision=record['revision'],tests_C=632,tests_D=632,
        annotation_writes=0,optimizer_steps=0,reviewer_name_exported=False),flush=True)


if __name__=='__main__':install()
