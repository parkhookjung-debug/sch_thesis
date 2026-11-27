"""Scoped, hash-checked deployment; never copy synthetic reviews into production."""
import argparse
from pathlib import Path
import subprocess
from small_expert_review_install_v1 import PROTECTED,copy_checked,sha
from small_expert_review_app.server import read
from heel_setup_video_v1 import canonical
from heel_setup_interval_server_v1 import Store


def install(stage,project):
    stage,project=stage.resolve(),project.resolve();tools=project/'tools/two_athlete'
    audit=project/'data/derived/two_athlete/heel_setup_video_audit_v1';receiptpath=audit/'install_receipt.json'
    if receiptpath.exists():raise ValueError('Already installed; do not repeat')
    protected=dict(PROTECTED)
    for slot in ('1','2'):
        p=f'data/annotations/small_expert_review_v1/reviewer_{slot}/head.json';protected[p]=sha(project/p)
    for p,h in protected.items():
        if sha(project/p)!=h:raise ValueError('Protected baseline changed')
    for p in ('small_expert_review_v1.py','small_expert_review_app/server.py'):
        if sha(stage/p)!=sha(tools/p):raise ValueError('Existing dependency differs between C and D')
    resume=project/'RESUME.md';resumehash=sha(resume);old=resume.read_bytes();audit.mkdir(parents=True,exist_ok=True);copied={}
    names=('heel_setup_video_v1.py','heel_setup_prepare_v1.py','heel_setup_geometry_probe_v1.py',
        'heel_setup_interval_server_v1.py','heel_setup_interval_launch_v1.py','test_heel_setup_video_v1.py',
        'heel_setup_browser_qa_v1.cjs','heel_setup_install_v1.py')
    for name in names:
        copy_checked(stage/name,tools/name);copied[str((tools/name).relative_to(project))]=sha(tools/name)
    for p in sorted((stage/'heel_setup_interval_app').rglob('*')):
        if p.is_file():
            dst=tools/'heel_setup_interval_app'/p.relative_to(stage/'heel_setup_interval_app');copy_checked(p,dst);copied[str(dst.relative_to(project))]=sha(dst)
    for folder in ('heel_setup_continuous_packet_v1','heel_setup_geometry_v1'):
        src=stage/'output'/folder;dst=project/'data/derived/two_athlete'/folder
        for p in sorted(src.rglob('*')):
            if p.is_file():
                target=dst/p.relative_to(src);copy_checked(p,target);copied[str(target.relative_to(project))]=sha(target)
    doc=project/'docs/heel_setup_video_v1.md';copy_checked(stage/'heel_setup_video_v1.md',doc);copied[str(doc.relative_to(project))]=sha(doc)
    for name in ('receipt.json','desktop.png','mobile.png'):
        copy_checked(stage/'output/heel_setup_browser_qa_v2'/name,audit/'browser_qa'/name)
    modules=['test_heel_setup_video_v1','test_small_expert_review_result_v1','test_small_expert_review_v1','test_cross_model_temporal_v1','test_upper_duplicate_v1']
    python=project/'.venv-maskpose/Scripts/python.exe'
    for label,cwd in (('C',stage),('D',tools)):
        p=subprocess.run([str(python),'-m','unittest',*modules,'-v'],cwd=cwd,capture_output=True,text=True)
        (audit/f'tests_{label}.txt').write_text(p.stdout+p.stderr,encoding='utf-8')
        if p.returncode or 'Ran 117 tests' not in p.stderr or '\nOK\n' not in p.stderr:raise ValueError('Tests failed: '+label)
    p=subprocess.run([str(python),str(tools/'heel_setup_geometry_probe_v1.py'),'--stage','analyze',
        '--packet',str(project/'data/derived/two_athlete/heel_setup_continuous_packet_v1'),
        '--output',str(project/'data/derived/two_athlete/heel_setup_geometry_v1')],cwd=tools,capture_output=True,text=True)
    (audit/'fresh_D_analysis.txt').write_text(p.stdout+p.stderr,encoding='utf-8')
    if p.returncode:raise ValueError('Frozen geometry replay failed')
    store=Store(project/'data/derived/two_athlete/heel_setup_continuous_packet_v1',project/'data/annotations/heel_setup_intervals_v1')
    heads={s:store.load(s) for s in ('1','2')}
    if any(h['review']['submitted'] or h['review']['intervals'] for h in heads.values()):raise ValueError('Unexpected actual interval labels at initial deployment')
    for path,h in copied.items():
        if sha(project/path)!=h:raise ValueError('Deployed content changed')
    for path,h in protected.items():
        if sha(project/path)!=h:raise ValueError('Protected content changed during install')
    if sha(resume)!=resumehash:raise ValueError('Concurrent resume edit')
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not old.startswith(marker):raise ValueError('Unknown resume format')
    history=old[len(marker):].lstrip(b'\r\n')
    new=marker+b'\n\n'+(stage/'heel_setup_resume_v1.md').read_bytes()+b'\n'+history
    if not new.endswith(history):raise ValueError('History not preserved')
    resume.write_bytes(new)
    receipt=dict(status='installed_and_verified',tests_C=117,tests_D=117,new_tests=41,skips=0,
        browser_qa_synthetic_not_copied_to_production=True,code_and_packet_hashes=copied,protected_unchanged=protected,
        packet_id=store.packet['packet_id'],initial_interval_count=0,metrics=None,injury_probability=None,
        clinical_warning=None,training_steps=0,new_model_calls=56,fresh_D_cached_analysis_exact=True,
        resume_previous_sha256=resumehash,resume_history_preserved=True,resume_sha256=sha(resume))
    receiptpath.write_bytes(canonical(receipt));print(receipt['status'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,default=Path(__file__).parent)
    p.add_argument('--project',type=Path,default=Path('D:/Assign/JIUJITSU'));a=p.parse_args();install(a.stage,a.project)
