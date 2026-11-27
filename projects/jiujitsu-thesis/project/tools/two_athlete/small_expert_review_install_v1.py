"""Scoped installation; protect existing annotations/weights and preserve resume history."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from small_expert_review_app.server import Store
from small_expert_review_v1 import canonical

PROTECTED={
 'data/derived/two_athlete/models/MaskPose-s-1.1.0.pth':'2ace4a217ca9182d88278c5e5dbd4e66688cac0c6a28030c0e2c9fd1ba804100',
 'data/annotations/landmark_review_v1/reviewer_1/head.json':'d83aa4cbf8c27eeb26bb7f28309a807294c6ea0a7407fa385b76c0a2e958a863',
 'data/annotations/landmark_review_v1/reviewer_2/head.json':'44fa758fbf404d2859585b8a7eca3e0476831d6fba94f480e5a0c1c2d0b4b9cb',
 'data/annotations/identity_feedback_v1/head.json':'87da71ec527c500819a69584e5fd755a5bf5cba58c299dbda74f2eb9fc3400d5'}
RESUME_SHA='686f5c3277111961f116d022513d845cec08b370f0c32f8d8ef9ae0c56209eec'
FILES=['small_expert_review_v1.py','small_expert_review_prepare_v1.py','small_expert_review_evaluate_v1.py',
 'small_expert_review_launch_v1.py','small_expert_review_install_v1.py','test_small_expert_review_v1.py']
ASSETS=['server.py','index.html','app.js','style.css','lucide.js']


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def copy_checked(src,dst):
    if dst.exists() and sha(src)!=sha(dst):raise ValueError(f'Refusing to overwrite different file: {dst}')
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():shutil.copyfile(src,dst)
    if sha(src)!=sha(dst):raise ValueError('Copy hash mismatch')


def install(stage,project):
    stage,project=Path(stage).resolve(),Path(project).resolve()
    for p,h in PROTECTED.items():
        if sha(project/p)!=h:raise ValueError(f'Protected baseline changed: {p}')
    if sha(project/'RESUME.md')!=RESUME_SHA:raise ValueError('Resume changed; reconcile before installation')
    tools=project/'tools/two_athlete';audit=project/'data/derived/two_athlete/small_expert_review_audit_v1'
    if audit.exists():raise ValueError('Audit already exists; do not overwrite')
    audit.mkdir(parents=True)
    copied={}
    for name in FILES:
        copy_checked(stage/name,tools/name);copied[str((tools/name).relative_to(project))]=sha(tools/name)
    for name in ASSETS:
        src=stage/'small_expert_review_app'/name;dst=tools/'small_expert_review_app'/name
        copy_checked(src,dst);copied[str(dst.relative_to(project))]=sha(dst)
    packet=project/'data/derived/two_athlete/small_expert_review_packet_v1'
    for src in sorted((stage/'output/small_expert_review_packet_v1').rglob('*')):
        if src.is_file():
            dst=packet/src.relative_to(stage/'output/small_expert_review_packet_v1');copy_checked(src,dst);copied[str(dst.relative_to(project))]=sha(dst)
    copy_checked(stage/'small_expert_review_v1.md',project/'docs/small_expert_review_v1.md')
    for name in ('browser_qa.json','desktop_raw.png','mobile_raw.png'):
        copy_checked(stage/'output/small_expert_review_qa_v1'/name,audit/name)
    modules=['test_small_expert_review_v1','test_cross_model_temporal_v1','test_upper_duplicate_v1']
    for label,cwd in [('C',stage),('D',tools)]:
        proc=subprocess.run([str(project/'.venv-maskpose/Scripts/python.exe'),'-m','unittest',*modules,'-v'],cwd=cwd,capture_output=True,text=True)
        (audit/f'tests_{label}.txt').write_text(proc.stdout+proc.stderr,encoding='utf-8')
        if proc.returncode!=0 or 'Ran 65 tests' not in proc.stderr or '\nOK\n' not in proc.stderr:raise ValueError(f'{label} tests failed')
    store=Store(packet,project/'data/annotations/small_expert_review_v1')
    heads={s:store.load(s) for s in ('1','2')}
    if any(h['review']['submitted'] or h['validation']['reviewed'] for h in heads.values()):raise ValueError('Unexpected actual labels at initial install')
    evaluation=store.evaluation();evaluation.update(packet_id=store.packet['packet_id'],review_revisions={s:h['revision'] for s,h in heads.items()})
    (audit/'current_evaluation.json').write_bytes(canonical(evaluation))
    if evaluation['metrics'] is not None:raise ValueError('Metrics must be null before expert reviews')
    old=(project/'RESUME.md').read_bytes();entry=(stage/'small_expert_review_resume_entry_v1.md').read_bytes()
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not old.startswith(marker):raise ValueError('Resume header mismatch')
    rest=old[len(marker):].lstrip(b'\r\n');new=marker+b'\n\n'+entry+b'\n'+rest
    if not new.endswith(rest):raise ValueError('History was not preserved')
    (project/'RESUME.md').write_bytes(new)
    for p,h in PROTECTED.items():
        if sha(project/p)!=h:raise ValueError('Protected file modified')
    receipt=dict(status='installed_and_verified',tests_C=65,tests_D=65,skips=0,new_tests=35,
        copied=copied,protected_unchanged=PROTECTED,packet_id=store.packet['packet_id'],
        actual_reviewers={s:h['validation'] for s,h in heads.items()},metrics=None,clinical_warning=None,
        training_steps=0,new_model_calls=0,resume_previous_sha256=RESUME_SHA,resume_history_preserved=True,
        resume_sha256=sha(project/'RESUME.md'),qa_labels_not_copied=True)
    (audit/'install_receipt.json').write_bytes(canonical(receipt));print(json.dumps({k:v for k,v in receipt.items() if k not in ('copied','protected_unchanged')}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,default=Path(__file__).parent);p.add_argument('--project',type=Path,default=Path('D:/Assign/JIUJITSU'))
    a=p.parse_args();install(a.stage,a.project)
