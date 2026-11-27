"""Deploy and replay the frozen submitted-review result without rewriting annotations."""
from pathlib import Path
import subprocess
from small_expert_review_install_v1 import PROTECTED,sha,copy_checked
from small_expert_review_app.server import Store,read
from small_expert_review_result_v1 import summarize,markdown
from small_expert_review_v1 import canonical


if __name__=='__main__':
    stage=Path(__file__).parent;project=Path('D:/Assign/JIUJITSU');tools=project/'tools/two_athlete'
    source=stage/'output/small_expert_review_results_v1';result=read(source/'comparison.json')
    target=project/'data/derived/two_athlete/small_expert_review_results_v1'
    if target.exists():
        if (target/'deployment_receipt.json').exists():raise ValueError('Verified frozen result directory already exists')
        for p in sorted(source.rglob('*')):
            if p.is_file() and (target/p.relative_to(source)).exists() and sha(p)!=sha(target/p.relative_to(source)):
                raise ValueError('Partial deployment differs from the frozen source')
    protected={**PROTECTED,**{f'data/annotations/small_expert_review_v1/reviewer_{s}/head.json':
        sha(project/f'data/annotations/small_expert_review_v1/reviewer_{s}/head.json') for s in ('1','2')}}
    for p,h in PROTECTED.items():
        if sha(project/p)!=h:raise ValueError('Protected baseline changed')
    store=Store(project/'data/derived/two_athlete/small_expert_review_packet_v1',project/'data/annotations/small_expert_review_v1')
    heads={s:store.load(s) for s in ('1','2')}
    if {s:h['revision'] for s,h in heads.items()}!=result['review_revisions']:raise ValueError('Review heads changed before deployment')
    resume=project/'RESUME.md';resume_hash=sha(resume);old=resume.read_bytes()
    deployed={}
    for name in ('small_expert_review_result_v1.py','test_small_expert_review_result_v1.py','small_expert_review_results_deploy_v1.py'):
        copy_checked(stage/name,tools/name);deployed[str((tools/name).relative_to(project))]=sha(tools/name)
    for p in sorted(source.rglob('*')):
        if p.is_file():copy_checked(p,target/p.relative_to(source))
    modules=['test_small_expert_review_result_v1','test_small_expert_review_v1','test_cross_model_temporal_v1','test_upper_duplicate_v1']
    for label,cwd in (('C',stage),('D',tools)):
        proc=subprocess.run([str(project/'.venv-maskpose/Scripts/python.exe'),'-m','unittest',*modules,'-v'],cwd=cwd,capture_output=True,text=True)
        (target/f'tests_{label}.txt').write_text(proc.stdout+proc.stderr,encoding='utf-8')
        if proc.returncode or 'Ran 76 tests' not in proc.stderr or '\nOK\n' not in proc.stderr:raise ValueError(f'{label} tests failed')
    code="from pathlib import Path;from small_expert_review_app.server import Store,read;from small_expert_review_result_v1 import summarize,markdown;from small_expert_review_v1 import canonical;s=Store(Path('D:/Assign/JIUJITSU/data/derived/two_athlete/small_expert_review_packet_v1'),Path('D:/Assign/JIUJITSU/data/annotations/small_expert_review_v1'));h={k:s.load(k) for k in ('1','2')};r=summarize(s.packet,h,s.predictions);saved=read(Path('D:/Assign/JIUJITSU/data/derived/two_athlete/small_expert_review_results_v1/comparison.json'));r.pop('created_at');saved.pop('created_at');assert canonical(r)==canonical(saved);assert markdown(r)==Path('D:/Assign/JIUJITSU/data/derived/two_athlete/small_expert_review_results_v1/report.md').read_text(encoding='utf-8');print('fresh_D_result_and_report_exact')"
    proc=subprocess.run([str(project/'.venv-maskpose/Scripts/python.exe'),'-c',code],cwd=tools,capture_output=True,text=True)
    if proc.returncode:raise ValueError(proc.stderr)
    for p,h in protected.items():
        if sha(project/p)!=h:raise ValueError('Annotation or protected weight changed')
    if sha(resume)!=resume_hash:raise ValueError('Resume changed concurrently')
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not old.startswith(marker):raise ValueError('Unknown resume header')
    history=old[len(marker):].lstrip(b'\r\n')
    resume.write_bytes(marker+b'\n\n'+(stage/'small_expert_review_results_resume_v1.md').read_bytes()+b'\n'+history)
    receipt=dict(status='submitted_review_results_verified',tests_C=76,tests_D=76,skips=0,new_tests=11,
        review_revisions=result['review_revisions'],protected_unchanged=protected,deployed_code=deployed,
        fresh_D_result_and_report_exact=True,resume_previous_sha256=resume_hash,resume_history_preserved=True,
        training_steps=0,new_model_calls=0,clinical_warning=None)
    (target/'deployment_receipt.json').write_bytes(canonical(receipt));print(receipt['status'])
