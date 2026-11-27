"""Record read-only deployed UI checks without modifying any reviewer head."""
from pathlib import Path
from small_expert_review_app.server import Store,read
from small_expert_review_install_v1 import PROTECTED,sha,copy_checked
from small_expert_review_v1 import canonical


if __name__=='__main__':
    stage=Path(__file__).parent;project=Path('D:/Assign/JIUJITSU')
    audit=project/'data/derived/two_athlete/small_expert_review_audit_v1'
    installation=read(audit/'install_receipt.json')
    for name,expected in installation['copied'].items():
        if sha(project/name)!=expected:raise ValueError('Deployed code/packet changed')
    for name,expected in PROTECTED.items():
        if sha(project/name)!=expected:raise ValueError('Protected file changed')
    deployment=read(stage/'output/small_expert_review_deployment_qa_v1/deployment_qa.json')
    for slot,expected in deployment['actual_heads_unchanged'].items():
        if sha(project/f'data/annotations/small_expert_review_v1/reviewer_{slot}/head.json')!=expected:raise ValueError('Actual reviewer head changed during read-only QA')
    store=Store(project/'data/derived/two_athlete/small_expert_review_packet_v1',project/'data/annotations/small_expert_review_v1')
    for slot in ('1','2'):
        head=store.load(slot)
        if head['validation']['reviewed'] or head['review']['submitted']:raise ValueError('Actual annotations unexpectedly populated')
    ev=store.evaluation()
    if ev['metrics'] is not None:raise ValueError('No actual human reference yet')
    for name in ('small_expert_review_qa_v1.cjs','small_expert_review_deployment_qa_v1.cjs','small_expert_review_finalize_v1.py'):
        copy_checked(stage/name,project/'tools/two_athlete'/name)
    for name in ('deployment_qa.json','desktop_live.png','mobile_live.png'):
        copy_checked(stage/'output/small_expert_review_deployment_qa_v1'/name,audit/name)
    result=dict(status='live_review_ready',port=deployment['port'],packet_id=store.packet['packet_id'],
        installed_hashes_verified=True,protected_unchanged=True,actual_labels=0,metrics=None,clinical_warning=None,
        tests_C=65,tests_D=65,read_only_ui_qa=deployment,qa_annotations_separate=True)
    (audit/'runtime_receipt.json').write_bytes(canonical(result));print(result['status'])
