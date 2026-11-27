"""Copy scoped artifacts to the requested project, verify, and preserve resume history."""
from pathlib import Path

from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

TESTS=('test_lower_owner_reference_v15','test_lower_owner_server_v15','test_small_expert_review_v1',
       'test_small_expert_review_result_v1','test_lower_owner_evaluate_v16','test_lower_owner_partial_v17',
       'test_lower_owner_reassociate_v18','test_lower_owner_temporal_v19','test_lower_owner_temporal_raw_v19',
       'test_lower_owner_supervised_v20','test_lower_owner_supervised_score_v20','test_lower_candidate_v21')
FILES=('lower_candidate_intake_v21.py','lower_candidate_prepare_v21.py','lower_candidate_review_v21.py',
       'lower_candidate_launch_v21.py','lower_candidate_export_v21.py','lower_candidate_deploy_v21.py',
       'test_lower_candidate_v21.py','lower_candidate_review_qa_v21.cjs')


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/lower_candidate_v21';output=root/'data/derived/two_athlete/lower_candidate_v21'
    if (output/'deployment_receipt.json').exists():raise ValueError('Already completed')
    protected=dict(read(root/'data/derived/two_athlete/lower_owner_supervised_v20/plan.json')['protected'])
    for p in (root/'data/annotations/lower_owner_v15').glob('reviewer_*/head.json'):
        protected[str(p)]=sha(p)
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Existing protected input changed')
    copied={}
    def copy(p,dest):
        copy_checked(p,dest);copied[str(dest.relative_to(root))]=sha(dest)
    for n in FILES:copy(stage/n,tools/n)
    for p in (stage/'lower_candidate_review_app_v21').glob('*'):
        if p.is_file():copy(p,tools/'lower_candidate_review_app_v21'/p.name)
    for p in sorted(source.rglob('*')):
        if p.is_file():
            if p.suffix in ('.lock','.part','.tmp'):raise ValueError('Unfinished intake')
            copy(p,output/p.relative_to(source))
    for name in ('lower_candidate_qa_v21','lower_candidate_qa_v21_run2'):
        for p in sorted((stage/'output'/name).rglob('*')):
            if p.is_file() and p.name not in ('access.json','server_state.json'):
                copy(p,output/'qa'/name/p.relative_to(stage/'output'/name))
    copy(stage/'lower_candidate_v21.md',root/'docs/lower_candidate_v21.md')
    for label,cwd in (('C',stage),('D',tools)):
        text=run([root/'.venv-maskpose/Scripts/python.exe','-B','-m','unittest',*TESTS],cwd,output/f'tests_{label}.txt')
        if 'Ran 225 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
            raise ValueError('Regression failure')
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copy changed')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Protected input changed')
    prior=(root/'RESUME.md').read_bytes()
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not prior.startswith(marker):raise ValueError('Resume format')
    entry=('## 2026-10-06: 새 2인 영상 간편 후보 검토 v21\n\n'
        '새 원본 S46WqRwc9v4 한 편의 추론 전 고정 6시점,75미검토 후보 준비. RTMO6회/RTMW10person crops; '
        'source 신규지만 Bernardo/Lachlan 기존개발 선수겹침/not독립최종시험. 세다인원후보 원본화면 확인후 제외, '
        'aHQozQc-feU 메타만예약/two-only·권한·선수독립 미확인. 공개권한CC미확인/optimizer_approvedFalse.\n\n'
        'lower_candidate_review_app_v21 별도저장소: 종류선택 후 A/B 한번선택, 소유권불명·명시nonjoint·보류, '
        'drag수정/+누락점, 전후8초맥락, autosave/localdraft/append-only/conflict, 남은항목체크리스트, '
        'reviewer1단독완료가능. 사람human_model_assisted/not원본blindGT, QA별도/미검토·보류음성X/옮긴원좌표음성X. '
        'owner A/B source-scoped/modelslotX; 향후상체anchor대응추가필요/좌우다리ID각도그립탭부상정답X.\n\n'
        'C/D225unit각 통과/새20. QA25check/errors0/mobile overflow0/실제canvas nonblank, '
        '실제사람새답지0/학습0/정확도개선null. 첫QA stale저장표시실패기록보존→run2재시험. '
        '권한읽기·원자교체실패수정 없이 권한재실행, 최초public403 뒤 일반재시도성공/cookies우회X. '
        'v15humanhead/v20원model·protected 불변. docs/lower_candidate_v21.md 및derived/v21/provenance/packet/qa.\n\n'
        '다음은사용자후보검토후 명시무릎·발목·nonjoint 분류학습을 개발대조로준비. '
        '답지미완료자동제안정답승격X/독립테스트와겸용X/최고성능·임상경고주장X. 사용자다음승인후.\n\n').encode('utf-8')
    (root/'RESUME.md').write_bytes(marker+b'\n\n'+entry+prior[len(marker):].lstrip(b'\r\n'))
    write(output/'deployment_receipt.json',dict(installed=True,tests_C=225,tests_D=225,qa_checks=25,
        copied=copied,protected_unchanged=protected,previous_resume_sha256=__import__('hashlib').sha256(prior).hexdigest(),
        old_resume_history_preserved=True,new_human_labels=0,training_steps=0,independent_accuracy=None,
        original_inference_only=True,model_promoted=False,new_sources_accepted=1,new_source_samples=6,unreviewed_proposals=75))
    print(dict(installed=True,tests_C=225,tests_D=225,qa_checks=25,human_labels=0))


if __name__=='__main__':install()
