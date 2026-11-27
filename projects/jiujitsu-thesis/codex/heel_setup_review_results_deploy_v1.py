"""Deploy a frozen human review result and replay it without editing answers."""
from pathlib import Path
import subprocess
from small_expert_review_install_v1 import PROTECTED,copy_checked,sha
from heel_setup_review_result_v1 import read,summarize,markdown,canonical


if __name__=='__main__':
    stage=Path(__file__).parent;project=Path('D:/Assign/JIUJITSU');tools=project/'tools/two_athlete'
    source=stage/'output/heel_setup_tonon_review_results_v1';target=project/'data/derived/two_athlete/heel_setup_tonon_review_results_v1'
    if (target/'deployment_receipt.json').exists():raise ValueError('Already deployed; preserve frozen result')
    receipt=read(source/'receipt.json');protected=dict(PROTECTED)
    for folder in ('small_expert_review_v1','heel_setup_intervals_v1','heel_setup_tonon_match_intervals_v1'):
        for s in ('1','2'):
            name=f'data/annotations/{folder}/reviewer_{s}/head.json';protected[name]=sha(project/name)
            if folder=='heel_setup_tonon_match_intervals_v1' and protected[name]!=receipt['reviewer_heads_sha256'][s]:raise ValueError('Submitted reviews changed; freeze a new result')
    for p,h in PROTECTED.items():
        if sha(project/p)!=h:raise ValueError('Protected baseline changed')
    if sha(tools/'heel_setup_video_v1.py')!=receipt['reference_core_sha256']:raise ValueError('Core changed')
    if sha(project/'data/derived/two_athlete/heel_setup_tonon_match_packet_v3/packet.json')!=receipt['packet_sha256']:raise ValueError('Packet changed')
    resume=project/'RESUME.md';old=resume.read_bytes();resumehash=sha(resume);copied={}
    for name in ('heel_setup_review_result_v1.py','test_heel_setup_review_result_v1.py','heel_setup_review_results_deploy_v1.py'):
        copy_checked(stage/name,tools/name);copied[name]=sha(tools/name)
    for p in sorted(source.rglob('*')):
        if p.is_file():copy_checked(p,target/p.relative_to(source))
    modules=['test_heel_setup_review_result_v1','test_heel_setup_launch_v1','test_heel_setup_video_v1','test_small_expert_review_result_v1','test_small_expert_review_v1','test_cross_model_temporal_v1','test_upper_duplicate_v1']
    for label,cwd in (('C',stage),('D',tools)):
        p=subprocess.run([str(project/'.venv-maskpose/Scripts/python.exe'),'-m','unittest',*modules,'-v'],cwd=cwd,capture_output=True,text=True)
        (target/f'tests_{label}.txt').write_text(p.stdout+p.stderr,encoding='utf-8')
        if p.returncode or 'Ran 137 tests' not in p.stderr or '\nOK\n' not in p.stderr:raise ValueError('Tests failed '+label)
    code="from pathlib import Path;from heel_setup_review_result_v1 import read,summarize,markdown,sha,canonical;r=Path('D:/Assign/JIUJITSU');out=r/'data/derived/two_athlete/heel_setup_tonon_review_results_v1';p=read(r/'data/derived/two_athlete/heel_setup_tonon_match_packet_v3/packet.json');a=r/'data/annotations/heel_setup_tonon_match_intervals_v1';heads={};\nfor s in ('1','2'):\n rev=read(a/f'reviewer_{s}/head.json')['revision'];path=a/f'reviewer_{s}/revisions/{rev}.json';assert sha(path)==rev;heads[s]=dict(revision=rev,review=read(path)['review'])\nx=summarize(p,heads);assert canonical(x)==canonical(read(out/'summary.json'));assert markdown(x)==(out/'report.md').read_text(encoding='utf-8');print('fresh_D_summary_and_report_exact')"
    p=subprocess.run([str(project/'.venv-maskpose/Scripts/python.exe'),'-c',code],cwd=tools,capture_output=True,text=True)
    (target/'fresh_D_check.txt').write_text(p.stdout+p.stderr,encoding='utf-8')
    if p.returncode:raise ValueError('Replay failed')
    for name,h in protected.items():
        if sha(project/name)!=h:raise ValueError('Prior or submitted answers changed')
    if sha(resume)!=resumehash:raise ValueError('Concurrent resume update')
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not old.startswith(marker):raise ValueError('Unknown resume header')
    entry='''## 2026-10-05: 실제 경기 구간 검토자 둘 제출, 잠정 합의 결과 동결

사용자 둘다 끝 이후 실제 head 확인: slot1 f3ba23156f7f5568d9051ed279b9356acdaff4b0008f4b85c7c23e3a1dacf192, slot2 86145c238ea11ace3446a4d921e201a598bc28826e9c59675d208426d58cc55d. 둘다 submitted/전문가/두선수단일카메라확인/AI미노출no, 서로다른이름 선언. 실제 전문가 독립성은 검증되지 않음. UI 답지수정/자동대체 없음.

둘다0–8초 판단불가,8–10.12초 heel_hook_setup_visible B토넌→A아오키 왼쪽,leg+heel evidence 선언. 라벨/역할시간일치100%는 모델정확도not. 판단가능2.12초20.95%, 확인된 비힐훅0초,불일치0. source466–468.12. 앞판단불가→8초는 실제 onset 확인불가,clip끝잘림→offset/tap 확인불가. 조기경고지연/부상예측 산출불가. 확정GT/heldouttest로승격금지. 기존 설명영상28/56 기하진단을 경기정확도로사용하지 않음.

`heel_setup_tonon_review_results_v1/{summary,report,receipt,private_review_snapshots,tests_C,tests_D,fresh_D_check,deployment_receipt}` 보존. private snapshots 전문가이름 포함 로컬only. 새result/tests14/deploy 구현, C/D137skip0, freshDsummary+report동일, oldweights+모든기존head+현재humanhead불변. 새NN/학습0. 다음승인후 판단가능 비힐훅 구간과 추가선수/경기그룹 확보, 비교계획고정→실제모델비교. 2.12초양성만으로 성능·논문우월성 결론 금지. 서버8791 유지/재검토강요없음. 아래 과거기록보존.

'''
    history=old[len(marker):].lstrip(b'\r\n');resume.write_bytes(marker+b'\n\n'+entry.encode('utf-8')+history)
    (target/'deployment_receipt.json').write_bytes(canonical(dict(status='submitted_interval_reviews_verified',tests_C=137,tests_D=137,
        new_tests=14,skips=0,deployed_code=copied,protected_unchanged=protected,
        review_revisions=receipt['review_revisions'],fresh_D_summary_and_report_exact=True,
        resume_previous_sha256=resumehash,resume_history_preserved=True,new_model_calls=0,training_steps=0,model_accuracy=None,clinical_warning=None)))
    print('submitted_interval_reviews_verified')
