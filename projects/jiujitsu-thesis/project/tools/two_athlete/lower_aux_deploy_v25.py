"""Scoped installation and cache-only replay; no old labels/model modification."""
import hashlib
from pathlib import Path

from heel_setup_geometry_probe_v1 import read, sha, write
from lower_candidate_deploy_v21 import TESTS
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

FILES=('lower_aux_data_v25.py','lower_aux_screen_v25.py','lower_aux_infer_v25.py',
       'lower_aux_score_v25.py','lower_aux_report_v25.py','lower_aux_deploy_v25.py','test_lower_aux_v25.py')
DEPENDENCIES=('heel_setup_geometry_probe_v1.py','public_bjj_prepare.py','recovery_probe.py',
              'lower_owner_evaluate_v16.py','lower_candidate_review_report_v23.py','upper_duplicate_v1.py',
              'environment_pose_probe.py','rtmo_probe.py','wholebody_rotation_probe.py')


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/lower_aux_diagnostic_v25';output=root/'data/derived/two_athlete/lower_aux_diagnostic_v25'
    if (output/'deployment_receipt.json').exists():raise ValueError('Already installed')
    # Protect the actual review store and latest completed audit, not only a copied snapshot.
    protected={}
    for directory in (root/'data/annotations/lower_candidate_correction_v22',
                      root/'data/derived/two_athlete/lower_candidate_review_result_v24'):
        for p in directory.rglob('*'):
            if p.is_file():protected[str(p)]=sha(p)
    for name in ('rtmo_l_body7_640','rtmw_dw_x_l_384x288'):
        p=root/'data/derived/two_athlete/models'/name/'end2end.onnx';protected[str(p)]=sha(p)
    for n in DEPENDENCIES:
        if sha(stage/n) != sha(tools/n):raise ValueError('Existing helper differs; do not overwrite: '+n)
    copied={}
    def cp(p,target):
        copy_checked(p,target);copied[str(target.relative_to(root))]=sha(target)
    for n in FILES:cp(stage/n,tools/n)
    for p in sorted(source.rglob('*')):
        if p.is_file():
            if p.suffix in ('.tmp','.part','.lock'):raise ValueError('Unfinished artifact')
            cp(p,output/p.relative_to(source))
    cp(source/'report_readable/report.md',root/'docs/lower_aux_diagnostic_v25.md')
    tests=(*TESTS,'test_lower_candidate_correction_v22','test_lower_candidate_review_audit_v23',
           'test_lower_candidate_review_revision_v24','test_lower_aux_v25')
    for label,cwd in (('C',stage),('D',tools)):
        result=run([root/'.venv-maskpose/Scripts/python.exe','-B','-m','unittest',*tests],cwd,output/f'tests_{label}.txt')
        if 'Ran 286 tests' not in result or '\nOK\n' not in result or 'skipped=' in result:
            raise ValueError('Regression failed')
    for label,script,python in (
        ('data','lower_aux_data_v25.py','.venv-maskpose'),
        ('inference','lower_aux_infer_v25.py','.venv-topdown'),
        ('scoring','lower_aux_score_v25.py','.venv-maskpose'),
        ('report','lower_aux_report_v25.py','.venv-maskpose')):
        result=run([root/python/'Scripts/python.exe','-B',tools/script,'--output',output],tools,output/f'replay_{label}_D.txt')
        if label=='inference' and "'new_rtmo_calls': 0, 'new_rtmw_person_crops': 0" not in result:
            raise ValueError('Unexpected repeated inference during replay')
    if any(sha(root/n)!=h for n,h in copied.items()):raise ValueError('Replay/copy bytes differ')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Prior model or human review changed')
    summary=read(output/'analysis.json')['summary']
    if summary['evaluated_images']!=6 or summary['actual_model_calls']!=dict(rtmo=6,rtmw_person_crops=10):
        raise ValueError('Phase receipt mismatch')
    prior=(root/'RESUME.md').read_bytes();marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not prior.startswith(marker):raise ValueError('Resume format')
    entry=('## 2026-10-06: 사람 주석 보조 진단 v25 (새 답지 요구 없음)\n\n'
        '사용자 다음 승인. COCO 공식 human 관절 주석/instances val2017 두 파일을 '
        '공식 HTTP ZIP exact ranges 9,516,513bytes로 확보(전체252,907,541bytes downloadX), '
        '개별사진CC BY/BY-SA 2.0 metadata선택/외부발표시사진작가·권리확인별도. '
        'exact2person/nocrowd/torso및lower주석필수/조건완화X. 초기6+6목표 '
        '겹침조건만족2장→추론전max6 cap로8장, raw서류광고+collage2제외/대체X. '
        '실제6장(박스겹침1분리5; contactGT아님).\n\n'
        'RTMO6회/RTMW자동box10crops; two pair5/6, visible45points10px '
        'RTMOposition/owner38/45, RTMW39/45, v1occluded3개각1/3. '
        '한명만검출한158945도분모포함/force2X, GT상체센터slotmap진단only '
        'not실전reID·좌우다리·COCOAP·영상추적. 기존모델COCO/body7학습중복가능 '
        'not독립시험/BJJ인식률/학습개선.\n\n'
        '전체lower8visible일때visibleelbow/wrist가모든lower와40px이상떨어진 '
        '보수적대리음성전체19/scene통과16, 각0/16표시오류/일반FPR아님/수동비관절GT아님. '
        'v=0/1·사용자보류9개음성변환X. COCOval은optimizerFalse/진단전용 '
        '새training0/모델승격0. BJJ43acceptedAI도기존승인조건유지/동일답지평가X.\n\n'
        'C/D286tests각skip0/새24. D단계data/inference/scoring/report cache재생성 '
        'bytesexact/newNN0, 보호humanv22전체·v24audit·두ONNX불변. '
        'docs/lower_aux_diagnostic_v25.md, derived/lower_aux_diagnostic_v25 '
        'official주석/선택계획/scene/packet/inference/analysis/readable6PNG/receipt. '
        '원래작은밀집PNGreport도보존/표시개선은report_readable.\n\n'
        '다음사용자승인시별도COCOtrain원본human주석으로knee/ankle/other보조학습 '
        '후BJJ개발과별도평가분리; 사전학습원모델/무학습대조/학습후같은분모비교. '
        '이번새수동검토없음. ViCoS좌표AI추정notGT, Hi4D/OCHuman승인없어자동취득X. '
        '부상예측·힐그립·탭논문성과새결론없음/아직SOTA주장X.\n\n').encode('utf-8')
    (root/'RESUME.md').write_bytes(marker+b'\n\n'+entry+prior[len(marker):].lstrip(b'\r\n'))
    write(output/'deployment_receipt.json',dict(installed=True,tests_C=286,tests_D=286,new_tests=24,
        copied=copied, protected_unchanged=protected, cache_replay_exact=True,
        old_resume_history_preserved=True,previous_resume_sha256=hashlib.sha256(prior).hexdigest(),
        human_answers_changed=False,training_steps=0,model_promoted=False,model_improvement_proven=False,
        summary=summary))
    print(dict(installed=True,tests_C=286,tests_D=286,replay_exact=True,training_steps=0))


if __name__=='__main__':install()
