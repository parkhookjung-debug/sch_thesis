"""Install a separate temporal task, regression-test, and preserve research history."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from lower_candidate_deploy_v21 import TESTS
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

FILES=('heel_interval_v26.py','heel_interval_prepare_v26.py','heel_interval_metrics_v26.py',
    'heel_interval_result_v26.py','heel_interval_launch_v26.py','heel_interval_deploy_v26.py',
    'heel_interval_qa_v26.cjs','test_heel_interval_v26.py')


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/heel_interval_task_v26';out=root/'data/derived/two_athlete/heel_interval_task_v26'
    if (out/'deployment_receipt.json').exists():raise ValueError('Already installed')
    protected=dict(read(source/'provenance.json')['protected'])
    for folder in (root/'data/annotations/lower_candidate_correction_v22',
                   root/'data/derived/two_athlete/heel_setup_tonon_review_results_v1'):
        for p in folder.rglob('*'):
            if p.is_file():protected[str(p)]=sha(p)
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Legacy protected artifact changed')
    qa=read(stage/'output/heel_interval_qa_v26_run3/qa_receipt.json')
    if qa['checks']!=32 or qa['errors'] or qa['external'] or qa['qa_fixture'] is not True:raise ValueError('UI QA failed')
    if any(sha(stage/'heel_interval_review_app_v26'/n)!=h for n,h in qa['asset_sha256'].items()):raise ValueError('UI changed since final QA')
    copied={}
    def cp(p,d):copy_checked(p,d);copied[str(d.relative_to(root))]=sha(d)
    for n in FILES:cp(stage/n,tools/n)
    for p in (stage/'heel_interval_review_app_v26').glob('*'):
        if p.is_file():cp(p,tools/'heel_interval_review_app_v26'/p.name)
    for p in sorted(source.rglob('*')):
        if p.is_file():cp(p,out/p.relative_to(source))
    for folder in ('heel_interval_qa_v26','heel_interval_qa_v26_run2','heel_interval_qa_v26_run3'):
        for p in (stage/'output'/folder).rglob('*'):
            if p.is_file() and p.name not in ('access.json','server_state.json') and p.suffix!='.lock':
                cp(p,out/'qa'/folder/p.relative_to(stage/'output'/folder))
    cp(stage/'heel_interval_task_v26.md',root/'docs/heel_interval_task_v26.md')
    tests=(*TESTS,'test_lower_candidate_correction_v22','test_lower_candidate_review_audit_v23',
        'test_lower_candidate_review_revision_v24','test_lower_aux_v25','test_heel_interval_v26')
    for label,cwd in (('C',stage),('D',tools)):
        result=run([root/'.venv-maskpose/Scripts/python.exe','-B','-m','unittest',*tests],cwd,out/f'tests_{label}.txt')
        if 'Ran 316 tests' not in result or '\nOK\n' not in result or 'skipped=' in result:raise ValueError('Regression failed')
    run([root/'.venv-maskpose/Scripts/python.exe','-B',tools/'heel_interval_prepare_v26.py','--output',out],tools,out/'replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copy/replay mismatch')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Original model input/review changed')
    prior=(root/'RESUME.md').read_bytes();marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not prior.startswith(marker):raise ValueError('Resume format')
    entry=('## 2026-10-06: 논문 주제 힐훅 관련 구간 탐지 기틀 v26\n\n'
        '사용자가 추천주제 진행 승인. 이전v25다음COCOtrain계획보다 최신지시 '
        '단일카메라힐훅관련구간 과제우선. 주질문sameRGBframe vs temporal; '
        'AI주석효율보조질문/신뢰가능pose추가선택. injury/부상예방효과검증X.\n\n'
        '기존v4 raw영상6clip41.956274s/5source그룹 재사용(Tonon2동일), '
        'newvideo0/newNN0/training0. oldcoarseweak .5 union 3controldrafts/low미검토 '
        'notnegative, kneebar같은다른하체제어높은score→GT승격X. '
        '정의entanglement(뒤꿈치영역확인필수)/heelcontrol(twoevidence)/other/unassessable, '
        'release/tap선택point사건분리/end·심판·가림으로추정X. '
        'oldTonon2.12s/관절답지불변·newstate자동GT이관X.\n\n'
        '새heel_interval_review_app_v26: timeline/select/split/끝경계/merge/undo/redo, '
        'AI초안조회저장0/인간구간확인/evidence2/장면/선택사건/자동저장/단일reviewer완료. '
        'frame이동실제nativePTS표사용. video전환로딩동안수정disabled/old영상clear. '
        '개발model-assisted/예측노출True/not독립GT. 새data/annotations/heel_interval_v26 '
        'qa분리/appendonlysha/optimisticconflict/loopbacktokenOriginCSRF. 기본8826/freefallback.\n\n'
        'metricsv26 scipy일대일tIoU.5/F1/오탐분당/확인가능onset오차/unknown시간커버리지. '
        '모델보류및누락knownpositive FN/사람unknown음성X, humanunknownclip full-eventF1막음, '
        '인접같은state병합. 신규human0→현재실제F1미산출. '
        '원본session선수group split/이번5source전부development/rightsoptimizerFalse. '
        'MS-TCN/ActionFormer는설계참고not이번재현·새학습.\n\n'
        'C/D316tests각skip0/새30; 첫C sandbox os.replace 권한2오류→같은코드승인실행pass. '
        '첫UIQA video선택저장완료대기없어서실패/QA답지보존; run2wait통과31receipt/32console '
        '집계순서차이→run3최종32receipt/assetsSHA일치검증. '
        'errors0/external0/실픽셀nonblank/desktopmobileoverflow0. QA서버정상shutdown. '
        'Dpacket+provenance byteexact재생성/보호old자료불변. '
        'docs/heel_interval_task_v26.md. artifacts data/derived/two_athlete/heel_interval_task_v26.\n\n'
        '다음사용자짧은구간수정후submittedreviewer1 snapshot/reference_export/result.py로 '
        '상태분포/가시성/경계가용성먼저확인; 단일AI-assisted를blind시험X. '
        '다음개발은다른원본·positive전후맥락/hardnegative와같은backboneframe/temporal '
        '대조. 현재새모델훈련완료나논문결론성공으로보고X.\n\n').encode('utf-8')
    (root/'RESUME.md').write_bytes(marker+b'\n\n'+entry+prior[len(marker):].lstrip(b'\r\n'))
    write(out/'deployment_receipt.json',dict(installed=True,tests_C=316,tests_D=316,qa_checks=32,
        copied=copied,protected_unchanged=protected,replay_exact=True,new_model_calls=0,training_steps=0,
        new_human_labels=0,model_accuracy=None,injury_prediction=None,old_resume_history_preserved=True))
    print(dict(installed=True,tests_C=316,tests_D=316,qa_checks=32,human_labels=0,training_steps=0))


if __name__=='__main__':install()
