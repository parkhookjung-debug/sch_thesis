"""Install causal candidate postprocessing without changing prior review or models."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run
from heel_event_reference_deploy_v4 import DATA_TESTS,MODEL_TESTS

FILES=('heel_event_temporal_v7.py','heel_event_temporal_probe_v7.py',
       'heel_event_temporal_report_v7.py','heel_event_temporal_deploy_v7.py','test_heel_event_temporal_v7.py')


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/heel_event_temporal_v7';output=root/'data/derived/two_athlete/heel_event_temporal_v7'
    if (output/'deployment_receipt.json').exists():raise ValueError('Completed phase exists')
    protected=read(source/'plan.json')['protected']
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Old model or reference changed')
    old_resume=(root/'RESUME.md').read_bytes();resume_sha=sha(root/'RESUME.md');copied={}

    def copy(path,target):
        copy_checked(path,target);copied[str(target.relative_to(root))]=sha(target)

    for name in FILES:copy(stage/name,tools/name)
    for path in sorted(source.rglob('*')):
        if path.is_file():
            if path.suffix in ('.partial','.lock','.tmp'):raise ValueError('Unfinished artifact')
            copy(path,output/path.relative_to(source))
    copy(source/'report.md',root/'docs/heel_event_temporal_v7.md')
    python=root/'.venv-maskpose/Scripts/python.exe';tracking=root/'.venv-tracking/Scripts/python.exe'
    for label,cwd in (('C',stage),('D',tools)):
        text=run([python,'-B','-m','unittest',*DATA_TESTS,'test_heel_event_stability_v5',
                  'test_heel_event_stability_report_v5','test_heel_event_consistency_v6',
                  'test_heel_event_temporal_v7'],cwd,output/f'data_tests_{label}.txt')
        if 'Ran 332 tests' not in text or '\nOK\n' not in text:raise ValueError('Unexpected data regression count')
        text=run([tracking,'-B','-m','unittest',*MODEL_TESTS,'test_heel_event_consistency_model_v6'],
                 cwd,output/f'model_tests_{label}.txt')
        if 'Ran 33 tests' not in text or '\nOK\n' not in text:raise ValueError('Unexpected model regression count')
    run([python,'-B',tools/'heel_event_temporal_probe_v7.py','--output',output],tools,output/'replay_D.txt')
    run([python,'-B',tools/'heel_event_temporal_report_v7.py','--phase',output],tools,output/'report_replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copied/replayed artifacts differ')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Previous model/reference modified')
    if sha(root/'RESUME.md')!=resume_sha:raise ValueError('Concurrent resume edit')
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not old_resume.startswith(marker):raise ValueError('Resume header mismatch')
    entry='''## 2026-10-05: 전문가 답안 없이 후보 시간 안정화 개발 v7

사용자 개발계속 요청. heel_event_temporal_v7 causal scorepostprocessor 별도설치. 영상·추가학습·AI답지생성0. 기존v4 6clip/5source/112창 두head 원점수재사용. rawthreshold.5/causalEMA tau.32/confirmhysteresis on.5 off.35 on/offdwell.64 maxgap.65 설정결과전고정·최적튜닝X. missing/gap 상태초기화; score가가림을인식한다는의미X. 원본1.28RGBwindow scorecenter를displaytime으로쓰지않고 conservativewindowendavailable 시각만사용. 원본입력timestamp/sha확인 224checks(112x2),모델wall latency미측정/실제streaming검증X/경고0.

6클립합 coarse rawcandidate5/EMA2/confirm1, rawstatetoggles9/EMA3/confirm1; global candidates6/EMA3/confirm2,toggles10/4/3. 후보분절↓ NOTfalsepositive↓/정확도↑/그립·힐훅확정X. 짧은실제사건삭제·merge위험. scenelevel noathleteID/nojointassociation. on_confirm첫high부터약.64추가소프트웨어확인지연,backdate출력X. left/rightcensoring/missing/gap/endarchive 분리. 실제HeelHookonset지연·부상사전예방능력미검증.

절차적점수fixtures6types(단발·지속·thresholdjitter·briefhigh·missing·gap) notBJJ/notGT. 단발/briefhigh 억제라는비용함께기록. 모든prefix JSONstate복원969conditions exact,미래시점입력의존없음 unit검증. snapshotwrongstream/config/futureverifiedepisode거부. MS-TCN CVPR2019 arxiv1903.01945 oversegmentation/smoothing문제의식참고only,네트워크·손실·논문수치재현X/새학습알고리즘주장X.

C/D각332data+33torch=365관련tests. D후처리·reportexact replay. 기존v4review/점수/pendingeval·v5자료·v6 27모델SHA그대로. actualexpertanswers0/independentmetricsnull/추가encoder0/optimizer0/운영알림0/tap학습없음. docs/heel_event_temporal_v7.md 및 candidate_streams/fig/receipt 저장. 아래기록보존.

다음개발은후보구간을선수ID·손뒤꿈치접촉/무릎발목관찰가능성과연결하는별도검증. 지금구간합치기를인식률개선으로포장X. 전문가기준없이도개발계속가능하나최종그립오탐미탐·onset평가는독립reference필요. 사용자다음승인후후속단계 진행.

'''
    history=old_resume[len(marker):].lstrip(b'\r\n');(root/'RESUME.md').write_bytes(marker+b'\n\n'+entry.encode('utf-8')+history)
    receipt=read(output/'receipt.json')
    write(output/'deployment_receipt.json',dict(status='causal_candidate_postprocessor_ready_not_clinical_detector',
          data_tests_C=332,data_tests_D=332,model_tests_C=33,model_tests_D=33,
          source_windows=112,clips=6,models=2,modes=3,prefix_restart_conditions_exact=receipt['every_prefix_restart_exact'],
          latest_input_before_availability_checks=receipt['native_latest_input_before_available_checks'],
          new_encoder_examples=0,new_optimizer_steps=0,independent_accuracy=None,
          false_positive_reduction=None,actual_event_onset_latency=None,athlete_association=False,
          production_alerts=0,production_model_promoted=False,
          score_review_model_artifacts_unchanged=True,copied_replay_exact=True,
          protected_unchanged=protected,copied=copied,resume_previous_sha256=resume_sha,resume_history_preserved=True))
    print('Temporal phase installed; C/D365 tests; causal availability/restarts exact; no accuracy/false-positive claims')


if __name__=='__main__':install()
