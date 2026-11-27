"""Install a baseline-preserving auxiliary comparison, replay exactly, keep prior history."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run
from heel_event_reference_deploy_v4 import DATA_TESTS,MODEL_TESTS
from heel_event_rotation_deploy_v10 import EXTRA_DATA_TESTS

FILES = ('heel_event_fallback_v12.py','heel_event_fallback_prepare_v12.py','heel_event_fallback_analyze_v12.py',
         'heel_event_fallback_report_v12.py','heel_event_fallback_deploy_v12.py','test_heel_event_fallback_v12.py')


def install():
    stage = Path(__file__).resolve().parent
    root = Path('D:/Assign/JIUJITSU')
    tools = root/'tools/two_athlete'
    source = stage/'output/heel_event_fallback_v12'
    output = root/'data/derived/two_athlete/heel_event_fallback_v12'
    if (output/'deployment_receipt.json').exists():
        raise ValueError('Completed fallback comparison already exists')
    plan = read(source/'inference/plan.json')
    protected = plan['protected']
    if any(sha(Path(p))!=h for p,h in protected.items()):
        raise ValueError('Old artifact modified')
    for name,digest in plan['code_sha256'].items():
        if sha(stage/name)!=digest:
            raise ValueError('Prepared integration code changed')
    old_resume = (root/'RESUME.md').read_bytes()
    old_resume_sha = sha(root/'RESUME.md')
    copied = {}

    def copy(path,target):
        copy_checked(path,target)
        copied[str(target.relative_to(root))] = sha(target)

    for name in FILES:
        copy(stage/name,tools/name)
    for path in sorted(source.rglob('*')):
        if path.is_file():
            if path.suffix in ('.tmp','.partial','.lock'):
                raise ValueError('Unfinished result')
            copy(path,output/path.relative_to(source))
    copy(source/'report/report.md',root/'docs/heel_event_fallback_v12.md')
    python = root/'.venv-maskpose/Scripts/python.exe'
    tracking = root/'.venv-tracking/Scripts/python.exe'
    topdown = root/'.venv-topdown/Scripts/python.exe'
    for label,cwd in (('C',stage),('D',tools)):
        text = run([python,'-B','-m','unittest',*DATA_TESTS,*EXTRA_DATA_TESTS,
                    'test_heel_event_flow_v11','test_heel_event_fallback_v12'],cwd,output/f'data_tests_{label}.txt')
        if 'Ran 433 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected data regression tests')
        text = run([tracking,'-B','-m','unittest',*MODEL_TESTS,'test_heel_event_consistency_model_v6'],
                   cwd,output/f'model_tests_{label}.txt')
        if 'Ran 33 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected model regression tests')
    text = run([python,'-B',tools/'heel_event_fallback_prepare_v12.py','--phase',output],tools,output/'cache_replay_D.txt')
    for token in ("'new_rtmo_calls': 0","'new_rtmw_crops': 0","'new_lk_calls': 0"):
        if token not in text:
            raise ValueError('Cache-only integration unexpectedly changed its scope')
    run([python,'-B',tools/'heel_event_fallback_analyze_v12.py','--phase',output],tools,output/'analysis_replay_D.txt')
    run([topdown,'-B',tools/'heel_event_fallback_report_v12.py','--phase',output],tools,output/'report_replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()):
        raise ValueError('Copied/replayed result differs')
    if any(sha(Path(p))!=h for p,h in protected.items()):
        raise ValueError('Prior model/review modified')
    if sha(root/'RESUME.md')!=old_resume_sha:
        raise ValueError('Concurrent resume edit')
    marker = '# 다음 작업 재개 지점'.encode('utf-8')
    if not old_resume.startswith(marker):
        raise ValueError('Resume header mismatch')
    summary = read(source/'preserved_analysis/summary.json')
    entry = '''## 2026-10-05: 기존 주추적 보존형 현재 ROI후보 보완 v12

사용자 다음으로 승인. heel_event_fallback_v12 설치. 기존v9/11 현재모델출력cache만재사용, 새RTMO/RTMW/LK/학습/영상/수동답지0. v9선택있으면58쌍 선정·17/133포즈배열 그대로 우선보존. 보류프레임에만 v11completepair+현재ROIorigin최소1+2현재모델관측/wholebody를후보추가. task/imageSHA/available_s동일·sourcearrayexact증거검증; 검색/impute관절허용X, nativeonly재정렬추가X. 선택indices는원native vs보조배열namespace분리. 사후v11결과를보고설계한통합비교/not새독립시험/정확도검증X.

동일선택61프레임으로2통합대조: (1)sequence_insertion 원래v9 UpperPairCandidates부터재실행: pair61/continued35/guardchain17. baseline선택58프레임의 상체상태·native후보순서·측정/속도의미차이0·기존usable체인소실0. generation문자열만바뀐것은ID오류로세지않음/physicalIDswitch미평가. 이번자료에서회귀관측X지만다른영상보장X. (2)isolatedsupplementary 원래112analysis행exact·58modelpairs exact보존: 주pair58/continued33/chain17 유지+보조pair3 표시로총61. 보조ID는frame별aux_v12 namespace, 원streamID연결X/속도0/continuedFalse/notifications0. 보조본검사통과체인0/그립null. 기존unknown주행을양성으로변경X.

추가pair3: case03_w0017(native1),case04_w0007(native3),case05_w0011(native1); 현재관측6exact native3+ROI3. case03 두상체model불일치,case04 한상체불일치=>하체보류. case05 상체모델대응되나3lowerchain불일치+1관절누락=>보조하체0. 기존보다관측후보늘어난것not인식률↑/정확한2선수복구. 원래잘못된포즈도보존되므로보존원칙이해부학정확성보증X. 양headscene+handheellink0/accuracy null/physicalID0/알림0/기본포즈모델승격X.

case각중앙6+첫보조3 원본/nativeRTMO/표시pair/RTMW그림저장. case04추가그림시각확인상대몸하체혼동남음; nonblindillustration/notGT/not학습타깃. docs/heel_event_fallback_v12.md/report/receipts保存. PoseTrackCVPR2017(arxiv1611.07727),PoseFlowBMVC2018(arxiv1802.00977) 시간대응문제참고only/원ILP/PF-NMS/FPS수치차용X. 실제새영상에서는과거v11 flow/ROI추론비용필요; cache재사용0호출을실시간효율개선으로주장X.

C/D각433data+33torch=466관련tests. primary우선/딥카피/미래frame·availability불일치거부/partial noforce/search·unknownorigin거부/보조ID·속도격리/semanticdiff generation vsnative순서·velocity구별검증. D prepare/analysis/reportbytesexact, 보호원본/맹검답안/점수/model/v11불변. 아래기록보존.

다음핵심은더많은bbox나느슨한filter가아니라 현재구별가능상체가어떤하체를소유하는지 포즈생성단계에서제약하는새비교. 같은bbox/overlap에서RTMW가같은사람·섞인몸을예측하는문제. 이전BUCTD/domain/upper조건실험과중복여부먼저검토. 성과를관측후보수로만증명X. 사용자다음승인후후속진행.

'''
    history = old_resume[len(marker):].lstrip(b'\r\n')
    (root/'RESUME.md').write_bytes(marker+b'\n\n'+entry.encode('utf-8')+history)
    write(output/'deployment_receipt.json',dict(status='baseline_preserving_auxiliary_comparison_ready_not_verified_recognition',
          data_tests_C=433,data_tests_D=433,model_tests_C=33,model_tests_D=33,
          primary_output_exact_checks=summary['primary_output_exact_checks'],primary_model_array_exact_checks=summary['primary_model_array_exact_checks'],
          combined_display_pair_frames=summary['combined_display_pair_frames'],supplementary_pair_frames=summary['supplementary_pair_frames'],
          primary_continued_frames=summary['primary_continued_frames'],primary_guarded_chains=summary['primary_guarded_chains'],
          supplementary_guarded_chains=summary['supplementary_guarded_chains'],sequence_insertion=summary['sequence_insertion'],
          new_rtmo_calls=0,new_rtmw_calls=0,new_lk_calls=0,new_training_steps=0,
          primary_ids_merged=False,default_pose_model_promoted=False,independent_accuracy=None,production_alerts=0,
          copied_replay_exact=True,protected_unchanged=protected,copied=copied,
          resume_previous_sha256=old_resume_sha,resume_history_preserved=True))
    print('Installed v12; C/D466 tests; primary112 rows exact; display58->61; additional lower chains0')


if __name__=='__main__':
    install()
