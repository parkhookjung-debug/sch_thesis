"""Deploy the controlled temporal-query experiment without promoting its weaker coverage."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run
from heel_event_reference_deploy_v4 import DATA_TESTS,MODEL_TESTS
from heel_event_rotation_deploy_v10 import EXTRA_DATA_TESTS

FILES = ('heel_event_flow_v11.py','heel_event_flow_infer_v11.py','heel_event_flow_analyze_v11.py',
         'heel_event_flow_report_v11.py','heel_event_flow_deploy_v11.py','test_heel_event_flow_v11.py')


def install():
    stage = Path(__file__).resolve().parent
    root = Path('D:/Assign/JIUJITSU')
    tools = root/'tools/two_athlete'
    source = stage/'output/heel_event_flow_v11'
    output = root/'data/derived/two_athlete/heel_event_flow_v11'
    if (output/'deployment_receipt.json').exists():
        raise ValueError('Completed flow experiment exists')
    plan = read(source/'inference/plan.json')
    protected = plan['protected']
    if any(sha(Path(p))!=h for p,h in protected.items()):
        raise ValueError('Old artifacts changed')
    for name,digest in plan['code_sha256'].items():
        if sha(stage/name)!=digest:
            raise ValueError('Sealed inference code changed')
    old_resume = (root/'RESUME.md').read_bytes()
    resume_sha = sha(root/'RESUME.md')
    copied = {}

    def copy(path,target):
        copy_checked(path,target)
        copied[str(target.relative_to(root))] = sha(target)

    for name in FILES:
        copy(stage/name,tools/name)
    for path in sorted(source.rglob('*')):
        if path.is_file():
            if path.suffix in ('.tmp','.partial','.lock'):
                raise ValueError('Unfinished experiment')
            copy(path,output/path.relative_to(source))
    copy(source/'report/report.md',root/'docs/heel_event_flow_v11.md')
    copy(stage/'heel_event_flow_visual_notes_v11.md',root/'docs/heel_event_flow_visual_notes_v11.md')
    copy(stage/'heel_event_flow_visual_notes_v11.md',output/'report/visual_notes.md')
    python = root/'.venv-maskpose/Scripts/python.exe'
    tracking = root/'.venv-tracking/Scripts/python.exe'
    topdown = root/'.venv-topdown/Scripts/python.exe'
    for label,cwd in (('C',stage),('D',tools)):
        text = run([python,'-B','-m','unittest',*DATA_TESTS,*EXTRA_DATA_TESTS,'test_heel_event_flow_v11'],
                   cwd,output/f'data_tests_{label}.txt')
        if 'Ran 409 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected data regression tests')
        text = run([tracking,'-B','-m','unittest',*MODEL_TESTS,'test_heel_event_consistency_model_v6'],
                   cwd,output/f'model_tests_{label}.txt')
        if 'Ran 33 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected model regression tests')
    text = run([topdown,'-B',tools/'heel_event_flow_infer_v11.py','--output',output/'inference'],
               tools,output/'cached_inference_D.txt')
    for token in ("'new_rtmo_roi_calls_this_run': 0","'new_rtmw_crops_this_run': 0","'new_lk_calls_this_run': 0"):
        if token not in text:
            raise ValueError('Cached stream repeated computation')
    run([python,'-B',tools/'heel_event_flow_analyze_v11.py','--phase',output],tools,output/'analysis_replay_D.txt')
    run([topdown,'-B',tools/'heel_event_flow_report_v11.py','--phase',output],tools,output/'report_replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()):
        raise ValueError('Copied/replayed artifacts differ')
    if any(sha(Path(p))!=h for p,h in protected.items()):
        raise ValueError('Old model/review changed')
    if sha(root/'RESUME.md')!=resume_sha:
        raise ValueError('Concurrent resume edit')
    marker = '# 다음 작업 재개 지점'.encode('utf-8')
    if not old_resume.startswith(marker):
        raise ValueError('Resume header mismatch')
    summary = read(source/'analysis/summary.json')
    entry = '''## 2026-10-05: 시간 상체 검색·현재 RGB 재검출 대조 v11

사용자 해봐 승인. heel_event_flow_v11 설치. 기존6clip/5source/112프레임에 memory_native/flow_native/flow_roi3조건336행. 같은현재RTMO cache공유. 초기v9구별쌍검출순서로임시slot생성(x좌우순요구X), 마지막실제관측부터.64s TTL/.35s samplegap reset. current공통shoulder+hip 평균40px/자기상대·차선margin12px대응. 검색slot은physicalID아님. 사람이한명만현재대응되면관측1/쌍·하체관계보류. 처음2쌍없는case02전체초기화못함.

OpenCV PyrLK 실제중간RGB프레임(미래X)로 어깨/골반 검색점전달. win21/maxLevel3/30iter/.01eps/minEig1e-4, FB1.5px/patcherror20/상태경계/.15s중간gap보류. 관절confidence·flow는가시성/소유정답X. 이전박스+유효상체median움직임+.15padding으로current RGBROI RTMO재검출. actual26RTMOroi/6RTMWpersoncrop/1696LK방향calls. 신규image0/정답0/학습0; 이전wholebody와동일crop조건간공유. 검색/이전하체를측정으로복사X, 각도·손뒤꿈치는current모델후보만입력. 코드조건새추론전SHA고정 but이미개발자료/notindependent/publicpreregX.

기존v9 pair58/continued33/guardchain17. memory49/33/16, flow41/23/12, flowROI44/26/12. ROI가flow보다쌍3/연속3↑ but하체이득0, 기존보다전체가용성↓. ROI쌍3frames case03_w0017(native1),case04_w0007(native3),case05_w0011(native1). 원래1명에서추가쌍2지만 실제2선수·소유정답검증X. 모든조건양head scene+handheellink0,physicalID0/accuracy null/알림0/기본승격X. 신규초기화·TTL도바뀌어v9차이를flow효과로단독귀속X.

각case중앙6+firstROI3 비교그림 저장. 개발자 비맹검 case03/05firstROI와case06중앙확인: 상대몸에다리연결/동일다리혼동여전히남음. visual_notes.md NOTGT/not학습타깃. docs/heel_event_flow_v11.md/visual_notes.md. 초기randomnoise이동QA4중2추적이라전부추적기대실패→조건그대로knowncorner이동QA로정상동작/무텍스처·gap실패검증, 절차적QA는BJJ정답X. PoseFlowBMVC2018(arxiv1802.00977) 시간대응문제의식+OpenCV공식LK API참고; PFBuilder/PFNMS/논문FPS·MOTA차용X. BUCTD이전모델실험읽고병목참고 but이번BUCTD재학습X.

C/D각409data+33torch=442관련tests. current관측300exact(native296/roi4), stream318prefix상태·848미래flowstep금지검사. D완료캐시 추가RTMO0/RTMW0/LK0, analysis/report그림 bytes exact, 기존raw/맹검답안/score/modelSHA그대로. transportedmeasurements0/3D관절각X/임상예방X. 아래기록보존.

다음우선 전면flowgating대신 기존v9관측쌍/포즈보존하면서 실제current추가ROI후보만 별도fallback으로제공하는 대조. 이번결과후제안이지사전가설X. baseline후보보다항상나쁘게만들지않되source보존·신체소유근거부족보류. 단순후보증가를accuracy로주장하거나AI답지정답사용X. 사용자다음승인후별도실험.

'''
    history = old_resume[len(marker):].lstrip(b'\r\n')
    (root/'RESUME.md').write_bytes(marker+b'\n\n'+entry.encode('utf-8')+history)
    write(output/'deployment_receipt.json',dict(status='temporal_roi_development_comparison_not_promoted',
          data_tests_C=409,data_tests_D=409,model_tests_C=33,model_tests_D=33,
          source_frames=112,stream_frames=336,original_new_rtmo_roi_calls=summary['original_new_rtmo_roi_calls'],
          original_new_rtmw_person_crops=summary['original_new_rtmw_person_crops'],original_lk_calls=summary['original_lk_calls'],
          arms=summary['arms'],observed_pose_evidence_checks=summary['observed_pose_evidence_checks'],
          causal_prefix_state_checks=summary['causal_prefix_state_checks'],no_future_flow_step_checks=summary['no_future_flow_step_checks'],
          cached_new_rtmo=0,cached_new_rtmw=0,cached_new_lk=0,transported_measurements=0,
          training_steps=0,production_alerts=0,default_promoted=False,independent_accuracy=None,
          copied_replay_exact=True,protected_unchanged=protected,copied=copied,
          resume_previous_sha256=resume_sha,resume_history_preserved=True))
    print('Installed v11; C/D442 tests; current ROI recovers two single-candidate frames but overall coverage worse; default preserved')


if __name__=='__main__':
    install()
