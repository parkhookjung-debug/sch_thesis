"""Install automatic body/contact interface and failure diagnosis, preserving prior states."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run
from heel_event_reference_deploy_v4 import DATA_TESTS,MODEL_TESTS

FILES=('heel_event_body_infer_v8.py','heel_event_body_v8.py','heel_event_body_analyze_v8.py',
       'heel_event_body_report_v8.py','heel_event_body_deploy_v8.py','test_heel_event_body_v8.py')


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/heel_event_body_v8';output=root/'data/derived/two_athlete/heel_event_body_v8'
    if (output/'deployment_receipt.json').exists():raise ValueError('Completed phase exists')
    plan=read(source/'inference/plan.json');protected=plan['protected']
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Previous model/reference changed')
    if any(sha(Path(t['image']))!=t['image_sha256'] for t in plan['tasks']):raise ValueError('Original input changed')
    old_resume=(root/'RESUME.md').read_bytes();resume_sha=sha(root/'RESUME.md');copied={}

    def copy(path,target):
        copy_checked(path,target);copied[str(target.relative_to(root))]=sha(target)

    for name in FILES:copy(stage/name,tools/name)
    for path in sorted(source.rglob('*')):
        if path.is_file():
            if path.suffix in ('.partial','.lock','.tmp'):raise ValueError('Unfinished artifact')
            copy(path,output/path.relative_to(source))
    copy(source/'report/report.md',root/'docs/heel_event_body_v8.md')
    python=root/'.venv-maskpose/Scripts/python.exe';tracking=root/'.venv-tracking/Scripts/python.exe'
    topdown=root/'.venv-topdown/Scripts/python.exe'
    for label,cwd in (('C',stage),('D',tools)):
        text=run([python,'-B','-m','unittest',*DATA_TESTS,'test_heel_event_stability_v5',
                  'test_heel_event_stability_report_v5','test_heel_event_consistency_v6',
                  'test_heel_event_temporal_v7','test_heel_event_body_v8'],cwd,output/f'data_tests_{label}.txt')
        if 'Ran 353 tests' not in text or '\nOK\n' not in text:raise ValueError('Unexpected data regression count')
        text=run([tracking,'-B','-m','unittest',*MODEL_TESTS,'test_heel_event_consistency_model_v6'],
                 cwd,output/f'model_tests_{label}.txt')
        if 'Ran 33 tests' not in text or '\nOK\n' not in text:raise ValueError('Unexpected model regression count')
    text=run([topdown,'-B',tools/'heel_event_body_infer_v8.py','--output',output/'inference'],tools,output/'cached_inference_D.txt')
    if "'new_detector_calls_this_run': 0" not in text or "'new_wholebody_person_crops_this_run': 0" not in text:
        raise ValueError('Completed cache performed extra inference')
    run([python,'-B',tools/'heel_event_body_analyze_v8.py','--phase',output],tools,output/'analysis_replay_D.txt')
    run([topdown,'-B',tools/'heel_event_body_report_v8.py','--phase',output],tools,output/'report_replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copy/cache replay differs')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Prior model/review modified')
    if sha(root/'RESUME.md')!=resume_sha:raise ValueError('Concurrent resume edit')
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not old_resume.startswith(marker):raise ValueError('Resume header mismatch')
    entry='''## 2026-10-05: 자동 손·뒤꿈치·상체 ID와 사건 후보 연결 v8

사용자 해봐 승인. heel_event_body_v8 설치. v4 원본6clip/112창 마지막관측프레임을 RTMO17 자동검출·upperduplicate 후 exactly2후보시에만 자동박스로RTMW133. actual112RTMOcalls/43frames*2=86personcropRTMWcalls,manualboxes0/훈련0. n!=2면추론/연결보류 nottop2force. CPU. 기존모델SHA/vendorcommit확인; RTMO BGR/RTMW RGB,actualRTMW288x384graph확인. RTMW arxiv2407.08634및공식MMPoseWholeBody mapping heel19/22 hands91..132참고,발표성능차용X/3D복원X. 첫maskposevenv ort없음/일반sandbox vendorGit권한실패 후 기존topdownvenv+권한승인으로정상완료;새설치X.

기존UpperPairCandidates 어깨/골반임시generation ID재사용; track신원/관절소유/좌우 검증X. 새RTMO↔RTMW upperalignment&crosspersonmargin,hip/knee/ankle namedchain agreement,heel/toes/hand confidence 및투영선분조건으로2D손뒤꿈치근접proxy/영상평면무릎내각·shankfootaxis각/연속derivative구현. scoreconfidence NOT visibilityproof;2Dnear NOT contact/grip. conditionalprojected proxies NOT anatomical flexion/dorsiflexion/torque/injury/ROM.

실제상체임시IDcontinued17/112,투영chain11 samples/velocity1,손heelstaticproxy1frame(Cobrinha)이고v7지속scene 후보와같이통과한link양head0frames. 높은scene점수구간에서신뢰할관계연결성공X. 기존wristankleproxy9frames vsnew1는조건/모델다른측정 notFPR↓. 주요원인 personcount/uppertemporal/crossmodel lowerdisagreement. gate결과전고정후완화튜닝X. unknown 음성변환/보간/실제ID강제배정X. 접촉정답0/관절정확도null/물리ID0/경고0/학습0. 이전v4review/v7scores/v6models그대로.

6case각중앙고정frame raw/RTMO/RTMW 나란히1920x426설명그림저장. case01/04시각확인 다리연결혼동있음. M0/M1은localcrop순서not선수A/B. 그림notblindGT/선별좋은frame벤치마크X;기존전문가review화면에추가X. docs/heel_event_body_v8.md에서실패원인/원래운동학목적/논문근거/한계정리.

C/D각353data+33torch=386관련tests. namedmapping/orderreversal/missingunknown/2Dgeometry/derivativegate 검사. D완료cacheRTMO0/RTMW0추가,analysis/reportexact. 원본imageSHA·모델·이전답안/점수SHA보존. 아래기록보존. 다음실질개선우선은다인중실제대결pair구분 및접촉환경하체소유권/crossmodel mismatch. 단순confidence/거리완화로성공수치만증가시키지않음. 현재전문가자료없이개발계속가능,최종정확도/부상예방검증은별도. 사용자다음승인후후속 진행.

'''
    history=old_resume[len(marker):].lstrip(b'\r\n');(root/'RESUME.md').write_bytes(marker+b'\n\n'+entry.encode('utf-8')+history)
    write(output/'deployment_receipt.json',dict(status='automatic_relation_interface_complete_linkage_unproven',
          data_tests_C=353,data_tests_D=353,model_tests_C=33,model_tests_D=33,
          new_rtmo_calls_original=112,new_rtmw_person_crops_original=86,cached_new_rtmo_calls=0,cached_new_rtmw_crops=0,
          manual_boxes=0,new_training_steps=0,upper_continued_frames=17,projected_chain_samples=11,
          projected_velocity_samples=1,fine_hand_heel_static_frames=1,
          linked_scene_candidate_frames={'coarse_uniform':0,'global_baseline':0},
          independent_accuracy=None,contact_accuracy=None,joint_angle_accuracy=None,
          physical_ids_verified=0,production_alerts=0,copy_analysis_report_replay_exact=True,
          protected_unchanged=protected,copied=copied,resume_previous_sha256=resume_sha,resume_history_preserved=True))
    print('Body interface installed; C/D386 tests; linkage0 honestly reported; previous scores/models/reviews protected')


if __name__=='__main__':install()
