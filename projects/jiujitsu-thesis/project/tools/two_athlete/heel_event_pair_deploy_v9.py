"""Deploy conservative interaction selection and ownership conflict withholding."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run
from heel_event_reference_deploy_v4 import DATA_TESTS,MODEL_TESTS

FILES=('heel_event_pair_v9.py','heel_event_pair_infer_v9.py','heel_event_pair_analyze_v9.py',
       'heel_event_pair_report_v9.py','heel_event_pair_deploy_v9.py','test_heel_event_pair_v9.py')


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/heel_event_pair_v9';output=root/'data/derived/two_athlete/heel_event_pair_v9'
    if (output/'deployment_receipt.json').exists():raise ValueError('Completed pair phase exists')
    protected=read(source/'inference/plan.json')['protected']
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Previous artifact changed')
    tasks=read(source/'inference/plan.json')['tasks']
    if any(sha(Path(e['task']['image']))!=e['task']['image_sha256'] for e in tasks):raise ValueError('Native source changed')
    old_resume=(root/'RESUME.md').read_bytes();resume_sha=sha(root/'RESUME.md');copied={}

    def copy(path,target):
        copy_checked(path,target);copied[str(target.relative_to(root))]=sha(target)

    for name in FILES:copy(stage/name,tools/name)
    for path in sorted(source.rglob('*')):
        if path.is_file():
            if path.suffix in ('.tmp','.partial','.lock'):raise ValueError('Unfinished artifact')
            copy(path,output/path.relative_to(source))
    copy(source/'report/report.md',root/'docs/heel_event_pair_v9.md')
    python=root/'.venv-maskpose/Scripts/python.exe';tracking=root/'.venv-tracking/Scripts/python.exe'
    topdown=root/'.venv-topdown/Scripts/python.exe'
    for label,cwd in (('C',stage),('D',tools)):
        text=run([python,'-B','-m','unittest',*DATA_TESTS,'test_heel_event_stability_v5',
                  'test_heel_event_stability_report_v5','test_heel_event_consistency_v6','test_heel_event_temporal_v7',
                  'test_heel_event_body_v8','test_heel_event_pair_v9'],cwd,output/f'data_tests_{label}.txt')
        if 'Ran 365 tests' not in text or '\nOK\n' not in text:raise ValueError('Unexpected data test result')
        text=run([tracking,'-B','-m','unittest',*MODEL_TESTS,'test_heel_event_consistency_model_v6'],
                 cwd,output/f'model_tests_{label}.txt')
        if 'Ran 33 tests' not in text or '\nOK\n' not in text:raise ValueError('Unexpected model test result')
    text=run([topdown,'-B',tools/'heel_event_pair_infer_v9.py','--output',output/'inference'],tools,output/'cached_inference_D.txt')
    if "'new_wholebody_person_crops_this_run': 0" not in text:raise ValueError('Completed cache repeated pose inference')
    run([python,'-B',tools/'heel_event_pair_analyze_v9.py','--phase',output],tools,output/'analysis_replay_D.txt')
    run([topdown,'-B',tools/'heel_event_pair_report_v9.py','--phase',output],tools,output/'report_replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copied/replayed artifact differs')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Previous review/model modified')
    if sha(root/'RESUME.md')!=resume_sha:raise ValueError('Concurrent resume edit')
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not old_resume.startswith(marker):raise ValueError('Resume header mismatch')
    entry='''## 2026-10-05: 배경 인물 분리 쌍 선택·다리 중복 소유권 보류 v9

사용자 다음으로 승인. heel_event_pair_v9 설치. 기존v8 112RTMOcache재사용/새RTMO0. torso구별/normalizedcenter거리/양방향손상대몸근접/scale차이cost,차선margin.25미달unknown. n1/n>8/상체정보부족/손근거부족/duplicate구별불가unknown,detector상위2·큰box2강제X. v8실패·Dan한개발frame관측후설계/이미개발자료/threshold v9결과전고정NOTindependenttest/학습된pair모델X. PoseTrack CVPR2017 arxiv1611.07727 사람관절시간대응문제의식참고only/ILP·원논문수치재현X.

기존43pairframes→새58, 기존exact2중36유지/7보류, n>2중22추가(단일Tonon1+Dan21). 기존RTMW72personcrops재사용/추가44crops실제CPU추론. 기존86crop보존/새학습·manualboxes·영상0. 상체임시IDcontinued17→33frames,Dan0→19. n1복원X/실제pair정확도미검증. case02새선택0이라모든환경개선X.

같은새선택/포즈출력에서selectiononly vsownershipguard 대조. RTMOownhip와상대hipmargin8px+동일hip/knee/ankle중복반경max4px/.05torso면충돌모두withhold,재배정/숨은관절imputeX. selectionchain22→guarded17:hip소유모호3/중복관절2(1frame). 보류로consistency지켰다는뜻not실제오배정5고침/poseaccuracy개선. guardedstate unusable시각도None/velocity누락보간X. finehandheel+지속scene link양head여전히0/physicalID0/ownerGT0/운영경고0/3D관절각X.

case01/case06중앙원본/전체RTMO/선택RTMW그림저장. Dan예시관람자제외전경pair선택시각확인oneframeonly/nonblindillustrationNOTGT. 다리좌표혼동남음;green=guardpassnotverified. 기존맹검review그림/답안/점수변경X. docs/heel_event_pair_v9.md/모델cache/analysis/receipt저장.

C/D각365data+33torch=398관련tests. background detector 높은 점수에도상호작용pair선택/ambiguousabstain/orderinvariance/sharedjoint양쪽보류/hipownerambiguity unit검증. D완료cache추가RTMW0/analysisreportexact/sourceimages·이전모델답안SHA그대로. 아래기록보존. 다음실질과제 n1프레임검출복구·접촉환경하체관측후보개선. pair/continuedcount를정답으로학습X/인식률보장X. 사용자다음승인후후속단계 진행.

'''
    history=old_resume[len(marker):].lstrip(b'\r\n');(root/'RESUME.md').write_bytes(marker+b'\n\n'+entry.encode('utf-8')+history)
    write(output/'deployment_receipt.json',dict(status='provisional_pair_and_ownership_guard_ready_not_verified_recognition',
          data_tests_C=365,data_tests_D=365,model_tests_C=33,model_tests_D=33,
          original_new_rtmo_calls=0,original_new_rtmw_person_crops=44,reused_prior_rtmw_person_crops=72,
          cached_new_rtmw_crops=0,new_training_steps=0,manual_boxes=0,
          selected_pair_frames=58,selected_from_more_than_two=22,upper_continued_frames=33,
          selection_only_chain_samples=22,guarded_chain_samples=17,joint_conflict_frames=1,
          scene_linked_frames={'coarse_uniform':0,'global_baseline':0},
          physical_pair_accuracy=None,limb_ownership_accuracy=None,production_alerts=0,
          copied_replay_exact=True,protected_unchanged=protected,copied=copied,
          resume_previous_sha256=resume_sha,resume_history_preserved=True))
    print('Pair phase installed; C/D398 tests; provisional availability33; event linkage0; prior states protected')


if __name__=='__main__':install()
