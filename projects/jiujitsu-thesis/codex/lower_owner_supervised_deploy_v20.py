"""Install human-supervised pilot and preserve all original labels/models."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

FILES=('lower_owner_supervised_v20.py','lower_owner_supervised_prepare_v20.py','lower_owner_supervised_features_v20.py',
    'lower_owner_supervised_train_v20.py','lower_owner_supervised_score_v20.py','lower_owner_supervised_audit_v20.py',
    'lower_owner_supervised_control_v20.py','lower_owner_supervised_parity_v20.py','lower_owner_supervised_same_runtime_control_v20.py',
    'lower_owner_supervised_report_v20.py','lower_owner_supervised_deploy_v20.py',
    'test_lower_owner_supervised_v20.py','test_lower_owner_supervised_score_v20.py')


def install():
    stage=Path(__file__).parent.resolve();root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/lower_owner_supervised_v20';output=root/'data/derived/two_athlete/lower_owner_supervised_v20'
    if (output/'deployment_receipt.json').exists():raise ValueError('Completed experiment already installed')
    plan=read(source/'plan.json');protected=plan['protected']
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Protected original changed')
    if any(sha(stage/n)!=h for n,h in plan['code_sha256'].items()):raise ValueError('Sealed training code changed')
    old=(root/'RESUME.md').read_bytes();old_sha=sha(root/'RESUME.md');copied={}
    def copy(p,target):
        copy_checked(p,target);copied[str(target.relative_to(root))]=sha(target)
    for n in FILES:copy(stage/n,tools/n)
    for p in sorted(source.rglob('*')):
        if p.is_file():
            if p.suffix in ('.lock','.tmp','.partial'):raise ValueError('Incomplete training file')
            copy(p,output/p.relative_to(source))
    copy(stage/'lower_owner_supervised_visual_v20.md',output/'report/visual_notes.md')
    copy(stage/'lower_owner_supervised_visual_v20.md',root/'docs/lower_owner_supervised_visual_v20.md')
    copy(source/'report/report.md',root/'docs/lower_owner_supervised_v20.md')
    python=root/'.venv-maskpose/Scripts/python.exe';tracking=root/'.venv-tracking/Scripts/python.exe';topdown=root/'.venv-topdown/Scripts/python.exe'
    for label,cwd in (('C',stage),('D',tools)):
        text=run([python,'-B','-m','unittest','test_lower_owner_reference_v15','test_lower_owner_server_v15',
            'test_small_expert_review_v1','test_small_expert_review_result_v1','test_lower_owner_evaluate_v16',
            'test_lower_owner_partial_v17','test_lower_owner_reassociate_v18','test_lower_owner_temporal_v19',
            'test_lower_owner_temporal_raw_v19','test_lower_owner_supervised_v20','test_lower_owner_supervised_score_v20'],cwd,output/f'tests_{label}.txt')
        if 'Ran 205 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Regression failure')
    text=run([tracking,'-B',tools/'lower_owner_supervised_features_v20.py','--phase',output],tools,output/'feature_cache_replay_D.txt')
    if "'new_paired_rgb_forwards_this_run': 0" not in text:raise ValueError('Encoder cache missed')
    text=run([tracking,'-B',tools/'lower_owner_supervised_train_v20.py','--phase',output],tools,output/'completed_train_replay_D.txt')
    if "'new_optimizer_updates_this_run': 0" not in text:raise ValueError('Complete checkpoint repeated training')
    run([tracking,'-B',tools/'lower_owner_supervised_train_v20.py','--phase',output,'--predict-only'],tools,output/'prediction_replay_D.txt')
    run([python,'-B',tools/'lower_owner_supervised_score_v20.py','--phase',output],tools,output/'score_replay_D.txt')
    run([python,'-B',tools/'lower_owner_supervised_control_v20.py','--phase',output],tools,output/'initial_control_replay_D.txt')
    run([tracking,'-B',tools/'lower_owner_supervised_parity_v20.py','--phase',output],tools,output/'same_runtime_logits_replay_D.txt')
    run([python,'-B',tools/'lower_owner_supervised_same_runtime_control_v20.py','--phase',output],tools,output/'same_runtime_control_replay_D.txt')
    run([tracking,'-B',tools/'lower_owner_supervised_audit_v20.py','--phase',output,'--output',output/'audit_D'],tools,output/'uninterrupted_audit_D.txt')
    run([topdown,'-B',tools/'lower_owner_supervised_report_v20.py','--phase',output],tools,output/'report_replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copied/replayed bytes differ')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Human/model/media original changed')
    if sha(root/'RESUME.md')!=old_sha:raise ValueError('Concurrent resume change')
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not old.startswith(marker):raise ValueError('Resume marker mismatch')
    entry='''## 2026-10-06: 사람 답지 감독학습 v20 (학습우월성 미입증)

사용자 해봐 승인. 기존v15 evaluationonly원본purpose/training_approvedFalse/좌표불변. 별도derived_use=user_authorized_local_supervised_development_pilot 신규기록; media훈련권한인증False/원rights inferenceonly/CCsignal미인증보존/로컬파일only. 검토자1 pending자료4장10visiblepositive를초기소형감독학습으로사용. 원본polaris l1J-6468ffM vsBattleBeetle ezlxJG2AA4E hash분리2fold: 2frames5labels→다른2frames5labels,역방향. 기존재사용개발자료/not새독립평가/선수세션독립미확인. hidden/nonjoint negative0.

공식BUCTDpreNet 원weights SHA951016c4.../vendorcommitdc635742.../BN·backbonefreeze. currentRTMOunion sameRGB+own shoulderhip prompt, kneeankleGTprompt0/수동crop0/사람xyencoder입력X. 신규4paired fullRGBforward/8personexamples,2x48x96x72 finalfeatures. local48 및upper straight route144 특징. 기존weakadapterX/route실제해부학chainX. 학습146/434param owner sharedlinear contrast+kind2cls, trainonlymean/std/AdamW.01weightdecay.01clip1/steps100/seeds10031,32,33/2arms×2fold×3seed12models 본1200updates. 20→100재개(240+960). 모든GT10/current32 sharedfeature지원. teacherpseudo라벨0.

mainfixed3seedmean/no bestseed. 자동좌표·kind유지 capacitymax2/owner/kind SciPyLSA: inputowner3/10→local4/10,route4/10(20px4→5/5),둘다16/32재귀속. 위치 primary6/10고정/전체v17位置19/26불변이나이번head적용4frames32후보only/다른8frames48및aux16owner승격X. oraclehumanxy조건부(not검출)nearestRTMO owner7/kind7/joint5 /10,local4/4/2,route5/5/2. seed결과전체보존/route10032owner7만선택보고X. 모든12model자기trainowner/kind5/5 fit but타원본저하. 과적합양상/원인단일확정X.

첫trainedscore후추가한posthoc zero-update진단: 동일step000/normalizer/seeds/decoder initial local5/10 vsroute3/10. 학습4/10증가만으로성공주장X/운영승격X. 최초zero logitsmasktorch2.1 vs학습torch2.11 numericdifference3.56e-5, 1e-5검사오류(logits순서/owner부호/kind동일). 원진단보존하고초기logits도torch2.11 CPU에서다시계산한same_runtime주대조(결과동일5/3). 숫자/decision차이분리기록/무학습추가optimizer0. reportparse오류및toolhoststdout닫힘보존 technical_failures.md/학습settings·checkpoint·답지불변.

C/D205regressiontests(skip0). 각12model100step uninterrupted scratchaudit=추가C1200+D1200updates; 본1200과분리총3600, model/AdamW/history/normalizer exact. 새scoredmodel아님/원본weights변경0. D완성encoder캐시4재사용NN추가0/학습완성checkpoint0updates/predictions·score·zero둘군·4PNG exact再現. 원humanheads/model/sourceRGB/media/v16-19 artifactsSHA불변. docs/lower_owner_supervised_v20.md/visual 및derived/training/feature/samples/analyses/controls/audits.

결론: 실제human-supervised source-split학습기틀완료 but학습generalization/우월성입증X. knee vsankle positive분류only/notjoint-vs-nonjoint검출; 얼굴손을하체오탐하는문제미해결. 마지막층5labelfit 반복만으로논문성능주장X. 다음자료source별확장/소유권·종류·명시nonjoint negative분리/쉬운후보검토/새원본평가설계. 평가GT학습한자료를최종blindtest로쓰지않기. 각도ROM·힐그립탭·부상경고0. 사용자다음승인후.

'''
    (root/'RESUME.md').write_bytes(marker+b'\n\n'+entry.encode('utf-8')+old[len(marker):].lstrip(b'\r\n'))
    summary=read(source/'analysis/summary.json');control=read(source/'zero_update_control/same_runtime/summary.json')
    write(output/'deployment_receipt.json',dict(status='human_supervised_pilot_without_established_learning_superiority',
        tests_C=205,tests_D=205,actual_original_paired_rgb_forwards=4,actual_original_supervised_updates=1200,
        additional_audit_updates_C=1200,additional_audit_updates_D=1200,cached_new_encoder_forwards=0,cached_completed_training_updates=0,
        original_annotation_purpose_preserved=True,media_training_rights_certified=False,
        automatic_methods=summary['automatic_candidate_owner_evaluation'],zero_update_control=control,
        learning_superiority_established=False,production_alerts=0,model_promoted=False,copied_replay_exact=True,copied=copied,
        protected_unchanged=protected,resume_history_preserved=True))
    print(dict(installed=True,tests_C=205,tests_D=205,original_optimizer_updates=1200,learning_superiority=False))


if __name__=='__main__':install()
