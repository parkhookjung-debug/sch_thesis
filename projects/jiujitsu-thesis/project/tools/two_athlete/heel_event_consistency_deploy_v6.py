"""Install controlled weak-learning results without promoting or rewriting prior GT."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run
from heel_event_reference_deploy_v4 import DATA_TESTS,MODEL_TESTS

FILES=('heel_event_consistency_v6.py','heel_event_consistency_data_v6.py',
       'heel_event_consistency_features_v6.py','heel_event_consistency_model_v6.py',
       'heel_event_consistency_train_v6.py','heel_event_consistency_report_v6.py',
       'heel_event_consistency_resume_v6.py','heel_event_consistency_seal_v6.py',
       'heel_event_consistency_recover_v6.py','heel_event_consistency_deploy_v6.py',
       'test_heel_event_consistency_v6.py','test_heel_event_consistency_model_v6.py')


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/heel_event_consistency_v6';output=root/'data/derived/two_athlete/heel_event_consistency_v6'
    if (output/'deployment_receipt.json').exists():raise ValueError('Completed experiment exists')
    protected=read(source/'inputs/plan.json')['protected']
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Previous review/model changed')
    old_resume=(root/'RESUME.md').read_bytes();resume_sha=sha(root/'RESUME.md');copied={}

    def copy(path,target):
        copy_checked(path,target);copied[str(target.relative_to(root))]=sha(target)

    for name in FILES:copy(stage/name,tools/name)
    for path in sorted(source.rglob('*')):
        if path.is_file():
            if path.suffix in ('.partial','.lock','.tmp'):raise ValueError('Unfinished artifact')
            copy(path,output/path.relative_to(source))
    copy(stage/'heel_event_consistency_protocol_v6.md',root/'docs/heel_event_consistency_protocol_v6.md')
    copy(source/'report/results.md',root/'docs/heel_event_consistency_results_v6.md')
    python=root/'.venv-maskpose/Scripts/python.exe';tracking=root/'.venv-tracking/Scripts/python.exe'
    for label,cwd in (('C',stage),('D',tools)):
        text=run([python,'-B','-m','unittest',*DATA_TESTS,'test_heel_event_stability_v5',
                  'test_heel_event_stability_report_v5','test_heel_event_consistency_v6'],cwd,output/f'data_tests_{label}.txt')
        if 'Ran 308 tests' not in text or '\nOK\n' not in text:raise ValueError('Unexpected data regression result')
        text=run([tracking,'-B','-m','unittest',*MODEL_TESTS,'test_heel_event_consistency_model_v6'],cwd,output/f'model_tests_{label}.txt')
        if 'Ran 33 tests' not in text or '\nOK\n' not in text:raise ValueError('Unexpected model regression result')
    text=run([tracking,'-B',tools/'heel_event_consistency_features_v6.py','--phase',output],tools,output/'cached_features_D.txt')
    if "'new_encoder_examples_this_run': 0" not in text:raise ValueError('Completed cache did new inference')
    text=run([tracking,'-B',tools/'heel_event_consistency_train_v6.py','--phase',output],tools,output/'cached_training_D.txt')
    if "'new_optimizer_steps_this_run': 0" not in text:raise ValueError('Completed training did new updates')
    run([python,'-B',tools/'heel_event_consistency_report_v6.py','--phase',output],tools,output/'cached_report_D.txt')
    run([tracking,'-B',tools/'heel_event_consistency_resume_v6.py','--phase',output,
         '--output',output/'resume_D'],tools,output/'fresh_resume_D.txt')
    if not read(output/'resume_D/receipt.json')['weights_and_scores_exact']:raise ValueError('Fresh restart differs')
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copied/cache replay artifact differs')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Old reference/model modified')
    if sha(root/'RESUME.md')!=resume_sha:raise ValueError('Concurrent resume edit')
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not old_resume.startswith(marker):raise ValueError('Resume header differs')
    entry='''## 2026-10-05: 논문 연결 반전 증강·일관성 학습 대조 v6

사용자 계속논문연관·확실한연구요청. heel_event_consistency_v6 controlled개발실험설치. Laine/Aila ICLR2017 arxiv1610.02242 Π-model pairedprediction MSE원리참고only; 우리frozenRGB weakobservedgrip/반전쌍/.5선형15stepwarmup변형, dropout/temporalensemble/EMAteacher/unlabeledtraining/원논문수치재현X. MeanTeacher arxiv1703.01780 다른방식임구별.

v5진단 후v6모델전 localprotocol·코드·자료·조건 SHA고정, protocol_seal firsthead없음기록 NOTpublicpreregistration. 기존304창중AIweakpositive36+negative54=90만, unknown214/probe/competition optimizer제외; targetmask원구간에서재계산exact. 반복kneebar/heel Battle같은세션group,Strong별도=>지도학습2groups/3원본,새출처X/이미development사용NOTindependenttest. 한group제외2+allsource1, originalonly/flipaugmentation/flipconsistency3arm, seed721/722/7233=>27models 동일22884params·60updates/initfingerprint동일. 반전원본2view라동일계산량주장X. 원래고정기준두heldfold모두gap20%↓/원본weakBCE증가<=.02/weak양음성separation>=.02. 결과후튜닝X.

held Battle mean3seed original gap.05644/BCE.62317→aug .04716/.60659→cons .04672/.61020. Strong .03090/.51932→aug .03322/.46654→cons .03322/.46628. augmentation weaklabelBCE낮지만방향gap조건상충,consistency추가이득작음. aug/cons 둘다고정기준미통과=>보편안정성개선가설미지지/최고성능승격X. BCE=AI추정일치 noteventaccuracy/seedSD notvideoCI/clinical없음. 반전평균추론BCE 별도기록,rule효과와training효과구별.

반전90*7+원본재현7=실제637encoderexamples/identitymax0/encodertraining0. 본27models1620weakAdamupdates. Windows progressrenameWinError5 한번발생:15번째job step60checkpoint/tmp검증·step45과pending백업후promote,추가update0. 첫900+재개720=1620/설정불변. C/D allsource seed721cons step45재개15씩weights+original/mirror scores exact=>phase총1650검증포함. 완료Dcache추가encoder0/train추가optimizer0/reportexact. C/D각308data+33torch=341관련tests. 보호기존모델/v4rawreview·점수/pendingevalSHA그대로,사람답안0/운영경고0/tap 미학습/추적·과신전·부상사전예방효과미검증. modelpromotionX.

docs/heel_event_consistency_protocol_v6.md 및 results_v6.md,fold/seed/arm별모델·점수·figure·receipts 설치. belowhistory보존. 다음우선순위는전문가v4최소사건JSON확보와별도출처정답기준에대한오탐/미탐평가. 이결과만보고일관성계수반복튜닝해최고방법으로포장X. 현재약한labelsemantic/손뒤꿈치접촉·가림은미해결,관절추적성과별도평가필요. 사용자다음승인후후속실험 진행.

'''
    history=old_resume[len(marker):].lstrip(b'\r\n');(root/'RESUME.md').write_bytes(marker+b'\n\n'+entry.encode('utf-8')+history)
    write(output/'deployment_receipt.json',dict(status='controlled_weak_learning_complete_criteria_not_met',
          data_tests_C=308,data_tests_D=308,model_tests_C=33,model_tests_D=33,
          models=27,seeds=[721,722,723],training_source_groups=2,observed_weak_windows=90,unknown_excluded=214,
          original_encoder_examples=637,original_optimizer_steps=1620,
          resume_verification_steps_C=15,resume_verification_steps_D=15,total_optimizer_steps_including_verification=1650,
          cached_new_encoder_examples=0,cached_new_optimizer_steps=0,recovery_new_optimizer_steps=0,
          fresh_restart_weights_scores_exact=True,copy_replay_exact=True,protocol_sealed_before_heads=True,
          public_preregistration=False,independent_accuracy=None,trained_tap=False,clinical_accuracy=None,
          production_model_promoted=False,production_alerts=0,
          criteria=read(output/'report/held_source_results.json')['overall_development_criteria_pass'],
          protected_unchanged=protected,copied=copied,resume_previous_sha256=resume_sha,resume_history_preserved=True))
    print('Controlled v6 installed; C/D341 tests; criteria not met reported honestly; previous review/models unchanged')


if __name__=='__main__':install()
