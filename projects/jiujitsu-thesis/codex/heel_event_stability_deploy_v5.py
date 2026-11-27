"""Install unlabelled stability diagnostics, preserving the pending blind packet."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run
from heel_event_reference_deploy_v4 import DATA_TESTS, MODEL_TESTS

FILES = ('heel_event_stability_v5.py','heel_event_stability_probe_v5.py',
         'heel_event_stability_report_v5.py','heel_event_stability_deploy_v5.py',
         'test_heel_event_stability_v5.py','test_heel_event_stability_report_v5.py')


def install():
    stage = Path(__file__).resolve().parent
    root = Path('D:/Assign/JIUJITSU')
    tools = root/'tools/two_athlete'
    source = stage/'output/heel_event_stability_v5'
    output = root/'data/derived/two_athlete/heel_event_stability_v5'
    if (output/'deployment_receipt.json').exists():
        raise ValueError('Completed diagnostic phase exists')
    protected = read(source/'plan.json')['protected']
    if any(sha(Path(p))!=h for p,h in protected.items()):
        raise ValueError('Prior reference or model changed')
    resume_sha = sha(root/'RESUME.md')
    old_resume = (root/'RESUME.md').read_bytes()
    copied = {}

    def copy(path,target):
        copy_checked(path,target)
        copied[str(target.relative_to(root))]=sha(target)

    for name in FILES:
        copy(stage/name,tools/name)
    for path in sorted(source.rglob('*')):
        if path.is_file():
            if path.suffix in ('.partial','.lock'):
                raise ValueError('Unfinished artifact')
            copy(path,output/path.relative_to(source))
    copy(source/'report.md',root/'docs/heel_event_stability_v5.md')
    python = root/'.venv-maskpose/Scripts/python.exe'
    tracking = root/'.venv-tracking/Scripts/python.exe'
    for label,cwd in (('C',stage),('D',tools)):
        text = run([python,'-B','-m','unittest',*DATA_TESTS,'test_heel_event_stability_v5',
                    'test_heel_event_stability_report_v5'],cwd,output/f'data_tests_{label}.txt')
        if 'Ran 296 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Data regression result unexpected')
        text = run([tracking,'-B','-m','unittest',*MODEL_TESTS],cwd,output/f'model_tests_{label}.txt')
        if 'Ran 27 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Model regression result unexpected')
    text = run([tracking,'-B',tools/'heel_event_stability_probe_v5.py','--output',output],
               tools,output/'cached_probe_D.txt')
    if "'new_encoder_examples_this_run': 0" not in text or "'new_optimizer_steps': 0" not in text:
        raise ValueError('Completed diagnostic performed new work')
    run([python,'-B',tools/'heel_event_stability_report_v5.py','--phase',output],
        tools,output/'report_replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()):
        raise ValueError('Frozen copy/replay changed')
    if any(sha(Path(p))!=h for p,h in protected.items()):
        raise ValueError('Prior reference/model changed after verification')
    if sha(root/'RESUME.md')!=resume_sha:
        raise ValueError('Concurrent resume edit')
    marker = '# 다음 작업 재개 지점'.encode('utf-8')
    if not old_resume.startswith(marker):
        raise ValueError('Unexpected resume header')
    entry = '''## 2026-10-05: 힐 그립 방향·화질 안정성 진단 v5

사용자 그 다음 승인. heel_event_stability_v5 설치. 전문가결과아직미제공이므로 정확도꾸며내거나 QA답을 GT로 쓰지 않음. 기존 raw reference6사례에서 새점수전 균등4창씩총24창/5출처group 고정. 겹치는창/Tonon2사례 독립표본X/새출처X. 반전·밝기.75·JPEG35 각72창*7views+원본재현7=실제511 frozenencoderexamples, 원본featuremaxdiff0 및두head원점수1e-6내재현. encodertraining0/headoptimizer0/alert0. Hendrycks ICLR2019 arxiv1903.12261 commoncorruption평가원칙 only/notfullImageNet-C. Lakshminarayanan NeurIPS2017 arxiv1612.01474 불확실성아이디어 only, 두sharedencoderhead는calibrateddeepensembleX.

평균abs점수변화 coarseuniform 반전.07244/밝기.02242/JPEG.02336 vs global.08795/.02578/.02623. 미보정.5cross coarse4/0/0 of24 vs global6/1/2. coarse 반전max.21667/global.35341. 이표본에서방향민감도중요/후보화질민감도작음 NOT eventaccuracy개선. groupbalanced진단 별도저장; correctness/CI/independenttest/추적/임상/시간경계/탭검증X.

새 mirror_pair_candidate.json 원본·반전평균추론후보(24선택창only) 분리. 방향쌍대칭은수식특성 NOT맞는정답증거/전체영상성능. v4고정두모델점수/검토화면/평가계약미변경,후보운영승격X/임계튜닝X. investigation_queue6항목은case당최우선내부조사,자동정답/위험점수/학습허가아님. blind전문가payload 예측공개X. 전문가결과metricsnull유지.

C/D각296data+27torch=323관련tests. D완료cache추가encoder0/headupdate0/score/reportexact. 이전publicrawreviewbundle·두모델·privatepredictions·pendingeval SHA 보존. docs/heel_event_stability_v5.md/figure/receipts 설치, 아래기록보존. 다음은전문가JSON제공시먼저검증; 학습방향은좌우반전증강·일관성학습을기존동일용량/steps와대조하되학습용/평가용변형분리 및원본반전평균후보도대조. 독립라벨없이최고모델확정X. 사용자다음승인후별도단계진행.

'''
    history = old_resume[len(marker):].lstrip(b'\r\n')
    (root/'RESUME.md').write_bytes(marker+b'\n\n'+entry.encode('utf-8')+history)
    write(output/'deployment_receipt.json',dict(status='development_stability_probe_installed_not_production',
          data_tests_C=296,data_tests_D=296,model_tests_C=27,model_tests_D=27,
          original_encoder_examples=511,cached_new_encoder_examples=0,new_optimizer_steps=0,
          selected_windows=24,source_groups=5,variants=3,original_feature_repeat_max_abs_error=0.0,
          cached_score_and_report_exact=True,human_reference_accuracy=None,
          confidence_calibrated=False,candidate_promoted=False,production_alerts=0,
          prior_review_packet_and_scores_unchanged=True,protected_unchanged=protected,copied=copied,
          resume_previous_sha256=resume_sha,resume_history_preserved=True))
    print('Stability phase installed; C/D323 tests; protected review unchanged; no GT/accuracy/alert claim')


if __name__ == '__main__':
    install()
