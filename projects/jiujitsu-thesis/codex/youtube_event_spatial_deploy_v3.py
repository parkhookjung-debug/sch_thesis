"""Install the spatial ablation separately and retain all previous review/model history."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from heel_hook_rgb_deploy_v1 import MODULES
from youtube_event_deploy_v1 import run
from youtube_event_spatial_data_v3 import prepare

FILES = ('youtube_event_spatial_v3.py', 'youtube_event_fine_features_v3.py',
         'youtube_event_spatial_model_v3.py', 'youtube_event_spatial_data_v3.py',
         'youtube_event_spatial_train_v3.py', 'youtube_event_coarse_control_v3.py',
         'youtube_event_spatial_transfer_v3.py', 'youtube_event_spatial_resume_v3.py',
         'youtube_event_spatial_report_v3.py', 'youtube_event_spatial_deploy_v3.py',
         'test_youtube_event_spatial_v3.py', 'test_youtube_event_spatial_model_v3.py',
         'test_youtube_event_coarse_control_v3.py')
DIRECTORIES = ('inputs', 'features', 'training', 'coarse_uniform_control', 'transfer', 'resume_check', 'reports')


def install():
    stage = Path(__file__).resolve().parent
    root = Path('D:/Assign/JIUJITSU')
    tools = root / 'tools/two_athlete'
    source = stage / 'output/youtube_event_spatial_v3'
    output = root / 'data/derived/two_athlete/youtube_event_spatial_v3'
    if (output / 'deployment_receipt.json').exists():
        raise ValueError('Completed spatial experiment exists; preserve it')
    protected = read(source / 'inputs/plan.json')['protected_before']
    if any(sha(Path(p)) != h for p, h in protected.items()):
        raise ValueError('Prior review/model changed before installation')
    old_resume = (root / 'RESUME.md').read_bytes()
    resume_sha = sha(root / 'RESUME.md')
    copied = {}
    for name in FILES:
        target = tools / name
        copy_checked(stage / name, target)
        copied[str(target.relative_to(root))] = sha(target)
    for directory in DIRECTORIES:
        for path in sorted((source / directory).rglob('*')):
            if path.is_file():
                if path.suffix in ('.partial', '.lock'):
                    raise ValueError('Unfinished artifact')
                target = output / path.relative_to(source)
                copy_checked(path, target)
                copied[str(target.relative_to(root))] = sha(target)
    doc = root / 'docs/youtube_event_spatial_v3.md'
    copy_checked(stage / 'youtube_event_spatial_v3.md', doc)
    python = root / '.venv-maskpose/Scripts/python.exe'
    tracking = root / '.venv-tracking/Scripts/python.exe'
    for label, cwd in (('C', stage), ('D', tools)):
        text = run([python, '-B', '-m', 'unittest', 'test_heel_hook_event_learning_v1',
                    'test_heel_hook_event_learning_prepare_v1', 'test_heel_hook_rgb_tiles_v1',
                    'test_heel_hook_regions_v1', 'test_youtube_event_weak_v1',
                    'test_youtube_event_diversity_v2', 'test_youtube_event_decode_v2',
                    'test_youtube_event_spatial_v3', *MODULES], cwd, output / f'data_tests_{label}.txt')
        if 'Ran 267 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected data regression result')
        text = run([tracking, '-B', '-m', 'unittest', 'test_heel_hook_event_model_v1',
                    'test_youtube_event_weak_model_v1', 'test_youtube_event_diversity_model_v2',
                    'test_youtube_event_spatial_model_v3', 'test_youtube_event_coarse_control_v3'],
                   cwd, output / f'model_tests_{label}.txt')
        if 'Ran 27 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected model regression result')
    fresh_inputs = prepare(output / 'fresh_D_contract')
    if read(fresh_inputs / 'receipt.json') != read(output / 'inputs/receipt.json'):
        raise ValueError('Fresh source/label/geometry contract differs')
    for name, digest in read(fresh_inputs / 'receipt.json')['files'].items():
        if sha(fresh_inputs / name) != digest:
            raise ValueError('Fresh contract artifact changed')
    for dataset in ('tutorial', 'competition'):
        text = run([tracking, '-B', tools / 'youtube_event_fine_features_v3.py', '--dataset', dataset,
                    '--output', output / 'features' / dataset], tools, output / f'cached_encoder_{dataset}_D.txt')
        if "'new_encoder_examples_this_run': 0" not in text:
            raise ValueError('Completed region cache replay did new encoder work')
    text = run([tracking, '-B', tools / 'youtube_event_spatial_train_v3.py', '--phase', output],
               tools, output / 'cached_training_D.txt')
    if "'new_optimizer_steps_this_run': 0" not in text:
        raise ValueError('Completed spatial training replay did new updates')
    text = run([tracking, '-B', tools / 'youtube_event_coarse_control_v3.py', '--phase', output],
               tools, output / 'cached_control_D.txt')
    if "'new_control_optimizer_steps_this_run': 0" not in text:
        raise ValueError('Completed control replay did new updates')
    run([tracking, '-B', tools / 'youtube_event_spatial_transfer_v3.py', '--phase', output],
        tools, output / 'cached_transfer_D.txt')
    run([tracking, '-B', tools / 'youtube_event_spatial_resume_v3.py', '--phase', output,
         '--output', output / 'resume_check'], tools, output / 'cached_resume_D.txt')
    fresh_resume = output / 'fresh_D_resume'
    run([tracking, '-B', tools / 'youtube_event_spatial_resume_v3.py', '--phase', output,
         '--output', fresh_resume], tools, output / 'fresh_resume_D.txt')
    if not read(fresh_resume / 'resume_verification.json')['model_scores_attention_exact']:
        raise ValueError('Fresh spatial restart differs')
    run([python, '-B', tools / 'youtube_event_spatial_report_v3.py', '--phase', output],
        tools, output / 'cached_report_D.txt')
    if any(sha(root / p) != h for p, h in copied.items()):
        raise ValueError('Copied frozen artifact changed')
    if any(sha(Path(p)) != h for p, h in protected.items()):
        raise ValueError('Previous reviews/model changed after installation')
    if sha(root / 'RESUME.md') != resume_sha:
        raise ValueError('Concurrent resume edit')
    marker = '# 다음 작업 재개 지점'.encode('utf-8')
    if not old_resume.startswith(marker):
        raise ValueError('Unexpected resume header')
    entry = '''## 2026-10-05: 공간 영역 크기·학습형 중요도와 효율 대조

사용자 “다음” 승인. youtube_event_spatial_v3 설치. 기존5유튜브/304창/약한양성36/음성54/unknown214·출처분리유지, 새라벨/좌표답지/영상0. prior labels unchanged notexpertGT,자료가이미development사용됐으므로held-source진단NOTindependenttest. 권리미확정시합74창은추론only/학습제외.

전체화면+영역pool0.5:0.5결합/windowreset. 기존coarse320x240 6views 재사용, fine160x120 overlap40px 20views 추가. frozenR3D tutorial6100+competition1500=실제7600 encoderexamples(각repeat20포함),repeat오차0/encodertraining0. feature벽시계120.4+29.2초는취득·학습제외notrealtime시스템지연. coarseattention/fineuniform/fineattention 같은60steps 각3fold=540weakupdates; 원결과후효과분리를위해coarseuniform3fold대조군추가180, post-initial 추가명시/튜닝X. 원총12models720steps. C step45resume15+Dfresh15=>phase총750검증포함. uniform22884/attention31101params; coarse/fineattention동일params,uniform과attention동일용량주장X. ICML2018 Ilse etal gatedMIL집계식참고,우리R3D/온도.25/context/약한영상라벨변형이며논문전체재현X.

제외Battle AIweakBCE 기존global.837→coarseuniform.628/coarseatt.667/fineuniform.673/fineatt.675. 제외Strong .676→.517/.522/.558/.554. coarseuniform약한양성/음성mean Battle.334/.201,Strong.250/.126. 방향개선은개발추정라벨일치only,실제eventaccuracy/FPR/recall없음. coarseuniform은기존특징재사용/같은22884params라현재효율후보,최고검출기확정X/운영승격X. allsourcefineattention entropy2.9947(max2.9957),coarse1.7910(max1.7918)거의uniform/설정기준distinct0/304. 손·뒤꿈치위치인식성공X. raw+weightspreview에semanticbbox없음,우선순위평탄함표시. 세예시는developer nonblind 고정시각not평가GT.

기존시합74창coarseuniform최대Polaris.532/Tononfinish.302/guard.445, 이전global.725/.375/.444. fineatt.506/.166/.114. 점수상승감소NOT탐지성공/실패,독립그립탭GT없음. 안내0/tapnull/임상위험라벨0. 1.28offlinefuturewindow 실시간사전예방주장X. 선수ID/무릎발목trackingaccuracy개선을이번head실험으로주장X.

C/D각267data+27torch=294관련tests. D새source/labels/geometry입력계약exact,기존pixel/PTS SHA검증·fine완료cache추가encoder0,main/control재개추가optimizer0,transfer/reportexact. C/D step45 fineatt 재개15씩weights/scores/attention exact. 보호26기존답안·모델SHA보존. docs/youtube_event_spatial_v3.md,phase코드/모델/그림/receipt 저장. 아래과거기록보존.

다음은현재효율후보coarseuniform고정하고명확한그립/혼동다른발관절기/unknown을독립최소사건기준으로평가. 사용자매프레임좌표답지요구X. 손발전용검출/접촉관계전용학습은위치/관계자료필요별도후보;평탄한attention을localization이라포장X. 사용자다음승인후진행.

'''
    history = old_resume[len(marker):].lstrip(b'\r\n')
    (root / 'RESUME.md').write_bytes(marker + b'\n\n' + entry.encode('utf-8') + history)
    write(output / 'deployment_receipt.json', dict(status='spatial_weak_ablation_installed_not_production',
          data_tests_C=267, data_tests_D=267, model_tests_C=27, model_tests_D=27,
          fresh_input_contract_exact=True, cached_encoder_new_examples=0, cached_training_new_steps=0,
          cached_control_new_steps=0, fresh_resume_models_scores_attention_exact=True,
          original_encoder_examples=7600, original_fitted_models=12,
          original_weak_optimizer_steps=720, resume_steps_C=15, resume_steps_D_fresh=15,
          total_weak_optimizer_steps_including_verification=750,
          input_windows=304, weak_positive=36, weak_negative=54, unknown=214,
          independent_accuracy=None, semantic_part_localization_accuracy=None,
          calibrated=False, trained_tap=False, production_model_promoted=False, notifications=[],
          coarse_uniform_control_added_after_initial_results=True, protected_unchanged=protected,
          copied=copied, doc_sha256=sha(doc), resume_previous_sha256=resume_sha, resume_history_preserved=True))
    print('Spatial phase installed; C/D294tests; exact cache/restart; previous states protected; no accuracy/localization claims')


if __name__ == '__main__':
    install()
