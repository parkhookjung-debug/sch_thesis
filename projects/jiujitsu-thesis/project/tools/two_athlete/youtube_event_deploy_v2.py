"""Separate diversity experiment installation; preserve prior labels, models and history."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from heel_hook_rgb_deploy_v1 import MODULES
from youtube_event_deploy_v1 import run

FILES = ('youtube_event_intake_v2.py', 'youtube_event_sources_v2.py', 'youtube_event_weak_labels_v2.json',
         'youtube_event_decode_v2.py', 'youtube_event_prepare_v2.py', 'youtube_event_diversity_v2.py',
         'youtube_event_train_v2.py', 'youtube_event_transfer_v2.py', 'youtube_event_resume_v2.py',
         'youtube_event_report_v2.py', 'youtube_event_deploy_v2.py',
         'test_youtube_event_decode_v2.py', 'test_youtube_event_diversity_v2.py',
         'test_youtube_event_diversity_model_v2.py')
DIRECTORIES = ('intake', 'screen', 'dense_battle_first', 'dense_battle_second',
               'inputs', 'features', 'training', 'transfer', 'resume_check', 'reports')


def install():
    stage = Path(__file__).resolve().parent
    root = Path('D:/Assign/JIUJITSU')
    tools = root / 'tools/two_athlete'
    source = stage / 'output/youtube_event_diversity_v2'
    output = root / 'data/derived/two_athlete/youtube_event_diversity_v2'
    if (output / 'deployment_receipt.json').exists():
        raise ValueError('Completed phase exists; preserve it')
    protected = read(source / 'inputs/plan.json')['protected_before']
    if any(sha(Path(p)) != h for p, h in protected.items()):
        raise ValueError('Protected review or previous model changed')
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
                    raise ValueError('Incomplete artifact')
                target = output / path.relative_to(source)
                copy_checked(path, target)
                copied[str(target.relative_to(root))] = sha(target)
    copy_checked(source / 'source_inventory.json', output / 'source_inventory.json')
    copied[str((output / 'source_inventory.json').relative_to(root))] = sha(output / 'source_inventory.json')
    doc = root / 'docs/youtube_event_diversity_v2.md'
    copy_checked(stage / 'youtube_event_diversity_v2.md', doc)
    python = root / '.venv-maskpose/Scripts/python.exe'
    tracking = root / '.venv-tracking/Scripts/python.exe'
    intake_python = root / '.venv/Scripts/python.exe'
    for label, cwd in (('C', stage), ('D', tools)):
        text = run([python, '-B', '-m', 'unittest', 'test_heel_hook_event_learning_v1',
                    'test_heel_hook_event_learning_prepare_v1', 'test_heel_hook_rgb_tiles_v1',
                    'test_heel_hook_regions_v1', 'test_youtube_event_weak_v1',
                    'test_youtube_event_diversity_v2', 'test_youtube_event_decode_v2', *MODULES],
                   cwd, output / f'data_tests_{label}.txt')
        if 'Ran 262 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected data regression result')
        text = run([tracking, '-B', '-m', 'unittest', 'test_heel_hook_event_model_v1',
                    'test_youtube_event_weak_model_v1', 'test_youtube_event_diversity_model_v2'],
                   cwd, output / f'model_tests_{label}.txt')
        if 'Ran 15 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected model regression result')
    run([intake_python, '-B', tools / 'youtube_event_intake_v2.py', '--output', output / 'intake'],
        tools, output / 'cached_intake_D.txt')
    fresh = output / 'fresh_D_inputs'
    if not fresh.exists():
        run([python, '-B', tools / 'youtube_event_prepare_v2.py', '--phase', output, '--output', fresh],
            tools, output / 'fresh_prepare_D.txt')
    if read(fresh / 'receipt.json') != read(output / 'inputs/receipt.json'):
        raise ValueError('C/D native frame/label/group rebuild differs')
    for name, digest in read(fresh / 'receipt.json')['files'].items():
        if sha(fresh / name) != digest:
            raise ValueError('Fresh input artifact changed')
    text = run([tracking, '-B', tools / 'youtube_event_features_v1.py', '--inputs', output / 'inputs',
                '--output', output / 'features'], tools, output / 'cached_encoder_D.txt')
    if "'new_encoder_examples_this_run': 0" not in text:
        raise ValueError('Completed encoder replay did new inference')
    text = run([tracking, '-B', tools / 'youtube_event_train_v2.py', '--inputs', output / 'inputs',
                '--features', output / 'features', '--output', output / 'training'],
               tools, output / 'cached_training_D.txt')
    if "'new_optimizer_steps_this_run': 0" not in text:
        raise ValueError('Completed weak training replay did new updates')
    run([tracking, '-B', tools / 'youtube_event_transfer_v2.py', '--training', output / 'training',
         '--output', output / 'transfer'], tools, output / 'cached_transfer_D.txt')
    run([tracking, '-B', tools / 'youtube_event_resume_v2.py', '--inputs', output / 'inputs',
         '--features', output / 'features', '--training', output / 'training', '--output', output / 'resume_check'],
        tools, output / 'cached_resume_D.txt')
    fresh_resume = output / 'fresh_D_resume'
    run([tracking, '-B', tools / 'youtube_event_resume_v2.py', '--inputs', output / 'inputs',
         '--features', output / 'features', '--training', output / 'training', '--output', fresh_resume],
        tools, output / 'fresh_resume_D.txt')
    if not read(fresh_resume / 'resume_verification.json')['parameter_and_scores_exact']:
        raise ValueError('Step45 restart differs')
    run([python, '-B', tools / 'youtube_event_report_v2.py', '--phase', output, '--output', output / 'reports'],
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
    entry = '''## 2026-10-05: 유튜브 출처 다양화·동일 용량 사건 학습 비교

사용자 “다음으로 해봐” 승인. youtube_event_diversity_v2 설치. 새 CC Attribution 신호 영상 NltrDyH8PLQ(heel setup144s), ezlxJG2AA4E(kneebar74s), RLfzQWYDT78(practice66s) 실제 확보. 게시자 BattleBeetle/DanTheWolfman 제목/URL/license/SHA 보관, 권리 관계 독립 인증X/우회X/외부재배포X. 기존2영상합쳐5원본/4출처그룹. Battle두영상 같은선수/배경/세션그룹으로연결, 반복을독립경기로세지않음. 배경관람자로exactly-two-person recognition benchmark아님.

모델점수전 raw4s+heel dense0.5s 시각확인,304창/약한양성36/음성54/unknown214. exact lock semantics 불확실AI추정 notexpertGT, tap/entry/release미학습. Dan 발가림 unknown/probe, kneebar제목만으로음성라벨X. 이전약한구간유지. 큰FFmpeg select식 OOM실패 C inputs_raw보존, 새native arithmetic-run압축/48term분할추출기로정확한원본번호/PTS유지. 정상inputs만설치.

frozen R3D18 실제2135encoderexamples(304x7+repeat7), repeat오차0, encodertraining0. globalRGB512/hidden32/22884params 동일3arm Sequence/WindowReset/ResetCrossSource,seed721/60step고정. group별평균loss,contrast계수.02/cosmargin.2 결과전고정. 한출처제외2진단+allsource1학습,1domain의crosscontrast0모델2개는Resetalias로중복최적화생략. 실제7모델x60=420weakAdamsteps. C step45resume15+Dfresh15=>phase총450(검증포함). 기존v1모델3개보호,새head별도저장/운영승격X.

제외Battle 약한labelBCE Sequence.967786 vs Reset.836728,Reset양성mean.234719/음성.250080. 제외Strong BCE1.183141 vs.675671,Reset양성.187106/음성.194837. BCE낮아져도양음성분리안됨=>generalization개선결론X. allsource fit .005335/.010097/.010659는AI약한학습lossnotaccuracy. CrossSource와Reset거의같음,대조학습이득미입증. 기존시합개발74창: Polaris최대old.25→Reset/Cross.72,Tononfinishold.25→.38/.36. 점수상승NOT탐지성공,독립eventGT없어FPR/recall계산X. safe_notification보류/안내0/tapnull/부상실시간예방효과주장X.

CoLA arxiv2103.16392, DCC CVPR2022 authorpdf(tianyu-yang.com/resources/dcc.pdf) 원문확인: 영상조각/영상간비교·라벨잡음아이디어참고only,전체논문/메모리뱅크/마이닝재현X/논문성능차용X. 우리구간AI라벨은video-level supervision과다름.

C/D각262data+15torch=277관련tests. Dfresh전체nativeframes/labels/groups receipts exact,완료encoder추가0/학습추가0,transfer/report exact,step45 재개weights/scoresexact. 보호19기존답안·가중치SHA보존. docs/youtube_event_diversity_v2.md 및 phase 그림/JSON/체크포인트/영수증보관. 사용자좌표답지요구X. 아래과거기록보존.

다음우선순위는무작정더학습아닌 실제손-뒤꿈치공간특징과다른관절기마무리혼동구분,독립최소사건구간검토확보. 학습출처2그룹만으로최고방법선정X. 단일카메라offline초심유지,선수ID/무릎발목인식률개선을이번head실험으로주장X. 사용자다음승인후진행.

'''
    history = old_resume[len(marker):].lstrip(b'\r\n')
    (root / 'RESUME.md').write_bytes(marker + b'\n\n' + entry.encode('utf-8') + history)
    write(output / 'deployment_receipt.json', dict(status='diversity_weak_development_comparison_installed_not_production',
          source_videos_total=5, source_groups_total=4, source_training_groups=2,
          windows=304, weak_positive=36, weak_negative=54, unknown_windows=214,
          data_tests_C=262, data_tests_D=262, model_tests_C=15, model_tests_D=15,
          fresh_native_input_rebuild_exact=True, completed_encoder_new_examples=0,
          completed_training_new_updates=0, fresh_resume_parameters_scores_exact=True,
          original_encoder_examples=2135, original_optimizer_steps=420, fitted_models=7,
          redundant_fold_contrast_runs_skipped=2, resume_optimizer_steps_C=15,
          resume_optimizer_steps_D_fresh=15, total_weak_optimizer_steps_including_verification=450,
          independent_accuracy=None, calibrated=False, trained_tap=False, notifications=[],
          production_model_promoted=False, copied=copied, protected_unchanged=protected,
          doc_sha256=sha(doc), resume_previous_sha256=resume_sha, resume_history_preserved=True))
    print('Diversity phase installed; C/D277tests; exact native rebuild/restart; no accuracy/clinical claims')


if __name__ == '__main__':
    install()
