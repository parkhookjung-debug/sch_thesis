"""Deploy a separate offline reference packet; preserve prior models and reviews."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from heel_hook_rgb_deploy_v1 import MODULES
from youtube_event_deploy_v1 import run

FILES = ('heel_event_reference_prepare_v4.py', 'heel_event_reference_v4.py',
         'heel_event_reference_bundle_v4.py', 'heel_event_reference_predict_v4.py',
         'heel_event_reference_evaluate_v4.py', 'heel_event_reference_verify_v4.py',
         'heel_event_reference_qa_v4.cjs', 'test_heel_event_reference_v4.py',
         'heel_event_reference_deploy_v4.py')
DIRECTORIES = ('screening', 'packet', 'inputs', 'features', 'private_predictions',
               'review_v2', 'qa_C', 'evaluation_pending')
DATA_TESTS = ('test_heel_hook_event_learning_v1', 'test_heel_hook_event_learning_prepare_v1',
              'test_heel_hook_rgb_tiles_v1', 'test_heel_hook_regions_v1',
              'test_youtube_event_weak_v1', 'test_youtube_event_diversity_v2',
              'test_youtube_event_decode_v2', 'test_youtube_event_spatial_v3',
              'test_heel_event_reference_v4', *MODULES)
MODEL_TESTS = ('test_heel_hook_event_model_v1', 'test_youtube_event_weak_model_v1',
               'test_youtube_event_diversity_model_v2', 'test_youtube_event_spatial_model_v3',
               'test_youtube_event_coarse_control_v3')


def install():
    stage = Path(__file__).resolve().parent
    root = Path('D:/Assign/JIUJITSU')
    tools = root / 'tools/two_athlete'
    source = stage / 'output/heel_event_reference_v4'
    output = root / 'data/derived/two_athlete/heel_event_reference_v4'
    if (output / 'deployment_receipt.json').exists():
        raise ValueError('Completed phase exists; preserve it')
    protected = read(source / 'inputs/plan.json')['protected_before']
    if any(sha(Path(p)) != h for p, h in protected.items()):
        raise ValueError('Previous review/model changed before installation')
    old_resume = (root / 'RESUME.md').read_bytes()
    resume_sha = sha(root / 'RESUME.md')
    copied = {}

    def copy(src, target):
        copy_checked(src, target)
        copied[str(target.relative_to(root))] = sha(target)

    for name in FILES:
        copy(stage / name, tools / name)
    for path in sorted((stage / 'heel_event_reference_app_v4').glob('*')):
        if path.is_file():
            copy(path, tools / 'heel_event_reference_app_v4' / path.name)
    for directory in DIRECTORIES:
        for path in sorted((source / directory).rglob('*')):
            if path.is_file():
                if path.suffix in ('.partial', '.lock'):
                    raise ValueError('Unfinished artifact')
                copy(path, output / path.relative_to(source))
    for name in ('approved_ranges.json', 'private_manifest.json', 'bundle_receipt.json',
                 'review_v2_bundle_receipt.json'):
        copy(source / name, output / name)
    doc = root / 'docs/heel_event_reference_v4.md'
    copy(stage / 'heel_event_reference_v4.md', doc)
    python = root / '.venv-maskpose/Scripts/python.exe'
    tracking = root / '.venv-tracking/Scripts/python.exe'
    for label, cwd in (('C', stage), ('D', tools)):
        text = run([python, '-B', '-m', 'unittest', *DATA_TESTS], cwd, output / f'data_tests_{label}.txt')
        if 'Ran 282 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected data regression result')
        text = run([tracking, '-B', '-m', 'unittest', *MODEL_TESTS], cwd, output / f'model_tests_{label}.txt')
        if 'Ran 27 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected model regression result')
    text = run([tracking, '-B', tools / 'youtube_event_features_v1.py', '--inputs', output / 'inputs',
                '--output', output / 'features'], tools, output / 'cached_features_D.txt')
    if "'new_encoder_examples_this_run': 0" not in text:
        raise ValueError('Completed cache replay did new encoder work')
    run([tracking, '-B', tools / 'heel_event_reference_predict_v4.py', '--phase', output],
        tools, output / 'prediction_replay_D.txt')
    run([python, '-B', tools / 'heel_event_reference_bundle_v4.py', '--phase', output],
        tools, output / 'bundle_replay_D.txt')
    run([python, '-B', tools / 'heel_event_reference_evaluate_v4.py', '--phase', output,
         '--output', output / 'evaluation_pending'], tools, output / 'evaluation_replay_D.txt')
    run([root.parent.parent / 'node.exe', tools / 'heel_event_reference_qa_v4.cjs', output,
         output / 'qa_D'], tools, output / 'offline_browser_qa_D.txt')
    run([python, '-B', tools / 'heel_event_reference_verify_v4.py', '--phase', output,
         '--qa-name', 'qa_D'], tools, output / 'qa_isolation_D.txt')
    if any(sha(root / p) != h for p, h in copied.items()):
        raise ValueError('Copied frozen artifacts changed')
    if any(sha(Path(p)) != h for p, h in protected.items()):
        raise ValueError('Previous reviews/models changed after installation')
    if sha(root / 'RESUME.md') != resume_sha:
        raise ValueError('Concurrent resume edit')
    marker = '# 다음 작업 재개 지점'.encode('utf-8')
    if not old_resume.startswith(marker):
        raise ValueError('Unexpected resume header')
    entry = '''## 2026-10-05: 좌표 없는 오프라인 힐 그립·탭 최소 사건 검토

사용자 다음 승인. heel_event_reference_v4 별도 설치. 현재 coarseuniform6와 이전 global window-reset all-source checkpoint를 전문가 답안 전 SHA 고정. 원본5출처/6사례 약41.96초, 시합3사례와 혼동·가림 사례. 같은 Tonon 시합2사례 동일출처group, 이미development사용출처라 NOT independenttest. Tonon466~478초 스크리닝 후 심판진입 종료맥락 제외466~469초로 단축; 전문가/새모델답 전 approved_ranges에 기록. 권리/배경사람/엄격two-only 인증X. 원본native PTS/framecount 확인, 검토MP4 시각오차<=.002초. 입력원본PNG/112창; frozen R3D actual791examples(112*7+7repeat), encodertraining0/headupdates0. Dcache추가examples0, 두후보예측exact. 점수 private_predictions, reviewerpayload scores/titles없음. threshold.5/maxclipscore 답전 고정 미보정 개발rule NOT 운영경고.

최종 review_v2/index.html standalone local HTML, 서버불필요. 서로다른 전문가 각6클립 grip/tap 선택, positiveheel/leg evidence2checks; optionalinterval/taptimes/notes, 좌표/프레임별coverage요구X. reviewer1/2 순서다름/blankinitial/localStorage/reload/export/stale-tab refusal. 자기보고 자격/독립선언; 브라우저저장 인증X/보안ID분리X. AI예측노출·동일이름·미완료는 reference막음. unknown/disagreement 음성변환X. 합의해도 provisionalclipreference NOT independentlyverifiedGT/temporalGT. 탭모델untrained, 그립≠부상, 예방/실시간/임상주장X. 실제전문가답0/metricsnull/운영경고0.

C/D각282data+27torch=309관련tests. offlineQA6videosdecode/desktopmobile/reviewerreload/export/incompleteblocking/staletab/외부HTTP0 통과. QA답안 qa_fixture=True와 QA접두사, 일반검증거부 확인. 실제annotation폴더 생성/가짜전문가답안입력X. 기존답안·모델보호SHA유지. docs/heel_event_reference_v4.md와 deployment_receipt 보관, 아래기록보존.

다음은서로다른전문가2명이 review_v2 검토후 내보낸JSON파일경로 제공. validate provenance/QA거부/자기보고blind확인→일치가능 grip positive+negative 모두있을때만 고정두후보 descriptive개발 confusion/F1/recall 비교. 현재독립정확도null이며 새모델학습/최고성능주장X. 같은자료사후threshold선택을독립성능으로포장X. 사용자의검토나다음승인후 진행.

'''
    history = old_resume[len(marker):].lstrip(b'\r\n')
    (root / 'RESUME.md').write_bytes(marker + b'\n\n' + entry.encode('utf-8') + history)
    write(output / 'deployment_receipt.json', dict(status='offline_development_reference_ready_awaiting_humans',
          data_tests_C=282, data_tests_D=282, model_tests_C=27, model_tests_D=27,
          original_encoder_examples=791, cached_new_encoder_examples=0, new_optimizer_steps=0,
          frozen_prediction_replay_exact=True, offline_bundle_replay_exact=True,
          clips=6, source_groups=5, windows=112, human_reviews_received=0, independent_accuracy=None,
          temporal_event_accuracy=None, trained_tap=False, production_alerts=0,
          production_model_promoted=False, qa_answers_rejected=True,
          offline_browser_qa_D_sha256=sha(output / 'qa_D/qa_receipt.json'),
          protected_unchanged=protected, copied=copied, doc_sha256=sha(doc),
          resume_previous_sha256=resume_sha, resume_history_preserved=True))
    print('Offline review installed; C/D309 tests; no human answers yet; no training or accuracy claim')


if __name__ == '__main__':
    install()
