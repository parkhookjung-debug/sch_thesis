"""Install a separate weak pilot; verify copies, replay and restart without GT promotion."""
from pathlib import Path
import re
import subprocess
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from heel_hook_rgb_deploy_v1 import MODULES

FILES = ('youtube_event_intake_v1.py', 'youtube_event_screen_v1.py',
         'youtube_event_weak_v1.py', 'youtube_event_weak_labels_v1.json',
         'youtube_event_weak_prepare_v1.py', 'youtube_event_clock_v2.py',
         'youtube_event_features_v1.py', 'youtube_event_train_v1.py',
         'youtube_event_resume_verify_v1.py', 'youtube_event_transfer_v1.py',
         'youtube_event_report_v1.py', 'youtube_event_deploy_v1.py',
         'test_youtube_event_weak_v1.py', 'test_youtube_event_weak_model_v1.py')
DIRECTORIES = ('intake', 'screen', 'dense_first', 'dense_second', 'inputs',
               'inputs_native', 'features', 'training', 'resume_check', 'transfer', 'reports')


def run(command, cwd, log):
    result = subprocess.run([str(v) for v in command], cwd=cwd, capture_output=True,
                            text=True, encoding='utf-8', errors='replace', timeout=600)
    text = result.stdout + result.stderr
    log.write_text(text, encoding='utf-8')
    if result.returncode:
        raise ValueError('Command failed; see ' + str(log))
    print(log.name + ': ' + text.strip()[-220:], flush=True)
    return text


def install():
    stage = Path(__file__).resolve().parent
    root = Path('D:/Assign/JIUJITSU')
    tools = root / 'tools/two_athlete'
    source = stage / 'output/youtube_event_weak_v1'
    output = root / 'data/derived/two_athlete/youtube_event_weak_v1'
    if (output / 'deployment_receipt.json').exists():
        raise ValueError('Phase already installed; preserve completed experiment')
    protected = read(source / 'inputs_native/plan.json')['protected_before']
    if any(sha(Path(p)) != h for p, h in protected.items()):
        raise ValueError('Existing review/model changed before installation')
    old_resume = (root / 'RESUME.md').read_bytes()
    resume_sha = sha(root / 'RESUME.md')
    copied = {}
    for name in FILES:
        target = tools / name
        copy_checked(stage / name, target)
        copied[str(target.relative_to(root))] = sha(target)
    for directory in DIRECTORIES:
        for file in sorted((source / directory).rglob('*')):
            if file.is_file():
                if file.suffix in ('.partial', '.lock'):
                    raise ValueError('Unfinished artifact: ' + str(file))
                target = output / file.relative_to(source)
                copy_checked(file, target)
                copied[str(target.relative_to(root))] = sha(target)
    doc = root / 'docs/youtube_event_weak_v1.md'
    copy_checked(stage / 'youtube_event_weak_v1.md', doc)
    python = root / '.venv-maskpose/Scripts/python.exe'
    tracking = root / '.venv-tracking/Scripts/python.exe'
    intake_python = root / '.venv/Scripts/python.exe'
    for label, cwd in (('C', stage), ('D', tools)):
        text = run([python, '-B', '-m', 'unittest', 'test_heel_hook_event_learning_v1',
                    'test_heel_hook_event_learning_prepare_v1', 'test_heel_hook_rgb_tiles_v1',
                    'test_heel_hook_regions_v1', 'test_youtube_event_weak_v1', *MODULES],
                   cwd, output / f'data_tests_{label}.txt')
        if 'Ran 250 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected data regression result')
        text = run([tracking, '-B', '-m', 'unittest', 'test_heel_hook_event_model_v1',
                    'test_youtube_event_weak_model_v1'], cwd, output / f'model_tests_{label}.txt')
        if 'Ran 10 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected model regression result')
    run([intake_python, '-B', tools / 'youtube_event_intake_v1.py', '--output', output / 'intake'],
        tools, output / 'cached_intake_D.txt')
    fresh_raw, fresh_native = output / 'fresh_D_inputs_raw', output / 'fresh_D_inputs_native'
    if not fresh_raw.exists():
        run([python, '-B', tools / 'youtube_event_weak_prepare_v1.py',
             '--intake', output / 'intake', '--screens', output / 'screen', '--output', fresh_raw],
            tools, output / 'fresh_prepare_D.txt')
    if not fresh_native.exists():
        run([python, '-B', tools / 'youtube_event_clock_v2.py', '--source', fresh_raw, '--output', fresh_native],
            tools, output / 'fresh_clock_D.txt')
    if read(fresh_native / 'receipt.json') != read(output / 'inputs_native/receipt.json'):
        raise ValueError('C/D source frames or native clock rebuild differs')
    for relative, digest in read(fresh_native / 'receipt.json')['files'].items():
        if sha(fresh_native / relative) != digest:
            raise ValueError('Fresh native artifact changed')
    text = run([tracking, '-B', tools / 'youtube_event_features_v1.py', '--inputs', output / 'inputs_native',
                '--output', output / 'features'], tools, output / 'cached_encoder_D.txt')
    if "'new_encoder_examples_this_run': 0" not in text:
        raise ValueError('Completed encoder replay did new inference')
    text = run([tracking, '-B', tools / 'youtube_event_train_v1.py', '--inputs', output / 'inputs_native',
                '--features', output / 'features', '--output', output / 'training'],
               tools, output / 'cached_training_D.txt')
    if "'new_weak_optimizer_steps_this_run': 0" not in text:
        raise ValueError('Completed training replay did new optimization')
    run([tracking, '-B', tools / 'youtube_event_transfer_v1.py', '--training', output / 'training',
         '--output', output / 'transfer'], tools, output / 'cached_transfer_D.txt')
    resume_output = output / 'fresh_D_resume'
    text = run([tracking, '-B', tools / 'youtube_event_resume_verify_v1.py', '--inputs', output / 'inputs_native',
                '--features', output / 'features', '--training', output / 'training', '--output', resume_output],
               tools, output / 'fresh_resume_D.txt')
    match = re.search(r"'new_weak_optimizer_steps_this_run': (\d+)", text)
    if not match:
        raise ValueError('Missing actual resume update count')
    actual_resume_steps = int(match.group(1))
    if actual_resume_steps not in (0, 90):
        raise ValueError('Unexpected resume work')
    if not read(resume_output / 'resume_verification.json')['parameters_and_scores_exact']:
        raise ValueError('Real-video resume differs')
    run([python, '-B', tools / 'youtube_event_report_v1.py', '--phase', output, '--output', output / 'reports'],
        tools, output / 'cached_report_D.txt')
    if any(sha(root / p) != h for p, h in copied.items()):
        raise ValueError('Frozen copied artifact changed')
    if any(sha(Path(p)) != h for p, h in protected.items()):
        raise ValueError('Existing review/model changed after installation')
    if sha(root / 'RESUME.md') != resume_sha:
        raise ValueError('Concurrent resume edit; reconcile before updating')
    marker = '# 다음 작업 재개 지점'.encode('utf-8')
    if not old_resume.startswith(marker):
        raise ValueError('Unexpected resume header')
    entry = '''## 2026-10-05: 실제 유튜브 교육 영상으로 그립 후보 약한 학습 실행

사용자 “이어서 해봐 근데 그냥 유튜브 영상을 써” 승인. youtube_event_weak_v1 별도 설치. OB5Z-2nZnzg(Strong For Life Method), 7v9tVMKWzz4(Cobrinha) 공개 CC Attribution reuse 신호와 제목/게시자/URL/SHA 보관. 저작권 관계 독립 인증 아님, 로그인/쿠키/우회 없음, 원본/모델 외부 배포 없음. 첫 영상 메타데이터40s vs 실제PTS82.149s/검은후반부 제외, 선택구간23.5s전 raw시각확인. 배경다른pair존재로 exactly-two-person 평가자료 아님. 세로영상비율패딩 보존.

실제 64창, 같은원본2회시연42창(one train group)+Cobrinha22창 unlabeled probe. 모델점수전고정 AI추정 양성9/음성21, 나머지34 unknown. heel detail 불명확해 다른footgrip일수있음. 전문가GT아님. weak0.35설정, unknown을negative승격X, tap/entry/release손실마스크/출력보류. frozen R3D18 실제455encoderexamples(448+repeat7), repeat error0, CNN optimizer0. RGB512 GRU22884params / RGBdense1024 GRU39268 / shuffledcontrol22884 각각60Adamsteps=원180(정상120/대조60). real YouTube weak head 학습 시작됨; 기존 strict expert GT gate는그대로. 선수/관절추적 인식률개선 학습아님.

약한학습손실 global0.239389→0.005312, dense0.246197→0.006588, shuffled0.240010→0.138574. 손실NOT독립정확도, 같은원본자세/배경/시간외우기가능. dense우월증거X/params다름. Cobrinha점수최대0.126/0.173은GT없어negative정확도아님. 기존시합개발74창 transfer: Tononfinish최대0.25/0.35, guard0.31/0.48, Polaris0.25/0.26. 독립eventGT없음/기존development자료, low score환경전이한계의심, recall/FPR계산X. calibratedfalse=>안내0, 탭모델없음, 임상부상/실시간예방효과주장X.

원학습180 + C step30재개90 + D새step30재개90=실제총360약한optimizer업데이트(검증포함), 최종각모델60단계 지문/점수exact. 캐시재개추가optimizer0/encoder0. C/D 각250data+10torch=260관련tests. Dfresh raw RGB/actualPTS clock 입력receipt exact. inherited schedule-age필드 inputs_native에서actualsourceage로정정, 원inputs보존. copied hashes/16기존답안·가중치보존. docs/youtube_event_weak_v1.md, data/derived/two_athlete/youtube_event_weak_v1 증빙/모델/비교그림. weakhead 별도보관, production 승격X. 아래과거기록보존.

다음은같은클립더학습/입력인프라추가만아닌 다른게시자·선수·각도의명확한heelgrip/혼동footlocks 자료확보와 source별분리. 자동약한라벨가능하나독립논문성능측정GT대체불가. 좌표답지다시요구X, 최소사건구간expert검토는정확도결론시필요. tap은별도실제탭관측자료/촘촘한시간분기필요. 사용자다음승인후진행.

'''
    history = old_resume[len(marker):].lstrip(b'\r\n')
    (root / 'RESUME.md').write_bytes(marker + b'\n\n' + entry.encode('utf-8') + history)
    write(output / 'deployment_receipt.json', dict(status='real_YouTube_weak_pilot_installed_not_production',
          data_tests_C=250, data_tests_D=250, model_tests_C=10, model_tests_D=10,
          fresh_native_input_rebuild_exact=True, completed_encoder_replay_new_examples=0,
          completed_training_replay_new_updates=0, fresh_D_resume_exact=True,
          original_weak_training_steps=180, original_normal_label_steps=120, original_control_steps=60,
          resume_verification_steps_C=90, resume_verification_steps_D=90,
          total_weak_optimizer_steps_including_verification=360,
          new_D_resume_steps_this_install_attempt=actual_resume_steps,
          encoder_examples_original=455, expert_GT_training_steps=0,
          source_training_groups=1, weak_positive_windows=9, weak_negative_windows=21,
          independent_accuracy=None, calibrated=False, trained_tap=False,
          production_model_promoted=False, notifications=[], copied=copied,
          prior_heads_and_weights_unchanged=protected, doc_sha256=sha(doc),
          resume_previous_sha256=resume_sha, resume_history_preserved=True))
    print('YouTube weak pilot installed; C/D260tests; source-clock and restart exact; no accuracy/clinical claims')


if __name__ == '__main__':
    install()
