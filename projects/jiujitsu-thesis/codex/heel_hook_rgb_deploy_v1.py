"""Install frozen RGB feature experiment, preserving all prior answers/models."""
from pathlib import Path
import subprocess
import numpy as np
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked


MODULES = (
    'test_heel_hook_rgb_features_v1', 'test_heel_hook_event_candidates_v2',
    'test_heel_setup_upper_pair_v1', 'test_heel_setup_review_result_v1',
    'test_heel_setup_launch_v1', 'test_heel_setup_video_v1',
    'test_small_expert_review_result_v1', 'test_small_expert_review_v1',
    'test_cross_model_temporal_v1', 'test_upper_duplicate_v1')
FILES = (
    'heel_hook_rgb_model_v1.py', 'heel_hook_rgb_features_v1.py',
    'heel_hook_rgb_probe_v1.py', 'heel_hook_rgb_analyze_v1.py',
    'heel_hook_rgb_preview_v1.py', 'test_heel_hook_rgb_features_v1.py',
    'heel_hook_rgb_deploy_v1.py')


def run(command, cwd, log):
    result = subprocess.run([str(x) for x in command], cwd=cwd,
                            capture_output=True, text=True, encoding='utf-8', errors='replace')
    log.write_text(result.stdout + result.stderr, encoding='utf-8')
    if result.returncode:
        raise ValueError('Command failed; see ' + str(log))
    return result.stdout + result.stderr


def deploy():
    stage = Path(__file__).resolve().parent
    root = Path('D:/Assign/JIUJITSU')
    tools = root / 'tools/two_athlete'
    inputs = root / 'data/derived/two_athlete/heel_hook_event_rebuild_v2'
    source = stage / 'output/heel_hook_rgb_probe_v1'
    output = root / 'data/derived/two_athlete/heel_hook_rgb_features_v1'
    model = root / 'data/derived/two_athlete/models/r3d18_kinetics400_v1'
    if (output / 'deployment_receipt.json').exists():
        raise ValueError('Phase already installed')
    plan = read(source / 'inference_plan.json')
    before = plan['protected_before']
    for name, digest in before.items():
        if sha(Path(name)) != digest:
            raise ValueError('Prior answer/model changed: ' + name)
    for name, digest in plan['code_hashes'].items():
        if sha(stage / name) != digest:
            raise ValueError('Frozen inference code changed')
    if sha(stage / 'upper_duplicate_v1.py') != sha(tools / 'upper_duplicate_v1.py'):
        raise ValueError('C/D shared helper differs')
    resume = root / 'RESUME.md'
    resume_bytes = resume.read_bytes()
    resume_digest = sha(resume)
    copied = {}
    for name in FILES:
        copy_checked(stage / name, tools / name)
        copied[str((tools / name).relative_to(root))] = sha(tools / name)
    for path in sorted(source.rglob('*')):
        if path.is_file():
            if path.suffix in ('.partial', '.lock'):
                raise ValueError('Unfinished source artifact')
            target = output / path.relative_to(source)
            copy_checked(path, target)
            copied[str(target.relative_to(root))] = sha(target)
    for name in ('r3d_18-b3b3357e.pth', 'receipt.json'):
        copy_checked(stage / 'output/heel_hook_r3d18_model_v1' / name, model / name)
        copied[str((model / name).relative_to(root))] = sha(model / name)
    doc = root / 'docs/heel_hook_rgb_features_v1.md'
    copy_checked(source / 'report.md', doc)
    python = root / '.venv-maskpose/Scripts/python.exe'
    tracking = root / '.venv-tracking/Scripts/python.exe'
    for label, cwd in (('C', stage), ('D', tools)):
        log = output / f'tests_{label}.txt'
        text = run([python, '-B', '-m', 'unittest', *MODULES], cwd, log)
        if 'Ran 177 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected regression suite result')
    # Cache-only replay must not silently perform another neural inference.
    inference_text = run([
        tracking, '-B', tools / 'heel_hook_rgb_probe_v1.py', '--inputs', inputs,
        '--model', model, '--output', output], tools, output / 'cache_replay_D.txt')
    if "'new_model_examples_this_run': 0" not in inference_text:
        raise ValueError('Replay unexpectedly performed inference')
    run([python, '-B', tools / 'heel_hook_rgb_analyze_v1.py', '--output', output,
         '--no-figure'], tools, output / 'analysis_replay_D.txt')
    run([tracking, '-B', tools / 'heel_hook_rgb_preview_v1.py', '--inputs', inputs,
         '--output', output], tools, output / 'preview_replay_D.txt')
    for relative, digest in copied.items():
        if sha(root / relative) != digest:
            raise ValueError('Installed frozen artifact changed: ' + relative)
    with np.load(output / 'comparison_inputs.npz', allow_pickle=False) as arrays:
        expected = read(output / 'summary.json')['comparison_input_shapes']
        if set(arrays.files) != set(expected):
            raise ValueError('Comparison branches differ')
        for name, shape in expected.items():
            if list(arrays[name].shape) != shape or not np.isfinite(arrays[name]).all():
                raise ValueError('Invalid comparison branch')
    for name, digest in before.items():
        if sha(Path(name)) != digest:
            raise ValueError('Prior answer/model changed after install: ' + name)
    if sha(resume) != resume_digest:
        raise ValueError('Concurrent resume edit')
    marker = '# 다음 작업 재개 지점'.encode('utf-8')
    if not resume_bytes.startswith(marker):
        raise ValueError('Unexpected resume header')
    entry = '''## 2026-10-05: RGB 특징 추출 실제 실행 및 포즈 결측 대응 입력 설치

사용자 “해봐” 승인으로 frozen R3D-18 Kinetics400 공식 모델 특징 추출. 새 이벤트 헤드는 미학습. `heel_hook_rgb_features_v1`: 기존 토넌–아오키 [458,474) 16초 개발영상의 47창 × 중앙크롭/전체화면/순서섞기 = 141예제 + 동일입력반복3, 실제 GPU144예제. model SHA b3b3357ead25631ec9c57362ff2128a92d0427e01e2cd184951a44380c3f2e9d. 분류기 제거,512Davgpool. 실제 native샘플링12.5fps, 공식15fps평가재현 아님. 학습0/semantic event0/notification0. 타경기 독립평가 아직 없음.

RGB3조건 각각47/47유효. 포즈 사용가능28/47, 캐시없는15창·임시ID세대변경4창은명시적으로masked하여다른선수시퀀스로연결안함. 포즈불가19창에서도RGB유지. 이 수치는입력coverage이며힐훅/탭recall/정확도아님. 가시포즈소유권/선수physicalID 미검증. RGB중앙512/전체512/두뷰1024/포즈137/융합입력1161 저장; 단순입력결합은학습된융합모델아님.

동일입력반복 최대오차0, 순서섞기 cosine평균0.057080은특징진단만. 중앙크롭밖하체예측관절0/5520(중복창반복예측,GT아님)으로본영상에서전체화면이더낫다고주장금지. 실제112입력preview확인: 전체화면은손발작아짐, 후속고해상도상호작용영역비교필요. 심판포함마무리는challenge/development이며primarytwo-athlete로재분류X. 포즈없음!=안전, motion!=tap, referee!=tap, grip!=injury.

추출wall5.256초/GPU배치합2.938초, 다운로드/사전검사제외, 이벤트시스템실시간지연증명X. C/D177tests통과, D캐시재실행 새NN0, 분석배열/요약/실제입력preview C/D일치. 이전답안과가중치모두SHA보존. docs/heel_hook_rgb_features_v1.md 결과보고, phasefolder에inference/analysis/preview/deploymentreceipt 및로그. 중간중단후같은plan으로캐시재개가능.

다음 승인 후: 다른 경기/공방 RGB 비교 + 선수/손뒤꿈치 고해상도 입력. 실제 이벤트학습에는이용허가/독립분할/이벤트자료필요. 사용자의매번답지입력을전제하지말것. 가짜GT/학습/정확도수치생성금지. 기존research_v2 유지. 아래과거기록보존.

'''
    history = resume_bytes[len(marker):].lstrip(b'\r\n')
    resume.write_bytes(marker + b'\n\n' + entry.encode('utf-8') + history)
    write(output / 'deployment_receipt.json', dict(
        status='frozen_rgb_features_installed', tests_C=177, tests_D=177,
        copied=copied, prior_heads_and_weights_unchanged=before,
        cached_replay_new_model_examples=0, arrays_and_reports_exact=True,
        actual_inputs_preview_exact=True, transform_checks_passed=True,
        comparison_matrix_shapes=read(output / 'summary.json')['comparison_input_shapes'],
        original_feature_model_examples=144, training_steps=0,
        event_model_trained=False, semantic_event_detections=0,
        clinical_warning=None, user_frame_labels_requested=0,
        source_permission=plan['source_permission'],
        resume_previous_sha256=resume_digest, resume_history_preserved=True,
        doc_sha256=sha(doc)))
    print('RGB features installed; C/D177 tests; cache-only replay0; prior answers/models preserved')


if __name__ == '__main__':
    deploy()
