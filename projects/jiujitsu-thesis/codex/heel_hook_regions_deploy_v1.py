"""Scoped installation and native-input replay for spatial RGB comparison."""
from pathlib import Path
import subprocess
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from heel_hook_rgb_deploy_v1 import MODULES as PREVIOUS_MODULES

FILES = ('heel_hook_regions_v1.py', 'test_heel_hook_regions_v1.py',
         'heel_hook_regions_prepare_v1.py', 'heel_hook_regions_probe_v1.py',
         'heel_hook_regions_analyze_v1.py', 'heel_hook_regions_preview_v1.py',
         'heel_hook_regions_deploy_v1.py')


def run(command, cwd, log):
    result = subprocess.run([str(x) for x in command], cwd=cwd, capture_output=True,
                            text=True, encoding='utf-8', errors='replace')
    text = result.stdout + result.stderr
    log.write_text(text, encoding='utf-8')
    if result.returncode:
        raise ValueError('Command failed; see ' + str(log))
    return text


def install():
    stage = Path(__file__).resolve().parent
    root = Path('D:/Assign/JIUJITSU')
    tools = root / 'tools/two_athlete'
    source = stage / 'output/heel_hook_regions_v1'
    output = root / 'data/derived/two_athlete/heel_hook_regions_v1'
    if (output / 'deployment_receipt.json').exists():
        raise ValueError('Already installed; preserve completed phase')
    protected = read(source / 'inputs/input_plan.json')['protected_before']
    if any(sha(Path(p)) != digest for p, digest in protected.items()):
        raise ValueError('Prior labels / weights changed')
    frozen = read(source / 'features/inference_plan.json')
    if any(sha(stage / p) != digest for p, digest in frozen['code_hashes'].items()):
        raise ValueError('Frozen inference code changed')
    resume = root / 'RESUME.md'
    old_resume = resume.read_bytes()
    resume_sha = sha(resume)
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
    copy_checked(stage / 'heel_hook_regions_visual_notes_v1.md', output / 'visual_notes.md')
    copied[str((output / 'visual_notes.md').relative_to(root))] = sha(output / 'visual_notes.md')
    doc = root / 'docs/heel_hook_regions_v1.md'
    copy_checked(source / 'features/report.md', doc)
    copy_checked(stage / 'heel_hook_regions_visual_notes_v1.md', root / 'docs/heel_hook_regions_visual_notes_v1.md')
    python = root / '.venv-maskpose/Scripts/python.exe'
    tracking = root / '.venv-tracking/Scripts/python.exe'
    for name, cwd in (('C', stage), ('D', tools)):
        text = run([python, '-B', '-m', 'unittest', 'test_heel_hook_regions_v1', *PREVIOUS_MODULES],
                   cwd, output / f'tests_{name}.txt')
        if 'Ran 196 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected regression result')
    fresh = output / 'fresh_D_inputs'
    if not fresh.exists():
        run([python, '-B', tools / 'heel_hook_regions_prepare_v1.py', '--output', fresh],
            tools, output / 'fresh_input_rebuild_D.txt')
    if read(fresh / 'input_receipt.json') != read(output / 'inputs/input_receipt.json'):
        raise ValueError('Native input rebuild is not C/D exact')
    for relative, digest in read(fresh / 'input_receipt.json')['files'].items():
        if sha(fresh / relative) != digest:
            raise ValueError('Fresh native input artifact changed')
    text = run([tracking, '-B', tools / 'heel_hook_regions_probe_v1.py',
                '--inputs', output / 'inputs', '--output', output / 'features'],
               tools, output / 'cache_replay_D.txt')
    if "'new_model_examples_this_run': 0" not in text:
        raise ValueError('Cache replay unexpectedly performed inference')
    run([python, '-B', tools / 'heel_hook_regions_analyze_v1.py',
         '--inputs', output / 'inputs', '--output', output / 'features'],
        tools, output / 'analysis_replay_D.txt')
    run([tracking, '-B', tools / 'heel_hook_regions_preview_v1.py',
         '--inputs', output / 'inputs', '--output', output / 'features'],
        tools, output / 'preview_replay_D.txt')
    for relative, digest in copied.items():
        if sha(root / relative) != digest:
            raise ValueError('Copied artifact changed: ' + relative)
    if any(sha(Path(p)) != digest for p, digest in protected.items()):
        raise ValueError('Prior labels / weights changed after deployment')
    if sha(resume) != resume_sha:
        raise ValueError('Concurrent resume edit')
    marker = '# 다음 작업 재개 지점'.encode('utf-8')
    if not old_resume.startswith(marker):
        raise ValueError('Unexpected resume header')
    entry = '''## 2026-10-05: 2경기 3구간 공간 RGB 입력 비교 및 중복 추론 재사용

사용자 “다음으로 해봐” 승인. `heel_hook_regions_v1` 신규phase 설치. 기존Tonon마무리전10.12초·공방10초·Polaris6.94초(독립경기2개, 기존development자료, 새heldout아님). 심판없는후보구간711nativeRGB, 기존pose캐시재사용/newpose0. 원본25/29.97fps를pastRGB12.5fps 목표에맞춤,1.28초/0.32hop74창. Polaris최대샘플age약0.033초. 단일카메라각경기이며multi-view아님.

공식중앙/전체화면/선수영역/손발목문맥4뷰. 관측손목팔꿈치+상대발목무릎 근접8/16프레임및localgeneration불변때만crop, 불확실시fullfallback. 손발목영역Tonon24/28·공방1/28·Polaris2/18(총27/74), 나머지47전체화면유지. crop선형확대중앙값각3.06/3.22/3.12배는pixel배정이며정확도아님. 네뷰각74/74유효. 심판제외로가림/ID/관절소유권해결된것아님.

명목뷰296중정확히동일입력94개재사용(31.8%예제생략,동비율latency개선주장X). 실제특징202+반복4=GPU206예제, 반복오차0. extractionwall7.217초/GPU합3.846초(전처리모델셋업포함,다운로드사전검사제외,실시간eventlatency아님). 학습0/그립탭확정0/임상경고0. cache중단재개및D재실행새NN0.

실제spatial_inputs.png확인: Tonon손다리픽셀증가하나Polariscrop은몸통상체포함·발목명확하지않음, 관절연결오류영향가능. 좌표crop을heelhook탐지로배포하지말것. `visual_notes.md`는developer입력점검이지GT/전문가정답아님. 공방접촉crop도positive/negative확정X. crop은고정windowoffline context이므로causalwarningX.

FineParserCVPR2024 primaryarXiv확인: targetforegroundregion중심설계참고만,논문모델/학습/손실/데이터재현아님. 기존R3D18분류기제거실행. 원본권한미확인localdevelopmentonly·도메인training0. C/D196tests, D711nativefreshrebuildreceipt전체동일,analysis/actualpreview exact,16priorheadsweightsSHA보존. docs/heel_hook_regions_v1.md·visualnotes, phase receipts및로그보존.

다음승인후RGB기반선수/손발다중영역제안으로pose잘못붙을때도분석되는입력비교, region신뢰도/보류설계. 실제grip/tap분류에는허가자료및독립event평가필요. 답지매번요구금지·geometry를GT로승격금지·학습성능완료주장금지. 아래과거기록보존.

'''
    history = old_resume[len(marker):].lstrip(b'\r\n')
    resume.write_bytes(marker + b'\n\n' + entry.encode('utf-8') + history)
    summary = read(output / 'features/summary.json')
    write(output / 'deployment_receipt.json', dict(
        status='spatial_rgb_comparison_installed', tests_C=196, tests_D=196,
        native_input_rebuild_exact=True, cached_replay_new_model_examples=0,
        arrays_reports_preview_exact=True, copied=copied,
        prior_heads_and_weights_unchanged=protected, original_model_examples=206,
        duplicate_examples_saved=94, windows=74, source_bouts=2,
        contact_crops=summary['contact_crops'], semantic_event_detections=0,
        training_steps=0, clinical_warning=None, user_frame_labels_requested=0,
        visual_notes_sha256=sha(output / 'visual_notes.md'), doc_sha256=sha(doc),
        resume_previous_sha256=resume_sha, resume_history_preserved=True))
    print('Spatial phase installed; C/D196tests; 711 native inputs exact; cache0 new inference; all prior state preserved')


if __name__ == '__main__':
    install()
