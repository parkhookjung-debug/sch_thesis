"""Install RGB-only multi-region experiment and verify exact C/D replay."""
from pathlib import Path
import subprocess
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from heel_hook_rgb_deploy_v1 import MODULES

FILES = ('heel_hook_rgb_tiles_v1.py', 'test_heel_hook_rgb_tiles_v1.py',
         'heel_hook_rgb_tiles_prepare_v1.py', 'heel_hook_rgb_tiles_probe_v1.py',
         'heel_hook_rgb_tiles_report_v1.py', 'heel_hook_rgb_tiles_grid_v2.py',
         'heel_hook_rgb_tiles_deploy_v1.py')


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
    source = stage / 'output/heel_hook_rgb_tiles_v1'
    output = root / 'data/derived/two_athlete/heel_hook_rgb_tiles_v1'
    if (output / 'deployment_receipt.json').exists():
        raise ValueError('Already installed; preserve completed results')
    protected = read(source / 'inputs_ready/input_plan.json')['protected_before']
    if any(sha(Path(p)) != h for p, h in protected.items()):
        raise ValueError('Prior labels/model changed')
    plan = read(source / 'features/inference_plan.json')
    if any(sha(stage / p) != h for p, h in plan['code_hashes'].items()):
        raise ValueError('Frozen code changed')
    resume = root / 'RESUME.md'
    resume_bytes, resume_digest = resume.read_bytes(), sha(resume)
    copied = {}
    for name in FILES:
        copy_checked(stage / name, tools / name)
        copied[str((tools / name).relative_to(root))] = sha(tools / name)
    for name in ('inputs_ready', 'features'):
        for file in sorted((source / name).rglob('*')):
            if file.is_file():
                if file.suffix in ('.lock', '.partial'):
                    raise ValueError('Unfinished artifact')
                target = output / file.relative_to(source)
                copy_checked(file, target)
                copied[str(target.relative_to(root))] = sha(target)
    copy_checked(stage / 'heel_hook_rgb_tiles_visual_notes_v1.md', output / 'visual_notes.md')
    copied[str((output / 'visual_notes.md').relative_to(root))] = sha(output / 'visual_notes.md')
    doc = root / 'docs/heel_hook_rgb_tiles_v1.md'
    copy_checked(source / 'features/report.md', doc)
    copy_checked(stage / 'heel_hook_rgb_tiles_visual_notes_v1.md', root / 'docs/heel_hook_rgb_tiles_visual_notes_v1.md')
    python = root / '.venv-maskpose/Scripts/python.exe'
    tracking = root / '.venv-tracking/Scripts/python.exe'
    for name, cwd in (('C', stage), ('D', tools)):
        text = run([python, '-B', '-m', 'unittest', 'test_heel_hook_rgb_tiles_v1',
                    'test_heel_hook_regions_v1', *MODULES], cwd, output / f'tests_{name}.txt')
        if 'Ran 217 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected regression result')
    fresh = output / 'fresh_D_inputs'
    if not fresh.exists():
        run([python, '-B', tools / 'heel_hook_rgb_tiles_prepare_v1.py', '--output', fresh],
            tools, output / 'fresh_RGB_rebuild_D.txt')
    if read(fresh / 'input_receipt.json') != read(output / 'inputs_ready/input_receipt.json'):
        raise ValueError('C/D RGB inputs or motion priority differ')
    for name, digest in read(fresh / 'input_receipt.json')['files'].items():
        if sha(fresh / name) != digest:
            raise ValueError('Fresh RGB artifact changed')
    text = run([tracking, '-B', tools / 'heel_hook_rgb_tiles_probe_v1.py',
                '--inputs', output / 'inputs_ready', '--output', output / 'features'],
               tools, output / 'cache_replay_D.txt')
    if "'new_model_examples_this_run': 0" not in text:
        raise ValueError('Unexpected new inference in cached replay')
    run([python, '-B', tools / 'heel_hook_rgb_tiles_report_v1.py',
         '--inputs', output / 'inputs_ready', '--output', output / 'features'],
        tools, output / 'analysis_replay_D.txt')
    run([tracking, '-B', tools / 'heel_hook_rgb_tiles_report_v1.py',
         '--inputs', output / 'inputs_ready', '--output', output / 'features', '--preview-only'],
        tools, output / 'preview_replay_D.txt')
    run([tracking, '-B', tools / 'heel_hook_rgb_tiles_grid_v2.py',
         '--inputs', output / 'inputs_ready', '--output', output / 'features'],
        tools, output / 'grid_v2_replay_D.txt')
    if any(sha(root / p) != h for p, h in copied.items()):
        raise ValueError('Installed frozen artifact changed')
    if any(sha(Path(p)) != h for p, h in protected.items()):
        raise ValueError('Prior labels/model changed after install')
    if sha(resume) != resume_digest:
        raise ValueError('Concurrent resume edit')
    marker = '# 다음 작업 재개 지점'.encode('utf-8')
    if not resume_bytes.startswith(marker):
        raise ValueError('Unexpected resume header')
    entry = '''## 2026-10-05: 포즈 없는 RGB 6영역 실제 실행과 영역 보존 비교

사용자 “다음으로” 승인. `heel_hook_rgb_tiles_v1` 설치. 이전2경기3개development구간74창 그대로(새heldout아님). 별도RGB-only inputs_ready에332개샘플JPEG/원본시각/스케줄만복사,pose/ID/정답파일없음. 관절영역메타데이터변경이RGB스케줄에영향없음테스트. 전체화면+320×240겹침6타일로640×360기하화면전체보존,각112입력선형2배pixel배정. 카메라가여러대라는뜻아님.

OpenCVFarneback공식함수로RGBmotionpriority만계산(160×90/15transition,median2Dflow빼기heuristic). 힐훅/탭/선수/foreground탐지아님. 74창모두priority선택2영역이지만선택영역만화면50%를덮으므로기본은7뷰모두유지. weak/flat/cutproxy는allfallback규칙+tests. 실제대표Tonon상위영역은상체치우쳐발을자름, 움직임우선순위단독탐지로배포금지. Polaris전체타일은포즈없이foot주변영상포함하나소유권/heelgripGT아님.

실제R3D18분류기제거features444예제+동일입력반복6=GPU450,전체화면74features는동일백본/원본/스케줄SHA검증후이전cache재사용. repeatmax0. tileextractionwall10.626초/GPU합7.372초(광류준비·전역baseline·사전검사제외,전체실시간eventlatency아님). 74×6전부finite/nonzero,포즈불가로drop0. dense/motionpooled512,globalconcat1024,unpooled7×512 저장. pooling은학습된attention아님. 계산비용증가하여기존보다빠르다/정확하다주장금지.

C/D217tests, DfreshRGB스케줄/광류/receipt전체exact, cache재실행새NN0,analysis/previewexact,16priorheadsweightsSHA보존. gridv1footer겹침은all_tiles_polaris_v2.png로새로수정·원본보존,사용자6영역그림은v2만. docs/heel_hook_rgb_tiles_v1.md와visualnotes,phase receipts/logs보존. SlowFastICCV2019는문헌참고만재현/학습X. 학습0/그립탭확정0/경고0/임상효과미평가. 권한미확인localdevelopmentonly.

다음은입력만계속늘리지말고event의미학습을우선. 이용허가확인자료/경기별split/독립event평가 필요. 소량event수준검증은논문용이며매영상사용자좌표답지전제금지. pseudo/공식경기결과를frameGT로승격금지. 포즈전용/RGB전용/다중영역을같은temporalhead로공정비교할것. 아래과거기록보존.

'''
    history = resume_bytes[len(marker):].lstrip(b'\r\n')
    resume.write_bytes(marker + b'\n\n' + entry.encode('utf-8') + history)
    write(output / 'deployment_receipt.json', dict(status='rgb_only_tiles_installed',
          tests_C=217, tests_D=217, copied=copied, prior_heads_and_weights_unchanged=protected,
          fresh_RGB_and_motion_exact=True, cache_replay_new_model_examples=0,
          analysis_and_previews_exact=True, original_model_examples=450,
          pose_inputs=0, event_model_trained=False, semantic_event_detections=0,
          training_steps=0, clinical_warning=None, user_frame_labels_requested=0,
          doc_sha256=sha(doc), visual_notes_sha256=sha(output / 'visual_notes.md'),
          resume_previous_sha256=resume_digest, resume_history_preserved=True))
    print('RGB-only phase installed; C/D217tests; RGB/motion exact; cache0; prior state preserved')


if __name__ == '__main__':
    install()
