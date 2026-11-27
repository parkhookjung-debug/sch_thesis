"""Install event learning mechanics without upgrading provisional answers to GT."""
from pathlib import Path
import subprocess
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from heel_hook_rgb_deploy_v1 import MODULES

FILES = ('heel_hook_event_learning_v1.py', 'heel_hook_event_model_v1.py',
         'heel_hook_event_learning_prepare_v1.py', 'heel_hook_event_learning_probe_v1.py',
         'heel_hook_event_model_smoke_v1.py', 'test_heel_hook_event_learning_v1.py',
         'test_heel_hook_event_learning_prepare_v1.py', 'test_heel_hook_event_model_v1.py',
         'heel_hook_event_learning_deploy_v1.py')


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
    source = stage / 'output/heel_hook_event_learning_v1'
    output = root / 'data/derived/two_athlete/heel_hook_event_learning_v1'
    if (output / 'deployment_receipt.json').exists():
        raise ValueError('Already installed; preserve completed phase')
    protected = read(source / 'inputs/plan.json')['protected_before']
    if any(sha(Path(p)) != h for p, h in protected.items()):
        raise ValueError('Prior labels/model changed')
    old_resume = (root / 'RESUME.md').read_bytes()
    resume_sha = sha(root / 'RESUME.md')
    copied = {}
    for name in FILES:
        copy_checked(stage / name, tools / name)
        copied[str((tools / name).relative_to(root))] = sha(tools / name)
    for directory in ('inputs', 'forward', 'smoke'):
        for file in sorted((source / directory).rglob('*')):
            if file.is_file():
                if file.suffix in ('.partial', '.lock'):
                    raise ValueError('Unfinished artifact')
                target = output / file.relative_to(source)
                copy_checked(file, target)
                copied[str(target.relative_to(root))] = sha(target)
    doc = root / 'docs/heel_hook_event_learning_v1.md'
    copy_checked(stage / 'heel_hook_event_learning_v1.md', doc)
    python = root / '.venv-maskpose/Scripts/python.exe'
    tracking = root / '.venv-tracking/Scripts/python.exe'
    for label, cwd in (('C', stage), ('D', tools)):
        text = run([python, '-B', '-m', 'unittest', 'test_heel_hook_event_learning_v1',
                    'test_heel_hook_event_learning_prepare_v1', 'test_heel_hook_rgb_tiles_v1',
                    'test_heel_hook_regions_v1', *MODULES], cwd, output / f'tests_{label}.txt')
        if 'Ran 242 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected regression result')
        text = run([tracking, '-B', '-m', 'unittest', 'test_heel_hook_event_model_v1'],
                   cwd, output / f'model_tests_{label}.txt')
        if 'Ran 6 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Model tests failed')
    fresh = output / 'fresh_D_inputs'
    if not fresh.exists():
        run([python, '-B', tools / 'heel_hook_event_learning_prepare_v1.py', '--output', fresh],
            tools, output / 'fresh_inputs_D.txt')
    if read(fresh / 'receipt.json') != read(output / 'inputs/receipt.json'):
        raise ValueError('C/D prepared inputs and targets differ')
    for relative, digest in read(fresh / 'receipt.json')['files'].items():
        if sha(fresh / relative) != digest:
            raise ValueError('Fresh prepared artifact differs')
    run([tracking, '-B', tools / 'heel_hook_event_learning_probe_v1.py',
         '--inputs', output / 'inputs', '--output', output / 'forward'],
        tools, output / 'untrained_forward_replay_D.txt')
    run([tracking, '-B', tools / 'heel_hook_event_model_smoke_v1.py', '--output', output / 'smoke'],
        tools, output / 'completed_smoke_replay_D.txt')
    fresh_smoke = output / 'fresh_D_smoke'
    run([tracking, '-B', tools / 'heel_hook_event_model_smoke_v1.py', '--output', fresh_smoke],
        tools, output / 'fresh_smoke_D.txt')
    if read(fresh_smoke / 'summary.json') != read(output / 'smoke/summary.json'):
        raise ValueError('Fresh procedural optimization/resume differs')
    if any(sha(root / p) != h for p, h in copied.items()):
        raise ValueError('Copied frozen artifact changed')
    if any(sha(Path(p)) != h for p, h in protected.items()):
        raise ValueError('Prior answers/model changed after installation')
    if sha(root / 'RESUME.md') != resume_sha:
        raise ValueError('Concurrent resume edit')
    marker = '# 다음 작업 재개 지점'.encode('utf-8')
    if not old_resume.startswith(marker):
        raise ValueError('Unexpected resume header')
    entry = '''## 2026-10-05: 공통 사건 GRU·미확정 마스크·학습/평가 준비 상태 검증

사용자 “해봐” 승인. `heel_hook_event_learning_v1` 설치. 같은74창 RGB512/pose137/RGBpose649/RGBdense1024/RGB7views3584에같은hidden32 GRU+4독립sigmoid채널. adapter용량달라총params10884/22884/27268/39268/121188, 동일params모델이라고주장금지. 실제5arm×74=370창untrained forward검사,3clip별hiddenreset. 랜덤확률사용자저장표시X, 안내0. prefixcausalGRU테스트는RGB1.28offlinewindow 실시간경고증명아님.

관측pose44/74는일부계산가능notaccuracy,localgeneration변경mask보류. event_targets296모두unknown,미검토를negative로승격X. 기존setupvisible2.12초잠정합의그대로보존,grip/tap GT변환X. 모든class정답0,rightsunverified,developmentsplitunassigned => 실제BJJ optimizer0/성능null. unknown-only손실거부,학습미완/미검증prob높아도안내보류,split연결group/기존developmenttest승격거부. current0.32s중앙target시간격의짧은tap누락별도검출,실제tap에는더촘촘한분기필요.

PyTorch기반별도합성smoke C48optimizer+Dfresh48=총96,각24uninterrupted vs12stop+12resume model지문exact. loss0.697252→0.040955는절차검증only NOT 주짓수학습/정확도. syntheticcheckpoint명확히notdeployable. eventtIoU/Hungarian일대일매칭/오경보수numeric커널tests,실제독립GT평가없음. mAP/관측시간마스크/잘린boundary추가구현필요.

C/D각242기존·자료tests+6torchmodeltests=248통과. Dfresh동일timeline/5arm/target/mask/receipt exact,untrainedforwardreceipt exact,completedsmoke재개optimizer0,freshsmoke결과exact.16기존답안/가중치SHA보존. docs/heel_hook_event_learning_v1.md, phase data_roles/event_annotation_template 및증빙저장. 좌표답지없음·새semanticlabels없음·논문성능완료주장X.

MS-TCN/ActionFormer공식primary시간구간연구참고only,논문재현X. ViCoS는positionlabels CC BY-NC-SA문맥보조candidate(현재그립탭GT아님),BJJ-VQA정지화면VQA57viewer/카드초기규모상이시간GT아님,MMA-82는combat아닌microaction제외. 새dataset다운로드/자동GT변환0.

다음은허가확인사건학습자료와독립event기준확보. 매프레임좌표나매영상사용자답지요구X; 소수구간사건start/end·명시적양성/음성/unknown expert확인필요. 입력확대만계속해개선됐다고보고하지말것. 구체적그립/탭domaintraining아직시작X. 아래과거기록보존.

'''
    history = old_resume[len(marker):].lstrip(b'\r\n')
    (root / 'RESUME.md').write_bytes(marker + b'\n\n' + entry.encode('utf-8') + history)
    write(output / 'deployment_receipt.json', dict(status='common_event_head_and_readiness_installed',
          data_tests_C=242, data_tests_D=242, model_tests_C=6, model_tests_D=6,
          prepared_input_rebuild_exact=True, untrained_forward_replay_exact=True,
          fresh_synthetic_resume_exact=True, synthetic_optimizer_steps_C=48,
          synthetic_optimizer_steps_D_fresh=48, total_synthetic_optimizer_steps=96,
          real_BJJ_training_steps=0, observed_event_targets=0, unknown_event_targets=296,
          trained_model_deployed=False, semantic_accuracy=None, notifications=[],
          copied=copied, prior_heads_and_weights_unchanged=protected,
          doc_sha256=sha(doc), resume_previous_sha256=resume_sha, resume_history_preserved=True))
    print('Event learning mechanics installed; C/D248tests; exact inputs/resume; real BJJ training0; prior answers preserved')


if __name__ == '__main__':
    install()
