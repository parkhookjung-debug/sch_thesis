"""Install the non-promoted rotation comparison, verify cached replay, preserve history."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run
from heel_event_reference_deploy_v4 import DATA_TESTS, MODEL_TESTS

FILES = ('heel_event_rotation_v10.py', 'heel_event_rotation_infer_v10.py',
         'heel_event_rotation_analyze_v10.py', 'heel_event_rotation_report_v10.py',
         'heel_event_rotation_audit_v10.py', 'heel_event_rotation_deploy_v10.py',
         'test_heel_event_rotation_v10.py')
EXTRA_DATA_TESTS = ('test_heel_event_stability_v5', 'test_heel_event_stability_report_v5',
                    'test_heel_event_consistency_v6', 'test_heel_event_temporal_v7',
                    'test_heel_event_body_v8', 'test_heel_event_pair_v9',
                    'test_heel_event_rotation_v10')


def install():
    stage = Path(__file__).resolve().parent
    root = Path('D:/Assign/JIUJITSU')
    tools = root/'tools/two_athlete'
    source = stage/'output/heel_event_rotation_v10'
    output = root/'data/derived/two_athlete/heel_event_rotation_v10'
    if (output/'deployment_receipt.json').exists():
        raise ValueError('Completed rotation comparison exists')
    plan = read(source/'inference/plan.json')
    protected = plan['protected']
    if any(sha(Path(p))!=h for p,h in protected.items()):
        raise ValueError('Previous artifacts changed')
    if any(sha(Path(e['task']['image']))!=e['task']['image_sha256'] for e in plan['tasks']):
        raise ValueError('Source frame changed')
    for name, digest in plan['code_sha256'].items():
        if sha(stage/name)!=digest:
            raise ValueError('Inference code differs from sealed comparison')
    old_resume = (root/'RESUME.md').read_bytes()
    previous_resume_sha = sha(root/'RESUME.md')
    copied = {}

    def copy(path, target):
        copy_checked(path, target)
        copied[str(target.relative_to(root))] = sha(target)

    for name in FILES:
        copy(stage/name, tools/name)
    for path in sorted(source.rglob('*')):
        if path.is_file():
            if path.suffix in ('.tmp', '.partial', '.lock'):
                raise ValueError('Incomplete artifact')
            copy(path, output/path.relative_to(source))
    copy(source/'report/report.md', root/'docs/heel_event_rotation_v10.md')
    copy(source/'report/diagnostic_addendum.md', root/'docs/heel_event_rotation_diagnosis_v10.md')
    python = root/'.venv-maskpose/Scripts/python.exe'
    tracking = root/'.venv-tracking/Scripts/python.exe'
    topdown = root/'.venv-topdown/Scripts/python.exe'
    for label, cwd in (('C', stage), ('D', tools)):
        text = run([python, '-B', '-m', 'unittest', *DATA_TESTS, *EXTRA_DATA_TESTS], cwd,
                   output/f'data_tests_{label}.txt')
        if 'Ran 383 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected data tests')
        text = run([tracking, '-B', '-m', 'unittest', *MODEL_TESTS, 'test_heel_event_consistency_model_v6'],
                   cwd, output/f'model_tests_{label}.txt')
        if 'Ran 33 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected model tests')
    text = run([topdown, '-B', tools/'heel_event_rotation_infer_v10.py', '--output', output/'inference'],
               tools, output/'cached_inference_D.txt')
    if "'new_rtmo_calls_this_run': 0" not in text or "'new_rtmw_crops_this_run': 0" not in text:
        raise ValueError('Completed cache repeated inference')
    run([python, '-B', tools/'heel_event_rotation_analyze_v10.py', '--phase', output], tools,
        output/'analysis_replay_D.txt')
    run([topdown, '-B', tools/'heel_event_rotation_report_v10.py', '--phase', output], tools,
        output/'report_replay_D.txt')
    run([topdown, '-B', tools/'heel_event_rotation_audit_v10.py', '--phase', output], tools,
        output/'audit_replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()):
        raise ValueError('Copied/replayed artifact differs')
    if any(sha(Path(p))!=h for p,h in protected.items()):
        raise ValueError('Previous artifacts modified')
    if sha(root/'RESUME.md')!=previous_resume_sha:
        raise ValueError('Concurrent resume modification')
    marker = '# 다음 작업 재개 지점'.encode('utf-8')
    if not old_resume.startswith(marker):
        raise ValueError('Resume header mismatch')
    c = read(source/'analysis/rotation_comparison.json')
    entry = f'''## 2026-10-05: 회전 입력 상체 쌍 일치 기반 후보 복구 v10

사용자 다음으로 승인. heel_event_rotation_v10 설치. 단일 카메라 기존6클립/5출처 고정112프레임 전체에 RTMO90/180/270도 추가336회, 원본112cache 재사용. 실제원본좌표로 역변환한 이름별 어깨+골반 일치/자기상대margin과 v9쌍선택을 만족하는 서로다른회전2개 이상 지지 요구. 지지쌍 상충시 보류. 같은 모델 상관된 입력이지 독립모델/다중카메라X. 단일회전 선택의 전체 skeleton만 사용; 관절fusion/숨은관절impute/수동박스/강제2명X. RTMW도 선택회전에서 추론 후 복원. 설정/코드SHA 새결과전 로컬고정 but이미개발자료/notindependent/publicpreregX.

기존v9쌍58개 RTMO/RTMW 좌표그대로 exact보존. 추가쌍 {c['recovered']}개(case06 원본검출5명/90도선택), 쌍58→{c['selected']}, 상체임시IDcontinued33→{c['upper_continued_after']}. 원본검출1명에서 추가0; case02 전부복구못함. 소유권검사후체인17→{c['guarded_chain_after']}, 양head지속scene+손뒤꿈치연결0, 실제ID/관절정답0/accuracy null/알림0. 새RTMW2personcrops+기존116재사용, 학습0/새영상0. 주요가림·하체소유권 문제해결X, 최선모델/운영모델 승격X.

초기1frame JSON회전번호dictkey int→str 캐시 비교오류 중단. 초기RTMO3회/RTMW0 보존(inference_initial_failed)하고 JSONroundtrip검사추가 후 새336회 정상완료. 총실제RTMO339회; 실패출력정량결과제외. 평가회전검출 CPU합 {c['additional_rotation_detector_cpu_elapsed_s']:.3f}s, 앱전체FPS/실시간경고latency측정X. 원래추론불변; 상체generation연속상태는 gap복구후다를수있고 IDswitch정확도개선주장X.

각case중앙6+case06첫추가1 비교그림, case02중앙4회전동시그림. 개발자비맹검/정답X. 추가case06도 하체혼동시각관측남음. 후사후진단 회전별단독쌍선택 [case01 6/4/2/5,case02 0/1/0/0,case03 11/6/11/4,case04 16/18/7/6,case05 4/5/0/0,case06 21/21/22/22]; 튜닝없이기록. 단독쌍선택수는 accuracyX. 기존맹검UI/답안/이벤트점수/모델SHA보호. docs/heel_event_rotation_v10.md 및 diagnosis/analysis/receipt저장.

C/D각383data+33torch=416관련tests 통과. 좌표pixelcenter/boxedge roundtrip, 입력불변, 순서반전, 한회전금지, 모호쌍보류, JSONroundtrip 검증. D완료캐시RTMO0/RTMW0추가, analysis/report/진단그림 bytes exact. 아래기록보존. 다음우선 시간상 먼저관측된 선수상체와 현재 신체조각의 조건부대응/가시관절 관측후보개선. 회전 threshold완화로 성공수치만올리지말것. 사용자다음승인후별도실험.

'''
    history = old_resume[len(marker):].lstrip(b'\r\n')
    (root/'RESUME.md').write_bytes(marker+b'\n\n'+entry.encode('utf-8')+history)
    write(output/'deployment_receipt.json', dict(status='rotation_comparison_completed_not_promoted',
          data_tests_C=383, data_tests_D=383, model_tests_C=33, model_tests_D=33,
          actual_total_rtmo_calls=c['actual_total_rtmo_calls'], evaluated_rtmo_calls=336,
          new_rtmw_crops=2, cached_new_rtmo_calls=0, cached_new_rtmw_crops=0,
          selected_pair_frames=c['selected'], upper_continued_frames=c['upper_continued_after'],
          guarded_chain_samples=c['guarded_chain_after'], scene_linked_frames=c['scene_linked_frames'],
          native_pose_exact_checks=58, promoted_to_default=False, independent_accuracy=None,
          new_training_steps=0, production_alerts=0, copied_replay_exact=True,
          protected_unchanged=protected, copied=copied, resume_previous_sha256=previous_resume_sha,
          resume_history_preserved=True))
    print('Installed v10; C/D416 tests; no lower-chain or event-link gain; default not promoted')


if __name__ == '__main__':
    install()
