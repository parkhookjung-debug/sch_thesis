"""Verify the prepared C workspace independently of approval for project installation."""
import os
from pathlib import Path
from heel_setup_geometry_probe_v1 import write,sha
from youtube_event_deploy_v1 import run
from heel_event_reference_deploy_v4 import DATA_TESTS,MODEL_TESTS
from heel_event_rotation_deploy_v10 import EXTRA_DATA_TESTS


def verify():
    stage = Path(__file__).resolve().parent
    root = Path('D:/Assign/JIUJITSU')
    phase = stage/'output/heel_event_condition_v13'
    python = root/'.venv-maskpose/Scripts/python.exe'
    tracking = root/'.venv-tracking/Scripts/python.exe'
    topdown = root/'.venv-topdown/Scripts/python.exe'
    os.environ['BUCTD_VENDOR'] = str(root/'data/derived/two_athlete/vendor/BUCTD')
    os.environ['BUCTD_RUNTIME'] = str(root/'data/derived/two_athlete/runtime/buctd_v1')
    temporary = stage/'output/heel_event_condition_v13/test_tmp'
    temporary.mkdir(exist_ok=True)
    for name in ('TMPDIR','TEMP','TMP'):
        os.environ[name] = str(temporary)
    text = run([python,'-B','-m','unittest',*DATA_TESTS,*EXTRA_DATA_TESTS,'test_heel_event_flow_v11',
                'test_heel_event_fallback_v12','test_heel_event_condition_v13',
                'test_buctd_core','test_buctd_orientation','test_buctd_audit'],stage,phase/'data_tests_C_workspace_temp.txt')
    if 'Ran 499 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
        raise ValueError('Unexpected C data tests')
    text = run([tracking,'-B','-m','unittest',*MODEL_TESTS,'test_heel_event_consistency_model_v6'],
               stage,phase/'model_tests_C_workspace_temp.txt')
    if 'Ran 33 tests' not in text or '\nOK\n' not in text:
        raise ValueError('Unexpected C model tests')
    text = run([tracking,'-B',stage/'heel_event_condition_infer_v13.py','--output',phase/'inference'],stage,phase/'cached_inference_C.txt')
    if "'new_paired_model_forwards_this_run': 0" not in text:
        raise ValueError('Cached model repeated inference')
    run([python,'-B',stage/'heel_event_condition_analyze_v13.py','--phase',phase],stage,phase/'analysis_replay_C.txt')
    text = run([tracking,'-B',stage/'heel_event_condition_audit_v13.py','--phase',phase],stage,phase/'audit_replay_C.txt')
    if "'new_model_forwards_this_run': 0" not in text:
        raise ValueError('Cached audit repeated inference')
    run([topdown,'-B',stage/'heel_event_condition_report_v13.py','--phase',phase],stage,phase/'report_replay_C.txt')
    write(phase/'verification_C.json',dict(data_tests=499,model_tests=33,vendor_skips=0,
          cached_new_forwards=0,cached_new_audit_forwards=0,analysis_report_replay_exact=True,
          report_receipt_sha256=sha(phase/'report/receipt.json'),independent_accuracy=None,
          project_D_installation_confirmed=False))
    print('C verification complete; 532 tests; zero extra model forwards; D installation not claimed')


if __name__=='__main__':
    verify()
