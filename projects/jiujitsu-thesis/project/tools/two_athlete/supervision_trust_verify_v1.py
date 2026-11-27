"""Scoped regression receipts and final uncertainty experiment integrity checks."""
from pathlib import Path
import unittest
import supervision_trust_experiment_v1 as exp
from paired_decoder_verify_v1 import TESTS as PREVIOUS_TESTS
from buctd_domain import verify
from recovery_probe import read, digest, atomic_json

TESTS=PREVIOUS_TESTS+['test_supervision_trust_v1']


def tests(a):
    import test_buctd_core
    test_buctd_core.VENDOR=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/vendor/BUCTD')
    test_buctd_core.RUNTIME=Path('D:/Assign/JIUJITSU/data/derived/two_athlete/runtime/buctd_v1')
    result=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if not result.wasSuccessful() or result.skipped or result.testsRun!=325:
        raise ValueError('Expected 325 passing tests without skips')
    a.trust_audit.mkdir(parents=True,exist_ok=True)
    atomic_json(a.trust_audit/f'tests_{a.scope}.json',dict(tests=result.testsRun,skipped=0,passed=True,
        execution_source=str(Path(__file__).resolve()),scope=a.scope,modules=TESTS,
        source_sha256={name:digest(Path(__file__).with_name(name+'.py')) for name in TESTS}))


def finalize(a):
    prov,_,packet=exp.contract(a);verify(a.trust_output/'trust',prov)
    manifest=read(a.trust_output/'report_manifest.json')
    if manifest['contract']!=prov:raise ValueError('Changed report contract')
    for name,sha in manifest['files'].items():
        if digest(a.trust_output/name)!=sha:raise ValueError('Changed reported artifact')
    audits={scope:read(a.trust_audit/('audit.json' if scope=='C' else 'd_verified/audit.json')) for scope in ('C','D')}
    receipts={scope:read(a.trust_audit/f'tests_{scope}.json') for scope in ('C','D')}
    if receipts['C']['source_sha256']!=receipts['D']['source_sha256']:
        raise ValueError('Regression source differs between scopes')
    for scope in ('C','D'):
        audit=audits[scope];test=receipts[scope]
        if test['tests']!=325 or test['skipped'] or not test['passed']:
            raise ValueError('Incomplete regression receipts')
        if scope=='D' and (not audit['execution_source'].startswith('D:') or not test['execution_source'].startswith('D:')):
            raise ValueError('Copied staging receipt is not project verification')
        if audit['summary_sha256']!=digest(a.trust_output/'summary.json') or audit['audit_code_sha256']!=digest(Path(__file__).with_name('supervision_trust_audit_v1.py')):
            raise ValueError('Stale audit')
        if not audit['protected_originals_unchanged'] or not audit['models']['report_exact'] or audit['evidence']['trust_inputs_reconstructed_exactly']!=36:
            raise ValueError('Incomplete experiment audit')
        for arm in exp.ARMS:verify(a.trust_output/arm,exp.training_contract(a,prov,arm))
    for name,sha in packet['protected'].items():
        if digest(a.root/name)!=sha:raise ValueError('Changed protected original')
    summary=read(a.trust_output/'summary.json');fit=summary['weak_training_fit_only']
    changes={arm:{group:100*(fit[arm][group]['partial_region_mse']/fit['control'][group]['partial_region_mse']-1)
                   for group in ('old','new')} for arm in exp.ARMS[1:]}
    atomic_json(a.final_config,dict(phase='supervision_trust_v1',status='complete_C_and_D_reproduced_no_promotion',
        tests=receipts,settings=exp.SETTINGS,weak_training_fit_only=fit,
        common_partial_MSE_change_percent_vs_control=changes,
        point_weight_min=summary['point_weight_min'],point_weight_max=summary['point_weight_max'],
        point_weight_mean=summary['point_weight_mean'],weak_point_exposures=150,
        training_frames=18,training_inputs_with_flip=36,development_cases=8,
        completed_full_RGB_forwards=dict(preparation=72,audit_C=188,audit_D=188,total=448),
        optimizer_updates=dict(main=320,disposable_audit_C=80,disposable_audit_D=80,total=480),
        cached_report_decoder_calls=dict(main=260,audit_C=260,audit_D=260,total=780),
        control_exact_previous_independent_weights_optimizer_history_and_maps=True,
        summary_sha256=digest(a.trust_output/'summary.json'),maps_sha256=digest(a.trust_output/'report_maps.pt'),
        audit_sha256={scope:digest(a.trust_audit/('audit.json' if scope=='C' else 'd_verified/audit.json')) for scope in ('C','D')},
        new_video_frames=0,new_expert_labels=0,new_negative_labels=0,temporal_training=False,
        upper_identity_connections_corrected=False,original_coordinates_masks_and_labels_changed=False,
        common_unfiltered_decoder=True,stable_wrong_evidence_not_resolved=True,
        independent_accuracy=None,risk_warning=None,measured_real_time_FPS=None,
        superiority_proven=False,automatic_deployment=False,operating_pipeline_changed=False,
        protected_originals_unchanged=True,previous_prompt_D_replay_status='still_unverified_not_retried_this_phase'))
    print(changes,flush=True)


if __name__=='__main__':
    parser=exp.defaults()
    parser.add_argument('--trust-audit',type=Path,default=Path('output/supervision_trust_audit_v1'))
    parser.add_argument('--verification-stage',choices=('tests','finalize'),required=True)
    parser.add_argument('--scope',choices=('C','D'),default='C')
    parser.add_argument('--final-config',type=Path,default=Path('supervision_trust_verify_v1.json'))
    a=parser.parse_args();(tests if a.verification_stage=='tests' else finalize)(a)
