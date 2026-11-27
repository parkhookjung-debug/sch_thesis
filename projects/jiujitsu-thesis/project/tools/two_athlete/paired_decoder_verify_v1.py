"""Persist scoped test receipts and verify final paired experiment artifacts."""
from pathlib import Path
import argparse
import unittest
import paired_decoder_experiment_v1 as exp
from buctd_domain import verify
from recovery_probe import read, digest, atomic_json

TESTS = ('test_paired_decoder_v1 test_upper_prompt_diagnostic_v1 test_upper_robust_v1 '
         'test_heatmap_focus_v1 test_rotation_occlusion_v1 test_open_guard_training_v1 '
         'test_contact_feature_v2 test_buctd_domain test_prompt_feature_adapter '
         'test_ai_owner test_nonjoint_v1 test_linked_owner_v1 test_candidate_validator_v1').split()


def tests(a):
    import test_buctd_core
    # Resolve the real isolated runtime before the dependent skip decorator runs.
    test_buctd_core.VENDOR = Path('D:/Assign/JIUJITSU/data/derived/two_athlete/vendor/BUCTD')
    test_buctd_core.RUNTIME = Path('D:/Assign/JIUJITSU/data/derived/two_athlete/runtime/buctd_v1')
    result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromNames(TESTS))
    if not result.wasSuccessful() or result.skipped or result.testsRun != 301:
        raise ValueError('Expected 301 passing tests without skips')
    a.verification_output.mkdir(parents=True, exist_ok=True)
    atomic_json(a.verification_output/f'tests_{a.scope}.json', dict(
        modules=TESTS, tests=result.testsRun, skipped=len(result.skipped), passed=True,
        scope=a.scope, execution_source=str(Path(__file__).resolve()),
        official_runtime_resolved=True, test_code_sha256={
            name:digest(Path(__file__).with_name(name+'.py')) for name in TESTS}))


def finalize(a):
    prov, _, packet = exp.contract(a)
    cache = verify(a.pair_output/'cache', prov)
    manifest = read(a.pair_output/'report_manifest.json')
    if manifest['contract'] != prov:
        raise ValueError('Changed manifest provenance')
    for name, sha in manifest['files'].items():
        if digest(a.pair_output/name) != sha:
            raise ValueError('Changed paired result')
    receipts = {scope:read(a.verification_output/f'tests_{scope}.json') for scope in ('C','D')}
    if any(r['tests'] != 301 or r['skipped'] or not r['passed'] for r in receipts.values()):
        raise ValueError('Missing tests')
    if receipts['C']['test_code_sha256'] != receipts['D']['test_code_sha256']:
        raise ValueError('Test source differs')
    audits = {scope:read(a.verification_output/(Path('audit.json') if scope=='C' else Path('d_verified/audit.json')))
              for scope in ('C','D')}
    expected_sha = digest(a.pair_output/'summary.json')
    for scope, audit in audits.items():
        if not all(audit[k] for k in ('fresh_features_exact','assembled_RGB_maps_exact','report_exact',
                                     'equal_initial_states','frozen_encoder_and_BN_unchanged','protected_originals_unchanged')):
            raise ValueError('Incomplete audit')
        if audit['summary_sha256'] != expected_sha or audit['audit_code_sha256'] != digest(Path(__file__).with_name('paired_decoder_audit_v1.py')):
            raise ValueError('Audit provenance differs')
        if scope=='D' and not audit['execution_source'].startswith('D:'):
            raise ValueError('Copied C audit is not a D receipt')
    old = a.root/'data/derived/two_athlete/upper_prompt_diagnostic_v1'
    old_manifest = read(old/'report_manifest.json')
    for name, sha in old_manifest['files'].items():
        if digest(old/name) != sha:
            raise ValueError('Previous report changed after stopped replay')
    for name, sha in packet['protected'].items():
        if digest(a.root/name) != sha:
            raise ValueError('Protected originals changed')
    fit = read(a.pair_output/'summary.json')['weak_training_fit_only']
    changes = {group:100*(fit['paired'][group]['partial_region_mse']/fit['independent'][group]['partial_region_mse']-1)
               for group in ('old','new')}
    atomic_json(a.final_config, dict(phase='paired_decoder_v1', status='complete_C_and_D_reproduced_no_promotion',
        tests=receipts, fixed_settings=prov['settings'], weak_training_fit_only=fit,
        paired_vs_independent_partial_MSE_change_percent=changes,
        training_frames=18, training_inputs_with_flip=36, development_cases=8,
        full_RGB_forwards=dict(preparation=52, audit_C=100, audit_D=100, completed_verified_total=252),
        optimizer_updates=dict(main=160, disposable_audit_C=40, disposable_audit_D=40, completed_total=240),
        cached_report_decoder_calls=dict(main=228, audit_C=228, audit_D=228),
        preparation_decoder_initialization_checks=104,
        initial_legacy_map_max_error=cache['initial_legacy_max_error'],
        different_crop_inputs=cache['different_crop_inputs'],
        audit_sha256={scope:digest(a.verification_output/('audit.json' if scope=='C' else 'd_verified/audit.json')) for scope in ('C','D')},
        summary_sha256=expected_sha, report_maps_sha256=digest(a.pair_output/'report_maps.pt'),
        previous_prompt_D_replay=dict(completed=False, attempts_this_phase=2,
            failure='All observed threads suspended on both default and four-thread retry; identified own processes stopped',
            optimizer_updates=0, completed_verified_forwards=0, interrupted_forwards=None,
            previous_report_artifact_hashes_preserved=True),
        initial_D_test_attempt=dict(tests=301, skipped=2, reason='Staging-relative vendor/runtime missing in D; resolved real official runtime before dependent test import'),
        source_training_permission='existing ViCoS CC BY-NC-SA 4.0 noncommercial weak train only',
        new_video_frames=0, new_expert_labels=0, paper_or_PPT_created=False,
        peer_use_proven=True, paired_superiority_proven=False, independent_accuracy=None,
        risk_warning=None, operating_pipeline_changed=False, automatic_deployment=False,
        protected_originals_unchanged=True))
    print(f'Final verification: paired/control weak MSE change {changes}; no model promotion', flush=True)


if __name__ == '__main__':
    parser = exp.defaults()
    parser.add_argument('--verification-stage', choices=('tests','finalize'), required=True)
    parser.add_argument('--scope', choices=('C','D'), default='C')
    parser.add_argument('--verification-output', type=Path, default=Path('output/paired_decoder_audit_v1'))
    parser.add_argument('--final-config', type=Path, default=Path('paired_decoder_verify_v1.json'))
    args = parser.parse_args()
    (tests if args.verification_stage=='tests' else finalize)(args)
