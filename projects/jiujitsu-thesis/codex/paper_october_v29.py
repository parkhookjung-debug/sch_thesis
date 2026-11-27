"""Freeze manuscript evidence and install drafts without touching research inputs."""
import argparse
from pathlib import Path

from heel_interval_v26 import validate
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked

ROOT = Path('D:/Assign/JIUJITSU')
BASE = ROOT / 'data/derived/two_athlete'
FILES = ('heel_hook_manuscript_v29.md', 'paper_october_plan_v29.md')
REFERENCES = [
    dict(id=1, authors='Hinz et al.', year=2021,
         title='Injury Patterns, Risk Factors, and Return to Sport in Brazilian Jiu Jitsu: A Cross-sectional Survey of 1140 Athletes',
         doi='10.1177/23259671211062568', url='https://pubmed.ncbi.nlm.nih.gov/34988235/',
         use='Injury research motivation; not video labels or causal technique-risk ranking'),
    dict(id=2, authors='Piekarski et al.', year=2026,
         title='Knee Injury in Competitive Brazilian Jiu Jitsu Athletes: Implications for Training',
         doi='10.1177/19417381251400303', url='https://pmc.ncbi.nlm.nih.gov/articles/PMC12815628/',
         use='Heel-hook injury research motivation; confounding and few events acknowledged'),
    dict(id=3, authors='Abu Farha and Gall', year=2019,
         title='MS-TCN: Multi-Stage Temporal Convolutional Network for Action Segmentation',
         url='https://openaccess.thecvf.com/content_CVPR_2019/html/Abu_Farha_MS-TCN_Multi-Stage_Temporal_Convolutional_Network_for_Action_Segmentation_CVPR_2019_paper.html',
         use='Temporal segmentation design reference; not implemented or BJJ-validated here'),
    dict(id=4, authors='He et al.', year=2016,
         title='Deep Residual Learning for Image Recognition',
         url='https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html',
         use='Residual-network architecture reference; official benchmark accuracy not borrowed')]


def document_check(stage, evidence):
    manuscript = (stage / FILES[0]).read_text(encoding='utf-8')
    plan = (stage / FILES[1]).read_text(encoding='utf-8')
    required = ('결과 미완료 초안', '## 초록', '## 1. 서론', '## 2. 관련 연구', '## 3. 연구 방법',
                '## 4. 실험 및 평가 계획', '## 5. 결과', '## 6. 논의', '## 7. 결론', '## 참고문헌',
                '[저자 미기입]', '[실험 후 입력]')
    if any(token not in manuscript for token in required):
        raise ValueError('Missing draft section or uncertainty marker')
    if not all(token in plan for token in ('10월 23일', '10월 31일', '10월 14일', '임시')):
        raise ValueError('Missing provisional deadline or feasibility gate')
    facts = evidence['facts']
    expected = dict(development_clips=6, original_groups=5, confirmed_v26_segments=0,
                    pending_v26_segments=11, feature_frames=520, feature_windows=112,
                    tests_C=348, tests_D=348, v27_head_training_steps=0)
    if any(facts[key] != value for key, value in expected.items()) or abs(facts['development_seconds'] - 41.956274) > 1e-8:
        raise ValueError('Draft factual text must be updated for changed evidence')
    for row_name in ('단일 프레임', '시간 정보'):
        rows = [line for line in manuscript.splitlines() if line.startswith('| ' + row_name + ' |')]
        if len(rows) != 1 or rows[0].count('[실험 후 입력]') != 6:
            raise ValueError('Model-result cells must remain explicitly unmeasured')
    if not all(ref['url'] in manuscript for ref in REFERENCES):
        raise ValueError('Reference URLs differ from evidence register')
    return dict(required_sections_present=True, results_explicitly_unmeasured=True,
                placeholder_occurrences=manuscript.count('[실험 후 입력'),
                references=len(REFERENCES), publication_ready=False)


def prepare(output, stage=None):
    stage = stage or Path(__file__).resolve().parent
    packet_path = BASE / 'heel_interval_task_v26/packet/packet.json'
    provenance_path = BASE / 'heel_interval_task_v26/provenance.json'
    head = ROOT / 'data/annotations/heel_interval_v26/reviewer_1/head.json'
    protected = {str(p): sha(p) for p in (packet_path, provenance_path, head,
                 ROOT / 'RESUME.md', ROOT / 'docs/heel_prevention_research_v28.md')}
    revision = read(head)['revision']
    if not isinstance(revision, str) or len(revision) != 64 or any(x not in '0123456789abcdef' for x in revision):
        raise ValueError('Invalid human revision')
    review_path = head.parent / 'revisions' / (revision + '.json')
    if sha(review_path) != revision:
        raise ValueError('Human revision hash differs')
    protected[str(review_path)] = revision
    packet = read(packet_path); review = read(review_path)['review']; status = validate(review, packet, '1', False)
    provenance = read(provenance_path)
    plan_path = stage / 'output/heel_frame_comparison_v27/data_plan.json'
    feature_path = stage / 'output/heel_frame_comparison_v27/feature_receipt.json'
    deployment_path = BASE / 'heel_prevention_v28/deployment_receipt.json'
    for p in (plan_path, feature_path, deployment_path):
        protected[str(p)] = sha(p)
    frame_plan = read(plan_path); features = read(feature_path); deployment = read(deployment_path)
    for name, digest in features['arrays'].items():
        path = feature_path.parent / name
        if sha(path) != digest:
            raise ValueError('Frozen RGB feature array changed')
        protected[str(path)] = digest
    if features['plan_sha256'] != sha(feature_path.parent / 'inference_plan.json'):
        raise ValueError('Frozen inference plan changed')
    if read(feature_path.parent / 'inference_plan.json')['data_plan_sha256'] != sha(plan_path):
        raise ValueError('Feature and data plans differ')
    if frame_plan['interval_packet_id'] != packet['packet_id']:
        raise ValueError('Features and annotation packet differ')
    facts = dict(development_clips=len(packet['clips']),
        original_groups=len({c['source_group'] for c in provenance['source_clips']}),
        development_seconds=sum(c['duration_s'] for c in packet['clips']),
        confirmed_v26_segments=sum(n for label, n in status['counts'].items() if label != 'unreviewed'),
        pending_v26_segments=status['pending_segments'], submitted_v26=status['submitted'],
        feature_frames=features['frames'], feature_windows=len(frame_plan['windows']),
        tests_C=deployment['tests_C'], tests_D=deployment['tests_D'],
        v27_head_training_steps=features['real_head_optimizer_steps'],
        new_state_model_accuracy=None, injury_probability=None, prevention_effect=None)
    evidence = dict(schema='paper-evidence-v29', as_of_client_date='2026-10-06',
        deadline='2026-10-31', deadline_provisional=True, whole_manuscript_target='2026-10-23',
        submission_venue=None, template=None, publication_ready=False,
        review_revision=revision, facts=facts, protected=protected, references=REFERENCES,
        references_verification='Primary publisher/author bibliographic records checked; not a systematic literature review',
        frame_preparation_code_differs_from_frozen_plan=frame_plan['code_sha256'] != sha(stage / 'heel_frame_data_v27.py'),
        claims=dict(software_and_definition='implemented', new_state_model_comparison='not_run',
                   tap_release_same_attempt_statistics='not_validated', hierarchical_model_gain='not_tested',
                   clinical_risk_or_prevention='not_evaluated'),
        next_required=['Continuous single-view source eligibility and rights checks',
                       'Submitted state annotations and separate independent evaluation procedure',
                       'Minimum frozen comparison and honest uncertainty/results reporting'])
    check = document_check(stage, evidence)
    if any(sha(Path(p)) != digest for p, digest in protected.items()):
        raise ValueError('Source evidence changed during preparation')
    output.mkdir(parents=True, exist_ok=True)
    write(output / 'evidence_snapshot.json', evidence); write(output / 'draft_checks.json', check)
    write(output / 'manifest.json', dict(schema='paper-documents-v29',
        documents={name: sha(stage / name) for name in FILES}, script_sha256=sha(Path(__file__)),
        evidence_sha256=sha(output / 'evidence_snapshot.json'),
        checks_sha256=sha(output / 'draft_checks.json'), publication_ready=False,
        new_model_calls=0, new_human_labels=0, new_training_steps=0))
    print(dict(prepared=True, draft_checks=check, clinical_results=None))


def install(output, stage=None):
    stage = stage or Path(__file__).resolve().parent
    evidence = read(output / 'evidence_snapshot.json'); manifest = read(output / 'manifest.json')
    if manifest['script_sha256'] != sha(Path(__file__)):
        raise ValueError('Document installer changed')
    if manifest['evidence_sha256'] != sha(output / 'evidence_snapshot.json') or manifest['checks_sha256'] != sha(output / 'draft_checks.json'):
        raise ValueError('Draft evidence changed')
    if any(sha(Path(p)) != digest for p, digest in evidence['protected'].items()):
        raise ValueError('Inputs changed since manuscript snapshot')
    if document_check(stage, evidence) != read(output / 'draft_checks.json'):
        raise ValueError('Draft checks differ')
    copied = {}
    def cp(p, destination):
        copy_checked(p, destination); copied[str(destination.relative_to(ROOT))] = sha(destination)
    for name, digest in manifest['documents'].items():
        if sha(stage / name) != digest:
            raise ValueError('Draft changed after checks')
        cp(stage / name, ROOT / 'docs' / name)
    cp(Path(__file__), ROOT / 'tools/two_athlete/paper_october_v29.py')
    target = BASE / 'paper_october_v29'
    for name in ('evidence_snapshot.json', 'draft_checks.json', 'manifest.json'):
        cp(output / name, target / name)
    if any(sha(ROOT / p) != digest for p, digest in copied.items()) or any(sha(Path(p)) != digest for p, digest in evidence['protected'].items()):
        raise ValueError('Copied document or protected input changed')
    write(target / 'deployment_receipt.json', dict(installed=True, copied=copied,
        protected_inputs_unchanged=True, existing_answers_and_models_modified=False,
        exact_deadline_unknown=True, provisional_deadline='2026-10-31',
        whole_manuscript_target='2026-10-23', publication_ready=False,
        results_status='Draft requires empirical results', new_model_calls=0, new_training_steps=0))
    print(dict(installed=True, documents=len(FILES), results_status='Draft requires empirical results',
               publication_ready=False, protected_inputs_unchanged=True))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--action', choices=('prepare', 'install'), required=True)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--stage', type=Path)
    a = p.parse_args()
    prepare(a.output, a.stage) if a.action == 'prepare' else install(a.output, a.stage)
