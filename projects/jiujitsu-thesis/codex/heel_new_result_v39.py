"""Freeze submitted new-video truth and audit pre-review predictions by domain."""
import argparse
import re
from pathlib import Path

import numpy as np

from heel_binary_core_v36 import targets, metrics, interval_metrics, aggregate_duration, features_for_arms
from heel_semantic_v34 import LABELS, export_reference, packet_id, validate
from heel_setup_geometry_probe_v1 import read, sha, write


def analyze(packet, review, sources, units, predictions, training_groups):
    status = validate(review, packet, '1', False)
    if not status['submitted']:
        raise ValueError('Submitted real human review required')
    by_id = {s['id']: s for s in sources}
    ids = {c['id'] for c in packet['clips']}
    if len(by_id) != len(sources) or set(by_id) != ids:
        raise ValueError('Exact unique source mapping required')
    if any(s['domain'] not in ('BJJ', 'Sambo_auxiliary') for s in sources):
        raise ValueError('Explicit audited source domains required')
    if set(u['clip'] for u in units) != ids or len({u['key'] for u in units}) != len(units):
        raise ValueError('Exact unique prediction units required')
    if any(u['source_group'] != by_id[u['clip']]['source_group'] for u in units):
        raise ValueError('Unit source group differs')
    predictions = np.asarray(predictions)
    y = targets(packet, review, units)
    metrics(y, predictions)
    domains = {}
    clips = []
    changes = []
    for c in packet['clips']:
        decision = review['clips'][c['id']]
        selected = [i for i, u in enumerate(units) if u['clip'] == c['id']]
        seconds = {k: 0. for k in LABELS if k != 'unreviewed'}
        for s in decision['segments']:
            seconds[s['label']] += s['end_s'] - s['start_s']
            for d in c['draft_segments']:
                dt = max(0., min(s['end_s'], d['end_s']) - max(s['start_s'], d['start_s']))
                if dt and s['label'] != d['suggested_label']:
                    changes.append(dict(clip=c['id'], suggested=d['suggested_label'],
                                        confirmed=s['label'], overlap_s=dt))
        observable = decision['scene'] == 'two_target_athletes'
        intervals = interval_metrics(c, review, [units[i] for i in selected], predictions[selected]) if observable else None
        clips.append(dict(id=c['id'], domain=by_id[c['id']]['domain'],
            source_group=by_id[c['id']]['source_group'], duration_s=c['duration_s'],
            scene=decision['scene'], label_seconds=seconds,
            source_group_seen_in_proposal_training=by_id[c['id']]['source_group'] in training_groups,
            center_metrics=metrics(y[selected], predictions[selected]), interval_diagnostic=intervals))
    for domain in sorted({s['domain'] for s in sources}):
        rows = [c for c in clips if c['domain'] == domain]
        selected = [i for i, u in enumerate(units) if by_id[u['clip']]['domain'] == domain]
        durations = {k: sum(r['label_seconds'][k] for r in rows) for k in rows[0]['label_seconds']}
        domains[domain] = dict(clips=[r['id'] for r in rows],
            seconds=sum(r['duration_s'] for r in rows),
            source_groups=sorted({r['source_group'] for r in rows}), label_seconds=durations,
            center_metrics=metrics(y[selected], predictions[selected]),
            interval_diagnostic=aggregate_duration([r['interval_diagnostic'] for r in rows if r['interval_diagnostic']]),
            any_training_group_overlap=any(r['source_group_seen_in_proposal_training'] for r in rows),
            independent_test=False)
    return dict(schema='heel-new-result-v39', submitted=True, total_clips=len(clips),
        total_seconds=status['covered_s'], human_segments=sum(status['counts'].values()),
        domains=domains, clips=clips, proposal_changes=changes,
        unknown_centers=int((y < 0).sum()),
        other_foot_control_seconds=sum(c['label_seconds']['other_foot_control'] for c in clips),
        events=sum(len(c['events']) for c in review['clips'].values()),
        event_review_statuses={k: c['events_status'] for k, c in review['clips'].items()},
        prediction_exposure=True, independent_test=False, optimizer_steps=0,
        annotation_writes=0, clinical_results=None,
        model_boundary_exposure=True,
        diagnostic_role='pre-review frozen binary predictions against model-assisted development truth',
        readiness=dict(new_BJJ_source_groups=len(domains.get('BJJ', {}).get('source_groups', [])),
            new_BJJ_groups_unseen_by_proposal=sorted({c['source_group'] for c in clips
                if c['domain'] == 'BJJ' and not c['source_group_seen_in_proposal_training']}),
            separate_domains_required=True, split_original_source_groups_required=True,
            other_foot_classification_ready=any(c['label_seconds']['other_foot_control'] for c in clips),
            tap_release_delay_ready=False, training_executed=False))


def report(result):
    lines = ['# 새 영상 답지 및 모델 진단 v39', '', '확인일: 2026-10-07.', '',
        f"검토자 1의 최종 제출 답지를 고정했다. 영상 {result['total_clips']}개, "
        f"{result['total_seconds']:.6f}초, 확인 구간 {result['human_segments']}개다.", '',
        'AI 후보를 보고 수정한 개발용 답지다. 독립·맹검 평가나 전문가 간 합의가 아니다. '
        '이전 답지, 모델 및 실패한 비교실험 결과는 수정하지 않았다.', '',
        '## 사람 확인 상태', '',
        '| 자료 | 영상 수 | 시간(초) | 파지 | 얽힘 | 기타 | 다른 발 제어 | 판단 불가 | 원본 그룹 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, d in result['domains'].items():
        s = d['label_seconds']
        values = [s[k] for k in ('heel_control_visible','entanglement','other_or_none','other_foot_control','unassessable')]
        lines.append(f"| {name} | {len(d['clips'])} | {d['seconds']:.3f} | "+
                     ' | '.join(f'{v:.3f}' for v in values)+f" | {len(d['source_groups'])} |")
    lines += ['', '## 검토 전 모델의 진단', '',
        '검토 전 저장된 이진 모델 출력만 사용했다. UI의 미검토 표시는 음성 정답이 아니다. '
        '아래 점수는 사람이 확인한 상태와 원래 이진 출력을 비교한 개발용 진단이다. '
        '삼보는 주짓수 성적에 합산하지 않는다. 문맥은 미래 프레임을 포함한 오프라인 평균이다.', '',
        '| 자료 | 중심 프레임 수 | 균형 정확도 | 파지 구간 F1 | 파지 시간 재현율 |',
        '|---|---:|---:|---:|---:|']
    def number(v):
        return '미산출' if v is None else f'{v:.4f}'
    for name, d in result['domains'].items():
        m = d['center_metrics']; e = d['interval_diagnostic']
        lines.append(f"| {name} | {m['known_centers']} | {number(m['balanced_accuracy'])} | "
                     f"{number(e['event_f1'])} | {number(e['target_time_recall'])} |")
    lines += ['', '- 중심 프레임은 겹치는 시간 창의 표본이며 독립 사례 수가 아니다.',
        '- 파지 구간 F1은 상태 구간의 tIoU 0.5 매칭이다. 탭 사건 F1이 아니다.',
        '- 사람이 모델이 만든 경계를 본 뒤 확인한 자료다. 경계가 그대로 유지된 구간의 '
        '완전 일치 또는 시작 시각 오차 0초는 독립적인 정확한 경계 탐지 증거가 아니다.',
        '- 주짓수 새 영상은 기존 Strong 자료와 같은 선수·체육관 그룹으로 묶었다. '
        '이 그룹은 후보 모델 학습에 포함됐으므로 새 파일이라는 이유만으로 독립 평가가 되지 않는다.',
        '- 삼보 자료의 세션 그룹은 시각적 점검에 따른 임시 구분이며 동일 인물·세션 독립성을 인증한 것은 아니다.', '',
        '| 영상 | 모델이 놓친 파지 시간(초) | 잘못 파지로 표시한 시간(초) |',
        '|---|---:|---:|']
    for c in result['clips']:
        diagnostic = c['interval_diagnostic']
        if diagnostic:
            counts = diagnostic['metrics']['duration_counts']
            lines.append(f"| {c['id']} | {counts['fn_s']:.3f} | {counts['fp_s']:.3f} |")
    lines += ['',
        '## 다음 비교실험 조건', '',
        '- 새 영상 답지를 학습에 반영할 때 기존 학습만 사용한 기준 모델과 같은 평가 범위에서 비교한다.',
        '- 같은 선수·체육관 그룹의 구간을 학습과 평가 양쪽에 나누지 않는다. '
        '삼보 보조 학습의 효과는 별도 실험군으로 보고한다.',
        f"- 이번 다른 발 제어 표본은 {result['other_foot_control_seconds']:.3f}초다. "
        '해당 상태가 0초이면 힐훅 대 다른 발 관절기 구분 성능을 주장하지 않는다.',
        '- 탭·해제 사건은 표시되지 않았고 사건 검토는 미완료일 수 있다. '
        '탭이 없었다고 단정하거나 반응 지연·부상 예방 효과를 계산하지 않는다.',
        '- 이번 작업은 답지 고정과 진단이며 추가 최적화 업데이트는 0회다.', '']
    return '\n'.join(lines)


def freeze(root, output):
    prepared = root/'data/derived/two_athlete/heel_new_review_v38'
    store = root/'data/annotations/heel_new_review_v38'
    packet_path = prepared/'packet/packet.json'
    packet = read(packet_path); raw = dict(packet); ident = raw.pop('packet_id')
    if packet_id(raw) != ident:
        raise ValueError('Packet identity differs')
    access = read(store/'access.json')
    if access['qa'] is not False or access['packet_id'] != ident:
        raise ValueError('Real matching store required')
    head = store/'reviewer_1/head.json'; head_sha = sha(head)
    revision = read(head)['revision']
    if not isinstance(revision, str) or not re.fullmatch('[0-9a-f]{64}', revision):
        raise ValueError('Invalid human revision')
    human = head.parent/'revisions'/(revision+'.json')
    if sha(human) != revision:
        raise ValueError('Human revision differs')
    record = read(prepared/'preparation_receipt.json')
    for name, expected in [('packet/packet.json', record['packet_sha256']),
                           ('sources.json', record['sources_sha256']),
                           ('frame_features.npy', record['feature_sha256']),
                           ('proposal_head/receipt.json', record['proposal_receipt_sha256'])]:
        if sha(prepared/name) != expected:
            raise ValueError('Prepared artifact differs: '+name)
    proposal = read(prepared/'proposal_head/receipt.json')
    for name, expected in proposal['arrays'].items():
        if sha(prepared/'proposal_head'/name) != expected:
            raise ValueError('Frozen model output differs')
    baseline = root/'data/derived/two_athlete/heel_binary_comparison_v36'
    for name, expected in proposal['baseline_input_hashes'].items():
        if sha(baseline/name) != expected:
            raise ValueError('Proposal training input differs')
    units = read(prepared/'units.json')
    x = features_for_arms(np.load(prepared/'frame_features.npy', allow_pickle=False), units)['temporal_mean']
    job = prepared/'proposal_head'
    logits = np.load(job/'logits.npy', allow_pickle=False)
    predictions = np.load(job/'predictions.npy', allow_pickle=False)
    reconstructed = x @ np.load(job/'weight.npy', allow_pickle=False).T + np.load(job/'bias.npy', allow_pickle=False)
    if logits.shape != reconstructed.shape or not np.allclose(logits, reconstructed, atol=1e-5, rtol=1e-5):
        raise ValueError('Model outputs do not match frozen features and units')
    if not np.array_equal(predictions, reconstructed.argmax(axis=1)):
        raise ValueError('Predictions do not match the frozen head')
    protected = {str(p): sha(p) for p in (head, human, packet_path, prepared/'sources.json',
        prepared/'units.json', prepared/'preparation_receipt.json', prepared/'proposal_head/receipt.json',
        prepared/'frame_features.npy',
        baseline/'units.json', root/'data/annotations/heel_semantic_v34/reviewer_1/head.json',
        root/'data/annotations/heel_interval_v26/reviewer_1/head.json')}
    for name in proposal['arrays']:
        protected[str(prepared/'proposal_head'/name)] = sha(prepared/'proposal_head'/name)
    for name in proposal['baseline_input_hashes']:
        protected[str(baseline/name)] = sha(baseline/name)
    review = read(human)['review']
    result = analyze(packet, review, read(prepared/'sources.json'), units, predictions,
        {u['source_group'] for u in read(baseline/'units.json')})
    result['review_revision'] = revision
    target = output/revision; target.mkdir(parents=True, exist_ok=True)
    write(target/'reference.json', export_reference(packet, review))
    write(target/'summary.json', result)
    path = target/'report.md'; content = report(result)
    if path.exists() and path.read_text(encoding='utf-8') != content:
        raise ValueError('Frozen report differs')
    if not path.exists():
        path.write_text(content, encoding='utf-8')
    if sha(head) != head_sha or any(sha(Path(p)) != h for p, h in protected.items()):
        raise ValueError('Input changed during snapshot; retry')
    code = [Path(__file__), Path(__file__).with_name('heel_semantic_v34.py'),
            Path(__file__).with_name('heel_binary_core_v36.py')]
    write(target/'receipt.json', dict(revision=revision, packet_id=ident,
        code_sha256={p.name: sha(p) for p in code}, protected=protected,
        outputs={p.name: sha(p) for p in (target/'reference.json', target/'summary.json', path)},
        annotation_writes=0, optimizer_steps=0, independent_test=False,
        prediction_head_reconstructed_from_frozen_features=True,
        reviewer_name_exported=False, source_domains_separate=True))
    print(dict(submitted=True, revision=revision, clips=result['total_clips'],
        seconds=result['total_seconds'], domains=list(result['domains']), optimizer_steps=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    freeze(args.root, args.output)
