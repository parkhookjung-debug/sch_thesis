"""Freeze real contrast review and diagnose pre-review outputs, without fitting."""
import argparse
import re
from pathlib import Path

import numpy as np

from heel_binary_core_v36 import features_for_arms, targets
from heel_contrast_center_fix_v41 import unique_centers
from heel_new_result_v39 import analyze
from heel_semantic_v34 import export_reference, packet_id
from heel_setup_geometry_probe_v1 import read, sha, write


def prepared_protection(root, protected):
    result = {}
    for name, expected in protected.items():
        path = Path(name)
        if not path.is_absolute():
            if path != Path('output/heel_hard_negative_v41/review/cobrinha_metadata_audit.json'):
                raise ValueError('Unrecognized preparation-relative path')
            path = root/'data/derived/two_athlete/heel_hard_negative_v41/review/cobrinha_metadata_audit.json'
        result[str(path)] = expected
    return result


def diagnose(packet, review, sources, raw_units, raw_predictions, training_groups):
    units = []
    predictions = []
    aliases = []
    for clip in packet['clips']:
        selected = [i for i, u in enumerate(raw_units) if u['clip'] == clip['id']]
        clean, pred, collisions = unique_centers(
            [raw_units[i] for i in selected], np.asarray(raw_predictions)[selected])
        units.extend(clean)
        predictions.extend(pred.tolist())
        aliases.extend(dict(clip=clip['id'], **r) for r in collisions)
    if len(raw_units) != len(units) + len(aliases):
        raise ValueError('Raw unit mapping differs')
    predictions = np.asarray(predictions, dtype=np.int64)
    outputs = dict(frozen_pre_review=predictions,
                   always_positive=np.ones(len(units), dtype=np.int64),
                   always_negative=np.zeros(len(units), dtype=np.int64))
    runs = {name: analyze(packet, review, sources, units, p, training_groups)
            for name, p in outputs.items()}
    result = runs['frozen_pre_review']
    result.update(schema='heel-contrast-result-v42', raw_centers=len(raw_units),
                  unique_centers=len(units), center_aliases=aliases,
                  constant_baselines_are_not_trained_models=True,
                  human_segments_not_independent_samples=True,
                  annotation_source='human_model_assisted', reviewer_count=1,
                  trained_on_this_review=False, promoted_model=False)
    y = targets(packet, review, units)
    by_id = {s['id']: s for s in sources}
    for domain, d in result['domains'].items():
        d['comparisons'] = {}
        for name, run in runs.items():
            row = run['domains'][domain]
            intervals = row['interval_diagnostic']
            counts = intervals['duration_counts']
            negative = counts['tn_s'] + counts['fp_s']
            d['comparisons'][name] = dict(center_metrics=row['center_metrics'],
                interval_diagnostic=intervals,
                non_target_time_specificity=counts['tn_s'] / negative if negative else None)
        state_rows = {}
        for state in ('entanglement', 'other_foot_control', 'other_or_none'):
            selected = []
            for i, u in enumerate(units):
                if by_id[u['clip']]['domain'] != domain or y[i] < 0:
                    continue
                label = next(s['label'] for s in review['clips'][u['clip']]['segments']
                             if s['start_s'] <= u['reference_time_s'] < s['end_s'])
                if label == state:
                    selected.append(i)
            state_rows[state] = dict(centers=len(selected),
                false_positive_centers=int(predictions[selected].sum()),
                false_positive_rate=float(predictions[selected].mean()) if selected else None)
        d['non_target_state_diagnostic'] = state_rows
    result['tap_release_delay_ready'] = False
    result['readiness']['other_foot_classification_ready'] = False
    result['readiness']['reason'] = (
        'Binary state labels only; positive other-foot samples and independent group validation required')
    return result


def report(r):
    def number(v):
        return '미산출' if v is None else f'{v:.4f}'
    lines = ['# 대조 답지 고정 및 검토 전 모델 진단 v42', '',
        '## 확인된 답지', '',
        f"검토자 1의 전체 제출을 확인했다. {r['total_clips']}개 클립, "
        f"{r['total_seconds']:.3f}초, {r['human_segments']}개 확인 구간이다.",
        'AI 후보를 본 뒤 수정한 개발용 답지다. 독립·맹검 평가나 두 전문가 합의가 아니다. '
        '검토자의 실명은 이 보고서와 분석 결과에 포함하지 않는다.', '',
        '| 자료 | 파지(초) | 얽힘(초) | 기타(초) | 다른 발 제어(초) | 판단 불가(초) | 원본 그룹 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for domain, d in r['domains'].items():
        s = d['label_seconds']
        values = [s[k] for k in ('heel_control_visible', 'entanglement', 'other_or_none',
                                 'other_foot_control', 'unassessable')]
        lines.append(f'| {domain} | ' + ' | '.join(f'{v:.3f}' for v in values) +
                     f" | {len(d['source_groups'])} |")
    lines += ['', '## 모델과 상수 기준 비교', '',
        '검토 전에 고정된 v38 제안용 temporal_mean 모델을 재구성해 평가했다. '
        'v40의 실패 모델을 배포하거나 새 답지로 재학습하지 않았다. '
        '상수 기준은 학습 모델이 아닌 진단용 출력이며, 같은 평가 구간을 사용한다.', '',
        '| 자료 | 출력 | 확인 중심 수 | 균형 정확도 | 비파지 특이도 | 파지 재현율 | 잘못 파지로 표시한 시간(초) |',
        '|---|---|---:|---:|---:|---:|---:|']
    names = dict(frozen_pre_review='검토 전 AI', always_positive='항상 파지', always_negative='항상 비파지')
    for domain, d in r['domains'].items():
        for key, comparison in d['comparisons'].items():
            m = comparison['center_metrics']
            fp = comparison['interval_diagnostic']['duration_counts']['fp_s']
            lines.append(f"| {domain} | {names[key]} | {m['known_centers']} | "
                f"{number(m['balanced_accuracy'])} | {number(m['specificity'])} | "
                f"{number(m['positive_recall'])} | {fp:.3f} |")
    lines += ['', '- 삼보 보조 자료는 주짓수 성적에 합산하지 않는다. '
        '삼보에 파지 양성이 없으면 균형 정확도와 파지 재현율은 산출하지 않는다.',
        f"- 원시 시간 창 {r['raw_centers']}개 중 정확히 같은 원본 중심의 중복 "
        f"{len(r['center_aliases'])}개를 준비 단계에서 정한 규칙으로 제외했다. "
        f"분석에는 {r['unique_centers']}개 중심을 사용했고 원시 특징은 보존했다.",
        '- 겹치는 시간 창과 같은 원본에서 잘라낸 클립은 독립 사례 수가 아니다. '
        '이번 주짓수 클립 3개는 Cobrinha 원본 그룹 1개다.',
        '- Cobrinha 자료는 기존 비라벨 개발 탐색에 등장한 원본이다. '
        '제안용 모델 학습 그룹과 겹치지 않아도 새로운 독립 테스트라고 주장하지 않는다.',
        '- AI가 제시한 경계를 사람이 보았으므로 경계 일치나 구간 F1은 개발용 진단이다. '
        '힐훅 형태 파지 상태의 표시는 실제 회전 토크나 부상 발생의 측정이 아니다.', '',
        '## 구간별 오류', '',
        '| 클립 | 자료 | 놓친 파지 시간(초) | 잘못 파지로 표시한 시간(초) |',
        '|---|---|---:|---:|']
    for c in r['clips']:
        if c['interval_diagnostic']:
            counts = c['interval_diagnostic']['metrics']['duration_counts']
            lines.append(f"| {c['id']} | {c['domain']} | {counts['fn_s']:.3f} | {counts['fp_s']:.3f} |")
    lines += ['', '## 다음 실험의 조건', '',
        '- 이번 단계의 추가 optimizer 업데이트는 0회다. 답지 고정과 기존 출력 비교만 수행했다.',
        '- 다음 학습 비교에서는 Cobrinha 원본의 모든 구간을 같은 그룹으로 묶는다. '
        '자료 추가 전후 모델을 같은 원본 그룹 제외 조건과 같은 평가 범위에서 비교한다.',
        '- 파지 정확도뿐 아니라 비파지 특이도, 오탐 시간, 전부 파지 출력 여부를 함께 보고한다. '
        '항상 비파지 모델의 높은 특이도도 파지 재현율 없이 개선이라고 부르지 않는다.',
        f"- 다른 발 제어는 {r['other_foot_control_seconds']:.3f}초다. "
        '해당 표본이 없으면 힐훅 대 다른 발 관절기 분류 성능을 주장하지 않는다.',
        '- 탭·해제 사건 검토는 별도다. 사건 0개 저장과 사건 없음의 확인을 혼동하지 않으며 '
        '현재 자료로 반응 지연이나 부상 예방 효과를 산출하지 않는다.', '']
    return '\n'.join(lines)


def freeze(root, output):
    prepared = root/'data/derived/two_athlete/heel_hard_negative_v41/review'
    store = root/'data/annotations/heel_contrast_v41'
    packet_path = prepared/'balanced_review_packet/packet.json'
    packet = read(packet_path)
    raw = dict(packet)
    ident = raw.pop('packet_id')
    if packet_id(raw) != ident:
        raise ValueError('Packet identity differs')
    access = read(store/'access.json')
    if access['qa'] is not False or access['packet_id'] != ident:
        raise ValueError('Real matching store required')
    head = store/'reviewer_1/head.json'
    revision = read(head)['revision']
    if not isinstance(revision, str) or not re.fullmatch('[0-9a-f]{64}', revision):
        raise ValueError('Invalid human revision')
    human = head.parent/'revisions'/(revision+'.json')
    if sha(human) != revision:
        raise ValueError('Human revision differs')
    blocks = read(prepared/'balanced_review_block_receipt.json')
    receipt = read(prepared/'preparation_receipt.json')
    for path, expected in [(packet_path, blocks['packet_sha256']),
                           (prepared/'sources.json', receipt['source_sha256']),
                           (prepared/'frame_features.npy', receipt['feature_sha256'])]:
        if sha(path) != expected:
            raise ValueError('Prepared artifact differs: '+path.name)
    plan = read(prepared/'data_plan.json')
    preparation_protected = prepared_protection(root, plan['protected'])
    if any(sha(Path(p)) != h for p, h in preparation_protected.items()):
        raise ValueError('Protected preparation input differs')
    job = Path(plan['proposal_head'])
    model = read(job/'receipt.json')
    for name, expected in model['arrays'].items():
        if sha(job/name) != expected:
            raise ValueError('Frozen head differs')
    baseline = root/'data/derived/two_athlete/heel_binary_comparison_v36'
    for name, expected in model['baseline_input_hashes'].items():
        if sha(baseline/name) != expected:
            raise ValueError('Original model training inputs differ')
    units = read(prepared/'units.json')
    x = features_for_arms(np.load(prepared/'frame_features.npy', allow_pickle=False), units)['temporal_mean']
    logits = x @ np.load(job/'weight.npy', allow_pickle=False).T + np.load(job/'bias.npy', allow_pickle=False)
    stored_logits = np.load(prepared/'draft_logits.npy', allow_pickle=False)
    predictions = np.load(prepared/'draft_predictions.npy', allow_pickle=False)
    if not np.array_equal(logits, stored_logits) or not np.array_equal(predictions, logits.argmax(1)):
        raise ValueError('Frozen pre-review prediction replay differs')
    protected = dict(preparation_protected)
    paths = [head, human, store/'access.json', packet_path,
        prepared/'units.json', prepared/'sources.json', prepared/'preparation_receipt.json',
        prepared/'balanced_review_block_receipt.json', prepared/'center_amendment.json',
        prepared/'frame_features.npy', prepared/'draft_logits.npy', prepared/'draft_predictions.npy',
        prepared/'data_plan.json', job/'receipt.json',
        root/'data/derived/two_athlete/heel_data_ablation_v40/comparison.json']
    paths += [job/name for name in model['arrays']]
    paths += [baseline/name for name in model['baseline_input_hashes']]
    for p in paths:
        protected[str(p)] = sha(p)
    result = diagnose(packet, read(human)['review'], read(prepared/'sources.json'),
                      units, predictions, {u['source_group'] for u in read(baseline/'units.json')})
    expected_aliases = read(prepared/'center_amendment.json')['collisions']
    if result['center_aliases'] != expected_aliases:
        raise ValueError('Previously frozen center rule differs')
    result['review_revision'] = revision
    target = output/revision
    target.mkdir(parents=True, exist_ok=True)
    write(target/'reference.json', export_reference(packet, read(human)['review']))
    write(target/'summary.json', result)
    content = report(result)
    path = target/'report.md'
    if path.exists() and path.read_text(encoding='utf-8') != content:
        raise ValueError('Frozen report differs')
    if not path.exists():
        path.write_text(content, encoding='utf-8')
    if any(sha(Path(p)) != h for p, h in protected.items()):
        raise ValueError('Input changed during snapshot; retry')
    code = [Path(__file__), Path(__file__).with_name('heel_new_result_v39.py'),
            Path(__file__).with_name('heel_binary_core_v36.py'),
            Path(__file__).with_name('heel_contrast_center_fix_v41.py')]
    write(target/'receipt.json', dict(revision=revision, packet_id=ident,
        code_sha256={p.name: sha(p) for p in code}, protected=protected,
        outputs={p.name: sha(p) for p in (target/'reference.json', target/'summary.json', path)},
        annotation_writes=0, optimizer_steps=0, encoder_updates=0, independent_test=False,
        frozen_predictions_reconstructed=True, reviewer_name_exported=False,
        source_domains_separate=True, center_alias_rule_reused=True))
    print(dict(submitted=True, revision=revision, clips=result['total_clips'],
               human_segments=result['human_segments'], seconds=result['total_seconds'],
               optimizer_steps=0, unique_centers=result['unique_centers']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    freeze(a.root, a.output)
