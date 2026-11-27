"""Explicit provisional subset scoring; never submit or infer missing scenes."""
import argparse
import copy
from pathlib import Path

from heel_comparison_core_v30 import aggregate_clips
from heel_interval_metrics_v26 import measure
from heel_interval_v26 import validate
from heel_setup_geometry_probe_v1 import read, sha, write


def confirmed_subset(packet, review):
    validate(review, packet, review['reviewer_slot'], False)
    included = []; excluded = []
    for clip in packet['clips']:
        decision = review['clips'][clip['id']]
        reasons = []
        if decision['scene'] != 'two_target_athletes': reasons.append('scene_not_confirmed_for_two_athletes')
        if any(not s['reviewed'] for s in decision['segments']): reasons.append('unreviewed_segments')
        if reasons:
            excluded.append(dict(id=clip['id'], duration_s=clip['duration_s'], reasons=reasons)); continue
        segments = []
        for row in decision['segments']:
            if segments and segments[-1]['label'] == row['label']:
                segments[-1]['end_s'] = row['end_s']
            else: segments.append(copy.deepcopy(row))
        for i, row in enumerate(segments):
            row['onset_evaluable'] = bool(row['label'] == 'heel_control_visible' and i and segments[i-1]['label'] not in ('unassessable', 'unreviewed'))
        included.append(dict(id=clip['id'], duration_s=clip['duration_s'], segments=segments,
                             events_status=decision['events_status'], events=copy.deepcopy(decision['events'])))
    return included, excluded


def evaluate(packet, review, preview, sources):
    included, excluded = confirmed_subset(packet, review)
    source_map = {s['id']: s['source_group'] for s in sources}
    if set(source_map) != {c['id'] for c in packet['clips']}:
        raise ValueError('Original-source mapping differs')
    methods = []
    for method in preview['methods']:
        outputs = {c['id']: c for c in method['clips']}
        if len(outputs) != len(packet['clips']) or set(outputs) != set(source_map):
            raise ValueError('Predictions do not cover exact packet clip set')
        scored = []
        for ref in included:
            predicted = outputs[ref['id']]
            if predicted['duration_s'] != ref['duration_s']:
                raise ValueError('Prediction and human clocks differ')
            scored.append(dict(clip=ref['id'], duration_s=ref['duration_s'],
                metrics=measure(ref['segments'], predicted['predictions'], ref['duration_s'], .5)))
        totals = {k: sum(c['metrics']['duration_counts'][k] for c in scored) for k in ('tp_s', 'fp_s', 'fn_s', 'tn_s', 'model_abstain_s', 'human_unknown_s')}
        positive = totals['tp_s'] + totals['fn_s']
        denominator = 2*totals['tp_s'] + totals['fp_s'] + totals['fn_s']
        methods.append(dict(arm=method['arm'], aggregate=aggregate_clips(scored), duration_counts=totals,
            target_time_recall=totals['tp_s']/positive if positive else None,
            target_time_f1=2*totals['tp_s']/denominator if denominator else None, clips=scored))
    included_s = sum(c['duration_s'] for c in included); all_s = sum(c['duration_s'] for c in packet['clips'])
    return dict(schema='heel-review-result-v31', full_review_submitted=review['submitted'],
        evaluation_scope='submitted_development_review' if review['submitted'] else 'provisional_confirmed_subset_of_unsubmitted_review',
        included_clips=[c['id'] for c in included], excluded_clips=excluded, included_seconds=included_s,
        whole_packet_seconds=all_s, scene_confirmed_time_fraction=included_s/all_s if all_s else None,
        original_groups=len({source_map[c['id']] for c in included}), methods=methods,
        prediction_exposure=True, independent_test=False, threshold=.5, temporal_iou_threshold=.5,
        annotation_writes=0, training_steps=0, clinical_results=None, reference=included,
        event_annotations=sum(len(c['events']) for c in included),
        model_start_time_errors_are_not_injury_warning_latency=True)


def report(result):
    def value(x): return '미산출' if x is None else f'{x:.4f}'
    lines = ['# 검토 답지 기반 기존 모델 비교 v31', '',
        '단일 프레임/시간 모델 학습 비교가 아닌 기존 약한 모델 원출력/시간 평균 후처리의 개발용 대조다.',
        '실제 부상·부상 예방 효과·독립 시험 정확도로 해석하지 않는다.', '',
        f"- 전체 제출: {result['full_review_submitted']}",
        f"- 평가 범위: {', '.join(result['included_clips']) or '없음'}",
        f"- 포함 시간: {result['included_seconds']:.6f}초 / 전체 {result['whole_packet_seconds']:.6f}초",
        f"- 포함 원본 그룹: {result['original_groups']}개",
        f"- 제외 영상: {', '.join(c['id'] for c in result['excluded_clips']) or '없음'}", '',
        '| 방법 | 사건 F1(tIoU≥0.5) | TP / FP / FN | 목표 시간 재현율 | 시작 MAE(초) |',
        '|---|---:|---|---:|---:|']
    for m in result['methods']:
        a = m['aggregate']; e = a['event_counts']
        lines.append(f"| {m['arm']} | {value(a['event_f1'])} | {e['tp']} / {e['fp']} / {e['fn']} | {value(m['target_time_recall'])} | {value(a['onset_mae_s'])} |")
    lines += ['', '## 해석 조건', '',
        '- 전체 제출이 False면 확인된 장면의 잠정 부분 평가다. 미확인 장면을 임의로 포함하지 않았다.',
        '- 사건 FP는 사람 구간과 tIoU 기준으로 대응되지 않은 예측 구간이다. 정답 구간 안의 짧은 조각도 FP로 집계될 수 있다.',
        '- 예측 개수나 FP 감소만으로 개선을 주장하지 않는다. 목표 시간 재현율과 미탐도 함께 본다.',
        '- 일치한 평가 가능 시작 사건이 없으면 시작 오차는 미산출이다. 0초로 대체하지 않는다.',
        '- 관측 불가가 있는 클립은 완전 사건 F1에서 제외된다. 세부 분모는 JSON의 event_metric_clips/minutes에 기록한다.',
        '- 검토자는 AI 후보에 노출됐고 기존 개발 원본을 사용했다. 전문가 합의·독립 일반화 성능이 아니다.',
        '- 탭·해제 표시가 없으면 과정 시간이나 부상 라벨을 만들지 않는다.', '']
    return '\n'.join(lines)


def freeze(prepared, answers, preview_path, output):
    packet = read(prepared/'packet.json'); preview = read(preview_path)
    if preview['packet_sha256'] != sha(prepared/'packet.json') or preview['units_sha256'] != sha(prepared/'units.json'):
        raise ValueError('Prediction packet identity differs')
    head = answers/'reviewer_1/head.json'; before = sha(head); revision = read(head)['revision']
    if not isinstance(revision, str) or len(revision) != 64 or any(x not in '0123456789abcdef' for x in revision):
        raise ValueError('Invalid human revision')
    path = head.parent/'revisions'/(revision+'.json'); access = read(answers/'access.json')
    if sha(path) != revision or access['qa'] is not False or access['packet_id'] != packet['packet_id']:
        raise ValueError('Unchanged real human review required')
    review = read(path)['review']; result = evaluate(packet, review, preview, read(prepared/'sources.json'))
    result['review_revision'] = revision
    if sha(head) != before: raise ValueError('Human review changed during snapshot; retry')
    folder = output/revision; folder.mkdir(parents=True, exist_ok=True)
    write(folder/'result.json', result); write(folder/'human_snapshot.json', dict(packet=packet, review=review))
    text = report(result); path_report = folder/'report.md'
    if path_report.exists() and path_report.read_text(encoding='utf-8') != text: raise ValueError('Frozen report differs')
    if not path_report.exists(): path_report.write_text(text, encoding='utf-8')
    write(folder/'receipt.json', dict(revision=revision, human_revision_sha256=sha(path),
        preview_sha256=sha(preview_path), code_sha256=sha(Path(__file__)),
        result_sha256=sha(folder/'result.json'), report_sha256=sha(path_report),
        annotation_writes=0, training_steps=0, independent_test=False))
    print(dict(revision=revision, full_submission=result['full_review_submitted'], included=result['included_clips'],
        methods=[dict(arm=m['arm'], event_f1=m['aggregate']['event_f1'], target_time_recall=m['target_time_recall']) for m in result['methods']]))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--prepared',type=Path,required=True); p.add_argument('--answers',type=Path,required=True)
    p.add_argument('--preview',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); freeze(a.prepared,a.answers,a.preview,a.output)
