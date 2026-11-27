"""Freeze submitted semantic truth and report label coverage without relabelling."""
import argparse
from collections import Counter
from pathlib import Path

from heel_semantic_v34 import LABELS, export_reference, packet_id, validate
from heel_setup_geometry_probe_v1 import read, sha, write


def summarize(packet, review, sources):
    status = validate(review, packet, review['reviewer_slot'], False)
    if not status['submitted']: raise ValueError('Real submitted review required')
    by_id = {s['id']: s for s in sources}
    if len(by_id) != len(sources) or set(by_id) != {c['id'] for c in packet['clips']}:
        raise ValueError('Exact unique source mapping required')
    durations = {k: 0. for k in LABELS if k != 'unreviewed'}
    counts = Counter(); groups = {k: set() for k in durations}; rows = []; proposal_changes = []; prior_unchanged = []
    for clip in packet['clips']:
        decision = review['clips'][clip['id']]; merged = []
        if all(d['provenance'].startswith('previous_v26') for d in clip['draft_segments']):
            prior_unchanged.append([(s['start_s'],s['end_s'],s['label']) for s in decision['segments']] ==
                                   [(s['start_s'],s['end_s'],s['suggested_label']) for s in clip['draft_segments']])
        for segment in decision['segments']:
            label = segment['label']; dt = segment['end_s']-segment['start_s']
            durations[label] += dt; counts[label] += 1
            groups[label].add(by_id[clip['id']]['source_group'])
            if merged and merged[-1]['label'] == label:
                merged[-1]['end_s'] = segment['end_s']
            else: merged.append(dict(start_s=segment['start_s'], end_s=segment['end_s'], label=label))
            for draft in clip['draft_segments']:
                overlap = max(0., min(segment['end_s'], draft['end_s'])-max(segment['start_s'], draft['start_s']))
                if overlap and label != draft['suggested_label']:
                    proposal_changes.append(dict(clip=clip['id'], draft_id=draft['id'],
                        suggested_label=draft['suggested_label'], confirmed_label=label,
                        overlap_s=overlap, draft_provenance=draft['provenance']))
        rows.append(dict(id=clip['id'], scene=decision['scene'], duration_s=clip['duration_s'],
            source_group=by_id[clip['id']]['source_group'], merged_segments=merged,
            heel_seconds=sum(s['end_s']-s['start_s'] for s in merged if s['label']=='heel_control_visible')))
    # A fold is only a data-shape check: no optimizer use approval is inferred.
    eligible = [r for r in rows if r['scene']=='two_target_athletes']
    folds = []
    for group in sorted({r['source_group'] for r in eligible}):
        train = [r for r in eligible if r['source_group'] != group]
        held = [r for r in eligible if r['source_group'] == group]
        def coverage(items):
            labels = {s['label'] for r in items for s in r['merged_segments'] if s['label'] != 'unassessable'}
            return dict(labels=sorted(labels), positive='heel_control_visible' in labels,
                observable_non_target=bool(labels & {'entanglement','other_foot_control','other_or_none'}))
        a, b = coverage(train), coverage(held)
        folds.append(dict(held_group=group, train_clips=[r['id'] for r in train], held_clips=[r['id'] for r in held],
            train_coverage=a, held_coverage=b,
            binary_data_shape_eligible=a['positive'] and a['observable_non_target'] and b['positive'] and b['observable_non_target'],
            training_authorized=False))
    return dict(schema='heel-semantic-summary-v35', full_review_submitted=True,
        total_clips=len(rows), total_seconds=sum(r['duration_s'] for r in rows),
        raw_segments=sum(counts.values()), merged_segments=sum(len(r['merged_segments']) for r in rows),
        label_seconds=durations, label_segments={k: counts[k] for k in durations},
        label_source_groups={k: sorted(v) for k,v in groups.items()}, original_groups=len({r['source_group'] for r in rows}),
        clips=rows, proposal_changes=proposal_changes, group_folds=folds,
        prior_state_and_boundaries_unchanged=bool(prior_unchanged) and all(prior_unchanged),
        other_foot_contrast_ready=bool(durations['other_foot_control']),
        events=sum(len(c['events']) for c in review['clips'].values()),
        prediction_exposure=True, independent_test=False, optimizer_steps=0, annotation_writes=0,
        missing_other_foot_control_is_not_proof_of_absence_in_all_bjj=True,
        no_automatic_binary_label_conversion=True, clinical_results=None)


def report(result):
    labels = {'heel_control_visible':'힐훅 형태 뒤꿈치 파지', 'other_foot_control':'다른 발 제어',
              'entanglement':'하체 얽힘', 'other_or_none':'기타 동작', 'unassessable':'판단 불가'}
    lines = ['# 제출된 파지 구분 답지 결과 v35', '', '확인일: 2026-10-07.',
        '검토자 1의 실제 제출 답지를 읽기 전용으로 고정했다. 이전 v26 답지와 v32 점수는 변경하지 않았다.', '',
        f"- 영상 {result['total_clips']}개, {result['total_seconds']:.6f}초, 원본 그룹 {result['original_groups']}개.",
        f"- 사람 확인 구간 {result['raw_segments']}개; 인접 동일 상태 병합 후 {result['merged_segments']}개.",
        '- AI/이전 표시를 본 단일 검토자의 개발용 답지다. 독립·맹검 전문가 합의가 아니다.', '',
        '| 상태 | 확인 구간 수 | 시간(초) | 원본 그룹 수 |', '|---|---:|---:|---:|']
    for label, name in labels.items():
        lines.append(f"| {name} | {result['label_segments'][label]} | {result['label_seconds'][label]:.6f} | {len(result['label_source_groups'][label])} |")
    lines += ['', '## 이번 검토에서 확인한 것', '',
        '- 기존 검토 영상의 상태·경계 유지 여부: '+str(result['prior_state_and_boundaries_unchanged'])+'. 제목만으로 기존 답지를 바꾸지 않았다.']
    for clip in result['clips']:
        if clip['id'].startswith('edu'):
            confirmed = sum(c['overlap_s'] for c in result['proposal_changes'] if c['clip']==clip['id'] and
                            c['suggested_label']=='unreviewed' and c['confirmed_label']=='heel_control_visible')
            lines.append(f"- {clip['id']}: 이전 미검토 후보 중 {confirmed:.6f}초를 이번 사람이 파지로 확인했다.")
    lines += [
        '- 미검토 부분을 사람이 확인한 것은 AI 오류율의 측정이 아니다. 초기 후보는 완전 예측 정답이 아니었다.', '',
        '## 비교학습에 대한 판단', '',
        ('- 이번 답지에서 다른 발 제어 표본은 0개다. 따라서 힐훅 파지 대 다른 발 제어 구분 성능을 계산하거나 해당 클래스 학습이 완료됐다고 주장할 수 없다.'
         if not result['other_foot_contrast_ready'] else '- 다른 발 제어 표본이 있다. 실제 비교 가능 여부는 원본 그룹별 클래스 분포와 사용 근거로 추가 점검한다.'),
        '- 파지와 관측 가능한 비파지(얽힘·기타)를 비교하는 개발 실험은 데이터 모양을 점검할 수 있다. 가림·판단 불가를 음성으로 합치지 않는다.',
        '- 아래 원본 제외 표는 학습 전 클래스 유무 검사일 뿐 교차검증 점수나 학습 실행 결과가 아니다.',
        '- BattleBeetle의 기존 영상 4와 교육 후보 2는 같은 원본 세션 그룹으로 유지한다.', '',
        '| 제외 원본 그룹 | 학습 클립 | 평가 클립 | 양쪽에 파지·비파지 존재 |', '|---|---|---|---|']
    for fold in result['group_folds']:
        lines.append(f"| {fold['held_group']} | {', '.join(fold['train_clips'])} | {', '.join(fold['held_clips'])} | {fold['binary_data_shape_eligible']} |")
    lines += ['',
        '- 사용 근거가 미확인인 시합 원본은 최적화 승인으로 승격하지 않았다. CC 표시 교육 자료도 저장된 표시와 실제 사용 근거를 별도로 검토해야 한다.',
        '- 이번 단계의 새 학습 업데이트는 0회다. 답지 수집을 모델 인식률 향상으로 표현하지 않는다.',
        '- 탭·해제 표시가 없어 반응 지연, 부상 확률 또는 부상 예방 효과는 미산출이다.', '',
        '## 다음 실험 범위', '',
        '우선 사용 근거가 기록된 교육 원본에서 파지/관측 가능한 비파지 개발 비교를 구성한다. '
        '동일 프레임 특징과 동일 용량의 분류기를 사용해 단일 프레임과 시간 문맥을 비교하고, 원본 세션을 분리한다. '
        '다른 발 제어와의 혼동 실험은 해당 사람이 확인한 표본을 추가한 후 별도 수행한다.', '']
    return '\n'.join(lines)


def freeze(root, output):
    prepared = root/'data/derived/two_athlete/heel_semantic_v34'
    answers = root/'data/annotations/heel_semantic_v34'
    packet_path = prepared/'packet/packet.json'; packet = read(packet_path)
    raw = dict(packet); ident = raw.pop('packet_id')
    if packet_id(raw) != ident: raise ValueError('Packet hash differs')
    if read(answers/'access.json')['qa'] is not False or read(answers/'access.json')['packet_id'] != ident:
        raise ValueError('Real matching review store required')
    head = answers/'reviewer_1/head.json'; before = sha(head); revision = read(head)['revision']
    if not isinstance(revision,str) or len(revision)!=64 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('Invalid human revision')
    human_path = head.parent/'revisions'/(revision+'.json')
    if sha(human_path) != revision: raise ValueError('Human revision changed')
    review = read(human_path)['review']; sources = read(prepared/'sources.json')
    result = summarize(packet, review, sources); result['review_revision'] = revision
    reference = export_reference(packet, review)
    protected = read(prepared/'provenance.json')['protected']
    for p in (head, human_path, packet_path, prepared/'sources.json'):
        protected[str(p)] = sha(p)
    if any(sha(Path(p)) != h for p,h in protected.items()): raise ValueError('Old input changed')
    target = output/revision; target.mkdir(parents=True, exist_ok=True)
    write(target/'summary.json', result); write(target/'reference.json', reference)
    text = report(result); path = target/'report.md'
    if path.exists() and path.read_text(encoding='utf-8') != text: raise ValueError('Frozen report differs')
    if not path.exists(): path.write_text(text, encoding='utf-8')
    if sha(head) != before: raise ValueError('Human head changed; retry snapshot')
    write(target/'receipt.json', dict(revision=revision, code_sha256=sha(Path(__file__)), protected=protected,
        outputs={p.name:sha(p) for p in (target/'summary.json', target/'reference.json', path)},
        annotation_writes=0, optimizer_steps=0, independent_test=False))
    print(dict(revision=revision, submitted=True, clips=result['total_clips'],
        label_seconds=result['label_seconds'], other_foot_contrast_ready=result['other_foot_contrast_ready']))


if __name__=='__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True); a=p.parse_args(); freeze(a.root,a.output)
