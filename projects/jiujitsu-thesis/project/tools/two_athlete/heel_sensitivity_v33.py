"""Post-result source-removal analysis of frozen, previously scored predictions."""
import argparse
import copy
import math
from pathlib import Path

from heel_comparison_core_v30 import aggregate_clips
from heel_setup_geometry_probe_v1 import read, sha, write


ARMS = ('weak_raw', 'weak_temporal_mean3')
REVISION = '09def5e98036ba92dad6e398583f70efde95877ed4c7f05467a8285840ef3cc2'
COUNTS = ('tp_s', 'fp_s', 'fn_s', 'tn_s', 'model_abstain_s', 'human_unknown_s')
NEW_CANDIDATES = ('OB5Z-2nZnzg', 'NltrDyH8PLQ')


def summarize(clips):
    totals = {key: sum(c['metrics']['duration_counts'][key] for c in clips) for key in COUNTS}
    positive = totals['tp_s'] + totals['fn_s']
    return dict(aggregate=aggregate_clips(clips), duration_counts=totals,
                target_time_recall=totals['tp_s']/positive if positive else None,
                target_seconds=positive)


def same_numbers(actual, expected):
    if isinstance(actual, dict) and isinstance(expected, dict):
        return set(actual) == set(expected) and all(same_numbers(actual[k], expected[k]) for k in actual)
    if isinstance(actual, (int, float)) and not isinstance(actual, bool) and isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
    return actual == expected


def analyze(result, sources):
    if not result['full_review_submitted'] or result['independent_test']:
        raise ValueError('Submitted development result required')
    ids = result['included_clips']
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Nonempty unique included clip set required')
    source_map = {s['id']: s['source_group'] for s in sources}
    if len(source_map) != len(sources) or not set(ids) <= set(source_map):
        raise ValueError('Source identity missing or duplicated')
    if [m['arm'] for m in result['methods']] != list(ARMS):
        raise ValueError('Exact frozen comparator arms required')
    for method in result['methods']:
        if [c['clip'] for c in method['clips']] != ids:
            raise ValueError('Frozen scored clip identity differs')
        summary = summarize(method['clips'])
        for key in ('aggregate', 'duration_counts', 'target_time_recall'):
            if not same_numbers(summary[key], method[key]):
                raise ValueError('Frozen aggregate does not reproduce')
    groups = sorted({source_map[i] for i in ids})
    scenarios = []
    # Removal is descriptive robustness analysis, not retraining or cross-validation.
    for removed in [None, *groups]:
        kept = [i for i in ids if source_map[i] != removed]
        methods = []
        for method in result['methods']:
            clips = [c for c in method['clips'] if c['clip'] in kept]
            methods.append(dict(arm=method['arm'], **summarize(clips)))
        scenarios.append(dict(removed_group=removed, included_clips=kept,
                              original_groups=len({source_map[i] for i in kept}), methods=methods))
    contributions = []
    for ident in ids:
        methods = []
        for method in result['methods']:
            row = next(c for c in method['clips'] if c['clip'] == ident)
            methods.append(dict(arm=method['arm'], **summarize([row])))
        contributions.append(dict(clip=ident, source_group=source_map[ident], methods=methods))
    return dict(schema='heel-sensitivity-v33', analysis_kind='post_result_source_removal_sensitivity',
                review_revision=result.get('review_revision'), scenarios=scenarios,
                clip_contributions=contributions, independent_test=False,
                labels_changed=False, annotation_writes=0, training_steps=0,
                hyperparameter_selection=False, excluded_unknown_clips=copy.deepcopy(result['excluded_clips']),
                heel_hook_technique_confirmed=False, clinical_results=None)


def candidates(intake, weak_labels, sources):
    rows = []
    existing_ids = {s['source_url'].split('v=')[-1] for s in sources}
    for ident in NEW_CANDIDATES:
        folder = intake/ident
        metadata_path = folder/'metadata.json'; receipt_path = folder/'receipt.json'
        metadata = read(metadata_path); receipt = read(receipt_path)
        if sha(metadata_path) != receipt['metadata_sha256'] or sha(folder/'source.mp4') != receipt['source_sha256']:
            raise ValueError('Candidate intake hash differs')
        if metadata['id'] != ident or receipt['video_id'] != ident or 'creative commons' not in metadata['license'].lower():
            raise ValueError('Candidate identity or retained CC signal differs')
        if metadata['license'] != receipt['source_license_signal']:
            raise ValueError('Candidate retained license signals differ')
        proposals = [c for c in weak_labels['clips'] if c['video_id'] == ident]
        if not proposals or any(c['role'] != 'weak_train' for c in proposals):
            raise ValueError('Expected previously used weak training candidates')
        groups = {c['group'] for c in proposals}
        if len(groups) != 1:
            raise ValueError('Repeated demonstrations must share one group')
        group = next(iter(groups))
        rows.append(dict(video_id=ident, title=metadata['title'], author=metadata['channel'],
            url=metadata['webpage_url'], local_source=str((folder/'source.mp4').resolve()),
            source_sha256=receipt['source_sha256'], metadata_sha256=receipt['metadata_sha256'],
            retained_license_signal=metadata['license'], license_rechecked_online=False,
            attribution_required=True, copyright_chain_independently_verified=False,
            source_group=group, shares_current_source_group=group in {s['source_group'] for s in sources},
            new_to_current_packet=ident not in existing_ids, previously_weak_training_candidate=True,
            fresh_independent_test_candidate=False, human_truth_ready=False,
            optimization_approved=False,
            suggested_source_ranges=[dict(start_s=c['start_s'], end_s=c['end_s'],
                role='continuous_context_for_human_review_not_ground_truth') for c in proposals],
            weak_label_origin=weak_labels['label_origin'], title_used_as_frame_label=False))
    return dict(schema='heel-next-data-v33', sources=rows, automatic_human_labels_created=0,
                automatic_optimizer_approvals_created=0, clinical_labels_created=0,
                requirements=['verify heel encirclement separately from generic hand-foot control',
                    'retain other joint locks as separately adjudicated hard negatives',
                    'retain occlusion as unknown, not negative',
                    'keep repeated demonstrations and same-session material in one source group',
                    'audit use basis before optimization; no original source republication'])


def report(result, inventory):
    def fmt(x): return '미산출' if x is None else f'{x:.4f}'
    names = {'tonon_aoki_one_2017_bout': '영상 1·2 원본',
             'jones_shields_polaris_bout': '영상 3 원본',
             'battlebeetle_penco_session': '영상 4 원본', 'dan_practice_session': '영상 6 원본'}
    lines = ['# 원본별 민감도 분석 및 다음 데이터 준비 v33', '',
        '분석일: 2026-10-07. 기존 v32 결과를 본 뒤 추가한 탐색적 분석이다.',
        '기존 답지와 예측은 수정하지 않았다. 재학습, 교차검증, 새 독립 시험이 아니다.', '',
        '## 고정 예측의 원본 제외 민감도', '',
        '| 제외 원본 | 남은 클립 | 원출력 F1 | 평균 후처리 F1 | 원출력 시간 재현율 | 평균 시간 재현율 |',
        '|---|---:|---:|---:|---:|---:|']
    for scenario in result['scenarios']:
        a, b = scenario['methods']
        name = names.get(scenario['removed_group'], scenario['removed_group']) if scenario['removed_group'] else '없음(기존 전체)'
        lines.append(f"| {name} | {len(scenario['included_clips'])} | {fmt(a['aggregate']['event_f1'])} | {fmt(b['aggregate']['event_f1'])} | {fmt(a['target_time_recall'])} | {fmt(b['target_time_recall'])} |")
    lines += ['', '## 해석', '',
        '- 사건 F1은 tIoU≥0.5 기준이다. 정답 안의 짧은 예측 조각도 일치 기준을 충족하지 못하면 사건 FP가 된다.',
        '- 현재 유일한 사건 TP는 영상 4다. 이 원본을 제외하면 두 방법 모두 사건 F1=0이다.',
        '- 전체에서 시간 평균은 사건 분절을 줄이지만 목표 시간 재현율은 떨어진다. 일반적인 인식 향상으로 해석하지 않는다.',
        '- 영상 4는 입수 당시 니바 비교 사례였다. 제목만으로 정답을 변경하지 않으며, 일반 발 제어와 힐훅 형태 뒤꿈치 파지의 구분을 추가 확인해야 한다.',
        '- 영상 4 제외 분석은 라벨 오류를 확정하는 것이 아니다. 전체 결과와 함께 보고하며 유리한 범위만 선택하지 않는다.',
        '- 제외 후 시작 오차의 대응 표본이 없으면 미산출이다. 0초 지연이나 즉시 경고로 보고하지 않는다.',
        '- 영상 5의 판단 불가는 모든 시나리오에서 유지된다. 음성 정답으로 바꾸지 않았다.',
        '- 서로 겹치는 제거 시나리오는 독립 표본이 아니다. 유의성 검정이나 일반화 신뢰구간을 만들지 않았다.', '',
        '## 다음 교육 영상 후보', '',
        '새 다운로드 없이 기존 원본/메타데이터 해시를 대조했다. 과거 약한 학습 후보여서 새 독립 시험 자료로 쓰지 않는다.', '',
        '| 출처 | 후보 원본 시간(초) | 사용 범위 |', '|---|---|---|']
    for source in inventory['sources']:
        ranges = ', '.join(f"{r['start_s']:g}–{r['end_s']:g}" for r in source['suggested_source_ranges'])
        lines.append(f"| [{source['author']} · {source['video_id']}]({source['url']}) | {ranges} | 사람 검토 후 개발/학습 후보 |")
    lines += ['',
        '- BattleBeetle 힐훅 교육 영상은 영상 4와 같은 선수·세션 그룹으로 묶는다. 영상이 다르다는 이유로 시험 독립성을 주장하지 않는다.',
        '- 후보 범위는 과거 AI의 시각 추정에서 가져왔다. 정확한 시작·끝 및 기술 유형은 아직 사람 정답이 아니다.',
        '- 저장된 YouTube CC Attribution 표시와 원본 해시를 확인했지만, 현재 온라인 표시 재확인 및 권리 사슬 인증은 하지 않았다.',
        '- 다음 학습 승인 기록은 생성하지 않았다. 일반 발 파지와 힐훅 파지를 확인한 뒤 사용 근거를 기록해야 한다.',
        '- 공통 라벨은 얽힘 / 힐훅 형태 뒤꿈치 파지 관측 / 다른 발 제어 / 기타 / 판단 불가로 구분하는 방향을 권고한다. 기존 v26 라벨은 유지한다.', '',
        '## 논문에 넣을 현재 결론', '',
        '소규모 개발 자료에서 시간 평균 후처리는 예측 구간의 분절을 줄였으나, 시간 재현율의 손실과 원본별 민감도가 확인되었다. '
        '현재 결과는 힐훅 인식의 일반적 우월성이나 부상 예방 효과를 입증하지 않는다. '
        '다른 하체 관절기의 발 제어와 힐훅 형태의 파지를 구분하는 정답 정의와 독립 자료 확보가 우선이다.', '',
        '## 참고 근거', '',
        '- [MS-TCN, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Abu_Farha_MS-TCN_Multi-Stage_Temporal_Convolutional_Network_for_Action_Segmentation_CVPR_2019_paper.html): 과분절을 고려하는 시간 분할 연구. 현재 단순 평균을 MS-TCN 구현이나 동등한 효과로 주장하지 않는다.',
        '- [YouTube 라이선스 안내](https://support.google.com/youtube/answer/2797468): CC BY 조건에 따른 재사용 안내. 개별 업로더의 권리 보유를 본 분석이 인증하는 것은 아니다.', '']
    return '\n'.join(lines)


def build(root, output):
    frozen = root/'data/derived/two_athlete/heel_comparison_full_review_v32/scored'/REVISION
    prepared = root/'data/derived/two_athlete/heel_comparison_v30'
    receipt = read(frozen/'receipt.json')
    result_path = frozen/'result.json'; result = read(result_path)
    if sha(result_path) != receipt['result_sha256'] or result['review_revision'] != REVISION:
        raise ValueError('Frozen v32 identity differs')
    human = root/'data/annotations/heel_interval_v26/reviewer_1/revisions'/(REVISION+'.json')
    head = human.parent.parent/'head.json'
    if sha(human) != REVISION or read(head)['revision'] != REVISION:
        raise ValueError('Current human head differs; freeze a new baseline first')
    protected = {str(p): sha(p) for p in (head, human, result_path, frozen/'receipt.json', prepared/'sources.json', prepared/'input_seal.json')}
    sources = read(prepared/'sources.json')
    sensitivity = analyze(result, sources)
    inventory = candidates(root/'data/derived/two_athlete/youtube_event_diversity_v2/intake',
        read(root/'tools/two_athlete/youtube_event_weak_labels_v2.json'), sources)
    output.mkdir(parents=True, exist_ok=True)
    write(output/'sensitivity.json', sensitivity); write(output/'next_candidates.json', inventory)
    text = report(sensitivity, inventory); path = output/'report.md'
    if path.exists() and path.read_text(encoding='utf-8') != text:
        raise ValueError('Frozen report differs')
    if not path.exists(): path.write_text(text, encoding='utf-8')
    if any(sha(Path(p)) != expected for p, expected in protected.items()):
        raise ValueError('Protected inputs changed during audit')
    write(output/'receipt.json', dict(schema='heel-sensitivity-receipt-v33', code_sha256=sha(Path(__file__)),
        protected=protected, outputs={p.name: sha(p) for p in (output/'sensitivity.json', output/'next_candidates.json', path)},
        annotation_writes=0, optimizer_steps=0, old_results_preserved=True, independent_test=False))
    print(dict(scenarios=len(sensitivity['scenarios']), candidate_sources=len(inventory['sources']),
               annotation_writes=0, optimizer_steps=0, independent_test=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); a = p.parse_args()
    build(a.root, a.output)
