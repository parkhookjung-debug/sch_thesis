"""Read-only training/held-source and native clock diagnostics; no label correction."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from heel_binary_core_v36 import metrics, PROTOCOL as BINARY
from heel_data_ablation_v40 import verify
from heel_dino_rank_v61 import load as base_load
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_source_ablation_v52 import forward
from heel_source_balance_v53 import diagnostics

CONDITIONS = ('resnet_baseline', 'video_baseline', 'dino_center', 'dino_patch_mean')
PROTOCOL = dict(schema='heel-failure-audit-v62', conditions=list(CONDITIONS), seeds=[2701, 2702, 2703],
    encoder_updates=0, optimizer_steps=0, annotation_writes=0, production_model_modified=False,
    independent_test=False, training_scores_are_resubstitution=True, reviewer_count_causal_effect=None,
    visibility_ground_truth=False, auto_relabel=False, threshold_tuning=False,
    clock='compare native frame metadata -> packet frame_times_s -> submitted segment -> fixed target',
    examples='seed2701 DINO patch baseline; each source/outcome deepest inside submitted segment, then earliest row',
    example_scope='outcome-stratified diagnostic examples, not independent or random sampling')


def clock_row(unit, target, frames, packet, review, task):
    clip = next(c for c in packet['clips'] if c['id'] == unit['clip'])
    rows = [frames[i] for i in unit['frame_rows']]
    if len(rows) != 16 or unit['center_frame_row'] != unit['frame_rows'][8]: raise ValueError('Fixed 16-frame center differs')
    if task['key'] != unit['reference_set']+'_'+unit['key'] or task['source_group'] != unit['source_group'] or task['clip'] != unit['clip']:
        raise ValueError('Encoder window identity differs')
    times = []; offsets = []
    for f, encoded in zip(rows, task['frames']):
        if f['clip'] != unit['clip'] or f['image'] != encoded['image'] or f['image_sha256'] != encoded['image_sha256']:
            raise ValueError('Frame provenance differs')
        t = clip['frame_times_s'][f['native_index']]
        times.append(t); offsets.append(f['source_local_s']-t)
    if any(b <= a for a, b in zip(times, times[1:])): raise ValueError('Native clock order differs')
    error = abs(times[8]-unit['reference_time_s'])
    spread = max(offsets)-min(offsets)
    if error > 1e-6 or spread > 1e-6: raise ValueError('Native/answer clock mismatch')
    decision = review['clips'][unit['clip']]
    segments = [s for s in decision['segments'] if s['start_s'] <= times[8] < s['end_s']]
    if len(segments) != 1: raise ValueError('Unique answer coverage required')
    s = segments[0]; expected = BINARY['mapping'][s['label']] if decision['scene'] == 'two_target_athletes' else -100
    if target != expected: raise ValueError('Submitted target differs')
    # Same-state annotation blocks do not create a semantic transition.
    crossing = any(times[0] < z['start_s'] <= times[-1] and previous['label'] != z['label']
        for previous, z in zip(decision['segments'], decision['segments'][1:]))
    return dict(center_error_s=error, source_offset_spread_s=spread, source_offset_s=float(np.mean(offsets)),
        reference_time_s=times[8], source_time_s=rows[8]['source_local_s'], label=s['label'],
        scene=decision['scene'], evidence=s.get('evidence'), segment_start_s=s['start_s'], segment_end_s=s['end_s'],
        distance_to_segment_edge_s=min(times[8]-s['start_s'], s['end_s']-times[8]),
        window_crosses_semantic_boundary=crossing, center_frame=rows[8], display_frames=[rows[i] for i in (0, 8, 15)])


def group_stats(units, y, rows, logits):
    if len(rows) != len(logits) or len(rows) != len(set(rows)): raise ValueError('Unique corresponding diagnostic rows required')
    groups = []
    for group in sorted({units[i]['source_group'] for i in rows}):
        pos = [j for j, i in enumerate(rows) if units[i]['source_group'] == group]
        labels = y[[rows[j] for j in pos]]; ll = logits[pos]
        groups.append(dict(group=group, metrics=metrics(labels, ll.argmax(1)), diagnostic=diagnostics(labels, ll)))
    both = [g for g in groups if g['metrics']['balanced_accuracy'] is not None]
    return dict(pooled=metrics(y[rows], logits.argmax(1)), groups=groups, both_class_groups=len(both),
        macro_balanced_accuracy=float(np.mean([g['metrics']['balanced_accuracy'] for g in both])) if both else None,
        macro_auc=float(np.mean([g['diagnostic']['within_source_auc'] for g in both])) if both else None,
        constant_both_class_groups=sum(g['diagnostic']['constant_known_output'] for g in both))


def choose_examples(units, y, pred, clocks):
    result = []
    for group in sorted({u['source_group'] for u in units}):
        for a, b, outcome in ((1, 1, 'TP'), (1, 0, 'FN'), (0, 1, 'FP'), (0, 0, 'TN')):
            rows = [i for i, u in enumerate(units) if u['source_group'] == group and y[i] == a and pred[i] == b]
            if rows:
                i = max(rows, key=lambda j: (clocks[j]['distance_to_segment_edge_s'], -j))
                result.append(dict(index=i, group=group, outcome=outcome, target=int(y[i]), prediction=int(pred[i]),
                    key=units[i]['reference_set']+'_'+units[i]['key'], clip=units[i]['clip'], clock=clocks[i],
                    visibility_assessment='not independently annotated', label_correctness='not adjudicated'))
    return result


def load(root):
    data = base_load(root); prior = root/'data/derived/two_athlete/heel_dino_rank_v61'
    for p, h in read(prior/'deployment_receipt.json')['copied'].items():
        if sha(root/p) != h: raise ValueError('Frozen v61 artifact differs')
        data['protected'][str(root/p)] = h
    data['protected'][str(prior/'deployment_receipt.json')] = sha(prior/'deployment_receipt.json')
    base = root/'data/derived/two_athlete'
    paths = dict(old=base/'heel_binary_comparison_v36', new=base/'heel_new_review_v38',
        contrast=base/'heel_hard_negative_v41/review', v50=base/'heel_source_review_v50/review')
    data['frame_metadata'] = {k: read(p/'data_plan.json')['frames'] for k, p in paths.items()}
    for p in paths.values(): data['protected'][str(p/'data_plan.json')] = sha(p/'data_plan.json')
    data['tasks'] = read(base/'heel_videomae_v54/features/method_plan.json')['tasks']
    verify(data['protected']); return data


def prepare(root, out):
    data = load(root); out.mkdir(parents=True, exist_ok=True)
    code = {Path(p).name: h for p, h in data['protected'].items() if Path(p).parent == Path(__file__).parent}
    for n in ('heel_failure_audit_v62.py', 'heel_dino_rank_v61.py', 'heel_binary_core_v36.py', 'heel_source_balance_v53.py'):
        code[n] = sha(Path(__file__).with_name(n))
    write(out/'plan.json', dict(protocol=PROTOCOL, units=data['units'], targets=data['y'].tolist(), folds=data['folds'],
        code_sha256=code, protected={p: h for p, h in data['protected'].items() if Path(p).parent != Path(__file__).parent}))
    print(dict(prepared=True, new_training_steps=0, diagnostic_heads=96), flush=True)


def run(root, out):
    data = load(root); plan = read(out/'plan.json')
    if plan['protocol'] != PROTOCOL or plan['units'] != data['units'] or plan['targets'] != data['y'].tolist() or plan['folds'] != data['folds']:
        raise ValueError('Sealed diagnostic scope differs')
    verify(plan['protected'])
    for n, h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n)) != h: raise ValueError('Sealed diagnostic code differs')
    clocks = []
    for i, u in enumerate(data['units']):
        packet, review = data['references'][u['reference_set']]
        clocks.append(clock_row(u, int(data['y'][i]), data['frame_metadata'][u['reference_set']], packet, review, data['tasks'][i]))
    jobs = []; summaries = []; example_pred = np.full(len(clocks), -100, np.int64)
    for seed in PROTOCOL['seeds']:
        for condition in CONDITIONS:
            x = data['features'][condition]; held_rows = []; held_ll = []; train_stats = []
            for ordinal, fold in enumerate(data['folds']):
                tr = fold['training']['add_submitted_candidates']; held = fold['held']
                job = data['rank_baseline']/'jobs'/str(seed)/condition/str(ordinal); r = read(job/'receipt.json')
                if r['train_indices'] != tr or r['held_indices'] != held or r['group'] != fold['group']: raise ValueError('Frozen head rows differ')
                if any(sha(job/n) != h for n, h in r['arrays'].items()): raise ValueError('Frozen head arrays differ')
                w = np.load(job/'weight.npy', allow_pickle=False); b = np.load(job/'bias.npy', allow_pickle=False)
                train_logits = forward(x[tr], w, b); held_logits = forward(x[held], w, b)
                if not np.array_equal(held_logits, np.load(job/'logits.npy', allow_pickle=False)): raise ValueError('Exact held replay differs')
                training = group_stats(data['units'], data['y'], tr, train_logits)
                held_stats = group_stats(data['units'], data['y'], held, held_logits)
                jobs.append(dict(seed=seed, condition=condition, held_group=fold['group'], training=training, held=held_stats,
                    training_is_resubstitution_not_validation=True))
                train_stats.append(training['macro_balanced_accuracy']); held_rows += held; held_ll.append(held_logits)
                if seed == 2701 and condition == 'dino_patch_mean': example_pred[held] = held_logits.argmax(1)
            if sorted(held_rows) != list(range(len(clocks))): raise ValueError('Complete unique held scope required')
            held_stats = group_stats(data['units'], data['y'], held_rows, np.concatenate(held_ll))
            summaries.append(dict(seed=seed, condition=condition, train_fold_mean_source_macro=float(np.mean(train_stats)), held=held_stats))
    examples = choose_examples(data['units'], data['y'], example_pred, clocks)
    write(out/'audit.json', dict(protocol=PROTOCOL, jobs=jobs, summaries=summaries, clocks=clocks, examples=examples,
        center_clock_max_error_s=max(c['center_error_s'] for c in clocks),
        source_offset_max_spread_s=max(c['source_offset_spread_s'] for c in clocks),
        context_crossing_boundary_count=sum(c['window_crosses_semantic_boundary'] for c in clocks),
        images_verified_via_protected_sha=True, clock_consistency_is_not_video_semantic_ground_truth=True))
    verify(plan['protected']); print(dict(audited=True, heads=len(jobs), examples=len(examples), new_training_steps=0), flush=True)


def preview(out):
    audit = read(out/'audit.json'); outputs = {}; inputs = {}
    groups = sorted({e['group'] for e in audit['examples']})
    for number, group in enumerate(groups, 1):
        examples = [e for e in audit['examples'] if e['group'] == group]
        canvas = Image.new('RGB', (996, 62+len(examples)*252), 'white'); draw = ImageDraw.Draw(canvas)
        draw.text((10, 8), group, fill='black')
        draw.text((10, 28), 'DINO patch held-source / reviewer1 reference / NOT semantic adjudication', fill='black')
        for row, e in enumerate(examples):
            top = 62+row*252; c = e['clock']
            draw.text((10, top), f"{e['outcome']} | {e['key']} | reference={e['target']} predicted={e['prediction']} | clip {c['reference_time_s']:.3f}s / source {c['source_time_s']:.3f}s", fill='black')
            draw.text((10, top+18), f"state={c['label']} | edge distance={c['distance_to_segment_edge_s']:.3f}s | context crosses boundary={c['window_crosses_semantic_boundary']}", fill='black')
            for j, f in enumerate(c['display_frames']):
                p = Path(f['image'])
                if sha(p) != f['image_sha256']: raise ValueError('Diagnostic frame changed')
                with Image.open(p) as im: image = im.convert('RGB').resize((320, 180), Image.Resampling.LANCZOS)
                canvas.paste(image, (10+j*332, top+44)); inputs[str(p)] = f['image_sha256']
                draw.text((10+j*332, top+226), ('context start', 'reference center', 'context end')[j], fill='black')
        p = out/f'contact_{number:02d}.png'
        if p.exists(): raise ValueError('Preserve prior contact sheet')
        canvas.save(p); outputs[p.name] = sha(p)
    write(out/'preview_receipt.json', dict(inputs=inputs, outputs=outputs, outcome_stratified=True, visibility_ground_truth=False))


def report(out):
    a = read(out/'audit.json')
    lines = ['# 단일 검토자와 모델 실패 분리 진단 v62', '',
        '검토자 수가 원인이라는 결론은 내릴 수 없다. 이 감사는 정답과 구현의 내부 일관성 및 학습/원본 제외 차이를 점검한다.', '',
        '## 학습 자료와 원본 제외 자료', '',
        '| 모델 | 학습 fold 내 원본 평균 균형 정확도 | 원본 제외 평균 균형 정확도 | 단일 출력 원본 |',
        '| --- | ---: | ---: | ---: |']
    for condition in CONDITIONS:
        rows = [s for s in a['summaries'] if s['condition'] == condition]
        train = np.mean([s['train_fold_mean_source_macro'] for s in rows]); held = np.mean([s['held']['macro_balanced_accuracy'] for s in rows])
        const = np.mean([s['held']['constant_both_class_groups'] for s in rows])
        lines.append(f'| {condition} | {train*100:.2f}% | {held*100:.2f}% | {const:.2f}/7 |')
    lines += ['', '학습 점수는 학습에 사용한 답지와 창으로 다시 채점한 resubstitution이며 평가 성능이 아니다. 각 학습 fold에서 양·음성 원본 평균을 구한 뒤 fold/시드 평균했다. 원본 제외는 7개 양·음성 원본 평균이다. 두 평균의 분모가 다르며 창과 시드는 독립 표본이 아니다.', '',
        '## 시간과 답지 감사', '',
        f"- 중심 {len(a['clocks'])}개의 frame metadata, encoder 입력, packet 시간, 제출 구간, binary target 연결을 검사했다.",
        f"- 최대 중심 시간 오차 {a['center_clock_max_error_s']:.9f}s; 창 내 원본/답지 시간 offset 최대 편차 {a['source_offset_max_spread_s']:.9f}s.",
        f"- 문맥에 답지의 의미 구간 경계가 들어가는 창 {a['context_crossing_boundary_count']}/{len(a['clocks'])}. 창 중심 정답과 문맥 전체 상태는 같은 개념이 아니다.",
        '- 파일 SHA와 시간 매핑의 일치는 디코딩된 화면의 실제 기술 의미 또는 답지의 객관적 정확성 증명이 아니다.', '',
        '## 원인 해석', '',
        '한 검토자는 전문가 합의와 검토자 간 일치도를 측정하기 어렵게 한다. 정답 오류 가능성은 남지만 검토자 수 그 자체가 모델 입력이나 optimizer 조건은 아니다.',
        '학습 점수가 높고 원본 제외 점수가 낮으면 현재 파이프라인의 원본 간 일반화 실패에 부합한다. 정확한 원인은 데이터 규모/촬영 환경/접촉 가시성/표현/답지 품질을 추가로 분리해야 하며, 특정 모델 구조만의 문제라고 확정하지 않는다.',
        '라벨 불확실성을 다루는 [Confident Learning](https://arxiv.org/abs/1911.00068) 연구를 참고했지만 해당 방법을 실행하거나 검토자의 답지를 자동 교정하지 않았다. 클래스 조건부 잡음 등 가정을 검증하지 않았으므로 모델 불일치를 라벨 오류로 간주하지 않는다.', '',
        '## 화면 대조', '',
        '각 원본의 TP/FN/FP/TN 중 해당 답지 구간 경계에서 가장 먼 중심을 먼저 선택했다. 모델 점수나 결과에 따른 진단 사례 선정이지 무작위 표본이나 추가 정답이 아니다. 중앙만 아니라 문맥 시작/끝도 함께 표시한다.',
        '가림, 화면의 작은 손/발, 실제 접촉 증거와 기술 의미는 화면으로 추가 검토할 대상이다. 이 감사에 독립 visibility 정답은 없다.', '']
    for n in sorted(read(out/'preview_receipt.json')['outputs']): lines.append(f'![원본별 사례]({n})')
    text = '\n'.join(lines)+'\n'; p = out/'report.md'
    if p.exists() and p.read_text(encoding='utf-8') != text: raise ValueError('Frozen report differs')
    if not p.exists(): p.write_text(text, encoding='utf-8')
    write(out/'result_receipt.json', dict(outputs={n: sha(out/n) for n in ('plan.json', 'audit.json', 'preview_receipt.json', 'report.md')},
        encoder_updates=0, optimizer_steps=0, annotation_writes=0, independent_test=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output', type=Path, required=True); p.add_argument('--action', choices=('prepare', 'run', 'preview', 'report'), required=True)
    a = p.parse_args()
    {'preview': preview, 'report': report}[a.action](a.output) if a.action in ('preview', 'report') else {'prepare': prepare, 'run': run}[a.action](a.root, a.output)
