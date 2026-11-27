"""Fixed source-held contrast-data ablation; no test tuning or model promotion."""
import argparse
from pathlib import Path

import numpy as np

from heel_balanced_repeat_v37 import fit, PROTOCOL as BASE_PROTOCOL
from heel_binary_core_v36 import ARMS, targets, features_for_arms, metrics, interval_metrics, aggregate_duration
from heel_contrast_center_fix_v41 import unique_centers
from heel_data_ablation_v40 import load_inputs as old_inputs, verify
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read, sha, write

CONDITIONS = ('existing_BJJ', 'add_contrast_BJJ', 'add_contrast_BJJ_and_aux_negative')
PROTOCOL = dict(BASE_PROTOCOL, schema='heel-contrast-ablation-v43', conditions=list(CONDITIONS),
    source_split='leave one complete BJJ original player/gym group out of every training condition',
    fixed_scope='all existing BJJ centers and unique native contrast BJJ centers; scopes reported separately',
    training_baseline='old v34 plus submitted v38 BJJ, excluding held source group',
    auxiliary='v41 confirmed auxiliary non-targets, training only; prior positive Sambo excluded',
    constant_baselines=['always_positive', 'always_negative'],
    head_reuse='verified v40 add_new_BJJ weights or identical current training rows',
    threshold_tuning=False, model_selection=False, promoted_model=False,
    independence=False, clinical_results=None, new_video_supervised_training=True,
    study_status='exploratory follow-up to v40/v42 failures, not independent confirmation')


def schedule(units, y):
    y = np.asarray(y)
    if len(units) != len(y) or not np.isin(y, [-100, 0, 1]).all():
        raise ValueError('Corresponding binary targets required')
    if any(u['origin'] not in ('existing', 'contrast') or
           u['domain'] not in ('BJJ', 'Sambo_auxiliary') for u in units):
        raise ValueError('Explicit origin and domain required')
    if any(y[i] == 1 for i,u in enumerate(units) if u['domain']=='Sambo_auxiliary'):
        raise ValueError('This auxiliary condition requires confirmed non-targets only')
    groups = sorted({u['source_group'] for u in units if u['domain'] == 'BJJ'})
    if len(groups) != 3:
        raise ValueError('Exactly three frozen BJJ source groups required')
    folds = []
    for group in groups:
        held = [i for i, u in enumerate(units) if u['domain'] == 'BJJ' and u['source_group'] == group]
        base = [i for i, u in enumerate(units) if u['domain'] == 'BJJ' and
                u['origin'] == 'existing' and u['source_group'] != group and y[i] >= 0]
        bjj = [i for i, u in enumerate(units) if u['domain'] == 'BJJ' and
               u['origin'] == 'contrast' and u['source_group'] != group and y[i] >= 0]
        aux = [i for i, u in enumerate(units) if u['domain'] == 'Sambo_auxiliary' and
               u['origin'] == 'contrast' and u['source_group'] != group and y[i] >= 0]
        training = dict(existing_BJJ=base, add_contrast_BJJ=base+bjj,
                        add_contrast_BJJ_and_aux_negative=base+bjj+aux)
        for rows in training.values():
            if {int(y[i]) for i in rows} != {0, 1}:
                raise ValueError('Both training classes required')
            if any(units[i]['source_group'] == group for i in rows) or set(rows) & set(held):
                raise ValueError('Source group leakage')
        if not any(y[i] >= 0 for i in held):
            raise ValueError('Known held BJJ targets required')
        folds.append(dict(group=group, held=held, training=training))
    return folds


def load(root):
    old = old_inputs(root)
    keep = [i for i, u in enumerate(old['units']) if u['domain'] == 'BJJ']
    units = [dict(old['units'][i], origin='existing', reference_set=old['units'][i]['origin'],
                  original_v40_index=i) for i in keep]
    x = {arm: old['x'][arm][keep] for arm in ARMS}
    y = old['y'][keep]
    base = root/'data/derived/two_athlete/heel_contrast_result_v42'
    deployment = read(base/'deployment_receipt.json')
    folder = base/deployment['result_subdirectory']/deployment['revision']
    record = read(folder/'receipt.json')
    protected = dict(old['protected'])
    protected.update(record['protected'])
    for name, expected in record['outputs'].items():
        protected[str(folder/name)] = expected
    for p in (base/'deployment_receipt.json', folder/'receipt.json'):
        protected[str(p)] = sha(p)
    previous = root/'data/derived/two_athlete/heel_data_ablation_v40'
    for p in previous.joinpath('jobs').rglob('*'):
        if p.is_file():
            protected[str(p)] = sha(p)
    protected[str(previous/'data_plan.json')] = sha(previous/'data_plan.json')
    prepared = root/'data/derived/two_athlete/heel_hard_negative_v41/review'
    packet = read(prepared/'balanced_review_packet/packet.json')
    head = root/'data/annotations/heel_contrast_v41/reviewer_1'
    if read(head/'head.json')['revision'] != deployment['revision']:
        raise ValueError('Current answer differs from frozen submitted review')
    review = read(head/'revisions'/(deployment['revision']+'.json'))['review']
    raw = read(prepared/'units.json')
    raw_x = features_for_arms(np.load(prepared/'frame_features.npy', allow_pickle=False), raw)
    selected_keys = []
    for c in packet['clips']:
        rows = [u for u in raw if u['clip'] == c['id']]
        clean, _, _ = unique_centers(rows, np.zeros(len(rows), dtype=np.int64))
        selected_keys.extend(u['key'] for u in clean)
    index = {u['key']: i for i, u in enumerate(raw)}
    if len(index) != len(raw):
        raise ValueError('Unique raw contrast keys required')
    indices = [index[k] for k in selected_keys]
    mapping = {s['id']: s for s in read(prepared/'sources.json')}
    contrast = [dict(raw[i], origin='contrast', reference_set='contrast',
                     domain=mapping[raw[i]['clip']]['domain']) for i in indices]
    if any(u['source_group'] != mapping[u['clip']]['source_group'] for u in contrast):
        raise ValueError('Contrast source mapping differs')
    units.extend(contrast)
    x = {arm: np.concatenate([x[arm], raw_x[arm][indices]], axis=0) for arm in ARMS}
    y = np.concatenate([y, targets(packet, review, contrast)])
    verify(protected)
    return dict(units=units, x=x, y=y, protected=protected, old=old,
        references=dict(old=(old['old_packet'], old['old_review']),
                        new=(old['new_packet'], old['new_review']), contrast=(packet, review)),
        revision=deployment['revision'])


def score(data, indices, predictions):
    indices = list(indices)
    predictions = np.asarray(predictions, dtype=np.int64)
    if len(indices) != len(predictions):
        raise ValueError('Exact prediction mapping required')
    clips = []
    pairs = sorted({(data['units'][i]['reference_set'], data['units'][i]['clip']) for i in indices})
    for reference_set, ident in pairs:
        pos = [j for j, i in enumerate(indices) if data['units'][i]['reference_set'] == reference_set
               and data['units'][i]['clip'] == ident]
        packet, review = data['references'][reference_set]
        if review['clips'][ident]['scene'] != 'two_target_athletes':
            continue
        c = next(c for c in packet['clips'] if c['id'] == ident)
        row = interval_metrics(c, review, [data['units'][indices[j]] for j in pos], predictions[pos])
        row['reference_set'] = reference_set
        clips.append(row)
    aggregate = aggregate_duration(clips)
    counts = aggregate['duration_counts']
    negative = counts['tn_s'] + counts['fp_s']
    return dict(windows=metrics(data['y'][indices], predictions), aggregate=aggregate, clips=clips,
                non_target_time_specificity=counts['tn_s']/negative if negative else None)


def prepare(root, out):
    data = load(root)
    folds = schedule(data['units'], data['y'])
    out.mkdir(parents=True, exist_ok=True)
    write(out/'protocol.json', PROTOCOL)
    protected = {p: h for p, h in data['protected'].items() if Path(p).parent != Path(__file__).parent}
    code = {Path(p).name: h for p, h in data['protected'].items() if Path(p).parent == Path(__file__).parent}
    code[Path(__file__).name] = sha(Path(__file__))
    write(out/'data_plan.json', dict(protocol=PROTOCOL, protected=protected, code_sha256=code,
        units=data['units'], targets=data['y'].tolist(), folds=folds, revision=data['revision'],
        jobs=54, expected_optimizer_steps=3600, independent_test=False))
    write(out/'readiness.json', dict(folds=[dict(group=f['group'], held=len(f['held']),
        train={k: dict(total=len(v), classes=np.bincount(data['y'][v], minlength=2).tolist(),
            source_groups=sorted({data['units'][i]['source_group'] for i in v}))
            for k, v in f['training'].items()}) for f in folds],
        optimizer_steps=0, source_group_split=True, auxiliary_training_only=True))
    print(dict(prepared=True, jobs=54, expected_optimizer_steps=3600,
               BJJ_centers=sum(u['domain']=='BJJ' for u in data['units']),
               auxiliary_centers=sum(u['domain']!='BJJ' for u in data['units'])), flush=True)


def signature(data, rows):
    return [(data['units'][i]['reference_set'], data['units'][i]['key']) for i in rows]


def run(root, out):
    data = load(root)
    plan = read(out/'data_plan.json')
    if read(out/'protocol.json') != PROTOCOL or plan['protocol'] != PROTOCOL:
        raise ValueError('Frozen protocol differs')
    verify(plan['protected'])
    for name, expected in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(name)) != expected:
            raise ValueError('Sealed experiment code differs')
    if plan['units'] != data['units'] or plan['targets'] != data['y'].tolist() or plan['folds'] != schedule(data['units'], data['y']):
        raise ValueError('Frozen rows, labels or folds differ')
    v40 = root/'data/derived/two_athlete/heel_data_ablation_v40'
    old_groups = sorted({u['source_group'] for u in data['old']['units'] if u['origin']=='old'})
    summaries = []
    updates = 0
    for seed in PROTOCOL['seeds']:
        for arm in ARMS:
            for condition in CONDITIONS:
                all_rows = []
                all_p = []
                per_group = []
                for ordinal, fold in enumerate(plan['folds']):
                    train = fold['training'][condition]
                    held = fold['held']
                    job = out/'jobs'/str(seed)/arm/condition/str(ordinal)
                    job.mkdir(parents=True, exist_ok=True)
                    if (job/'receipt.json').exists():
                        record = read(job/'receipt.json')
                        if record['plan_sha256'] != sha(out/'data_plan.json') or record['train_indices'] != train or record['held_indices'] != held:
                            raise ValueError('Checkpoint mapping differs')
                        for name, expected in record['arrays'].items():
                            if sha(job/name) != expected:
                                raise ValueError('Checkpoint arrays differ')
                        pred = np.load(job/'predictions.npy', allow_pickle=False)
                    else:
                        reused = None
                        reuse_path = None
                        if condition == 'existing_BJJ' and fold['group'] in old_groups:
                            reuse_path = v40/'jobs'/str(seed)/arm/'add_new_BJJ'/str(old_groups.index(fold['group']))
                            old = read(reuse_path/'receipt.json')
                            original = data['old']['units']
                            expected_train = [(u['origin'], u['key']) for u in [original[i] for i in old['train_indices']]]
                            expected_held = [(u['origin'], u['key']) for u in [original[i] for i in old['held_indices']]]
                            if signature(data, train) != expected_train or signature(data, held) != expected_held:
                                raise ValueError('v40 reused training/held rows differ')
                            for name, expected in old['arrays'].items():
                                if sha(reuse_path/name) != expected:
                                    raise ValueError('v40 head arrays differ')
                            reused = old
                        elif condition == 'add_contrast_BJJ' and train == fold['training']['existing_BJJ']:
                            reuse_path = out/'jobs'/str(seed)/arm/'existing_BJJ'/str(ordinal)
                            reused = read(reuse_path/'receipt.json')
                        if reused is not None:
                            weight = np.load(reuse_path/'weight.npy', allow_pickle=False)
                            bias = np.load(reuse_path/'bias.npy', allow_pickle=False)
                            logits = data['x'][arm][held] @ weight.T + bias
                            pred = logits.argmax(1).astype(np.int64)
                            if not np.array_equal(pred, np.load(reuse_path/'predictions.npy', allow_pickle=False)):
                                raise ValueError('Reused predictions fail exact replay')
                            fitted = dict(weight=weight, bias=bias, logits=logits, predictions=pred,
                                initial_sha256=reused['initial_sha256'], initial_loss=reused['initial_loss'],
                                final_loss=reused['final_loss'], train_class_weights=reused['train_class_weights'],
                                parameters=1026, steps=0)
                        else:
                            fitted = fit(data['x'][arm][train], data['y'][train], data['x'][arm][held], seed)
                            paired = read(v40/'jobs'/str(seed)/arm/'add_new_BJJ'/'0'/'receipt.json')
                            if fitted['initial_sha256'] != paired['initial_sha256']:
                                raise ValueError('Paired initialization differs')
                            pred = fitted['predictions']
                            updates += fitted['steps']
                        arrays = ('weight.npy', 'bias.npy', 'logits.npy', 'predictions.npy')
                        for name in arrays:
                            save_array(job/name, fitted[name[:-4]])
                        write(job/'receipt.json', dict(seed=seed, arm=arm, condition=condition,
                            group=fold['group'], train_indices=train, held_indices=held,
                            plan_sha256=sha(out/'data_plan.json'),
                            arrays={name:sha(job/name) for name in arrays},
                            initial_sha256=fitted['initial_sha256'], initial_loss=fitted['initial_loss'],
                            final_loss=fitted['final_loss'], train_class_weights=fitted['train_class_weights'],
                            parameters=1026, optimizer_steps=fitted['steps'],
                            reuse_source=str(reuse_path) if reuse_path else None, encoder_updates=0,
                            independent_test=False))
                    all_rows.extend(held)
                    all_p.extend(pred.tolist())
                    per_group.append(dict(group=fold['group'], scores=score(data, held, pred)))
                scopes = {}
                for scope in ('all_BJJ', 'old_primary', 'new_Strong', 'Cobrinha'):
                    ref = {'old_primary':'old', 'new_Strong':'new', 'Cobrinha':'contrast'}.get(scope)
                    positions = [j for j, i in enumerate(all_rows) if ref is None or data['units'][i]['reference_set']==ref]
                    rows = [all_rows[j] for j in positions]
                    scopes[scope] = score(data, rows, np.asarray(all_p)[positions])
                macro = [p['scores']['windows']['balanced_accuracy'] for p in per_group]
                summary = dict(seed=seed, arm=arm, condition=condition, scopes=scopes, per_group=per_group,
                    group_macro_balanced_accuracy=float(np.mean([v for v in macro if v is not None])))
                summaries.append(summary)
                print(dict(seed=seed, arm=arm, condition=condition,
                    all_BJJ_balanced=scopes['all_BJJ']['windows']['balanced_accuracy'],
                    specificity=scopes['all_BJJ']['windows']['specificity'],
                    old_primary_balanced=scopes['old_primary']['windows']['balanced_accuracy'],
                    Cobrinha_balanced=scopes['Cobrinha']['windows']['balanced_accuracy']), flush=True)
    held = [i for i,u in enumerate(data['units']) if u['domain']=='BJJ']
    constants = {name:score(data, held, np.full(len(held), value, dtype=np.int64))
                 for name, value in [('always_positive',1), ('always_negative',0)]}
    total = sum(read(p)['optimizer_steps'] for p in (out/'jobs').rglob('receipt.json'))
    if total != plan['expected_optimizer_steps']:
        raise ValueError('Optimizer accounting differs')
    verify(plan['protected'])
    write(out/'comparison.json', dict(schema='heel-contrast-ablation-results-v43', protocol=PROTOCOL,
        summaries=summaries, constants=constants, optimizer_steps_total=total,
        trained_heads=total//100, reused_heads=54-total//100, BJJ_original_groups=3,
        independent_test=False, source_domains_separate=True, clinical_results=None,
        labels_changed=False, new_revision=data['revision'], encoder_updates=0))
    print(dict(complete=True, optimizer_steps_this_run=updates, optimizer_steps_total=total), flush=True)


def report(out):
    r = read(out/'comparison.json')
    lines = ['# 비파지 대조 답지 추가 비교학습 v43', '',
        '단일 카메라 오프라인 영상의 파지 형태 상태를 분석하는 개발용 실험이다. '
        'AI 후보를 수정한 단일 검토자의 답지를 사용했다. 독립 성능 확증이나 부상 예방 검증이 아니다.', '',
        f"새 분류기 {r['trained_heads']}개, 기존/동일 분류기 재사용 {r['reused_heads']}개, "
        f"실제 새 optimizer 업데이트 {r['optimizer_steps_total']}회. 특징 인코더는 고정했다.", '',
        '## 고정 조건', '',
        '- 기존 BJJ 답지, 새 Cobrinha BJJ 답지 추가, Cobrinha + 보조 비파지 답지 추가의 세 조건이다.',
        '- 원본 선수·체육관 그룹 3개를 하나씩 제외한다. 같은 원본의 모든 클립은 함께 제외한다.',
        '- 동일 평가 범위, 초기화 시드 3개, 입력 두 종류, 분류기 100회 업데이트를 고정했다. '
        '결과를 보고 임계값이나 하이퍼파라미터를 바꾸지 않았다.',
        '- 삼보 보조 비파지는 학습에만 사용하고 BJJ 점수에 포함하지 않는다. '
        '기존 삼보 파지 자료는 이번 세 조건의 기준 학습에 포함하지 않았다.', '',
        '## 전체 BJJ 개발용 비교', '',
        '| 입력 | 학습 조건 | 균형 정확도 평균 | 비파지 특이도 평균 | 파지 재현율 평균 | 그룹 평균 균형 정확도 | 오탐 시간 평균(초) |',
        '|---|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        for condition in CONDITIONS:
            rows = [s for s in r['summaries'] if s['arm']==arm and s['condition']==condition]
            m = [s['scopes']['all_BJJ']['windows'] for s in rows]
            values = [np.mean([v[k] for v in m]) for k in ('balanced_accuracy','specificity','positive_recall')]
            macro = np.mean([s['group_macro_balanced_accuracy'] for s in rows])
            fp = np.mean([s['scopes']['all_BJJ']['aggregate']['duration_counts']['fp_s'] for s in rows])
            lines.append(f'| {arm} | {condition} | '+ ' | '.join(f'{v:.4f}' for v in values)+f' | {macro:.4f} | {fp:.3f} |')
    lines += ['', '## 범위별 균형 정확도', '',
        '| 입력 | 학습 조건 | 기존 72 중심 | Strong 신규 78 중심 | Cobrinha 66 중심 |',
        '|---|---|---:|---:|---:|']
    for arm in ARMS:
        for condition in CONDITIONS:
            rows = [s for s in r['summaries'] if s['arm']==arm and s['condition']==condition]
            values = [np.mean([s['scopes'][k]['windows']['balanced_accuracy'] for s in rows])
                      for k in ('old_primary','new_Strong','Cobrinha')]
            lines.append(f'| {arm} | {condition} | '+' | '.join(f'{v:.4f}' for v in values)+' |')
    lines += ['', '## 해석 제한', '',
        '- Cobrinha가 평가 그룹일 때 해당 답지를 추가한 조건은 기준과 학습 행이 같아 분류기를 재사용한다. '
        '이 범위에서 같은 점수는 개선의 증거가 아니다.',
        '- 항상 파지/항상 비파지 기준의 균형 정확도는 각각 0.5다. '
        '특이도와 재현율 중 하나만 높은 모델을 성공으로 판정하지 않는다.',
        '- 그룹별 혼동행렬, 파지·비파지 시간, 예측 구간, 시드별 결과는 comparison.json에 보존했다. '
        '세 시드와 겹치는 중심 프레임을 독립 사례 수로 계산하지 않는다.',
        '- 새 답지 자체가 AI 후보에 노출됐고 그룹 3개뿐이므로 통계적 우월성을 주장하지 않는다.',
        '- 다른 발 제어 클래스의 확인 표본은 여전히 없다. 탭·해제, 관절 소유자, 토크, '
        '부상 발생 및 실시간 경고 성능은 평가하지 않았다.',
        '- 이번 모델을 서비스나 임상 경고에 승격하지 않았다. 실패한 v40 결과와 기존 답지를 보존했다.', '']
    p = out/'report.md'
    content = '\n'.join(lines)
    if p.exists() and p.read_text(encoding='utf-8') != content:
        raise ValueError('Frozen report differs')
    if not p.exists():
        p.write_text(content, encoding='utf-8')
    write(out/'result_receipt.json', dict(outputs={p.name:sha(p) for p in
        (out/'protocol.json',out/'data_plan.json',out/'readiness.json',out/'comparison.json',p)},
        annotation_writes=0, optimizer_steps_total=r['optimizer_steps_total'], independent_test=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--action', choices=('prepare','run','report'), required=True)
    p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    {'prepare':prepare,'run':run}[a.action](a.root,a.output) if a.action!='report' else report(a.output)
