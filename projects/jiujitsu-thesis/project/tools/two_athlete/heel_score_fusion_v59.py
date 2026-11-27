"""Training-only score scaling and source-nested fusion of frozen baseline heads."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from heel_contrast_ablation_v43 import score
from heel_data_ablation_v40 import verify
from heel_hook_rgb_probe_v1 import save_array
from heel_nested_svm_v58 import choose, inner_schedule, load, scopes, selection_stats
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_source_ablation_v52 import forward
from heel_videomae_compare_v54 import fit

FEATURES = ('v52_frame_mean', 'videomae_ordered')
WEIGHTS = (0., .25, .5, .75, 1.)
THRESHOLDS = (-.5, 0., .5)
PROTOCOL = dict(schema='heel-score-fusion-v59', seeds=[2701, 2702, 2703],
    features=list(FEATURES), weights=list(WEIGHTS), thresholds=list(THRESHOLDS),
    score='w * ResNet margin/train_std + (1-w) * VideoMAE margin/train_std',
    scale='std of class-1 minus class-0 logits on each head training rows only; floor 0.1, no centering',
    modes=['fixed_half', 'inner_weight_zero', 'inner_weight_threshold'],
    selection='same v58 internal OOF source macro criterion and feasibility; all source exclusions maintained',
    remaining_ties='first weight in declared grid, video-only first',
    inner_feasibility=dict(recall_min=.60, specificity_min=.50),
    inner_steps=100, lr=.01, weight_decay=.01, class_weights='fit-specific known class counts',
    inner_head_reuse='same ordered training rows for two excluded source groups; paired outer/inner contexts share weights only',
    expected_inner_score_jobs=336, expected_unique_inner_heads=168, expected_inner_optimizer_steps=16800,
    outer_heads_reused=48, encoder_updates=0, new_encoder_examples=0, annotation_writes=0,
    calibrated_probability=False, independent_test=False, clinical_results=None,
    production_model_modified=False, offline_future_context=True, new_domain_is_provisional=True,
    capacity='two existing heads, fixed scalar fusion; no new outer network fit',
    study='separate follow-up after v58 failure, same development data, NOT independent confirmation')


def scaled_margin(logits, training_logits):
    logits, training_logits = (np.asarray(a, np.float64) for a in (logits, training_logits))
    if logits.ndim != 2 or training_logits.ndim != 2 or logits.shape[1] != 2 or training_logits.shape[1] != 2 or not len(training_logits) or not np.isfinite(logits).all() or not np.isfinite(training_logits).all():
        raise ValueError('Finite binary logits and training-only scale reference required')
    scale = max(.1, float(np.std(training_logits[:, 1]-training_logits[:, 0])))
    return (logits[:, 1]-logits[:, 0])/scale, scale


def mix(resnet, video, weight):
    a, b = np.asarray(resnet), np.asarray(video)
    if a.ndim != 1 or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or weight not in WEIGHTS:
        raise ValueError('Matched finite scores and predeclared weight required')
    return weight*a+(1-weight)*b


def head_key(train, seed, feature):
    return hashlib.sha256(json.dumps(dict(train=train, seed=seed, feature=feature), sort_keys=True).encode('ascii')).hexdigest()


def prepare(root, out):
    data = load(root); out.mkdir(parents=True, exist_ok=True)
    code = {Path(p).name: h for p, h in data['protected'].items() if Path(p).parent == Path(__file__).parent}
    for n in ('heel_score_fusion_v59.py', 'heel_nested_svm_v58.py', 'heel_videomae_compare_v54.py'):
        code[n] = sha(Path(__file__).with_name(n))
    inner = [inner_schedule(data['units'], data['y'], f['training']['add_submitted_candidates'], f['held']) for f in data['folds']]
    keys = {head_key(i['train'], seed, feature) for f in inner for i in f for seed in PROTOCOL['seeds'] for feature in FEATURES}
    if len(keys) != 168: raise ValueError('Expected identical-pair inner training reuse differs')
    write(out/'protocol.json', PROTOCOL)
    write(out/'data_plan.json', dict(protocol=PROTOCOL, units=data['units'], targets=data['y'].tolist(),
        folds=data['folds'], inner=inner, recheck_revision=data['recheck_revision'], code_sha256=code,
        protected={p: h for p, h in data['protected'].items() if Path(p).parent != Path(__file__).parent}))
    print(dict(prepared=True, unique_inner_heads=168, optimizer_steps_expected=16800, new_encoder_examples=0), flush=True)


def cached_inner(out, plan, x, y, train, seed, feature):
    folder = out/'inner_heads'/head_key(train, seed, feature); folder.mkdir(parents=True, exist_ok=True)
    expected = dict(plan_sha256=sha(plan), train_indices=train, seed=seed, feature=feature)
    fitted_now = 0
    if not (folder/'receipt.json').exists():
        fitted = fit(x[train], y[train], x[train], seed); fitted_now = 1
        for n in ('weight', 'bias', 'logits'): save_array(folder/(n+'.npy'), fitted[n])
        _, scale = scaled_margin(fitted['logits'], fitted['logits'])
        write(folder/'receipt.json', dict(**expected, arrays={n+'.npy': sha(folder/(n+'.npy')) for n in ('weight', 'bias', 'logits')},
            scale=scale, optimizer_steps=100, initial_sha256=fitted['initial_sha256'], initial_loss=fitted['initial_loss'],
            final_loss=fitted['final_loss'], train_class_weights=fitted['train_class_weights']))
    r = read(folder/'receipt.json')
    if any(r[k] != v for k, v in expected.items()) or any(sha(folder/n) != h for n, h in r['arrays'].items()):
        raise ValueError('Cached inner head identity differs')
    w = np.load(folder/'weight.npy', allow_pickle=False); b = np.load(folder/'bias.npy', allow_pickle=False)
    logits = forward(x[train], w, b)
    if not np.array_equal(logits, np.load(folder/'logits.npy', allow_pickle=False)) or scaled_margin(logits, logits)[1] != r['scale']:
        raise ValueError('Exact training logits/scale replay differs')
    return w, b, logits, fitted_now


def run(root, out):
    data = load(root); plan = read(out/'data_plan.json')
    if plan['protocol'] != PROTOCOL or read(out/'protocol.json') != PROTOCOL or plan['units'] != data['units'] or plan['targets'] != data['y'].tolist() or plan['folds'] != data['folds'] or plan['recheck_revision'] != data['recheck_revision']:
        raise ValueError('Frozen fusion mapping changed')
    verify(plan['protected'])
    for n, h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n)) != h: raise ValueError('Sealed fusion code changed')
    summaries = []; selections = []; fitted_now = 0
    for seed in PROTOCOL['seeds']:
        modes = (*PROTOCOL['modes'], 'resnet_baseline', 'video_baseline')
        all_p = {m: [] for m in modes}; groups = {m: [] for m in modes}; all_rows = []
        for ordinal, fold in enumerate(data['folds']):
            train = fold['training']['add_submitted_candidates']; held = fold['held']
            if inner_schedule(data['units'], data['y'], train, held) != plan['inner'][ordinal]: raise ValueError('Inner source rows changed')
            oof = {}; outer = []; baseline = []
            for feature in FEATURES:
                x = data['original_features'][feature]; values = {}
                for inner in plan['inner'][ordinal]:
                    w, b, training_logits, fresh = cached_inner(out, out/'data_plan.json', x, data['y'], inner['train'], seed, feature)
                    fitted_now += fresh
                    logits = forward(x[inner['held']], w, b)
                    scores, _ = scaled_margin(logits, training_logits)
                    for i, s in zip(inner['held'], scores):
                        if i in values: raise ValueError('Duplicate internal OOF row')
                        values[i] = float(s)
                if set(values) != set(train): raise ValueError('Complete inner-only scores required')
                oof[feature] = np.asarray([values[i] for i in train])
                job = data['baseline']/'jobs'/str(seed)/feature/str(ordinal); receipt = read(job/'receipt.json')
                if receipt['train_indices'] != train or receipt['held_indices'] != held or receipt['group'] != fold['group']:
                    raise ValueError('Frozen outer head rows differ')
                for n, h in receipt['arrays'].items():
                    if sha(job/n) != h: raise ValueError('Frozen outer head changed')
                w = np.load(job/'weight.npy', allow_pickle=False); b = np.load(job/'bias.npy', allow_pickle=False)
                logits = forward(x[held], w, b)
                if not np.array_equal(logits, np.load(job/'logits.npy', allow_pickle=False)):
                    raise ValueError('Outer baseline exact replay differs')
                scores, scale = scaled_margin(logits, forward(x[train], w, b)); outer.append(scores)
                baseline.append(logits.argmax(1).astype(np.int64))
                write(out/(f'outer_scale_{seed}_{ordinal}_{feature}.json'), dict(seed=seed, group=fold['group'], feature=feature,
                    train_indices=train, scale=scale, original_receipt_sha256=sha(job/'receipt.json'), held_statistics_used=False))
            candidates = []
            for weight in WEIGHTS:
                decision = mix(oof[FEATURES[0]], oof[FEATURES[1]], weight)
                for threshold in THRESHOLDS:
                    s = selection_stats(data['y'][train], [data['units'][i]['source_group'] for i in train], decision, threshold)
                    candidates.append(dict(weight=weight, threshold=threshold, scores=s, config=dict(C=1., gamma=1.)))
            selected = choose(candidates)
            choice = dict(seed=seed, outer_group=fold['group'], selected=selected, candidates=candidates,
                selection_rows=train, outer_labels_used=False)
            write(out/f'selection_{seed}_{ordinal}.json', choice); selections.append(choice)
            predictions = dict(fixed_half=(mix(*outer, .5) >= 0).astype(np.int64),
                inner_weight_zero=(mix(*outer, selected['weight']) >= 0).astype(np.int64),
                inner_weight_threshold=(mix(*outer, selected['weight']) >= selected['threshold']).astype(np.int64),
                resnet_baseline=baseline[0], video_baseline=baseline[1])
            if not np.array_equal((outer[0] >= 0).astype(np.int64), baseline[0]) or not np.array_equal((outer[1] >= 0).astype(np.int64), baseline[1]):
                raise ValueError('Positive score scaling changed baseline endpoint decisions')
            all_rows += held
            for mode, pred in predictions.items():
                all_p[mode] += pred.tolist(); yy = data['y'][held]
                groups[mode].append(dict(group=fold['group'], cohort=data['units'][held[0]]['cohort'], scores=score(data, held, pred),
                    positive_blind=bool((yy == 1).any() and not (pred[yy == 1] == 1).any())))
            print(dict(seed=seed, outer=ordinal+1, weight=selected['weight'], threshold=selected['threshold'],
                inner_feasible=selected['scores']['feasible'], heads_this_run=fitted_now), flush=True)
        if sorted(all_rows) != list(range(566)): raise ValueError('Complete unique evaluation rows required')
        for mode in modes:
            s = scopes(data, groups[mode], all_rows, all_p[mode]); summaries.append(dict(seed=seed, condition=mode, groups=groups[mode], scopes=s))
            save_array(out/f'predictions_{seed}_{mode}.npy', np.asarray(all_p[mode], np.int64))
            print(dict(seed=seed, condition=mode, macro=s['all566']['group_macro_balanced_accuracy'],
                balanced=s['all566']['windows']['balanced_accuracy'], new_recall=s['new350']['windows']['positive_recall']), flush=True)
    records = list((out/'inner_heads').rglob('receipt.json'))
    if len(records) != 168 or sum(read(p)['optimizer_steps'] for p in records) != 16800: raise ValueError('Unique head/update accounting differs')
    verify(plan['protected'])
    write(out/'comparison.json', dict(protocol=PROTOCOL, summaries=summaries, selections=selections,
        unique_inner_heads=168, inner_score_jobs=336, optimizer_steps_total=16800, outer_heads_reused=48,
        outer_network_updates=0, new_encoder_examples=0, encoder_updates=0, annotation_writes=0,
        production_model_modified=False, independent_test=False))
    print(dict(complete=True, inner_heads_this_run=fitted_now, optimizer_steps_this_run=100*fitted_now,
        optimizer_steps_total=16800, production_model_modified=False), flush=True)


def report(out):
    r = read(out/'comparison.json'); rows = r['summaries']
    conditions = ('resnet_baseline', 'video_baseline', *PROTOCOL['modes'])
    lines = ['# 기존 정적·시간 분류기의 원본 내부 출력 결합 v59', '',
        '동일 개발 자료의 원본 제외 비교다. SVM 실패 이후 별도 계획으로 실행했으며 독립적인 확인 연구가 아니다.', '',
        '## 방법', '',
        '- 바깥 평가에서는 기존 분류기 48개를 그대로 사용한다. 원본 전체를 제외해 학습된 ResNet-18 및 VideoMAE 모델이다. 인코더 재추론·업데이트와 바깥 네트워크 추가 학습은 없다.',
        '- 각 분류기의 양성-음성 로짓을 해당 분류기의 학습 행에서만 계산한 표준편차로 나눈다. 하한 0.1이고 중심화하지 않는다. 평가 영상 통계를 사용하지 않는다. 교정된 확률이 아니다.',
        '- 고정 0.5 결합, 내부 선택 비중+임계값 0, 내부 선택 비중+임계값을 비교한다. 비중은 0/0.25/0.5/0.75/1이고 임계값은 -0.5/0/0.5다.',
        '- 내부 설정 선택의 예측을 만들 때도 바깥 평가 원본과 내부 검증 원본을 모두 제외한 새 분류기를 학습한다. 같은 제외 원본 쌍의 학습 행은 같아 가중치를 재사용한다.',
        '- 내부 분류기 168개, 시드 3개 포함 16800 optimizer 업데이트, 내부 점수 작업 336개다. 기존 바깥 분류기 48개 재사용이다. 이 수는 독립 사례 수가 아니다.',
        '- 내부 재현율 60%·특이도 50% 조건을 우선하고 원본별 평균 균형 정확도로 선택한다. 미충족 분할은 미충족 표시와 함께 사전 차선 규칙을 따른다. 임상 안전 기준이나 바깥 성능 보장이 아니다.', '',
        '## 시드 3개 평균', '', '| 범위 | 조건 | 균형 정확도 | 원본별 평균 균형 정확도 | 파지 재현율 | 비파지 특이도 |', '| --- | --- | ---: | ---: | ---: | ---: |']
    for scope in ('old216', 'new350', 'all566'):
        for c in conditions:
            s = [v['scopes'][scope] for v in rows if v['condition'] == c]
            values = [np.mean([v['windows']['balanced_accuracy'] for v in s]), np.mean([v['group_macro_balanced_accuracy'] for v in s]),
                np.mean([v['windows']['positive_recall'] for v in s]), np.mean([v['windows']['specificity'] for v in s])]
            lines.append(f'| {scope} | {c} | '+' | '.join(f'{100*v:.2f}%' for v in values)+' |')
    lines += ['', '원본별 균형 정확도 평균은 양·음성 있는 7개 운영상 그룹이다. 음성 전용 1개는 평균에서 제외하되 특이도에는 포함한다. 원본·권리·도메인·세션 독립성은 미확정이다.', '',
        '## 제한', '', '같은 개발 자료를 반복 사용한 후속 실험이며 단일 검토자의 AI 보조 답지다. 중첩 설정 선택은 바깥 원본 정답으로 임계값을 조정하지 않기 위한 절차이지 새로운 독립 검증이 아니다.',
        '선수 ID·관절 소유자, 부상 확률·토크·과신전, 실시간 예방이나 탭-해제 지연은 평가하지 않는다. 모델 결과를 보고 정답을 바꾸거나 후보를 운영 모델로 자동 승격하지 않는다.', '']
    text = '\n'.join(lines); p = out/'report.md'
    if p.exists() and p.read_text(encoding='utf-8') != text: raise ValueError('Frozen report changed')
    if not p.exists(): p.write_text(text, encoding='utf-8')
    write(out/'result_receipt.json', dict(outputs={n: sha(out/n) for n in ('protocol.json', 'data_plan.json', 'comparison.json', 'report.md')},
        inner_heads=168, optimizer_steps_total=16800, outer_network_updates=0, annotation_writes=0))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output', type=Path, required=True); p.add_argument('--action', choices=('prepare', 'run', 'report'), required=True)
    a = p.parse_args(); report(a.output) if a.action == 'report' else {'prepare': prepare, 'run': run}[a.action](a.root, a.output)
