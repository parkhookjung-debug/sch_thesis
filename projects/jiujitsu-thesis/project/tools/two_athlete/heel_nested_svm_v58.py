"""Source-nested SVM tuning on frozen complementary image/video features."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
from heel_binary_core_v36 import metrics
from heel_contrast_ablation_v43 import score
from heel_data_ablation_v40 import verify
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_source_ablation_v52 import forward
from heel_videomae_compare_v54 import load as video_load

FEATURES = ('resnet', 'video', 'dual')
GRID = tuple(dict(C=c, gamma=g) for c in (.1, 1., 10., 100.) for g in (1., 4., 16.))
THRESHOLDS = (-.5, 0., .5)
RUNTIME = Path('C:/Users/parkh/Documents/ChatGPT/주짓수 논문/output/heel_sklearn_runtime_v58')
PROTOCOL = dict(schema='heel-nested-svm-v58', feature_conditions=list(FEATURES), grid=list(GRID),
    thresholds=list(THRESHOLDS), kernel='precomputed sklearn RBF, float64',
    representation='per-row L2; dual = concatenate(resnet/sqrt(2), video/sqrt(2))',
    outer_split='same eight complete operational source-group exclusions as v52/v54',
    inner_split='leave each complete remaining source group out, wholly inside outer training rows',
    selection='feasible first, source macro balanced accuracy, pooled recall, pooled specificity, closest threshold to zero, smaller C, smaller gamma',
    feasibility=dict(inner_pooled_recall_min=.60, inner_pooled_specificity_min=.50),
    infeasible_fallback='best source macro balanced accuracy with flag; NOT certified safe',
    class_weight='balanced within each individual fit; no held class counts',
    solver=dict(tol=1e-4, max_iter=100000, shrinking=True, probability=False, random_state=0),
    baseline='frozen v54 ResNet and ordered VideoMAE linear heads; three seeds shown separately',
    selected_zero_control='same inner-selected C/gamma model scored at zero, not separately tuned for zero',
    expected_inner_fits=2016, expected_outer_fits=24, encoder_updates=0, new_encoder_examples=0,
    annotation_writes=0, production_model_modified=False, independent_test=False,
    clinical_results=None, calibrated_probability=False, offline_future_context=True,
    new_domain_is_provisional=True, deterministic_solver_not_three_seed_repeats=True,
    references=['https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html',
                'https://www.jmlr.org/papers/v12/kloft11a.html'],
    reproduction='feature combination and nested SVM, NOT learned multiple-kernel weights or original MKL reproduction')


def runtime():
    import scipy
    if str(RUNTIME) not in sys.path: sys.path.insert(0, str(RUNTIME))
    import sklearn, joblib, threadpoolctl
    if (sklearn.__version__, joblib.__version__, threadpoolctl.__version__) != ('1.5.2', '1.4.2', '3.5.0'):
        raise ValueError('Pinned isolated SVM runtime required')
    return dict(sklearn=sklearn.__version__, joblib=joblib.__version__, threadpoolctl=threadpoolctl.__version__,
        numpy=np.__version__, scipy=scipy.__version__, path=str(RUNTIME), encoder_updates=0)


def unit_rows(x):
    x = np.asarray(x, np.float64)
    if x.ndim != 2 or not np.isfinite(x).all(): raise ValueError('Finite feature matrix required')
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if (norm <= 0).any(): raise ValueError('Nonzero feature norms required')
    return x/norm


def combine(resnet, video):
    a, b = unit_rows(resnet), unit_rows(video)
    if len(a) != len(b): raise ValueError('Matched encoder rows required')
    return dict(resnet=a, video=b, dual=np.concatenate((a, b), axis=1)/np.sqrt(2.))


def inner_schedule(units, y, train, held):
    y = np.asarray(y)
    if y.shape != (len(units),) or len(set(train)) != len(train) or len(set(held)) != len(held) or set(train) & set(held):
        raise ValueError('Disjoint unique outer rows required')
    if any(i < 0 or i >= len(units) for i in train+held): raise ValueError('Valid row indices required')
    held_groups = {units[i]['source_group'] for i in held}
    if any(units[i]['source_group'] in held_groups or y[i] not in (0, 1) for i in train):
        raise ValueError('Known outer training rows with no source leakage required')
    groups = sorted({units[i]['source_group'] for i in train}); folds = []
    if len(groups) < 2: raise ValueError('Multiple inner source groups required')
    for group in groups:
        fit = [i for i in train if units[i]['source_group'] != group]
        val = [i for i in train if units[i]['source_group'] == group]
        if set(y[fit]) != {0, 1}: raise ValueError('Both inner training classes required')
        folds.append(dict(group=group, train=fit, held=val))
    return folds


def selection_stats(y, groups, decisions, threshold):
    y = np.asarray(y); decisions = np.asarray(decisions)
    if y.shape != decisions.shape or y.ndim != 1 or len(groups) != len(y) or not np.isin(y, [0, 1]).all() or not np.isfinite(decisions).all():
        raise ValueError('Only known inner OOF labels and finite matching scores required')
    p = (decisions >= threshold).astype(np.int64); pooled = metrics(y, p)
    values = []
    for g in sorted(set(groups)):
        indices = [i for i, name in enumerate(groups) if name == g]
        value = metrics(y[indices], p[indices])['balanced_accuracy']
        if value is not None: values.append(value)
    if not values or pooled['positive_recall'] is None or pooled['specificity'] is None:
        raise ValueError('Inner class coverage required')
    return dict(group_macro_balanced_accuracy=float(np.mean(values)), both_class_groups=len(values),
        pooled=pooled, feasible=pooled['positive_recall'] >= .60 and pooled['specificity'] >= .50)


def choose(candidates):
    if not candidates: raise ValueError('Inner candidate records required')
    def key(r):
        s = r['scores']
        return (s['feasible'], s['group_macro_balanced_accuracy'], s['pooled']['positive_recall'],
            s['pooled']['specificity'], -abs(r['threshold']), -r['config']['C'], -r['config']['gamma'])
    return max(candidates, key=key)


def load(root):
    base = root/'data/derived/two_athlete'; data = video_load(root, base/'heel_videomae_v54/features')
    freeze = base/'heel_recheck_result_v56'; revision = read(freeze/'deployment_receipt.json')['revision']
    head = root/'data/annotations/heel_semantic_recheck_v55/reviewer_1/head.json'
    if read(head)['revision'] != revision: raise ValueError('Submitted recheck changed')
    r = read(freeze/revision/'receipt.json'); verify(r['protected'])
    for n, h in r['outputs'].items():
        if sha(freeze/revision/n) != h: raise ValueError('Frozen reference changed')
        data['protected'][str(freeze/revision/n)] = h
    if not np.array_equal(data['y'], np.load(freeze/revision/'targets.npy', allow_pickle=False)):
        raise ValueError('Targets changed')
    data['protected'].update(r['protected'])
    for p in (head, freeze/'deployment_receipt.json', freeze/revision/'receipt.json'):
        data['protected'][str(p)] = sha(p)
    data['original_features'] = data['features']
    data['features'] = combine(data['features']['v52_frame_mean'], data['features']['videomae_ordered'])
    data['recheck_revision'] = revision; data['baseline'] = base/'heel_videomae_v54/comparison'
    verify(data['protected']); return data


def prepare(root, out):
    env = runtime(); from sklearn.metrics.pairwise import rbf_kernel
    from threadpoolctl import threadpool_limits
    data = load(root); out.mkdir(parents=True, exist_ok=True)
    codes = {Path(p).name: h for p, h in data['protected'].items() if Path(p).parent == Path(__file__).parent}
    codes['heel_nested_svm_v58.py'] = sha(Path(__file__))
    protected = {p: h for p, h in data['protected'].items() if Path(p).parent != Path(__file__).parent}
    for p in RUNTIME.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc': protected[str(p)] = sha(p)
    inner = [inner_schedule(data['units'], data['y'], f['training']['add_submitted_candidates'], f['held']) for f in data['folds']]
    if len(inner) != 8 or any(len(f) != 7 for f in inner): raise ValueError('Exact nested source scope required')
    write(out/'protocol.json', PROTOCOL); write(out/'runtime_plan.json', env)
    kernel_dir = out/'kernels'; kernel_dir.mkdir(exist_ok=True)
    kernels = {}
    with threadpool_limits(limits=1):
        for name in FEATURES:
            for gamma in (1., 4., 16.):
                path = kernel_dir/(name+'_'+str(int(gamma))+'.npy')
                matrix = rbf_kernel(data['features'][name], gamma=gamma)
                if matrix.shape != (566, 566) or not np.isfinite(matrix).all() or not np.allclose(np.diag(matrix), 1., atol=1e-12):
                    raise ValueError('Pairwise sample-local kernel contract differs')
                save_array(path, matrix); kernels[path.name] = sha(path)
    write(out/'data_plan.json', dict(protocol=PROTOCOL, runtime_plan_sha256=sha(out/'runtime_plan.json'),
        units=data['units'], targets=data['y'].tolist(), folds=data['folds'], inner=inner,
        recheck_revision=data['recheck_revision'], protected=protected, code_sha256=codes,
        kernels=kernels, kernel_includes_all_rows_but_fit_uses_training_block_only=True,
        label_based_feature_transform=False, expected_fits=2040))
    print(dict(prepared=True, windows=566, inner_fits=2016, outer_fits=24, encoder_examples=0), flush=True)


def cached_fit(job, plan, kernel, y, train, held, config, identity):
    import joblib
    from sklearn.svm import SVC
    job.mkdir(parents=True, exist_ok=True); path = job/'model.joblib'; record_path = job/'receipt.json'
    expected = dict(plan_sha256=sha(plan), train_indices=train, held_indices=held, config=config, identity=identity)
    fits = 0
    if not record_path.exists():
        if path.exists(): raise ValueError('Unfinished model artifact: preserve before separate retry')
        if set(y[train]) != {0, 1} or set(train) & set(held): raise ValueError('Known disjoint fit rows required')
        model = SVC(C=config['C'], kernel='precomputed', class_weight='balanced', **PROTOCOL['solver'])
        begin = time.perf_counter(); model.fit(kernel[np.ix_(train, train)], y[train]); elapsed = time.perf_counter()-begin
        if model.fit_status_ or model.classes_.tolist() != [0, 1]: raise ValueError('Converged binary SVM required')
        decision = model.decision_function(kernel[np.ix_(held, train)]); fits = 1
        joblib.dump(model, path, compress=3)
        save_array(job/'decision.npy', decision)
        write(record_path, dict(**expected, model_sha256=sha(path), decision_sha256=sha(job/'decision.npy'),
            class_weights=model.class_weight_.tolist(), support_vectors=int(model.n_support_.sum()),
            solver_iterations=int(model.n_iter_.sum()), fit_s=elapsed, converged=True))
    r = read(record_path)
    if any(r[k] != v for k, v in expected.items()) or sha(path) != r['model_sha256'] or sha(job/'decision.npy') != r['decision_sha256']:
        raise ValueError('Cached SVM identity differs')
    model = joblib.load(path)
    decision = model.decision_function(kernel[np.ix_(held, train)])
    if not np.array_equal(decision, np.load(job/'decision.npy', allow_pickle=False)):
        raise ValueError('Exact SVM decision replay differs')
    return decision, fits


def scopes(data, groups, indices, predictions):
    out = {}
    for scope in ('old216', 'new350', 'all566'):
        positions = [j for j, i in enumerate(indices) if scope == 'all566' or data['units'][i]['cohort'] == scope]
        chosen = [g for g in groups if scope == 'all566' or g['cohort'] == scope]
        r = score(data, [indices[j] for j in positions], np.asarray(predictions, np.int64)[positions])
        values = [g['scores']['windows']['balanced_accuracy'] for g in chosen if g['scores']['windows']['balanced_accuracy'] is not None]
        r.update(group_macro_balanced_accuracy=float(np.mean(values)), both_class_groups=len(values), total_groups=len(chosen),
            positive_blind_groups=sum(g['positive_blind'] for g in chosen))
        out[scope] = r
    return out


def run(root, out):
    env = runtime(); from threadpoolctl import threadpool_limits
    data = load(root); plan = read(out/'data_plan.json')
    if read(out/'protocol.json') != PROTOCOL or plan['protocol'] != PROTOCOL or env != read(out/'runtime_plan.json') or sha(out/'runtime_plan.json') != plan['runtime_plan_sha256'] or plan['units'] != data['units'] or plan['targets'] != data['y'].tolist() or plan['folds'] != data['folds'] or plan['recheck_revision'] != data['recheck_revision']:
        raise ValueError('Sealed protocol, reference, or runtime changed')
    verify(plan['protected'])
    for n, h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n)) != h: raise ValueError('Sealed experiment code changed')
    for n, h in plan['kernels'].items():
        if sha(out/'kernels'/n) != h: raise ValueError('Frozen kernel changed')
    matrices = {n: np.load(out/'kernels'/n, allow_pickle=False) for n in plan['kernels']}
    summaries = []; selections = []; new_fits = 0
    with threadpool_limits(limits=1):
        for feature in FEATURES:
            groups_by_mode = dict(zero=[], inner_threshold=[]); all_rows = []; all_p = dict(zero=[], inner_threshold=[])
            for ordinal, fold in enumerate(data['folds']):
                train = fold['training']['add_submitted_candidates']; held = fold['held']
                if inner_schedule(data['units'], data['y'], train, held) != plan['inner'][ordinal]: raise ValueError('Nested rows changed')
                candidates = []
                for config_index, config in enumerate(GRID):
                    kernel = matrices[feature+'_'+str(int(config['gamma']))+'.npy']
                    oof = {}
                    for inner_ordinal, inner in enumerate(plan['inner'][ordinal]):
                        job = out/'inner_jobs'/feature/str(ordinal)/str(config_index)/str(inner_ordinal)
                        decision, fitted = cached_fit(job, out/'data_plan.json', kernel, data['y'], inner['train'], inner['held'], config,
                            dict(feature=feature, outer_group=fold['group'], inner_group=inner['group']))
                        new_fits += fitted
                        for i, v in zip(inner['held'], decision):
                            if i in oof: raise ValueError('Duplicate inner OOF row')
                            oof[i] = float(v)
                    if set(oof) != set(train): raise ValueError('Complete inner-only OOF scores required')
                    for threshold in THRESHOLDS:
                        s = selection_stats(data['y'][train], [data['units'][i]['source_group'] for i in train], np.asarray([oof[i] for i in train]), threshold)
                        candidates.append(dict(config_index=config_index, config=config, threshold=threshold, scores=s))
                selected = choose(candidates)
                selection = dict(feature=feature, outer_group=fold['group'], outer_ordinal=ordinal,
                    selected=selected, candidates=candidates, selection_rows=train, outer_labels_used=False)
                write(out/('selection_'+feature+'_'+str(ordinal)+'.json'), selection); selections.append(selection)
                config = selected['config']; kernel = matrices[feature+'_'+str(int(config['gamma']))+'.npy']
                decision, fitted = cached_fit(out/'outer_jobs'/feature/str(ordinal), out/'data_plan.json', kernel, data['y'], train, held, config,
                    dict(feature=feature, outer_group=fold['group'], threshold=selected['threshold']))
                new_fits += fitted; all_rows += held
                for mode, threshold in (('zero', 0.), ('inner_threshold', selected['threshold'])):
                    pred = (decision >= threshold).astype(np.int64); all_p[mode] += pred.tolist()
                    groups_by_mode[mode].append(dict(group=fold['group'], cohort=data['units'][held[0]]['cohort'],
                        scores=score(data, held, pred), positive_blind=bool((data['y'][held] == 1).any() and not (pred[data['y'][held] == 1] == 1).any()),
                        threshold=threshold, selected_config=config, inner_feasible=selected['scores']['feasible']))
                print(dict(feature=feature, outer=ordinal+1, config=config, threshold=selected['threshold'],
                    inner_feasible=selected['scores']['feasible'], fits_this_run=new_fits), flush=True)
            if sorted(all_rows) != list(range(566)): raise ValueError('Complete outer held scope required')
            for mode in ('zero', 'inner_threshold'):
                s = scopes(data, groups_by_mode[mode], all_rows, all_p[mode])
                summaries.append(dict(condition=feature+'_svm_'+mode, seed=None, groups=groups_by_mode[mode], scopes=s))
                print(dict(condition=feature+'_svm_'+mode, macro=s['all566']['group_macro_balanced_accuracy'],
                    recall=s['all566']['windows']['positive_recall'], new_recall=s['new350']['windows']['positive_recall']), flush=True)
        for feature, condition in (('v52_frame_mean', 'resnet_linear'), ('videomae_ordered', 'video_linear')):
            for seed in (2701, 2702, 2703):
                groups = []; indices = []; pred_all = []
                for ordinal, fold in enumerate(data['folds']):
                    job = data['baseline']/'jobs'/str(seed)/feature/str(ordinal); r = read(job/'receipt.json')
                    if r['held_indices'] != fold['held'] or r['train_indices'] != fold['training']['add_submitted_candidates'] or r['group'] != fold['group']:
                        raise ValueError('Frozen baseline rows differ')
                    for n, h in r['arrays'].items():
                        if sha(job/n) != h: raise ValueError('Baseline changed')
                    # Baselines use their exact original preprocessing, not normalized SVM input.
                    original = data['original_features'][feature]
                    logits = forward(original[fold['held']], np.load(job/'weight.npy'), np.load(job/'bias.npy'))
                    if not np.array_equal(logits, np.load(job/'logits.npy')): raise ValueError('Baseline exact replay differs')
                    pred = logits.argmax(1).astype(np.int64); indices += fold['held']; pred_all += pred.tolist()
                    yy = data['y'][fold['held']]
                    groups.append(dict(group=fold['group'], cohort=data['units'][fold['held'][0]]['cohort'], scores=score(data, fold['held'], pred),
                        positive_blind=bool((yy == 1).any() and not (pred[yy == 1] == 1).any())))
                summaries.append(dict(condition=condition, seed=seed, groups=groups, scopes=scopes(data, groups, indices, pred_all)))
    inner_count = len(list((out/'inner_jobs').rglob('receipt.json'))); outer_count = len(list((out/'outer_jobs').rglob('receipt.json')))
    if (inner_count, outer_count) != (2016, 24): raise ValueError('Nested fit accounting differs')
    verify(plan['protected'])
    write(out/'comparison.json', dict(protocol=PROTOCOL, summaries=summaries, selections=selections,
        inner_fits=inner_count, outer_fits=outer_count, baseline_heads_reused=48,
        svm_outer_scored_jobs=48, baseline_scored_jobs=48, new_encoder_examples=0, encoder_updates=0,
        annotation_writes=0, production_model_modified=False, independent_test=False))
    print(dict(complete=True, svm_fits_this_run=new_fits, inner_fits=inner_count, outer_fits=outer_count,
        new_encoder_examples=0, production_model_modified=False), flush=True)


def report(out):
    result = read(out/'comparison.json'); conditions = ['resnet_linear', 'video_linear']+[f+'_svm_'+m for f in FEATURES for m in ('zero', 'inner_threshold')]
    lines = ['# 원본 내부 선택 SVM 및 이중 인코더 비교 v58', '',
        '같은 개발 자료의 중첩 원본 제외 비교다. 새로운 독립 검증이나 임상 안전성 평가가 아니다.', '',
        '## 방법', '',
        '- 기존 ResNet-18 정적 프레임 시간 평균 512D, VideoMAE 순서 유지 768D, 두 특징의 고정 동일 비중 결합 1280D를 사용했다. 인코더 재추론 및 업데이트는 0회다.',
        '- 각 행만 L2 정규화한다. 결합은 각각 1/sqrt(2)로 곱해 연결한다. 전체 평가 자료에서 정규화 통계나 차원 축소를 학습하지 않는다.',
        '- sklearn SVC의 RBF 커널을 사용했다. C 4개, gamma 3개, 판정 임계값 -0.5/0/0.5를 후보로 고정했다.',
        '- 평가 원본 전체를 제외한 뒤, 남은 원본 7개로 내부 원본 제외 검증을 수행했다. 각 내부 학습에서도 검증 원본 전체를 제외한다.',
        '- 내부 OOF 재현율 60% 이상·특이도 50% 이상 후보를 우선하고 원본별 평균 균형 정확도로 선택했다. 이 기준은 임상 안전 기준이 아니다. 적합 후보가 없으면 미충족 표시와 함께 최상 원본 평균 후보를 사용한다.',
        '- 내부 선택으로 고른 같은 C/gamma 모델을 임계값 0과 내부 선택 임계값으로 모두 채점했다. 임계값 0 조건을 위해 C/gamma를 별도로 다시 고른 것은 아니다.',
        '- SVM은 결정적 LIBSVM fit이며 같은 모델을 시드 3개로 반복하지 않는다. 기존 선형 기준은 기존 시드 3개 평균을 표시한다. 분류기 구조·용량 및 내부 설정 선택 비용이 다르다.',
        '- 내부 SVM fit 2016개, 바깥 최종 fit 24개, 기존 선형 분류기 48개 재사용이다. 같은 SVM을 임계값별 2번 채점해 SVM 48작업·기준 48작업이다. fit 수는 독립 표본 수나 딥러닝 업데이트 횟수가 아니다.',
        '- 전체 커널을 캐시하지만 fit에는 학습×학습 블록만, 예측에는 검증×학습 블록만 전달한다. 평가 행이나 평가 정답을 SVM fit·내부 설정 선택에 전달하지 않는다.', '',
        '## 같은 범위 결과', '', '| 범위 | 조건 | 균형 정확도 | 원본별 평균 균형 정확도 | 파지 재현율 | 비파지 특이도 |', '| --- | --- | ---: | ---: | ---: | ---: |']
    for scope in ('old216', 'new350', 'all566'):
        for c in conditions:
            selected = [r['scopes'][scope] for r in result['summaries'] if r['condition'] == c]
            values = [np.mean([r['windows']['balanced_accuracy'] for r in selected]), np.mean([r['group_macro_balanced_accuracy'] for r in selected]),
                np.mean([r['windows']['positive_recall'] for r in selected]), np.mean([r['windows']['specificity'] for r in selected])]
            lines.append(f'| {scope} | {c} | '+' | '.join(f'{100*v:.2f}%' for v in values)+' |')
    lines += ['', '원본별 균형 정확도 평균은 양성과 음성이 함께 있는 7개 운영상 그룹만 사용한다. 음성 전용 1개는 이 평균에서 제외하되 특이도는 따로 평가한다. 내부 선택 역시 양·음성 원본 평균을 사용하며 음성 전용 자료는 pooled 특이도 제약에 포함한다.', '',
        '## 내부 선택', '', '| 특징 | 평가 원본 | C | gamma | 임계값 | 내부 조건 충족 |', '| --- | --- | ---: | ---: | ---: | --- |']
    for r in result['selections']:
        s = r['selected']; c = s['config']
        lines.append(f"| {r['feature']} | {r['outer_group']} | {c['C']} | {c['gamma']} | {s['threshold']} | {s['scores']['feasible']} |")
    lines += ['', '## 논문 연결과 제한', '',
        '[중첩 검증 공식 설명](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)에 따라 설정 선택과 바깥 평가를 분리했다. 같은 개발 자료를 반복 사용했기 때문에 이 분리만으로 새로운 독립 평가가 되는 것은 아니다.',
        '[다중 커널 학습 연구](https://www.jmlr.org/papers/v12/kloft11a.html)는 이질적 특징 결합의 관련 근거다. 이번에는 특징을 고정 같은 비중으로 연결한 단일 RBF SVM이며 커널 가중치 학습이나 원 논문 재현이 아니다.',
        '자료의 기술 의미, 권리·도메인·촬영 세션 독립성은 미확정이다. 검토자 1이 AI 제안을 본 개발 답지이며 같은 창·클립·시드를 독립 사례 수로 세지 않는다.',
        'SVM 점수와 임계값은 확률로 교정하지 않았다. 선수 ID·관절 소유자, 회전 토크·과신전·부상 확률, 실시간 경고나 탭-해제 지연을 검증하지 않는다. 후보를 운영 모델로 자동 승격하지 않는다.', '']
    text = '\n'.join(lines); path = out/'report.md'
    if path.exists() and path.read_text(encoding='utf-8') != text: raise ValueError('Frozen report changed')
    if not path.exists(): path.write_text(text, encoding='utf-8')
    write(out/'result_receipt.json', dict(outputs={n: sha(out/n) for n in ('protocol.json', 'runtime_plan.json', 'data_plan.json', 'comparison.json', 'report.md')},
        inner_fits=2016, outer_fits=24, encoder_updates=0, annotation_writes=0, production_model_modified=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output', type=Path, required=True); p.add_argument('--action', choices=('prepare', 'run', 'report'), required=True)
    a = p.parse_args(); report(a.output) if a.action == 'report' else {'prepare': prepare, 'run': run}[a.action](a.root, a.output)
