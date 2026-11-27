"""Training-only within-video ranking with unchanged global class-weighted CE."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from heel_balanced_repeat_v37 import class_weights
from heel_contrast_ablation_v43 import score
from heel_data_ablation_v40 import verify
from heel_dino_compare_v60 import load as base_load
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_source_ablation_v52 import forward
from heel_source_balance_v53 import diagnostics, pair_loss

FEATURES = ('dino_center', 'dino_patch_mean')
MODES = ('baseline', 'source_pair', 'clip_pair')
PROTOCOL = dict(schema='heel-dino-ranking-v61', features=list(FEATURES), modes=list(MODES),
    seeds=[2701, 2702, 2703], steps=100, lr=.01, weight_decay=.01, pair_weight=.25,
    point_loss='unchanged global class-weighted CE N/(2*n_c), PyTorch weighted mean',
    rank_loss='equal mean across both-class training groups of mean softplus(s_neg-s_pos)',
    groups='source: operational source_group; clip: exact (source_group, reference_set, clip)',
    primary='held-source macro balanced accuracy, new350 recall/specificity, source AUC and constant-output count',
    training='same v60 added-candidate rows, no held labels or held statistics in fit',
    dimension=768, parameters=1538, expected_new_heads=96, expected_reused_heads=48,
    expected_scored_jobs=144, expected_optimizer_steps=9600, new_encoder_examples=0,
    encoder_updates=0, annotation_writes=0, threshold_tuning=False, model_selection=False,
    production_model_modified=False, independent_test=False, offline_future_context=True,
    new_domain_is_provisional=True, joint_owner_validated=False, clinical_results=None,
    references=['https://www.microsoft.com/en-us/research/wp-content/uploads/2005/08/icml_ranking.pdf'],
    official_reproduction=False,
    distinction_from_v53='DINO features, ordinary global class-weighted CE retained; no source/class-equal point loss')


def pair_groups(y, units, mode):
    y = np.asarray(y)
    class_weights(y)
    if len(units) != len(y) or mode not in ('source_pair', 'clip_pair'):
        raise ValueError('Matched training units and explicit ranking mode required')
    names = []
    for u in units:
        keys = ('source_group',) if mode == 'source_pair' else ('source_group', 'reference_set', 'clip')
        if any(not isinstance(u.get(k), str) or not u[k] for k in keys):
            raise ValueError('Explicit nonempty group fields required')
        names.append(json.dumps([u[k] for k in keys], separators=(',', ':')))
    pairs = []; counts = []
    for name in sorted(set(names)):
        rows = np.asarray([i for i, n in enumerate(names) if n == name], np.int64)
        neg = rows[y[rows] == 0]; pos = rows[y[rows] == 1]
        if len(neg) and len(pos): pairs.append((neg, pos))
        counts.append(dict(group=name, negative=len(neg), positive=len(pos), pair_terms=len(neg)*len(pos)))
    if not pairs: raise ValueError('Both-class training pair groups required')
    return pairs, counts


def fit_rank(x, y, held, units, seed, mode, coefficient=.25):
    import torch
    y = np.asarray(y); weights = class_weights(y)
    pairs, counts = pair_groups(y, units, mode)
    x = np.asarray(x, np.float32); held = np.asarray(held, np.float32)
    if x.shape != (len(y), 768) or held.ndim != 2 or held.shape[1] != 768 or not np.isfinite(x).all() or not np.isfinite(held).all():
        raise ValueError('Finite matched 768D features required')
    if not np.isfinite(coefficient) or coefficient < 0: raise ValueError('Nonnegative finite rank coefficient required')
    torch.set_num_threads(1); torch.manual_seed(seed); torch.use_deterministic_algorithms(True)
    model = torch.nn.Linear(768, 2)
    initial = hashlib.sha256(model.weight.detach().numpy().tobytes()+model.bias.detach().numpy().tobytes()).hexdigest()
    xx = torch.from_numpy(x); yy = torch.from_numpy(y.astype(np.int64)); cw = torch.from_numpy(weights)
    def loss():
        logits = model(xx)
        point = torch.nn.functional.cross_entropy(logits, yy, weight=cw)
        rank = pair_loss(logits[:, 1]-logits[:, 0], pairs)
        return point+coefficient*rank, point, rank
    with torch.no_grad(): start = float(loss()[0])
    opt = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=.01)
    for _ in range(100):
        opt.zero_grad(); value = loss()[0]
        if not torch.isfinite(value): raise ValueError('Nonfinite loss')
        value.backward(); opt.step()
    with torch.no_grad(): total, point, rank = loss()
    w = model.weight.detach().numpy().copy(); b = model.bias.detach().numpy().copy()
    logits = forward(held, w, b)
    return dict(weight=w, bias=b, logits=logits, predictions=logits.argmax(1).astype(np.int64),
        initial_sha256=initial, initial_loss=start, final_loss=float(total), final_point_loss=float(point),
        final_pair_loss=float(rank), train_class_weights=weights.tolist(), training_groups=counts,
        pair_groups=len(pairs), pair_terms=sum(c['pair_terms'] for c in counts), steps=100)


def split_check(units, y, fold):
    tr = fold['training']['add_submitted_candidates']; held = fold['held']; group = fold['group']
    if not tr or not held or len(tr) != len(set(tr)) or len(held) != len(set(held)) or set(tr) & set(held):
        raise ValueError('Nonempty unique disjoint training/held rows required')
    if any(i < 0 or i >= len(units) for i in tr+held): raise ValueError('Row outside scope')
    if any(units[i]['source_group'] == group for i in tr) or any(units[i]['source_group'] != group for i in held):
        raise ValueError('Entire held source must be excluded from training')
    class_weights(y[tr])


def load(root):
    old = root/'data/derived/two_athlete/heel_dino_v60'
    data = base_load(root, old/'features')
    receipt = read(old/'deployment_receipt.json')
    for p, h in receipt['copied'].items():
        if sha(root/p) != h: raise ValueError('Frozen v60 artifact changed')
        data['protected'][str(root/p)] = h
    data['protected'][str(old/'deployment_receipt.json')] = sha(old/'deployment_receipt.json')
    data['rank_baseline'] = old/'comparison'
    for fold in data['folds']: split_check(data['units'], data['y'], fold)
    verify(data['protected']); return data


def prepare(root, out):
    data = load(root); out.mkdir(parents=True, exist_ok=True)
    code = {Path(p).name: h for p, h in data['protected'].items() if Path(p).parent == Path(__file__).parent}
    for n in ('heel_dino_rank_v61.py', 'heel_dino_compare_v60.py', 'heel_source_balance_v53.py',
              'heel_contrast_ablation_v43.py', 'heel_balanced_repeat_v37.py', 'heel_source_ablation_v52.py'):
        code[n] = sha(Path(__file__).with_name(n))
    write(out/'protocol.json', PROTOCOL)
    write(out/'data_plan.json', dict(protocol=PROTOCOL, units=data['units'], targets=data['y'].tolist(),
        folds=data['folds'], recheck_revision=data['recheck_revision'], code_sha256=code,
        protected={p: h for p, h in data['protected'].items() if Path(p).parent != Path(__file__).parent}))
    print(dict(prepared=True, new_heads=96, reused_heads=48, updates_expected=9600), flush=True)


def scope_scores(data, rows, predictions, groups):
    scopes = {}
    for scope in ('old216', 'new350', 'all566'):
        positions = [j for j, i in enumerate(rows) if scope == 'all566' or data['units'][i]['cohort'] == scope]
        selected = [g for g in groups if scope == 'all566' or g['cohort'] == scope]
        s = score(data, [rows[j] for j in positions], np.asarray(predictions, np.int64)[positions])
        both = [g for g in selected if g['scores']['windows']['balanced_accuracy'] is not None]
        s.update(group_macro_balanced_accuracy=float(np.mean([g['scores']['windows']['balanced_accuracy'] for g in both])),
            group_macro_auc=float(np.mean([g['diagnostic']['within_source_auc'] for g in both])),
            constant_both_class_groups=sum(g['diagnostic']['constant_known_output'] for g in both),
            both_class_groups=len(both), total_groups=len(selected),
            positive_blind_groups=sum(g['diagnostic']['positive_blind'] for g in selected))
        scopes[scope] = s
    return scopes


def run(root, out):
    data = load(root); plan = read(out/'data_plan.json')
    expected = dict(protocol=PROTOCOL, units=data['units'], targets=data['y'].tolist(), folds=data['folds'], recheck_revision=data['recheck_revision'])
    if read(out/'protocol.json') != PROTOCOL or any(plan[k] != v for k, v in expected.items()): raise ValueError('Sealed experiment differs')
    verify(plan['protected'])
    for n, h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n)) != h: raise ValueError('Sealed code differs')
    summaries = []; updates = 0
    for seed in PROTOCOL['seeds']:
        for feature in FEATURES:
            x = data['features'][feature]
            for mode in MODES:
                groups = []; rows = []; predictions = []
                for ordinal, fold in enumerate(data['folds']):
                    tr = fold['training']['add_submitted_candidates']; held = fold['held']; group = fold['group']
                    job = out/'jobs'/str(seed)/feature/mode/str(ordinal); job.mkdir(parents=True, exist_ok=True)
                    identity = dict(plan_sha256=sha(out/'data_plan.json'), seed=seed, feature=feature, mode=mode,
                        group=group, train_indices=tr, held_indices=held)
                    if not (job/'receipt.json').exists():
                        source = data['rank_baseline']/'jobs'/str(seed)/feature/str(ordinal)
                        old = read(source/'receipt.json')
                        if any(old[k] != identity[k] for k in ('seed', 'group', 'train_indices', 'held_indices')): raise ValueError('Baseline mapping differs')
                        if mode == 'baseline':
                            if any(sha(source/n) != h for n, h in old['arrays'].items()): raise ValueError('Baseline arrays differ')
                            fitted = {n: np.load(source/(n+'.npy'), allow_pickle=False) for n in ('weight', 'bias', 'logits', 'predictions')}
                            fitted.update({k: old[k] for k in ('initial_sha256', 'initial_loss', 'final_loss', 'train_class_weights')})
                            fitted['steps'] = 0
                        else:
                            fitted = fit_rank(x[tr], data['y'][tr], x[held], [data['units'][i] for i in tr], seed, mode, PROTOCOL['pair_weight'])
                            updates += fitted['steps']
                        if fitted['initial_sha256'] != old['initial_sha256'] or fitted['train_class_weights'] != old['train_class_weights']:
                            raise ValueError('Paired initialization or point weights differ')
                        arrays = ('weight.npy', 'bias.npy', 'logits.npy', 'predictions.npy')
                        for n in arrays: save_array(job/n, fitted[n[:-4]])
                        extra = {k: v for k, v in fitted.items() if not isinstance(v, np.ndarray)}
                        write(job/'receipt.json', dict(**identity, **extra, arrays={n: sha(job/n) for n in arrays},
                            baseline_source=str(source), optimizer_steps=fitted['steps'], encoder_updates=0, annotation_writes=0))
                    r = read(job/'receipt.json')
                    if any(r[k] != v for k, v in identity.items()) or any(sha(job/n) != h for n, h in r['arrays'].items()): raise ValueError('Cached job differs')
                    logits = forward(x[held], np.load(job/'weight.npy', allow_pickle=False), np.load(job/'bias.npy', allow_pickle=False))
                    pred = logits.argmax(1).astype(np.int64)
                    if not np.array_equal(logits, np.load(job/'logits.npy', allow_pickle=False)) or not np.array_equal(pred, np.load(job/'predictions.npy', allow_pickle=False)):
                        raise ValueError('Exact replay differs')
                    groups.append(dict(group=group, cohort=data['units'][held[0]]['cohort'], scores=score(data, held, pred), diagnostic=diagnostics(data['y'][held], logits)))
                    rows += held; predictions += pred.tolist()
                if sorted(rows) != list(range(len(data['units']))): raise ValueError('Unique complete held scope required')
                scopes = scope_scores(data, rows, predictions, groups)
                summaries.append(dict(seed=seed, feature=feature, mode=mode, groups=groups, scopes=scopes))
                s = scopes['all566']; n = scopes['new350']
                print(dict(seed=seed, feature=feature, mode=mode, macro=s['group_macro_balanced_accuracy'], auc=s['group_macro_auc'],
                    constant=s['constant_both_class_groups'], new_recall=n['windows']['positive_recall'], new_specificity=n['windows']['specificity']), flush=True)
    jobs = list((out/'jobs').rglob('receipt.json')); total = sum(read(p)['optimizer_steps'] for p in jobs)
    if len(jobs) != 144 or total != 9600: raise ValueError('Work accounting differs')
    verify(plan['protected'])
    write(out/'comparison.json', dict(protocol=PROTOCOL, summaries=summaries, new_heads=96, reused_heads=48,
        scored_jobs=144, optimizer_steps_total=total, new_encoder_examples=0, encoder_updates=0,
        annotation_writes=0, independent_test=False, production_model_modified=False))
    print(dict(complete=True, optimizer_steps_this_run=updates, optimizer_steps_total=total), flush=True)


def report(out):
    result = read(out/'comparison.json')
    lines = ['# DINO 동일 영상 상태 비교 학습 v61', '',
        '개발 자료의 같은 원본 제외 비교이며 독립 검증이나 부상 예방 실험이 아니다.', '',
        '## 방법', '',
        '- v60의 고정 DINO 중심 CLS 및 공간 평균 특징을 그대로 재사용한다. 새 영상 추론이나 인코더 업데이트는 없다.',
        '- 기존 전역 클래스 균형 CE 손실을 유지하고 0.25 * softplus(비파지 점수 - 파지 점수)를 추가했다. 계수는 실행 전에 고정했다.',
        '- 원본 단위 및 정확한 (원본, 답지 묶음, 클립) 단위의 양·음성 쌍을 각각 비교한다. 쌍은 학습 행에서만 만든다.',
        '- 양·음성이 함께 있는 학습 그룹의 쌍 평균을 동일 가중 집계한다. 음성 전용 그룹은 CE에 포함하되 파지 쌍을 만들어 내지 않는다.',
        '- CE의 표본 가중치는 v60과 같으며 v53의 원본/클래스 동일 가중 CE를 반복하지 않는다. 순위 손실에서는 소수 음성 그룹의 영향이 여전히 있을 수 있다.',
        '- 같은 원본 전체 제외 8개 fold, 3개 시드, 초기 가중치·학습 행·100회 업데이트를 짝지었다. 새 분류기 96개/9600회, 기존 48개 재사용, 채점 144작업이다.',
        '- 점수 차이를 학습하는 [RankNet](https://www.microsoft.com/en-us/research/wp-content/uploads/2005/08/icml_ranking.pdf) 아이디어의 단순 보조 손실 응용이며 원 논문 재현이나 힐훅 검증 결과가 아니다.', '',
        '## 시드 3개 평균', '',
        '| 범위 | 특징 | 학습 | 균형 정확도 | 원본 평균 | 파지 재현율 | 비파지 특이도 | 원본 평균 AUC | 단일 출력 원본 |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for scope in ('old216', 'new350', 'all566'):
        for feature in FEATURES:
            for mode in MODES:
                ss = [r['scopes'][scope] for r in result['summaries'] if r['feature'] == feature and r['mode'] == mode]
                values = [np.mean([s['windows'][k] for s in ss]) for k in ('balanced_accuracy',)]
                values += [np.mean([s['group_macro_balanced_accuracy'] for s in ss])]
                values += [np.mean([s['windows'][k] for s in ss]) for k in ('positive_recall', 'specificity')]
                values += [np.mean([s['group_macro_auc'] for s in ss])]
                constant = np.mean([s['constant_both_class_groups'] for s in ss]); count = ss[0]['both_class_groups']
                lines.append(f'| {scope} | {feature} | {mode} | '+' | '.join(f'{100*v:.2f}%' for v in values)+f' | {constant:.2f}/{count} |')
    lines += ['', '원본 평균과 AUC는 양·음성 있는 원본 7개만 집계하며 음성 전용 1개 특이도는 전체 채점에 포함한다. AUC는 상태 점수의 순위일 뿐 임계값 분류나 구간 경계 정확도가 아니다.',
        '각 작업의 원본별 confusion matrix, interval 지표 및 순위 진단은 comparison.json에 저장했다. 쌍·겹치는 창·시드는 독립 연구 표본이 아니다.', '',
        '## 한계', '',
        '같은 단일 검토자 AI 보조 개발 답지의 반복 사용이다. 새 도메인 의미·영상 권리·독립 촬영 세션·전문가 합의는 확정되지 않았다. 새로운 검증 자료의 성능을 예측하지 않는다.',
        '오프라인 미래 문맥이 있고 선수별 하체 소유자·가린 관절 복원·회전 토크·부상 확률·실시간 예방·탭-해제 반응 지연은 검증하지 않았다.',
        '임계값 조정, 성능이 낮은 원본 제외, 정답 수정, 운영 모델 교체는 하지 않았다. 결과를 본 뒤 더 좋은 계수를 선택하지 않았다.', '']
    text = '\n'.join(lines); p = out/'report.md'
    if p.exists() and p.read_text(encoding='utf-8') != text: raise ValueError('Frozen report differs')
    if not p.exists(): p.write_text(text, encoding='utf-8')
    write(out/'result_receipt.json', dict(outputs={n: sha(out/n) for n in ('protocol.json', 'data_plan.json', 'comparison.json', 'report.md')},
        new_heads=96, optimizer_steps_total=9600, new_encoder_examples=0, encoder_updates=0, annotation_writes=0, production_model_modified=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output', type=Path, required=True); p.add_argument('--action', choices=('prepare', 'run', 'report'), required=True)
    a = p.parse_args(); report(a.output) if a.action == 'report' else {'prepare': prepare, 'run': run}[a.action](a.root, a.output)
