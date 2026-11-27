"""Fixed training-only affine feature conditioning, same encoder and linear head."""
import argparse
from pathlib import Path
import numpy as np
from heel_data_ablation_v40 import verify
from heel_dino_rank_v61 import scope_scores
from heel_failure_audit_v62 import load as base_load, group_stats
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_source_ablation_v52 import forward
from heel_source_balance_v53 import diagnostics
from heel_contrast_ablation_v43 import score
from heel_videomae_compare_v54 import fit

FEATURES = ('video_baseline', 'dino_patch_mean')
MODES = ('baseline', 'scale_sqrt_d', 'train_center', 'train_center_scale')
PROTOCOL = dict(schema='heel-feature-conditioning-v63', features=list(FEATURES), modes=list(MODES),
    seeds=[2701, 2702, 2703], steps=100, lr=.01, weight_decay=.01, dimensions=768, parameters=1538,
    scale_rule='float32(sqrt(768)), fixed before fits, no observed performance tuning',
    mean_rule='known training rows only, float64 mean then float32; no labels or held statistics used to estimate mean',
    affine='(x-training_mean)*scale; baseline/no-center uses zero mean; no subsequent L2 renormalization',
    initialization='same seeded linear weights, not same initial functions under changed coordinates',
    loss='unchanged global class-weighted CE N/(2*n_c), same Adam LR/weight_decay/steps',
    causal_scope='joint feature-coordinate/optimization/regularization sensitivity; not pure semantic feature gain',
    primary='held-source macro balanced accuracy, new350 recall/specificity, training source diagnostics',
    expected_new_heads=144, expected_reused_heads=48, expected_scored_jobs=192, expected_optimizer_steps=14400,
    encoder_updates=0, new_encoder_examples=0, annotation_writes=0, threshold_tuning=False,
    model_selection=False, production_model_modified=False, independent_test=False,
    training_scores_are_resubstitution=True, offline_future_context=True, new_domain_is_provisional=True,
    joint_owner_validated=False, clinical_results=None,
    references=['https://docs.pytorch.org/docs/2.1/generated/torch.optim.Adam.html', 'https://arxiv.org/abs/2203.12602'])


def conditioning(train, mode):
    x = np.asarray(train, np.float32)
    if mode not in MODES or x.ndim != 2 or x.shape[1] != 768 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Finite nonempty 768D training features and fixed mode required')
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32) if mode in ('train_center', 'train_center_scale') else np.zeros(768, np.float32)
    scale = float(np.float32(np.sqrt(768.))) if mode in ('scale_sqrt_d', 'train_center_scale') else 1.
    return mean, scale


def transform(x, mean, scale):
    x = np.asarray(x, np.float32); mean = np.asarray(mean, np.float32)
    if x.ndim != 2 or x.shape[1] != 768 or mean.shape != (768,) or not np.isfinite(x).all() or not np.isfinite(mean).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Finite matching features, mean and positive scale required')
    result = (x-mean)*np.float32(scale)
    if not np.isfinite(result).all(): raise ValueError('Transformed feature overflow')
    return result


def load(root):
    data = base_load(root); prior = root/'data/derived/two_athlete/heel_failure_audit_v62'
    for p, h in read(prior/'deployment_receipt.json')['copied'].items():
        if sha(root/p) != h: raise ValueError('Frozen v62 artifact differs')
        data['protected'][str(root/p)] = h
    data['protected'][str(prior/'deployment_receipt.json')] = sha(prior/'deployment_receipt.json')
    verify(data['protected']); return data


def prepare(root, out):
    data = load(root); out.mkdir(parents=True, exist_ok=True)
    code = {Path(p).name: h for p, h in data['protected'].items() if Path(p).parent == Path(__file__).parent}
    for n in ('heel_feature_scale_v63.py', 'heel_failure_audit_v62.py', 'heel_dino_rank_v61.py',
              'heel_videomae_compare_v54.py', 'heel_source_ablation_v52.py', 'heel_contrast_ablation_v43.py'):
        code[n] = sha(Path(__file__).with_name(n))
    write(out/'plan.json', dict(protocol=PROTOCOL, units=data['units'], targets=data['y'].tolist(), folds=data['folds'],
        code_sha256=code, protected={p: h for p, h in data['protected'].items() if Path(p).parent != Path(__file__).parent}))
    print(dict(prepared=True, new_heads=144, expected_updates=14400, encoder_updates=0), flush=True)


def run(root, out):
    data = load(root); plan = read(out/'plan.json')
    if plan['protocol'] != PROTOCOL or plan['units'] != data['units'] or plan['targets'] != data['y'].tolist() or plan['folds'] != data['folds']:
        raise ValueError('Sealed experiment scope differs')
    verify(plan['protected'])
    for n, h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n)) != h: raise ValueError('Sealed code differs')
    summaries = []; updates = 0
    for seed in PROTOCOL['seeds']:
        for feature in FEATURES:
            x = data['features'][feature]
            for mode in MODES:
                groups = []; rows = []; predictions = []; training_scores = []
                for ordinal, fold in enumerate(data['folds']):
                    tr = fold['training']['add_submitted_candidates']; held = fold['held']; group = fold['group']
                    mean, scale = conditioning(x[tr], mode); tx = transform(x[tr], mean, scale); hx = transform(x[held], mean, scale)
                    job = out/'jobs'/str(seed)/feature/mode/str(ordinal); job.mkdir(parents=True, exist_ok=True)
                    identity = dict(plan_sha256=sha(out/'plan.json'), seed=seed, feature=feature, mode=mode, group=group,
                        train_indices=tr, held_indices=held, scale=scale)
                    if not (job/'receipt.json').exists():
                        old = data['rank_baseline']/'jobs'/str(seed)/feature/str(ordinal); r = read(old/'receipt.json')
                        if any(r[k] != identity[k] for k in ('seed', 'group', 'train_indices', 'held_indices')): raise ValueError('Paired baseline mapping differs')
                        if mode == 'baseline':
                            if any(sha(old/n) != h for n, h in r['arrays'].items()): raise ValueError('Baseline arrays differ')
                            fitted = {n: np.load(old/(n+'.npy'), allow_pickle=False) for n in ('weight', 'bias', 'logits', 'predictions')}
                            fitted.update({k: r[k] for k in ('initial_sha256', 'initial_loss', 'final_loss', 'train_class_weights')}); fitted['steps'] = 0
                        else:
                            fitted = fit(tx, data['y'][tr], hx, seed); updates += 100
                        if fitted['initial_sha256'] != r['initial_sha256'] or fitted['train_class_weights'] != r['train_class_weights']:
                            raise ValueError('Paired initialization or class weights differ')
                        names = ('weight.npy', 'bias.npy', 'logits.npy', 'predictions.npy', 'mean.npy')
                        fitted['mean'] = mean
                        for n in names: save_array(job/n, fitted[n[:-4]])
                        write(job/'receipt.json', dict(**identity, arrays={n: sha(job/n) for n in names},
                            initial_sha256=fitted['initial_sha256'], initial_loss=fitted['initial_loss'], final_loss=fitted['final_loss'],
                            train_class_weights=fitted['train_class_weights'], optimizer_steps=fitted['steps'],
                            dimension=768, parameters=1538, baseline_source=str(old), mean_fitted_on_training_only=True,
                            training_centered_rms=float(np.sqrt(np.mean((x[tr]-x[tr].mean(0, dtype=np.float64))**2))),
                            encoder_updates=0, annotation_writes=0))
                    r = read(job/'receipt.json')
                    if any(r[k] != v for k, v in identity.items()) or any(sha(job/n) != h for n, h in r['arrays'].items()) or not np.array_equal(mean, np.load(job/'mean.npy', allow_pickle=False)):
                        raise ValueError('Cached transform/job differs')
                    w = np.load(job/'weight.npy', allow_pickle=False); b = np.load(job/'bias.npy', allow_pickle=False)
                    logits = forward(hx, w, b); pred = logits.argmax(1).astype(np.int64)
                    if not np.array_equal(logits, np.load(job/'logits.npy', allow_pickle=False)) or not np.array_equal(pred, np.load(job/'predictions.npy', allow_pickle=False)):
                        raise ValueError('Exact conditioned prediction replay differs')
                    training = group_stats(data['units'], data['y'], tr, forward(tx, w, b)); training_scores.append(training)
                    groups.append(dict(group=group, cohort=data['units'][held[0]]['cohort'], scores=score(data, held, pred), diagnostic=diagnostics(data['y'][held], logits),
                        training=training, training_is_resubstitution_not_validation=True))
                    rows += held; predictions += pred.tolist()
                if sorted(rows) != list(range(len(data['units']))): raise ValueError('Unique complete held scope required')
                scopes = scope_scores(data, rows, predictions, groups)
                training_mean = float(np.mean([s['macro_balanced_accuracy'] for s in training_scores]))
                summaries.append(dict(seed=seed, feature=feature, mode=mode, groups=groups, scopes=scopes,
                    train_fold_mean_source_macro=training_mean,
                    train_fold_mean_constant_groups=float(np.mean([s['constant_both_class_groups'] for s in training_scores]))))
                s = scopes['all566']; n = scopes['new350']
                print(dict(seed=seed, feature=feature, mode=mode, training_macro=training_mean, held_macro=s['group_macro_balanced_accuracy'],
                    constant=s['constant_both_class_groups'], new_recall=n['windows']['positive_recall'], new_specificity=n['windows']['specificity']), flush=True)
    jobs = list((out/'jobs').rglob('receipt.json')); total = sum(read(p)['optimizer_steps'] for p in jobs)
    if len(jobs) != 192 or total != 14400: raise ValueError('Work accounting differs')
    verify(plan['protected'])
    write(out/'comparison.json', dict(protocol=PROTOCOL, summaries=summaries, new_heads=144, reused_heads=48,
        scored_jobs=192, optimizer_steps_total=total, encoder_updates=0, annotation_writes=0,
        independent_test=False, production_model_modified=False))
    print(dict(complete=True, optimizer_steps_this_run=updates, optimizer_steps_total=total), flush=True)


def report(out):
    result = read(out/'comparison.json')
    lines = ['# 학습 전용 특징 좌표·스케일 비교 v63', '',
        '같은 개발 자료의 원본 전체 제외 비교다. 접촉 위치 추출, 새 인코더 학습 또는 독립 검증을 실행한 것이 아니다.', '',
        '## 방법', '',
        '- v62에서 확인한 낮은 학습 자료 내 상태 구분을 바탕으로 분류 학습 조건의 민감도를 점검한다.',
        '- 같은 고정 VideoMAE 및 DINO 공간 평균 특징에 원본 입력, sqrt(768) 배율, 학습 평균 제거, 둘의 결합을 적용한다. 이후 L2 재정규화는 하지 않는다.',
        '- 평균은 알려진 학습 행에서만 float64로 구하고 float32로 저장한다. 평가 원본의 정답·평균·분산을 쓰지 않으며, 원본별 중심화나 전체 시험 클립을 미리 보는 방식이 아니다.',
        '- 변환은 가역적인 고정 affine 좌표 변경이다. 가린 관절 복원, 손/발 위치 검출 또는 새 의미 정보 생성이 아니다.',
        '- 같은 시드의 초기 선형 가중치, 클래스 가중 CE, Adam LR .01/weight decay .01/100회 업데이트를 유지한다. 좌표가 바뀌면 초기 함수, gradient 및 유효 정규화 조건도 달라져 순수한 배율 한 요인의 인과 효과로 해석하지 않는다.',
        '- [PyTorch 2.1 Adam 문서](https://docs.pytorch.org/docs/2.1/generated/torch.optim.Adam.html)의 L2 penalty 구현을 현지 코드에서도 확인했다. 해당 문서는 우리 스케일 설정이나 BJJ 성능을 보장하지 않는다.',
        '- 새 분류기 144개/14400회 업데이트, 기존 48개 재사용, 채점 192작업이다. 새 encoder 추론·encoder 학습·답지 수정은 0회다.',
        '- 계수·모드·분할은 실행 전에 고정했다. 임계값 조정, 성능이 낮은 원본 제외, 테스트 점수에 따른 모델 선택 또는 운영 교체는 없다.', '',
        '## 시드 3개 평균', '',
        '| 범위 | 특징 | 조건 | 균형 정확도 | 원본 평균 | 파지 재현율 | 비파지 특이도 | 원본 평균 AUC | 단일 출력 원본 |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for scope in ('old216', 'new350', 'all566'):
        for feature in FEATURES:
            for mode in MODES:
                ss = [s['scopes'][scope] for s in result['summaries'] if s['feature'] == feature and s['mode'] == mode]
                values = [np.mean([s['windows']['balanced_accuracy'] for s in ss]), np.mean([s['group_macro_balanced_accuracy'] for s in ss]),
                    np.mean([s['windows']['positive_recall'] for s in ss]), np.mean([s['windows']['specificity'] for s in ss]), np.mean([s['group_macro_auc'] for s in ss])]
                constant = np.mean([s['constant_both_class_groups'] for s in ss]); count = ss[0]['both_class_groups']
                lines.append(f'| {scope} | {feature} | {mode} | '+' | '.join(f'{100*v:.2f}%' for v in values)+f' | {constant:.2f}/{count} |')
    lines += ['', '원본별 평균과 AUC 분모는 양·음성 있는 전체 7개/신규 4개/기존 3개다. 음성 전용 1개는 특이도 평가에 포함한다. 운영상 그룹의 독립 촬영 세션은 미확정이다.', '',
        '## 학습 자료 재채점', '', '| 특징 | 조건 | 학습 fold 내 원본 평균 | 학습 fold 내 단일 출력 원본 평균 |', '| --- | --- | ---: | ---: |']
    for feature in FEATURES:
        for mode in MODES:
            ss = [s for s in result['summaries'] if s['feature'] == feature and s['mode'] == mode]
            lines.append(f"| {feature} | {mode} | {100*np.mean([s['train_fold_mean_source_macro'] for s in ss]):.2f}% | {np.mean([s['train_fold_mean_constant_groups'] for s in ss]):.3f} |")
    lines += ['', '학습 점수는 학습에 사용한 행과 답지를 다시 채점한 resubstitution으로, 검증 성능이 아니다. 같은 원본과 겹치는 창은 여러 fold에 반복 등장한다.', '',
        '## 한계', '',
        'VideoMAE 공개 표현의 응용이며 [원 논문](https://arxiv.org/abs/2203.12602)의 BJJ 연구 재현이 아니다. 같은 단일 검토자 AI 보조 답지의 반복 비교이고 신규 기술 의미·권리·세션 중복은 미확정이다.',
        '검토자 수의 인과 영향, 실제 관절 소유자, 회전 토크, 부상 확률, 실시간 예방 또는 탭-해제 지연을 검증하지 않는다. 구간 탐지 세부 지표는 comparison.json에 함께 저장했다.', '']
    text = '\n'.join(lines); p = out/'report.md'
    if p.exists() and p.read_text(encoding='utf-8') != text: raise ValueError('Frozen report differs')
    if not p.exists(): p.write_text(text, encoding='utf-8')
    write(out/'result_receipt.json', dict(outputs={n: sha(out/n) for n in ('plan.json', 'comparison.json', 'report.md')},
        new_heads=144, optimizer_steps_total=14400, encoder_updates=0, annotation_writes=0, production_model_modified=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output', type=Path, required=True); p.add_argument('--action', choices=('prepare', 'run', 'report'), required=True)
    a = p.parse_args(); report(a.output) if a.action == 'report' else {'prepare': prepare, 'run': run}[a.action](a.root, a.output)
