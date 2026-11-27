"""Fixed DINOv2 representation controls on the same complete held-source scope."""
import argparse
import hashlib
from pathlib import Path
import numpy as np

from heel_balanced_repeat_v37 import class_weights
from heel_contrast_ablation_v43 import score
from heel_data_ablation_v40 import verify
from heel_dino_features_v60 import METHOD
from heel_hook_rgb_probe_v1 import save_array
from heel_nested_svm_v58 import load as base_load
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_source_balance_v53 import diagnostics
from heel_source_ablation_v52 import forward
from heel_spatial_attention_v55 import spatial_forward
from heel_videomae_compare_v54 import fit

CONDITIONS = ('resnet_baseline', 'video_baseline', 'dino_224_window', 'dino_center', 'dino_window', 'dino_patch_mean', 'dino_spatial')
PROTOCOL = dict(schema='heel-dino-comparison-v60', conditions=list(CONDITIONS), seeds=[2701, 2702, 2703],
    steps=100, lr=.01, weight_decay=.01, class_weights='individual known training rows N/(2*n_c)',
    source_split='same v52 complete operational group exclusions and added-candidate rows',
    new_dimensions=768, new_linear_parameters=1538, spatial_parameters=2306, spatial_tiles=12,
    spatial_rule='CLS + 0.5 * sum((softmax(tile @ zero-initialized query)-1/12)*tile); paired initial linear head',
    spatial_training='query and linear head jointly trained from scratch for 100 steps, not extra warm-start updates',
    static_temporal_pool='unit frame features averaged then unit-normalized; no temporal order sensitivity',
    resolution_control='DINO 224/448 same encoder and window; central frame and patch mean tested at 448',
    primary='all-source macro balanced accuracy plus new350 recall and specificity; no automatic promotion',
    expected_new_heads=120, expected_reused_heads=48, expected_scored_jobs=168, expected_optimizer_steps=12000,
    encoder_updates=0, annotation_writes=0, threshold_tuning=False, model_selection=False,
    production_model_modified=False, independent_test=False, clinical_results=None,
    new_domain_is_provisional=True, offline_future_context=True, joint_owner_validated=False,
    references=['https://arxiv.org/abs/2304.07193', 'https://huggingface.co/facebook/dinov2-base',
        'https://proceedings.mlr.press/v80/ilse18a.html'],
    official_reproduction=False)


def replay_spatial(x, tiles, weight, bias, query):
    import torch
    torch.set_num_threads(1)
    with torch.no_grad():
        logits, attention = spatial_forward(*[torch.from_numpy(np.asarray(a, np.float32)) for a in (x, tiles, weight, bias, query)])
    return logits.numpy().copy(), attention.numpy().copy()


def fit_spatial(x, tiles, y, held, held_tiles, seed):
    import torch
    x, tiles, held, held_tiles = (np.asarray(a, np.float32) for a in (x, tiles, held, held_tiles))
    if x.shape != (len(y), 768) or tiles.shape != (len(y), 12, 768) or held.ndim != 2 or held.shape[1] != 768 or held_tiles.shape != (len(held), 12, 768) or any(not np.isfinite(a).all() for a in (x, tiles, held, held_tiles)):
        raise ValueError('Finite matched 12-tile/global features required')
    weights = class_weights(y); torch.set_num_threads(1); torch.manual_seed(seed); torch.use_deterministic_algorithms(True)
    linear = torch.nn.Linear(768, 2); query = torch.nn.Parameter(torch.zeros(768))
    initial = hashlib.sha256(linear.weight.detach().numpy().tobytes()+linear.bias.detach().numpy().tobytes()).hexdigest()
    xx = torch.from_numpy(x); tt = torch.from_numpy(tiles); yy = torch.from_numpy(y.astype(np.int64)); cw = torch.from_numpy(weights)
    def loss():
        logits, _ = spatial_forward(xx, tt, linear.weight, linear.bias, query)
        return torch.nn.functional.cross_entropy(logits, yy, weight=cw)
    with torch.no_grad(): first = float(loss())
    opt = torch.optim.Adam([*linear.parameters(), query], lr=.01, weight_decay=.01)
    for _ in range(100):
        opt.zero_grad(); value = loss()
        if not torch.isfinite(value): raise ValueError('Nonfinite training loss')
        value.backward(); opt.step()
    with torch.no_grad(): last = float(loss())
    w = linear.weight.detach().numpy().copy(); b = linear.bias.detach().numpy().copy(); q = query.detach().numpy().copy()
    logits, attention = replay_spatial(held, held_tiles, w, b, q)
    return dict(weight=w, bias=b, query=q, logits=logits, predictions=logits.argmax(1).astype(np.int64),
        attention=attention, initial_sha256=initial, initial_loss=first, final_loss=last,
        train_class_weights=weights.tolist(), steps=100)


def load(root, features):
    data = base_load(root); plan = read(features/'method_plan.json'); receipt = read(features/'feature_receipt.json')
    if plan['method'] != METHOD or read(features/'comparison_protocol.json') != PROTOCOL or receipt['inference_plan_sha256'] != sha(features/'inference_plan.json') or receipt['repeat_max_abs_error'] is None or receipt['repeat_max_abs_error'] > 1e-5:
        raise ValueError('Frozen feature method/repeat verification differs')
    if len(plan['windows']) != len(data['units']): raise ValueError('Complete native window scope required')
    for i, (w, u) in enumerate(zip(plan['windows'], data['units'])):
        if w['index'] != i or w['key'] != u['reference_set']+'_'+u['key'] or w['source_group'] != u['source_group']:
            raise ValueError('Native window mapping differs')
    data['features'] = dict(resnet_baseline=data['original_features']['v52_frame_mean'], video_baseline=data['original_features']['videomae_ordered'])
    for n, h in receipt['arrays'].items():
        if sha(features/n) != h: raise ValueError('DINO array changed')
        a = np.load(features/n, allow_pickle=False); expected = (566, 12, 768) if n == 'tiles.npy' else (566, 768)
        if a.shape != expected or not np.isfinite(a).all() or not np.allclose(np.linalg.norm(a, axis=-1), 1., atol=1e-5):
            raise ValueError('Normalized DINO feature shapes differ')
        if n == 'tiles.npy': data['tiles'] = a
        else: data['features'][n[:-4]] = a
    data['features']['dino_spatial'] = data['features']['dino_window']
    for p in features.rglob('*'):
        if p.is_file(): data['protected'][str(p.resolve())] = sha(p)
    data['protected'].update(plan['protected']); verify(data['protected']); return data


def prepare(root, features, out):
    data = load(root, features); out.mkdir(parents=True, exist_ok=True)
    code = {Path(p).name: h for p, h in data['protected'].items() if Path(p).parent == Path(__file__).parent}
    for n in ('heel_dino_features_v60.py', 'heel_dino_compare_v60.py', 'heel_spatial_attention_v55.py', 'heel_videomae_compare_v54.py', 'heel_contrast_ablation_v43.py'):
        code[n] = sha(Path(__file__).with_name(n))
    write(out/'protocol.json', PROTOCOL)
    write(out/'data_plan.json', dict(protocol=PROTOCOL, units=data['units'], targets=data['y'].tolist(),
        folds=data['folds'], recheck_revision=data['recheck_revision'], code_sha256=code,
        protected={p: h for p, h in data['protected'].items() if Path(p).parent != Path(__file__).parent}))
    print(dict(prepared=True, new_heads=120, optimizer_steps_expected=12000, scored_jobs=168), flush=True)


def run(root, features, out):
    data = load(root, features); plan = read(out/'data_plan.json')
    if plan['protocol'] != PROTOCOL or read(out/'protocol.json') != PROTOCOL or plan['units'] != data['units'] or plan['targets'] != data['y'].tolist() or plan['folds'] != data['folds'] or plan['recheck_revision'] != data['recheck_revision']:
        raise ValueError('Sealed sample/protocol changed')
    verify(plan['protected'])
    for n, h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n)) != h: raise ValueError('Sealed code changed')
    summaries = []; updates = 0
    for seed in PROTOCOL['seeds']:
        for condition in CONDITIONS:
            x = data['features'][condition]; groups = []; all_rows = []; all_p = []
            for ordinal, fold in enumerate(data['folds']):
                tr = fold['training']['add_submitted_candidates']; held = fold['held']; group = fold['group']
                job = out/'jobs'/str(seed)/condition/str(ordinal); job.mkdir(parents=True, exist_ok=True)
                if not (job/'receipt.json').exists():
                    source = None
                    if condition in CONDITIONS[:2]:
                        feature = 'v52_frame_mean' if condition == CONDITIONS[0] else 'videomae_ordered'
                        old = data['baseline']/'jobs'/str(seed)/feature/str(ordinal); r = read(old/'receipt.json')
                        if r['train_indices'] != tr or r['held_indices'] != held or r['group'] != group: raise ValueError('Reused baseline rows differ')
                        for n, h in r['arrays'].items():
                            if sha(old/n) != h: raise ValueError('Reused baseline changed')
                        fitted = {n: np.load(old/(n+'.npy'), allow_pickle=False) for n in ('weight', 'bias', 'logits', 'predictions')}
                        fitted.update({k: r[k] for k in ('initial_sha256', 'initial_loss', 'final_loss', 'train_class_weights')}); fitted['steps'] = 0
                        source = str(old)
                    elif condition == 'dino_spatial':
                        fitted = fit_spatial(x[tr], data['tiles'][tr], data['y'][tr], x[held], data['tiles'][held], seed); updates += 100
                    else:
                        fitted = fit(x[tr], data['y'][tr], x[held], seed); updates += 100
                    if condition not in CONDITIONS[:3]:
                        paired = read(out/'jobs'/str(seed)/'dino_224_window'/str(ordinal)/'receipt.json')
                        if fitted['initial_sha256'] != paired['initial_sha256']: raise ValueError('Paired 768D initialization differs')
                    names = ('weight.npy', 'bias.npy', 'logits.npy', 'predictions.npy')+ (('query.npy', 'attention.npy') if condition == 'dino_spatial' else ())
                    for n in names: save_array(job/n, fitted[n[:-4]])
                    write(job/'receipt.json', dict(plan_sha256=sha(out/'data_plan.json'), seed=seed, condition=condition, group=group,
                        train_indices=tr, held_indices=held, arrays={n: sha(job/n) for n in names},
                        initial_sha256=fitted['initial_sha256'], initial_loss=fitted['initial_loss'], final_loss=fitted['final_loss'],
                        train_class_weights=fitted['train_class_weights'], optimizer_steps=fitted['steps'],
                        dimension=x.shape[1], parameters=2306 if condition == 'dino_spatial' else 2*x.shape[1]+2,
                        reuse_source=source, encoder_updates=0, annotation_writes=0, independent_test=False))
                r = read(job/'receipt.json'); expected = dict(plan_sha256=sha(out/'data_plan.json'), seed=seed, condition=condition, group=group, train_indices=tr, held_indices=held)
                if any(r[k] != v for k, v in expected.items()) or any(sha(job/n) != h for n, h in r['arrays'].items()): raise ValueError('Cached job identity differs')
                w = np.load(job/'weight.npy', allow_pickle=False); b = np.load(job/'bias.npy', allow_pickle=False)
                if condition == 'dino_spatial':
                    logits, attention = replay_spatial(x[held], data['tiles'][held], w, b, np.load(job/'query.npy', allow_pickle=False))
                    if not np.array_equal(attention, np.load(job/'attention.npy', allow_pickle=False)): raise ValueError('Exact attention replay differs')
                else: logits = forward(x[held], w, b)
                if not np.array_equal(logits, np.load(job/'logits.npy', allow_pickle=False)) or not np.array_equal(logits.argmax(1), np.load(job/'predictions.npy', allow_pickle=False)):
                    raise ValueError('Exact prediction replay differs')
                pred = logits.argmax(1).astype(np.int64); all_rows += held; all_p += pred.tolist()
                groups.append(dict(group=group, cohort=data['units'][held[0]]['cohort'], scores=score(data, held, pred), diagnostic=diagnostics(data['y'][held], logits)))
            if sorted(all_rows) != list(range(566)): raise ValueError('Complete unique held rows required')
            scopes = {}
            for scope in ('old216', 'new350', 'all566'):
                positions = [j for j, i in enumerate(all_rows) if scope == 'all566' or data['units'][i]['cohort'] == scope]
                selected = [g for g in groups if scope == 'all566' or g['cohort'] == scope]
                s = score(data, [all_rows[j] for j in positions], np.asarray(all_p, np.int64)[positions])
                values = [g['scores']['windows']['balanced_accuracy'] for g in selected if g['scores']['windows']['balanced_accuracy'] is not None]
                s.update(group_macro_balanced_accuracy=float(np.mean(values)), both_class_groups=len(values), total_groups=len(selected),
                    positive_blind_groups=sum(g['diagnostic']['positive_blind'] for g in selected))
                scopes[scope] = s
            summaries.append(dict(seed=seed, condition=condition, groups=groups, scopes=scopes))
            s = scopes['all566']; n = scopes['new350']
            print(dict(seed=seed, condition=condition, macro=s['group_macro_balanced_accuracy'], balanced=s['windows']['balanced_accuracy'],
                recall=s['windows']['positive_recall'], new_recall=n['windows']['positive_recall'], new_specificity=n['windows']['specificity']), flush=True)
    jobs = list((out/'jobs').rglob('receipt.json')); total = sum(read(p)['optimizer_steps'] for p in jobs)
    if len(jobs) != 168 or total != 12000: raise ValueError('Head/update accounting differs')
    verify(plan['protected'])
    write(out/'comparison.json', dict(protocol=PROTOCOL, summaries=summaries, new_heads=120, reused_heads=48,
        scored_jobs=168, optimizer_steps_total=total, encoder_updates=0, annotation_writes=0, independent_test=False, production_model_modified=False))
    print(dict(complete=True, optimizer_steps_this_run=updates, optimizer_steps_total=total), flush=True)


def report(out):
    result = read(out/'comparison.json'); rows = result['summaries']
    names = dict(resnet_baseline='기존 ResNet', video_baseline='기존 VideoMAE', dino_224_window='DINO 224 CLS 평균',
        dino_center='DINO 448 중심 CLS', dino_window='DINO 448 CLS 평균', dino_patch_mean='DINO 448 공간 평균', dino_spatial='DINO 448 공간 가중치')
    lines = ['# 고정 DINOv2 입력 표현 대조 v60', '', '같은 개발 자료의 원본 전체 제외 비교다. 독립 전문가 평가나 부상 예방 검증이 아니다.', '',
        '## 방법', '',
        '- facebook/dinov2-base의 공개 Apache-2.0 가중치를 고정 리비전·게시 LFS 해시로 검증했다. 모델 라이선스는 영상 권리를 보장하지 않는다.',
        '- 인코더는 완전 strict 로드했다. 기존 checkpoint의 96개 attention projection 이름만 현재 구현에 맞게 바꾸고 값은 그대로 유지했다. 무작위 누락 가중치를 허용하지 않는다.',
        '- 같은 네이티브 640x360 RGB를 전체 화면 letterbox224/448로 입력한다. 실제 장면 높이 126/252px다. 포즈 crop, 가림 복원 또는 새 원본 픽셀 생성은 아니다.',
        '- 448의 32x32 문맥 패치에서 새 패딩을 제외한 18x32 장면 패치를 3x4 타일로 평균했다. 각 영역은 6x8 패치이며 위치를 정답으로 선택하지 않는다. encoder 자체 attention에는 패딩도 포함된다.',
        '- 중복 네이티브 프레임은 같은 경로·해시일 때 한 번만 추론한다. 겹치는 창은 같은 프레임 특징을 재사용한다. 창 수 566과 프레임 수는 독립 연구 표본 수가 아니다.',
        '- 224 CLS 시간 평균, 448 중심 CLS, 448 CLS 시간 평균, 448 공간 평균, 448 CLS+공간 잔차 attention을 비교한다. 정적 DINO 평균은 프레임 순서에 민감하지 않다.',
        '- 선형 새 조건은 768D/1538파라미터, 공간 조건은 2306파라미터다. 동일 시드의 초기 선형 가중치와 100회 학습을 짝지었다. 공간 조건은 추가 100회가 아니라 처음부터 query와 분류기를 함께 학습한다.',
        '- query=0에서는 공간 잔차가 정확히 0이다. attention은 실제 뒤꿈치 접촉 위치, 관절 소유자 또는 설명의 정확성을 검증하지 않는다.',
        '- 같은 566개 중심과 원본 제외 학습 행, 시드 3개다. 새 분류기 120개, optimizer 업데이트 12000회, 기존 분류기 48개 재사용, 채점 168작업이다.',
        '- 임계값 조정·후보 선택·운영 모델 교체·사용자 답지 수정은 하지 않는다. 모든 창은 기존 오프라인 미래 문맥 규칙을 유지한다.', '',
        '## 시드 3개 평균', '', '| 범위 | 조건 | 균형 정확도 | 원본별 평균 균형 정확도 | 파지 재현율 | 비파지 특이도 |', '| --- | --- | ---: | ---: | ---: | ---: |']
    for scope in ('old216', 'new350', 'all566'):
        for condition in CONDITIONS:
            s = [r['scopes'][scope] for r in rows if r['condition'] == condition]
            values = [np.mean([v['windows']['balanced_accuracy'] for v in s]), np.mean([v['group_macro_balanced_accuracy'] for v in s]),
                np.mean([v['windows']['positive_recall'] for v in s]), np.mean([v['windows']['specificity'] for v in s])]
            lines.append(f'| {scope} | {names[condition]} | '+' | '.join(f'{100*v:.2f}%' for v in values)+' |')
    lines += ['', '원본 평균은 양·음성 있는 7개 운영상 그룹만 사용한다. 음성 전용 1개는 평균에서 제외하되 특이도는 평가한다. 8개의 독립 촬영 세션이 확인된 것은 아니다.', '',
        '## 논문 연결과 한계', '',
        '[DINOv2 논문](https://arxiv.org/abs/2304.07193)의 공개 시각 표현을 사용한 탐색적 개발 실험이다. 원 논문의 다른 데이터셋 성능을 BJJ 인식률로 가져오지 않는다. 우리 자료로 자기지도 사전학습을 실행한 것은 아니다.',
        '[Attention MIL](https://proceedings.mlr.press/v80/ilse18a.html)의 공간 가중 집계 아이디어를 단순 잔차 dot-query로 응용했다. 원 구조·데이터·실험 재현은 아니다.',
        'DINO 224/448 비교는 같은 encoder의 입력 해상도 효과를, 중심/시간 평균은 시간 집계 효과를 점검한다. VideoMAE와의 차이를 encoder 하나 또는 시간 순서 하나의 인과 효과로 해석하지 않는다.',
        '원본의 기존 검은 여백·자막·로고는 유지했다. 공간 가중치가 손·뒤꿈치보다 배경에 주목할 수 있으며 해당 위치 정답은 없다. 선수별 관절 소유자나 가린 관절을 복원한 결과가 아니다.',
        '단일 검토자의 AI 보조 개발 답지, 신규 기술 의미·도메인·권리·세션 중복 미확정, 같은 자료의 반복 사용이다. 독립 일반화·통계적 우월성·부상 확률·회전 토크·실시간 예방·탭-해제 지연은 검증하지 않는다.', '']
    text = '\n'.join(lines); p = out/'report.md'
    if p.exists() and p.read_text(encoding='utf-8') != text: raise ValueError('Frozen report changed')
    if not p.exists(): p.write_text(text, encoding='utf-8')
    write(out/'result_receipt.json', dict(outputs={n: sha(out/n) for n in ('protocol.json', 'data_plan.json', 'comparison.json', 'report.md')},
        new_heads=120, optimizer_steps_total=12000, encoder_updates=0, annotation_writes=0, production_model_modified=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--features', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--action', choices=('prepare', 'run', 'report'), required=True); a = p.parse_args()
    report(a.output) if a.action == 'report' else {'prepare': prepare, 'run': run}[a.action](a.root, a.features, a.output)
