"""Matched global/temporal-contact candidate inputs, complete source exclusions."""
import argparse
from pathlib import Path
import numpy as np
from heel_feature_scale_v63 import load as base_load
from heel_contact_infer_v64 import representations
from heel_contact_views_v64 import METHOD, check_plan
from heel_binary_core_v36 import metrics
from heel_contrast_ablation_v43 import score
from heel_data_ablation_v40 import verify
from heel_dino_rank_v61 import scope_scores
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_source_ablation_v52 import forward
from heel_source_balance_v53 import diagnostics
from heel_videomae_compare_v54 import fit

CONDITIONS = ('global_baseline', 'contact_roi', 'global_plus_contact')
PROTOCOL = dict(schema='heel-contact-video-comparison-v64', conditions=list(CONDITIONS), seeds=[2701, 2702, 2703],
    method=METHOD, steps=100, lr=.01, weight_decay=.01, dimensions=768, parameters=1538,
    representation='same fixed ordered VideoMAE; ROI-only or L2(global+ROI); exact global feature for unavailable ROI',
    feature_fallback_not_prediction_fallback=True, split='same complete eight operational source exclusions and added-candidate rows',
    expected_new_heads=48, expected_reused_heads=24, expected_jobs=72, expected_updates=4800,
    primary='source macro balanced accuracy, new350 recall/specificity; availability strata are diagnostics, never exclude failures',
    threshold_tuning=False, model_selection=False, independent_test=False, new_domain_is_provisional=True,
    encoder_updates=0, annotation_writes=0, production_model_modified=False, offline_future_context=True,
    contact_accuracy=None, physical_owner_accuracy=None, clinical_results=None,
    references=['https://arxiv.org/abs/2312.07526', 'https://arxiv.org/abs/2203.12602'])


def load(root, features):
    data = base_load(root); previous = root/'data/derived/two_athlete/heel_feature_scale_v63'
    for p, h in read(previous/'deployment_receipt.json')['copied'].items():
        if sha(root/p) != h: raise ValueError('Frozen v63 deployment changed')
        data['protected'][str(root/p)] = h
    data['protected'][str(previous/'deployment_receipt.json')] = sha(previous/'deployment_receipt.json')
    plan = check_plan(features); r = read(features/'feature_receipt.json')
    if read(features/'comparison_protocol.json') != PROTOCOL or r['inference_plan_sha256'] != sha(features/'inference_plan.json') or r['crop_sha256'] != sha(features/'crop.npy') or r['mask_sha256'] != sha(features/'mask.npy') or r['regions_sha256'] != sha(features/'regions.json') or r['repeat_max_abs_error'] > 1e-5:
        raise ValueError('Frozen feature receipt differs')
    for i, (task, u) in enumerate(zip(plan['tasks'], data['units'])):
        if task['index'] != i or task['key'] != u['reference_set']+'_'+u['key'] or task['source_group'] != u['source_group']: raise ValueError('Exact feature row mapping required')
    if len(plan['tasks']) != len(data['units']): raise ValueError('Complete scope required')
    data['mask'] = np.load(features/'mask.npy', allow_pickle=False)
    data['features'] = representations(data['features']['video_baseline'], np.load(features/'crop.npy', allow_pickle=False), data['mask'])
    for p in features.rglob('*'):
        if p.is_file(): data['protected'][str(p.resolve())] = sha(p)
    data['protected'].update(plan['protected']); verify(data['protected']); return data


def prepare(root, features, out):
    data = load(root, features); out.mkdir(parents=True, exist_ok=True)
    code = {Path(p).name: h for p, h in data['protected'].items() if Path(p).parent == Path(__file__).parent}
    for n in ('heel_contact_compare_v64.py', 'heel_contact_views_v64.py', 'heel_contact_infer_v64.py',
              'heel_videomae_compare_v54.py', 'heel_dino_rank_v61.py', 'heel_contrast_ablation_v43.py'):
        code[n] = sha(Path(__file__).with_name(n))
    write(out/'plan.json', dict(protocol=PROTOCOL, units=data['units'], targets=data['y'].tolist(), folds=data['folds'],
        code_sha256=code, protected={p: h for p, h in data['protected'].items() if Path(p).parent != Path(__file__).parent}))
    print(dict(prepared=True, new_heads=48, expected_updates=4800), flush=True)


def run(root, features, out):
    data = load(root, features); plan = read(out/'plan.json')
    if plan['protocol'] != PROTOCOL or plan['units'] != data['units'] or plan['targets'] != data['y'].tolist() or plan['folds'] != data['folds']: raise ValueError('Sealed comparison differs')
    verify(plan['protected'])
    for n, h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n)) != h: raise ValueError('Sealed code differs')
    summaries = []; updates = 0
    for seed in PROTOCOL['seeds']:
        for condition in CONDITIONS:
            x = data['features'][condition]; groups = []; rows = []; predictions = []
            for ordinal, fold in enumerate(data['folds']):
                tr = fold['training']['add_submitted_candidates']; held = fold['held']; group = fold['group']
                job = out/'jobs'/str(seed)/condition/str(ordinal); job.mkdir(parents=True, exist_ok=True)
                identity = dict(plan_sha256=sha(out/'plan.json'), seed=seed, condition=condition, group=group, train_indices=tr, held_indices=held)
                if not (job/'receipt.json').exists():
                    old = data['rank_baseline']/'jobs'/str(seed)/'video_baseline'/str(ordinal); r = read(old/'receipt.json')
                    if any(r[k] != identity[k] for k in ('seed', 'group', 'train_indices', 'held_indices')): raise ValueError('Paired baseline rows differ')
                    if condition == 'global_baseline':
                        if any(sha(old/n) != h for n, h in r['arrays'].items()): raise ValueError('Baseline arrays differ')
                        fitted = {n: np.load(old/(n+'.npy'), allow_pickle=False) for n in ('weight', 'bias', 'logits', 'predictions')}
                        fitted.update({k: r[k] for k in ('initial_sha256', 'initial_loss', 'final_loss', 'train_class_weights')}); fitted['steps'] = 0
                    else: fitted = fit(x[tr], data['y'][tr], x[held], seed); updates += 100
                    if fitted['initial_sha256'] != r['initial_sha256'] or fitted['train_class_weights'] != r['train_class_weights']: raise ValueError('Initialization or class weights differ')
                    names = ('weight.npy', 'bias.npy', 'logits.npy', 'predictions.npy')
                    for n in names: save_array(job/n, fitted[n[:-4]])
                    write(job/'receipt.json', dict(**identity, arrays={n: sha(job/n) for n in names}, initial_sha256=fitted['initial_sha256'],
                        initial_loss=fitted['initial_loss'], final_loss=fitted['final_loss'], train_class_weights=fitted['train_class_weights'],
                        optimizer_steps=fitted['steps'], encoder_updates=0, annotation_writes=0))
                r = read(job/'receipt.json')
                if any(r[k] != v for k, v in identity.items()) or any(sha(job/n) != h for n, h in r['arrays'].items()): raise ValueError('Cached job differs')
                ll = forward(x[held], np.load(job/'weight.npy', allow_pickle=False), np.load(job/'bias.npy', allow_pickle=False)); pred = ll.argmax(1).astype(np.int64)
                if not np.array_equal(ll, np.load(job/'logits.npy', allow_pickle=False)) or not np.array_equal(pred, np.load(job/'predictions.npy', allow_pickle=False)): raise ValueError('Exact head replay differs')
                groups.append(dict(group=group, cohort=data['units'][held[0]]['cohort'], scores=score(data, held, pred),
                    diagnostic=diagnostics(data['y'][held], ll), available_windows=int(data['mask'][held].sum()), windows=len(held)))
                rows += held; predictions += pred.tolist()
            if sorted(rows) != list(range(566)): raise ValueError('Complete unique held scope required')
            scopes = scope_scores(data, rows, predictions, groups)
            strata = {}
            for available, name in ((True, 'available_roi'), (False, 'fallback')):
                positions = [j for j, i in enumerate(rows) if bool(data['mask'][i]) == available]
                strata[name] = metrics(data['y'][[rows[j] for j in positions]], np.asarray(predictions)[positions])
            summaries.append(dict(seed=seed, condition=condition, groups=groups, scopes=scopes, diagnostic_strata=strata))
            s = scopes['all566']; n = scopes['new350']
            print(dict(seed=seed, condition=condition, macro=s['group_macro_balanced_accuracy'], balanced=s['windows']['balanced_accuracy'],
                new_recall=n['windows']['positive_recall'], new_specificity=n['windows']['specificity']), flush=True)
    jobs = list((out/'jobs').rglob('receipt.json')); total = sum(read(p)['optimizer_steps'] for p in jobs)
    if len(jobs) != 72 or total != 4800: raise ValueError('Update accounting differs')
    verify(plan['protected'])
    write(out/'comparison.json', dict(protocol=PROTOCOL, summaries=summaries, available_windows=int(data['mask'].sum()), full_scene_fallbacks=int((~data['mask']).sum()),
        new_heads=48, reused_heads=24, optimizer_steps_total=4800, encoder_updates=0, annotation_writes=0, independent_test=False))
    print(dict(complete=True, optimizer_steps_this_run=updates, optimizer_steps_total=total), flush=True)


def report(out):
    a = read(out/'comparison.json'); lines = ['# 시간적 접촉 후보 영상 입력 비교 v64', '',
        '실제 뒤꿈치 접촉/관절 소유자의 정답 없이 만든 기하 후보의 탐색적 개발 비교다. 접촉 정확도 또는 부상 예방 성과가 아니다.', '',
        f"전체 566창 가운데 접촉 후보 영역 사용 {a['available_windows']}, 전체 장면 특징 유지 {a['full_scene_fallbacks']}다. 가용성은 인식 정확도가 아니다.", '',
        '## 방법', '',
        '- [RTMO](https://arxiv.org/abs/2312.07526)의 보존된 공식 모델로 0/8/15 프레임의 두 검출 후보를 확인한다. 포즈의 선수 소유자나 실제 손/뒤꿈치 접촉은 미검증이다.',
        '- 확신도 .5 이상인 팔꿈치/손목과 다른 검출 후보의 무릎/발목, 손목-발목 거리 <=80px, 최소 2 anchor에서 후보 중심의 쌍별 거리 <=64px일 때만 영역을 사용한다.',
        '- 지지된 사지 점의 영역에 여유 24px를 넣은 160~320px 정사각형을 16프레임에 고정한다. 몸통 문맥을 넓게 포함하던 v44 및 고정 위치 3 crop v57과 다르다.',
        '- 사람 ID 추적이나 관절 가림 복원은 아니다. 시간적 공간 근접 반복이 실제 같은 접촉이라는 보장은 없다. 발목 좌표는 뒤꿈치 좌표가 아니다.',
        '- 같은 고정 [VideoMAE](https://arxiv.org/abs/2203.12602)의 순서를 보존한 16프레임 입력을 사용한다. crop 및 전체+crop 고정 동일 가중 합/L2를 비교한다.',
        '- 후보가 없으면 기존 전체 특징을 정확히 재사용한다. 새 분류기 가중치는 다르므로 후보가 없는 창의 최종 예측까지 기존 모델과 같다는 뜻은 아니다.',
        '- 답지/학습 행/원본 전체 제외/초기 시드/100회 업데이트/1538파라미터를 유지한다. 새 분류기 48개/4800회, 기존 24개 재사용이다.',
        '- 후보 실패를 평가에서 제외하지 않는다. 후보 영역에 대한 가용성별 점수는 진단일 뿐 독립 평가나 부분 구간 지표가 아니다.', '',
        '## 시드 3개 평균', '', '| 범위 | 조건 | 균형 정확도 | 원본 평균 | 파지 재현율 | 비파지 특이도 |', '| --- | --- | ---: | ---: | ---: | ---: |']
    for scope in ('old216', 'new350', 'all566'):
        for condition in CONDITIONS:
            ss = [r['scopes'][scope] for r in a['summaries'] if r['condition'] == condition]
            values = [np.mean([s['windows']['balanced_accuracy'] for s in ss]), np.mean([s['group_macro_balanced_accuracy'] for s in ss]),
                np.mean([s['windows']['positive_recall'] for s in ss]), np.mean([s['windows']['specificity'] for s in ss])]
            lines.append(f'| {scope} | {condition} | '+' | '.join(f'{100*v:.2f}%' for v in values)+' |')
    lines += ['', '## 한계', '',
        '동일 단일 검토자 AI 보조 개발 답지의 반복 비교다. 신규 도메인 의미·권리·세션 중복은 미확정이고 독립 일반화나 통계적 우월성은 증명하지 않는다.',
        '임계값 조정, 답지 수정 또는 운영 모델 교체는 없다. 오프라인 미래 문맥을 사용한다. 실제 회전 토크, 부상 확률, 실시간 예방 또는 탭-해제 지연은 미평가다.', '']
    text = '\n'.join(lines); p = out/'report.md'
    if p.exists() and p.read_text(encoding='utf-8') != text: raise ValueError('Frozen report differs')
    if not p.exists(): p.write_text(text, encoding='utf-8')
    write(out/'result_receipt.json', dict(outputs={n: sha(out/n) for n in ('plan.json', 'comparison.json', 'report.md')},
        new_heads=48, optimizer_steps_total=4800, encoder_updates=0, annotation_writes=0))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--features', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--action', choices=('prepare', 'run', 'report'), required=True); a = p.parse_args()
    report(a.output) if a.action == 'report' else {'prepare': prepare, 'run': run}[a.action](a.root, a.features, a.output)
