"""Matched-width global/local video ablation with no held-source tuning."""
import argparse
from pathlib import Path

import numpy as np
from heel_contrast_ablation_v43 import score
from heel_data_ablation_v40 import verify
from heel_hook_rgb_probe_v1 import save_array
from heel_local_views_v57 import representations
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_source_balance_v53 import diagnostics, replay_job
from heel_videomae_compare_v54 import fit, load as video_load, PROTOCOL as FIT_PROTOCOL

CONDITIONS = ('global_baseline', 'center_only', 'three_view_mean', 'global_plus_local')
PROTOCOL = dict(schema='heel-local-comparison-v57', conditions=list(CONDITIONS), seeds=[2701, 2702, 2703],
    steps=100, lr=.01, weight_decay=.01, dimension=768, parameters=1538,
    fusion='L2(global + L2(mean of three unit-normalized local features)); fixed equal coefficients',
    local_only='L2(mean of three unit-normalized local features)', center_only='center view, no global features',
    split='same complete v52/v54 source-group exclusion and known training rows',
    class_weights='training counts only N/(2*n_c)', initialization='same seed and width, fresh Adam for new conditions',
    reference='same targets confirmed in v56; current submitted recheck hash must match',
    threshold_tuning=False, model_selection=False, encoder_updates=0, annotation_writes=0,
    independent_test=False, offline_future_context=True, clinical_results=None,
    new_domain_is_provisional=True, production_model_modified=False,
    primary='source macro balanced accuracy; separately report new350 positive recall',
    compute='three extra video encoder forwards per window; cached full-scene features reused',
    source='https://github.com/MCG-NJU/VideoMAE/blob/main/FINETUNE.md',
    official_reproduction=False)


def load(root, features):
    base = root/'data/derived/two_athlete'
    data = video_load(root, base/'heel_videomae_v54/features')
    freeze = base/'heel_recheck_result_v56'
    deployment = read(freeze/'deployment_receipt.json'); revision = deployment['revision']
    head = root/'data/annotations/heel_semantic_recheck_v55/reviewer_1/head.json'
    if read(head)['revision'] != revision:
        raise ValueError('Latest recheck differs from the frozen submitted version')
    receipt = read(freeze/revision/'receipt.json')
    verify(receipt['protected'])
    for name, digest in receipt['outputs'].items():
        if sha(freeze/revision/name) != digest: raise ValueError('Frozen recheck output changed')
        data['protected'][str(freeze/revision/name)] = digest
    if not np.array_equal(data['y'], np.load(freeze/revision/'targets.npy', allow_pickle=False)):
        raise ValueError('Reference targets changed')
    data['protected'].update(receipt['protected'])
    for p in (head, freeze/'deployment_receipt.json', freeze/revision/'receipt.json'):
        data['protected'][str(p)] = sha(p)
    plan = read(features/'method_plan.json'); r = read(features/'feature_receipt.json')
    if read(features/'comparison_protocol.json') != PROTOCOL or sha(features/'comparison_protocol.json') != plan['comparison_protocol_sha256']:
        raise ValueError('Pre-feature comparison protocol changed')
    if r['inference_plan_sha256'] != sha(features/'inference_plan.json') or r['array_sha256'] != sha(features/'local.npy'):
        raise ValueError('Feature receipt differs')
    if len(plan['tasks']) != len(data['units']): raise ValueError('Complete sample mapping required')
    for i, (t, u) in enumerate(zip(plan['tasks'], data['units'])):
        if t['index'] != i or t['key'] != u['reference_set']+'_'+u['key'] or t['source_group'] != u['source_group']:
            raise ValueError('Local feature row identity differs')
    if any(v['repeat_max_abs_error'] is None or v['repeat_max_abs_error'] > 1e-5 for v in r['views'].values()):
        raise ValueError('Local repeat verification required')
    data['features'] = representations(data['features']['videomae_ordered'], np.load(features/'local.npy', allow_pickle=False))
    for p in features.rglob('*'):
        if p.is_file(): data['protected'][str(p.resolve())] = sha(p)
    data['protected'].update(plan['protected']); data['recheck_revision'] = revision
    data['previous'] = base/'heel_videomae_v54/comparison'
    verify(data['protected']); return data


def prepare(root, features, out):
    data = load(root, features); out.mkdir(parents=True, exist_ok=True)
    if any(FIT_PROTOCOL[k] != PROTOCOL[k] for k in ('steps', 'lr', 'weight_decay')):
        raise ValueError('Paired fitting protocol changed')
    code = {Path(p).name: h for p, h in data['protected'].items() if Path(p).parent == Path(__file__).parent}
    for n in ('heel_local_compare_v57.py', 'heel_local_views_v57.py', 'heel_videomae_compare_v54.py', 'heel_source_balance_v53.py', 'heel_source_ablation_v52.py', 'heel_contrast_ablation_v43.py'):
        code[n] = sha(Path(__file__).with_name(n))
    write(out/'protocol.json', PROTOCOL)
    write(out/'data_plan.json', dict(protocol=PROTOCOL, units=data['units'], targets=data['y'].tolist(),
        folds=data['folds'], previous_revision=data['revision'], recheck_revision=data['recheck_revision'],
        protected={p: h for p, h in data['protected'].items() if Path(p).parent != Path(__file__).parent},
        code_sha256=code, expected_new_heads=72, expected_scored_jobs=96, expected_optimizer_steps=7200))
    print(dict(prepared=True, windows=566, new_heads=72, optimizer_steps_expected=7200), flush=True)


def run(root, features, out):
    data = load(root, features); plan = read(out/'data_plan.json')
    if plan['protocol'] != PROTOCOL or read(out/'protocol.json') != PROTOCOL or plan['units'] != data['units'] or plan['targets'] != data['y'].tolist() or plan['folds'] != data['folds'] or plan['recheck_revision'] != data['recheck_revision']:
        raise ValueError('Frozen comparison mapping changed')
    verify(plan['protected'])
    for n, h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n)) != h: raise ValueError('Sealed comparison code changed')
    summaries = []; updates = 0
    for seed in PROTOCOL['seeds']:
        for condition in CONDITIONS:
            x = data['features'][condition]; groups = []; all_rows = []; all_p = []
            for ordinal, fold in enumerate(plan['folds']):
                tr = fold['training']['add_submitted_candidates']; held = fold['held']; group = fold['group']
                job = out/'jobs'/str(seed)/condition/str(ordinal); job.mkdir(parents=True, exist_ok=True)
                baseline = data['previous']/'jobs'/str(seed)/'videomae_ordered'/str(ordinal)
                old = read(baseline/'receipt.json')
                if old['train_indices'] != tr or old['held_indices'] != held or old['group'] != group:
                    raise ValueError('Baseline sample mapping differs')
                for n, digest in old['arrays'].items():
                    if sha(baseline/n) != digest: raise ValueError('Sealed baseline changed')
                if not (job/'receipt.json').exists():
                    if condition == CONDITIONS[0]:
                        fitted = {n: np.load(baseline/(n+'.npy'), allow_pickle=False) for n in ('weight', 'bias', 'logits', 'predictions')}
                        fitted.update(initial_sha256=old['initial_sha256'], initial_loss=old['initial_loss'],
                            final_loss=old['final_loss'], train_class_weights=old['train_class_weights'], steps=0)
                    else:
                        fitted = fit(x[tr], data['y'][tr], x[held], seed); updates += fitted['steps']
                    if fitted['initial_sha256'] != old['initial_sha256'] or fitted['train_class_weights'] != old['train_class_weights']:
                        raise ValueError('Initialization or training class weights not paired')
                    names = ('weight.npy', 'bias.npy', 'logits.npy', 'predictions.npy')
                    for n in names: save_array(job/n, fitted[n[:-4]])
                    write(job/'receipt.json', dict(plan_sha256=sha(out/'data_plan.json'), seed=seed,
                        condition=condition, group=group, train_indices=tr, held_indices=held,
                        arrays={n: sha(job/n) for n in names}, initial_sha256=fitted['initial_sha256'],
                        initial_loss=fitted['initial_loss'], final_loss=fitted['final_loss'],
                        train_class_weights=fitted['train_class_weights'], optimizer_steps=fitted['steps'],
                        dimension=768, parameters=1538, encoder_updates=0, annotation_writes=0,
                        reuse_source=str(baseline) if condition == CONDITIONS[0] else None, independent_test=False))
                logits = replay_job(job, out/'data_plan.json', tr, held, seed, condition, group, x[held])
                pred = logits.argmax(1).astype(np.int64); all_rows += held; all_p += pred.tolist()
                groups.append(dict(group=group, cohort=data['units'][held[0]]['cohort'],
                    scores=score(data, held, pred), diagnostic=diagnostics(data['y'][held], logits)))
            if sorted(all_rows) != list(range(566)): raise ValueError('Full held scope required')
            scopes = {}
            for scope in ('old216', 'new350', 'all566'):
                positions = [j for j, i in enumerate(all_rows) if scope == 'all566' or data['units'][i]['cohort'] == scope]
                selected = [g for g in groups if scope == 'all566' or g['cohort'] == scope]
                s = score(data, [all_rows[j] for j in positions], np.asarray(all_p, np.int64)[positions])
                balanced = [g['scores']['windows']['balanced_accuracy'] for g in selected if g['scores']['windows']['balanced_accuracy'] is not None]
                auc = [g['diagnostic']['within_source_auc'] for g in selected if g['diagnostic']['within_source_auc'] is not None]
                s.update(group_macro_balanced_accuracy=float(np.mean(balanced)), group_macro_auc=float(np.mean(auc)),
                    both_class_groups=len(balanced), total_groups=len(selected),
                    positive_blind_groups=sum(g['diagnostic']['positive_blind'] for g in selected))
                scopes[scope] = s
            summaries.append(dict(seed=seed, condition=condition, groups=groups, scopes=scopes))
            s = scopes['all566']
            print(dict(seed=seed, condition=condition, balanced=s['windows']['balanced_accuracy'],
                group_macro=s['group_macro_balanced_accuracy'], recall=s['windows']['positive_recall'],
                new_recall=scopes['new350']['windows']['positive_recall']), flush=True)
    jobs = list((out/'jobs').rglob('receipt.json')); total = sum(read(p)['optimizer_steps'] for p in jobs)
    if total != 7200 or len(jobs) != 96: raise ValueError('Training/job accounting differs')
    verify(plan['protected'])
    write(out/'comparison.json', dict(protocol=PROTOCOL, summaries=summaries, new_heads=72, reused_heads=24,
        scored_jobs=96, optimizer_steps_total=total, encoder_updates=0, annotation_writes=0,
        production_model_modified=False, independent_test=False))
    print(dict(complete=True, optimizer_steps_this_run=updates, optimizer_steps_total=total), flush=True)


def report(out):
    r = read(out/'comparison.json'); rows = r['summaries']
    names = dict(global_baseline='전신 기준', center_only='중앙 확대만', three_view_mean='세 영역 평균', global_plus_local='전신 + 세 영역')
    lines = ['# 고정 국소 영상 특징 비교 v57', '',
        '같은 개발 자료의 원본 제외 비교다. 독립 평가나 임상 부상 예방 검증이 아니다.', '',
        '## 방법', '',
        '- 관절·포즈·사람 정답에 의존하지 않는 좌·중앙·우 360x360 영역을 고정했다. 640x360 네이티브 RGB를 사용하고 각 영역을 224x224로 입력했다.',
        '- 전신 영상의 실제 장면 높이 126px 대비 국소 장면 높이 224px로 약 1.78배 크게 본다. 새로운 원본 픽셀, 가린 관절 복원 또는 촬영 해상도 개선이 아니다.',
        '- 같은 고정 VideoMAE SSv2 인코더와 시간 창을 사용했다. 원 모델의 174개 분류 출력을 정답으로 사용하지 않는다. 인코더 업데이트는 0회다.',
        '- 기존 전신 / 중앙 확대만 / 세 확대 영역 평균 / 전신+세 영역을 비교했다. 모두 768차원 선형 분류기 1538파라미터, 동일 시드 초기화와 100회 학습이다.',
        '- 전신+세 영역은 단위 정규화된 전신 특징과 단위 정규화된 세 영역 평균을 같은 계수로 더해 정규화한다. 학습·평가 결과로 가중치를 조정하지 않는다.',
        '- 같은 566개 중심과 원본 전체 제외 학습 행, 시드 3개다. 기준 모델 24개 재사용, 새 분류기 72개, 학습 업데이트 7200회, 채점 96작업이다.',
        '- 국소 영상 추론 1698개와 반복 검사 6개를 수행한다. 세 영역 및 전신+세 영역은 기존 전신 대비 세 인코더 추론이 추가된다. 실시간 속도는 검증하지 않는다.',
        '- v56 재확인 답지의 정답 동일성을 확인한다. 재확인을 새 영상이나 독립 전문가 정답으로 세지 않는다. 원본 영상·답지·운영 모델을 수정하지 않는다.', '',
        '## 시드 3개 평균', '',
        '| 범위 | 방법 | 균형 정확도 | 원본별 평균 균형 정확도 | 파지 재현율 | 비파지 특이도 | 원본별 평균 AUC |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for scope in ('old216', 'new350', 'all566'):
        for c in CONDITIONS:
            s = [v['scopes'][scope] for v in rows if v['condition'] == c]
            values = [np.mean([v['windows']['balanced_accuracy'] for v in s]),
                np.mean([v['group_macro_balanced_accuracy'] for v in s]),
                np.mean([v['windows']['positive_recall'] for v in s]), np.mean([v['windows']['specificity'] for v in s]),
                np.mean([v['group_macro_auc'] for v in s])]
            lines.append(f'| {scope} | {names[c]} | '+' | '.join(f'{100*v:.2f}%' for v in values)+' |')
    lines += ['', '원본별 균형 정확도·AUC 평균은 양성과 음성이 함께 있는 7개 운영상 그룹만 포함한다. 음성 전용 1개는 이 평균에서 제외하되 특이도는 따로 채점한다. 촬영 세션 8개가 독립적으로 확인됐다는 의미는 아니다.', '',
        '## 시드별 원본 미탐', '', '| 시드 | 방법 | 전체 파지 재현율 | 신규 파지 재현율 | 파지 전부 미탐 원본 |', '| --- | --- | ---: | ---: | ---: |']
    for v in rows:
        s = v['scopes']['all566']; n = v['scopes']['new350']
        lines.append(f"| {v['seed']} | {names[v['condition']]} | {100*s['windows']['positive_recall']:.2f}% | {100*n['windows']['positive_recall']:.2f}% | {s['positive_blind_groups']} / 7 |")
    lines += ['', '## 논문 연결과 제한', '',
        '[VideoMAE 공식 평가 설정](https://github.com/MCG-NJU/VideoMAE/blob/main/FINETUNE.md)의 다중 공간 크롭 평가에서 착안했다. 이번에는 고정 세 영역의 특징 집계와 같은 원본 제외 선형 분류기를 사용하므로 공식 다중 시점 평가나 논문 결과 재현이 아니다.',
        '확대 영역이 실제 손·뒤꿈치를 포함하는지, 접촉을 구분하는지, 선수·관절 소유자를 구별하는지는 별도 위치 정답으로 검증하지 않았다. 배경·도복 단서로 분류할 수 있다.',
        '기술 의미·원본 권리·도메인·세션 중복은 미확정이다. 단일 검토자가 AI 제안을 수정했고 같은 개발 자료를 반복 사용했다. 창·클립·시드를 독립 사례 수로 취급하지 않는다.',
        '토크·과신전·부상 확률, 실시간 안전 경고, 탭-해제 지연, 독립적 성능 우월성을 주장하지 않는다. 조건을 자동 선택하거나 운영 모델로 승격하지 않는다.', '']
    content = '\n'.join(lines); path = out/'report.md'
    if path.exists() and path.read_text(encoding='utf-8') != content: raise ValueError('Frozen report changed')
    if not path.exists(): path.write_text(content, encoding='utf-8')
    write(out/'result_receipt.json', dict(outputs={n: sha(out/n) for n in ('protocol.json', 'data_plan.json', 'comparison.json', 'report.md')},
        optimizer_steps_total=7200, encoder_updates=0, annotation_writes=0, production_model_modified=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--features', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--action', choices=('prepare', 'run', 'report'), required=True); a = p.parse_args()
    report(a.output) if a.action == 'report' else {'prepare': prepare, 'run': run}[a.action](a.root, a.features, a.output)
