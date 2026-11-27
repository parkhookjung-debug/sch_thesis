"""Fixed-scope source-held development ablation of newly reviewed training data."""
import argparse
from pathlib import Path

import numpy as np

from heel_balanced_repeat_v37 import fit, class_weights, PROTOCOL as BASE_PROTOCOL
from heel_binary_core_v36 import ARMS, targets, metrics, interval_metrics, aggregate_duration, features_for_arms
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read, sha, write

CONDITIONS = ('old_only', 'add_new_BJJ', 'add_new_BJJ_and_Sambo')
SETTINGS = dict(BASE_PROTOCOL, schema='heel-data-ablation-protocol-v40', conditions=list(CONDITIONS),
    new_video_labels_used=True, new_video_supervised_training=True,
    primary_scope='unchanged v36/v37 old edu01 and edu02 centers and full clip durations',
    secondary_scope='new BJJ clips, only when their complete player/gym group is held',
    source_split='exclude held original player/gym group from all old/new training',
    auxiliary_domain='Sambo training only, never pooled into primary or secondary scores',
    reuse_rule='reuse frozen v37 heads for identical known training row sets',
    independent_test=False, study_status='post-v39 exploratory development ablation, no test tuning',
    confidence_intervals=None, clinical_results=None)


def schedule(units, y):
    y = np.asarray(y)
    if len(units) != len(y) or not np.isin(y, [-100, 0, 1]).all():
        raise ValueError('Corresponding known/unknown targets required')
    if any(u['origin'] not in ('old', 'new') or u['domain'] not in ('BJJ', 'Sambo_auxiliary') for u in units):
        raise ValueError('Audited origins and domains required')
    groups = sorted({u['source_group'] for u in units if u['origin'] == 'old'})
    if len(groups) != 2:
        raise ValueError('Exactly the two frozen primary groups required')
    result = []
    for group in groups:
        held = [i for i,u in enumerate(units) if u['origin']=='old' and u['source_group']==group]
        secondary = [i for i,u in enumerate(units) if u['origin']=='new' and u['domain']=='BJJ' and u['source_group']==group]
        old = [i for i,u in enumerate(units) if u['origin']=='old' and u['source_group']!=group and y[i]>=0]
        bjj = [i for i,u in enumerate(units) if u['origin']=='new' and u['domain']=='BJJ' and u['source_group']!=group and y[i]>=0]
        aux = [i for i,u in enumerate(units) if u['origin']=='new' and u['domain']=='Sambo_auxiliary' and u['source_group']!=group and y[i]>=0]
        trains = dict(old_only=old, add_new_BJJ=old+bjj, add_new_BJJ_and_Sambo=old+bjj+aux)
        for condition, train in trains.items():
            if set(int(y[i]) for i in train) != {0,1}:
                raise ValueError('Both training classes required')
            if any(units[i]['source_group']==group for i in train) or set(train)&set(held+secondary):
                raise ValueError('Original group leakage')
        if not any(y[i]>=0 for i in held):
            raise ValueError('No known primary held targets')
        result.append(dict(group=group, held_primary=held, held_secondary=secondary,
                           training=trains, baseline_reusable={k:v==old for k,v in trains.items()}))
    return result


def verify(protected):
    if any(sha(Path(p)) != h for p,h in protected.items()):
        raise ValueError('Frozen source, annotation or model inputs changed')


def load_inputs(root):
    base = root/'data/derived/two_athlete/heel_binary_comparison_v36'
    balanced = root/'data/derived/two_athlete/heel_youtube_cycle_v37/heel_balanced_repeat_v37'
    new = root/'data/derived/two_athlete/heel_new_review_v38'
    exported = root/'data/derived/two_athlete/heel_new_result_v39'
    revision = read(exported/'deployment_receipt.json')['revision']
    receipt = read(exported/revision/'receipt.json')
    protected = dict(read(balanced/'input_identity.json')['protected'])
    protected.update(receipt['protected'])
    for name,h in receipt['outputs'].items():
        protected[str(exported/revision/name)] = h
    for p in (exported/'deployment_receipt.json', exported/revision/'receipt.json',
              balanced/'comparison.json', balanced/'input_identity.json', base/'usage_basis.json',
              new/'data_plan.json', new/'feature_receipt.json'):
        protected[str(p)] = sha(p)
    protected.update(read(new/'data_plan.json')['protected'])
    for p in balanced.joinpath('jobs').rglob('*'):
        if p.is_file(): protected[str(p)] = sha(p)
    for name in ('heel_data_ablation_v40.py','heel_balanced_repeat_v37.py','heel_binary_core_v36.py',
                 'heel_comparison_core_v30.py','heel_semantic_v34.py','heel_interval_metrics_v26.py'):
        p = Path(__file__).with_name(name)
        protected[str(p)] = sha(p)
    verify(protected)
    old_snapshot = read(base/'human_snapshot.json')
    packet = read(new/'packet/packet.json')
    store = root/'data/annotations/heel_new_review_v38/reviewer_1'
    if read(store/'head.json')['revision'] != revision:
        raise ValueError('Submitted frozen new answer must match current head')
    review = read(store/'revisions'/(revision+'.json'))['review']
    old_units = read(base/'units.json'); new_units = read(new/'units.json')
    old_y = targets(old_snapshot['packet'], old_snapshot['review'], old_units)
    if not np.array_equal(old_y,np.load(base/'targets.npy',allow_pickle=False)):
        raise ValueError('Old baseline targets changed')
    new_y = targets(packet, review, new_units)
    mapping = {s['id']:s for s in read(new/'sources.json')}
    units = [dict(u,origin='old',domain='BJJ') for u in old_units]
    units += [dict(u,origin='new',domain=mapping[u['clip']]['domain']) for u in new_units]
    if len({(u['origin'],u['key']) for u in units}) != len(units):
        raise ValueError('Duplicate frame windows')
    old_x = features_for_arms(np.load(base/'frame_features.npy',allow_pickle=False),old_units)
    new_x = features_for_arms(np.load(new/'frame_features.npy',allow_pickle=False),new_units)
    x = {a:np.concatenate([old_x[a],new_x[a]],axis=0) for a in ARMS}
    y = np.concatenate([old_y,new_y])
    return dict(protected=protected, units=units, y=y, x=x, balanced=balanced,
        old_packet=old_snapshot['packet'],old_review=old_snapshot['review'],
        new_packet=packet,new_review=review,revision=revision,old_count=len(old_units))


def prepare(root,out):
    data = load_inputs(root); folds = schedule(data['units'],data['y'])
    out.mkdir(parents=True,exist_ok=True)
    write(out/'protocol.json',SETTINGS)
    # Code paths are recorded by basename so the same sealed plan replays after deployment.
    protected = {p:h for p,h in data['protected'].items() if Path(p).parent != Path(__file__).parent}
    code = {Path(p).name:h for p,h in data['protected'].items() if Path(p).parent == Path(__file__).parent}
    write(out/'data_plan.json',dict(schema='heel-ablation-plan-v40',protected=protected,code_sha256=code,
        units=data['units'], folds=folds, targets=data['y'].tolist(),
        old_centers=data['old_count'],new_centers=len(data['units'])-data['old_count'],
        revision=data['revision'],root=str(root),protocol=SETTINGS,
        new_answer_public_fields_only=True,independent_test=False,
        job_count=36,expected_new_optimizer_steps=1800))
    write(out/'readiness.json',dict(folds=[dict(group=f['group'],
        held_primary=len(f['held_primary']),held_secondary=len(f['held_secondary']),
        training_counts={k:dict(total=len(v),class_counts=np.bincount(data['y'][v],minlength=2).tolist(),
            new_BJJ=sum(data['units'][i]['origin']=='new' and data['units'][i]['domain']=='BJJ' for i in v),
            new_Sambo=sum(data['units'][i]['origin']=='new' and data['units'][i]['domain']=='Sambo_auxiliary' for i in v))
            for k,v in f['training'].items()},baseline_reusable=f['baseline_reusable']) for f in folds],
        clinical_results=None,optimizer_steps=0,encoder_updates=0))
    print(dict(prepared=True,old_centers=data['old_count'],new_centers=len(data['units'])-data['old_count'],
        jobs=36,expected_new_optimizer_steps=1800),flush=True)


def score(data,indices,predictions,origin):
    units = data['units']; packet = data[origin+'_packet']; review = data[origin+'_review']
    clips=[]
    for ident in sorted({units[i]['clip'] for i in indices}):
        selected=[j for j,i in enumerate(indices) if units[i]['clip']==ident]
        clip=next(c for c in packet['clips'] if c['id']==ident)
        if review['clips'][ident]['scene']=='two_target_athletes':
            clips.append(interval_metrics(clip,review,[units[indices[j]] for j in selected],np.asarray(predictions)[selected]))
    return dict(windows=metrics(data['y'][indices],predictions), aggregate=aggregate_duration(clips),clips=clips)


def run(root,out):
    plan=read(out/'data_plan.json'); data=load_inputs(root)
    if read(out/'protocol.json') != SETTINGS or plan['protocol'] != SETTINGS:
        raise ValueError('Fixed protocol differs')
    verify(plan['protected'])
    for name,h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(name)) != h: raise ValueError('Sealed experiment code differs')
    if plan['units']!=data['units'] or plan['targets']!=data['y'].tolist() or plan['folds']!=schedule(data['units'],data['y']):
        raise ValueError('Sealed schedule or human truth differs')
    summaries=[]; updates=0; reused=0
    for seed in SETTINGS['seeds']:
        for arm in ARMS:
            for condition in CONDITIONS:
                primary=[]; pp=[]; secondary=[]; sp=[]; per_group=[]
                for ordinal,fold in enumerate(plan['folds']):
                    train=fold['training'][condition]; held=fold['held_primary']+fold['held_secondary']
                    job=out/'jobs'/str(seed)/arm/condition/str(ordinal); job.mkdir(parents=True,exist_ok=True)
                    old_job=data['balanced']/'jobs'/str(seed)/arm/str(ordinal)
                    old=read(old_job/'receipt.json')
                    if old['group']!=fold['group'] or old['held_indices']!=fold['held_primary'] or old['train_indices']!=fold['training']['old_only']:
                        raise ValueError('Frozen baseline fold mismatch')
                    if (job/'receipt.json').exists():
                        record=read(job/'receipt.json')
                        if record['plan_sha256']!=sha(out/'data_plan.json') or record['train_indices']!=train or record['held_indices']!=held:
                            raise ValueError('Checkpoint identity differs')
                        for name,h in record['arrays'].items():
                            if sha(job/name)!=h: raise ValueError('Checkpoint array differs')
                        pred=np.load(job/'predictions.npy',allow_pickle=False)
                    else:
                        reuse=fold['baseline_reusable'][condition]
                        if reuse:
                            weight=np.load(old_job/'weight.npy',allow_pickle=False); bias=np.load(old_job/'bias.npy',allow_pickle=False)
                            logits=data['x'][arm][held]@weight.T+bias; pred=logits.argmax(1).astype(np.int64)
                            if not np.array_equal(pred[:len(fold['held_primary'])],np.load(old_job/'predictions.npy',allow_pickle=False)):
                                raise ValueError('Reconstructed baseline primary output differs')
                            fitted=dict(weight=weight,bias=bias,logits=logits,predictions=pred,
                                initial_sha256=old['initial_sha256'],initial_loss=old['initial_loss'],final_loss=old['final_loss'],
                                train_class_weights=old['train_class_weights'],steps=0,parameters=1026)
                            reused+=1
                        else:
                            fitted=fit(data['x'][arm][train],data['y'][train],data['x'][arm][held],seed)
                            if fitted['initial_sha256']!=old['initial_sha256']: raise ValueError('Paired initialization differs')
                            pred=fitted['predictions']; updates+=fitted['steps']
                        names=('weight.npy','bias.npy','logits.npy','predictions.npy')
                        for name in names: save_array(job/name,fitted[name[:-4]])
                        write(job/'receipt.json',dict(seed=seed,arm=arm,condition=condition,group=fold['group'],
                            plan_sha256=sha(out/'data_plan.json'),train_indices=train,held_indices=held,
                            held_primary=fold['held_primary'],held_secondary=fold['held_secondary'],
                            initial_sha256=fitted['initial_sha256'],initial_loss=fitted['initial_loss'],final_loss=fitted['final_loss'],
                            train_class_weights=fitted['train_class_weights'],parameters=fitted['parameters'],
                            optimizer_steps_this_study=fitted['steps'],reused_v37_head=reuse,
                            arrays={name:sha(job/name) for name in names},
                            new_video_supervised_training=not reuse,encoder_updates=0,independent_test=False))
                    n=len(fold['held_primary']); primary.extend(fold['held_primary']); pp.extend(pred[:n].tolist())
                    secondary.extend(fold['held_secondary']); sp.extend(pred[n:].tolist())
                    per_group.append(dict(group=fold['group'],primary=score(data,fold['held_primary'],pred[:n],'old')))
                result=dict(seed=seed,arm=arm,condition=condition,primary=score(data,primary,pp,'old'),
                    secondary_new_BJJ=score(data,secondary,sp,'new'),per_group=per_group)
                if condition=='old_only':
                    old_result=next(r for r in read(data['balanced']/'comparison.json')['summaries'] if r['seed']==seed and r['arm']==arm)
                    if result['primary']['windows']!=old_result['windows'] or result['primary']['aggregate']!=old_result['aggregate']:
                        raise ValueError('Fixed evaluation scope baseline did not reproduce')
                summaries.append(result)
                print(dict(seed=seed,arm=arm,condition=condition,
                    balanced_accuracy=result['primary']['windows']['balanced_accuracy'],
                    event_f1=result['primary']['aggregate']['event_f1']),flush=True)
    verify(plan['protected'])
    total=sum(read(p)['optimizer_steps_this_study'] for p in (out/'jobs').rglob('receipt.json'))
    if total!=plan['expected_new_optimizer_steps']: raise ValueError('Unexpected study optimizer accounting')
    write(out/'comparison.json',dict(schema='heel-data-ablation-results-v40',protocol=SETTINGS,summaries=summaries,
        optimizer_steps_total=total,trained_heads=total//100,reused_heads=36-total//100,
        primary_original_groups=2,primary_centers=plan['old_centers'],new_revision=plan['revision'],
        labels_changed=False,source_domains_separate=True,independent_test=False,clinical_results=None))
    print(dict(complete=True,new_optimizer_steps_this_run=updates,heads_reused_this_run=reused,
        optimizer_steps_total=total,encoder_updates=0),flush=True)


def report(out):
    result=read(out/'comparison.json'); lines=['# 새 답지 추가 비교학습 v40','','실행일: 2026-10-07.',
        '', '기존 2개 원본 그룹의 평가 영상·72개 중심 프레임을 고정했다. '
        '전체 선수·체육관 그룹을 제외한 개발용 비교이며 독립 평가가 아니다. '
        '새 주짓수 자료는 기존 Strong 그룹에 속하고 삼보는 보조 학습에만 사용했다.', '',
        f"실제 새 최적화 업데이트 {result['optimizer_steps_total']}회, 새 분류기 {result['trained_heads']}개, "
        f"기존 분류기 재사용 {result['reused_heads']}개. 인코더는 고정했다.", '',
        '| 입력 | 학습 자료 | 균형 정확도 평균 | 범위(시드 3개) | 파지 구간 F1 평균 | 파지 시간 재현율 평균 |',
        '|---|---|---:|---|---:|---:|']
    names=dict(old_only='기존만',add_new_BJJ='새 주짓수 추가',add_new_BJJ_and_Sambo='새 주짓수 + 삼보 추가')
    for arm in ARMS:
        for condition in CONDITIONS:
            rows=[r for r in result['summaries'] if r['arm']==arm and r['condition']==condition]
            b=[r['primary']['windows']['balanced_accuracy'] for r in rows]
            f=[r['primary']['aggregate']['event_f1'] for r in rows]
            t=[r['primary']['aggregate']['target_time_recall'] for r in rows]
            lines.append(f"| {arm} | {names[condition]} | {np.mean(b):.4f} | {min(b):.4f}–{max(b):.4f} | {np.mean(f):.4f} | {np.mean(t):.4f} |")
    lines += ['','## 새 주짓수 자료의 보조 진단','','새 주짓수 2개는 Strong 그룹이 제외된 경우에만 평가한다. '
        '이때 새 주짓수 추가 조건은 동일 그룹 제외로 추가 학습 자료가 없어 기존 조건과 같다. '
        '삼보의 효과만 이 범위에서 추가 비교할 수 있다.', '',
        '| 입력 | 학습 자료 | 파지 구간 F1 평균 | 파지 시간 재현율 평균 |', '|---|---|---:|---:|']
    for arm in ARMS:
        for condition in CONDITIONS:
            rows=[r for r in result['summaries'] if r['arm']==arm and r['condition']==condition]
            f=[r['secondary_new_BJJ']['aggregate']['event_f1'] for r in rows]
            t=[r['secondary_new_BJJ']['aggregate']['target_time_recall'] for r in rows]
            lines.append(f"| {arm} | {names[condition]} | {np.mean(f):.4f} | {np.mean(t):.4f} |")
    lines += ['','## 해석 범위','',
        '- 각 원본 그룹의 개별 점수와 예측 구간은 comparison.json에 함께 저장했다. 전체 평균만으로 모든 영상 개선을 주장하지 않는다.',
        '- 동일한 평가 범위의 v37 기준 점수 재현을 확인했다. v39는 전체 기존 그룹으로 학습한 다른 후보 모델이라 직접 증감 비교하지 않는다.',
        '- 새 자료 추가는 시각적 다양성 및 클래스 분포를 함께 바꾼다. 이 실험만으로 특정 포즈·접촉 추론 능력이 개선됐다고 단정하지 않는다.',
        '- 학습에 반영된 새 답지는 AI 후보와 경계를 본 단일 검토자의 확인이다. 삼보 파지 형태가 주짓수 힐훅과 동등하다는 임상적 가정은 하지 않는다.',
        '- 겹치는 시간 창과 시드 3개는 독립 사례 수가 아니다. 2개 그룹으로 통계적 우월성을 입증하지 않는다.',
        '- 다른 발 제어 표본, 탭·해제 사건, 부상 라벨이 없어 해당 구분·반응 지연·부상 예방 효과는 미평가다.',
        '- 모든 조건은 오프라인 단일 카메라 영상의 전체 화면 RGB 특징이다. 관절 소유자 추적 또는 실시간 경고 시스템의 성능이 아니다.', '']
    path=out/'report.md'; content='\n'.join(lines)
    if path.exists() and path.read_text(encoding='utf-8')!=content: raise ValueError('Frozen report differs')
    if not path.exists(): path.write_text(content,encoding='utf-8')
    write(out/'result_receipt.json',dict(outputs={p.name:sha(p) for p in (out/'protocol.json',out/'data_plan.json',
        out/'readiness.json',out/'comparison.json',path)},optimizer_steps_total=result['optimizer_steps_total'],
        annotation_writes=0,independent_test=False,clinical_results=None))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--action',choices=('prepare','run','report'),required=True)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU')); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.action=='prepare': prepare(a.root,a.output)
    elif a.action=='run': run(a.root,a.output)
    else: report(a.output)
