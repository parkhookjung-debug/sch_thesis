"""Paired data-addition sensitivity experiment, not independent validation."""
import argparse
from pathlib import Path
import numpy as np

from heel_balanced_repeat_v37 import fit, PROTOCOL as BASE_PROTOCOL
from heel_binary_core_v36 import targets, features_for_arms
from heel_contrast_ablation_v43 import load as old_load, score, signature
from heel_data_ablation_v40 import verify
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read, sha, write

CONDITIONS = ('old_only', 'add_submitted_candidates')
PROTOCOL = dict(schema='heel-source-ablation-v52', seeds=[2701,2702,2703],
    conditions=list(CONDITIONS), arm='temporal_mean', steps=BASE_PROTOCOL['steps'],
    lr=BASE_PROTOCOL['lr'], weight_decay=BASE_PROTOCOL['weight_decay'],
    class_weight_rule='N_train/(2*training_class_count)', parameters=1026,
    split='leave one entire operational source group out of both conditions',
    new_domain='BJJ_candidate_unconfirmed', independent_test=False,
    study='submitted-reference sensitivity; technique/session validity unresolved',
    threshold_tuning=False, model_selection=False, encoder_updates=0,
    annotation_writes=0, clinical_results=None, production_model_modified=False,
    new_baseline='one all-old-data head per seed; NOT the v51 three-head average')


def schedule(units,y):
    y=np.asarray(y)
    if y.shape!=(len(units),) or y.dtype.kind not in 'iu' or not np.isin(y,[-100,0,1]).all():
        raise ValueError('Corresponding integer binary targets required')
    if len({(u['reference_set'],u['key']) for u in units})!=len(units):
        raise ValueError('Duplicate sample key')
    for u in units:
        if u['cohort'] not in ('old216','new350') or u['domain'] != ('BJJ' if u['cohort']=='old216' else 'BJJ_candidate_unconfirmed'):
            raise ValueError('Explicit cohort/domain required')
    groups=sorted({u['source_group'] for u in units});folds=[]
    for group in groups:
        held=[i for i,u in enumerate(units) if u['source_group']==group]
        if len({units[i]['cohort'] for i in held})!=1:
            raise ValueError('Shared group across cohorts needs an explicit merged protocol')
        train={c:[i for i,u in enumerate(units) if u['source_group']!=group and y[i]>=0
            and (c!='old_only' or u['cohort']=='old216')] for c in CONDITIONS}
        for rows in train.values():
            if set(rows)&set(held) or any(units[i]['source_group']==group for i in rows):
                raise ValueError('Source leakage')
            if set(y[rows])!={0,1}:raise ValueError('Both training classes required')
        folds.append(dict(group=group,held=held,training=train))
    return folds


def load(root):
    old=old_load(root);keep=[i for i,u in enumerate(old['units']) if u['domain']=='BJJ']
    units=[dict(old['units'][i],cohort='old216') for i in keep]
    x=old['x']['temporal_mean'][keep];y=old['y'][keep];protected=dict(old['protected'])
    base=root/'data/derived/two_athlete';result=base/'heel_source_result_v51'
    revision=read(result/'deployment_receipt.json')['revision'];folder=result/revision
    record=read(folder/'receipt.json');protected.update(record['protected'])
    for n,h in record['outputs'].items():protected[str(folder/n)]=h
    for p in (folder/'receipt.json',result/'deployment_receipt.json'):protected[str(p)]=sha(p)
    prepared=base/'heel_source_review_v50/review';packet=read(prepared/'packet/packet.json')
    review_path=root/'data/annotations/heel_source_review_v50/reviewer_1/revisions'/(revision+'.json')
    review=read(review_path)['review'];new=read(folder/'units.json')
    yy=targets(packet,review,new)
    if not np.array_equal(yy,np.load(folder/'targets.npy',allow_pickle=False)):
        raise ValueError('Submitted target replay differs')
    sources={s['id']:s for s in read(folder/'sources.json')}
    if any(u['source_group']!=sources[u['clip']]['source_group'] for u in new):
        raise ValueError('New source mapping differs')
    new=[dict(u,reference_set='v50',cohort='new350',domain=sources[u['clip']]['domain']) for u in new]
    xx=features_for_arms(np.load(prepared/'frame_features.npy',allow_pickle=False),new)['temporal_mean']
    if x.shape!=(216,512) or xx.shape!=(350,512):raise ValueError('Unexpected frozen cohort shape')
    units+=new;x=np.concatenate([x,xx]);y=np.concatenate([y,yy])
    if not np.isfinite(x).all():raise ValueError('Nonfinite features')
    previous=base/'heel_contrast_ablation_v43'
    for p in previous.rglob('*'):
        if p.is_file():protected[str(p)]=sha(p)
    verify(protected)
    return dict(units=units,x=x,y=y,protected=protected,old=old,revision=revision,
        references=dict(old['references'],v50=(packet,review)))


def forward(x,weight,bias):
    import torch
    torch.set_num_threads(1)
    with torch.no_grad():
        return torch.nn.functional.linear(torch.from_numpy(np.asarray(x,np.float32)),
            torch.from_numpy(weight),torch.from_numpy(bias)).numpy().copy()


def prepare(root,out):
    data=load(root);folds=schedule(data['units'],data['y'])
    if len(folds)!=8:raise ValueError('Eight operational groups expected, not verified independent groups')
    out.mkdir(parents=True,exist_ok=True)
    codes=('heel_source_ablation_v52.py','heel_contrast_ablation_v43.py','heel_balanced_repeat_v37.py',
        'heel_binary_core_v36.py','heel_data_ablation_v40.py','heel_semantic_v34.py')
    protected={p:h for p,h in data['protected'].items() if Path(p).parent!=Path(__file__).parent}
    code={Path(p).name:h for p,h in data['protected'].items() if Path(p).parent==Path(__file__).parent}
    code.update({n:sha(Path(__file__).with_name(n)) for n in codes})
    write(out/'protocol.json',PROTOCOL)
    write(out/'data_plan.json',dict(protocol=PROTOCOL,protected=protected,code_sha256=code,
        units=data['units'],targets=data['y'].tolist(),folds=folds,revision=data['revision'],
        expected_scored_jobs=48,expected_optimizer_steps=2700,expected_new_heads=27))
    print(dict(prepared=True,groups=8,centers=len(data['y']),scored_jobs=48,new_heads=27),flush=True)


def validate_job(job,plan,train,held):
    r=read(job/'receipt.json')
    if r['plan_sha256']!=sha(plan) or r['train_indices']!=train or r['held_indices']!=held:
        raise ValueError('Checkpoint mapping differs')
    for n,h in r['arrays'].items():
        if sha(job/n)!=h:raise ValueError('Checkpoint changed')
    return r


def run(root,out):
    data=load(root);plan=read(out/'data_plan.json')
    if plan['protocol']!=PROTOCOL or read(out/'protocol.json')!=PROTOCOL:raise ValueError('Protocol changed')
    if plan['units']!=data['units'] or plan['targets']!=data['y'].tolist() or plan['folds']!=schedule(data['units'],data['y']):
        raise ValueError('Frozen mapping changed')
    verify(plan['protected'])
    for n,h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n))!=h:raise ValueError('Sealed code changed')
    old_plan=read(root/'data/derived/two_athlete/heel_contrast_ablation_v43/data_plan.json')
    old_groups=[f['group'] for f in old_plan['folds']];summaries=[];updates=0
    for seed in PROTOCOL['seeds']:
        for condition in CONDITIONS:
            cache={};all_rows=[];all_p=[];groups=[]
            for ordinal,fold in enumerate(plan['folds']):
                train=fold['training'][condition];held=fold['held'];key=tuple(train)
                job=out/'jobs'/str(seed)/condition/str(ordinal);job.mkdir(parents=True,exist_ok=True)
                if (job/'receipt.json').exists():
                    r=validate_job(job,out/'data_plan.json',train,held)
                    logits=forward(data['x'][held],np.load(job/'weight.npy'),np.load(job/'bias.npy'))
                    if not np.array_equal(logits,np.load(job/'logits.npy')) or not np.array_equal(logits.argmax(1),np.load(job/'predictions.npy')):
                        raise ValueError('Exact checkpoint replay differs')
                    pred=logits.argmax(1).astype(np.int64)
                else:
                    reuse=None
                    if condition=='old_only' and fold['group'] in old_groups:
                        pos=old_groups.index(fold['group']);of=old_plan['folds'][pos]
                        if signature(data,train)!=signature(data['old'],of['training']['add_contrast_BJJ']) or signature(data,held)!=signature(data['old'],of['held']):
                            raise ValueError('Old reused rows differ')
                        reuse=root/'data/derived/two_athlete/heel_contrast_ablation_v43/jobs'/str(seed)/'temporal_mean/add_contrast_BJJ'/str(pos)
                        rr=read(reuse/'receipt.json')
                        for n,h in rr['arrays'].items():
                            if sha(reuse/n)!=h:raise ValueError('Prior model changed')
                    elif key in cache:
                        reuse=cache[key];rr=read(reuse/'receipt.json')
                    if reuse is not None:
                        weight=np.load(reuse/'weight.npy');bias=np.load(reuse/'bias.npy')
                        logits=forward(data['x'][held],weight,bias)
                        if condition=='old_only' and fold['group'] in old_groups and not np.array_equal(logits.argmax(1),np.load(reuse/'predictions.npy')):
                            raise ValueError('Prior decisions differ')
                        fitted=dict(weight=weight,bias=bias,logits=logits,predictions=logits.argmax(1).astype(np.int64),
                            initial_sha256=rr['initial_sha256'],initial_loss=rr['initial_loss'],final_loss=rr['final_loss'],
                            train_class_weights=rr['train_class_weights'],steps=0)
                    else:
                        fitted=fit(data['x'][train],data['y'][train],data['x'][held],seed);updates+=fitted['steps']
                    paired=read(root/'data/derived/two_athlete/heel_contrast_ablation_v43/jobs'/str(seed)/'temporal_mean/add_contrast_BJJ/0/receipt.json')
                    if fitted['initial_sha256']!=paired['initial_sha256']:raise ValueError('Paired initialization differs')
                    for n in ('weight','bias','logits','predictions'):save_array(job/(n+'.npy'),fitted[n])
                    r=dict(seed=seed,condition=condition,group=fold['group'],train_indices=train,held_indices=held,
                        plan_sha256=sha(out/'data_plan.json'),arrays={n:sha(job/n) for n in ('weight.npy','bias.npy','logits.npy','predictions.npy')},
                        initial_sha256=fitted['initial_sha256'],initial_loss=fitted['initial_loss'],final_loss=fitted['final_loss'],
                        train_class_weights=fitted['train_class_weights'],optimizer_steps=fitted['steps'],reuse_source=str(reuse) if reuse else None,
                        encoder_updates=0,independent_test=False)
                    write(job/'receipt.json',r);pred=fitted['predictions']
                cache[key]=job;all_rows+=held;all_p+=pred.tolist()
                groups.append(dict(group=fold['group'],cohort=data['units'][held[0]]['cohort'],scores=score(data,held,pred)))
            scopes={}
            for scope in ('old216','new350','all566'):
                positions=[j for j,i in enumerate(all_rows) if scope=='all566' or data['units'][i]['cohort']==scope]
                scopes[scope]=score(data,[all_rows[j] for j in positions],np.asarray(all_p,dtype=np.int64)[positions])
                values=[g['scores']['windows']['balanced_accuracy'] for g in groups if scope=='all566' or g['cohort']==scope]
                known=[v for v in values if v is not None]
                scopes[scope]['group_macro_balanced_accuracy']=float(np.mean(known)) if known else None
                scopes[scope]['both_class_groups']=len(known);scopes[scope]['total_groups']=len(values)
            summaries.append(dict(seed=seed,condition=condition,scopes=scopes,groups=groups))
            print(dict(seed=seed,condition=condition,balanced={k:v['windows']['balanced_accuracy'] for k,v in scopes.items()}),flush=True)
    total=sum(read(p)['optimizer_steps'] for p in (out/'jobs').rglob('receipt.json'))
    jobs=list((out/'jobs').rglob('receipt.json'))
    if total!=plan['expected_optimizer_steps'] or len(jobs)!=48:raise ValueError('Optimizer/job accounting differs')
    verify(plan['protected'])
    write(out/'comparison.json',dict(protocol=PROTOCOL,summaries=summaries,optimizer_steps_total=total,
        new_heads=total//100,scored_jobs=len(jobs),encoder_updates=0,annotation_writes=0,
        independent_test=False,new_domain_is_provisional=True,source_independence_verified=False,
        clinical_results=None,production_model_modified=False))
    print(dict(complete=True,optimizer_steps_this_run=updates,optimizer_steps_total=total),flush=True)


def report(out):
    result=read(out/'comparison.json');rows=result['summaries'];lines=['# 새 답지 추가 비교학습 v52','',
        '단일 카메라 오프라인 영상의 관측 가능한 파지 상태에 대한 탐색적 개발 실험이다.',
        '검토자가 AI 제안을 수정한 제출 답지를 그대로 사용했다. 일부 양성의 기술 의미와 전환 경계는 미확정이다. 독립 검증이나 부상 예측의 결과가 아니다.','',
        '## 고정 비교','',
        '- 기존 BJJ 216 중심과 새 후보 350 중심을 사용했다. 삼보 보조 자료는 제외했다.',
        '- 기존 3그룹과 신규 임시 5그룹을 하나씩 통째로 제외했다. 8개의 독립 선수·체육관·촬영 세션이 검증됐다는 의미는 아니다.',
        '- 기존 자료만 학습 / 새 제출 후보 추가 학습을 같은 제외 그룹과 시드 3개에서 비교했다.',
        '- ResNet-18 특징은 고정하고 temporal_mean 입력의 선형 분류기만 100회씩 학습했다. 임계값 탐색과 모델 선정은 하지 않았다.',
        '- 새 자료의 기준 모델은 시드별 기존 자료 전체로 학습한 분류기 하나다. v51의 세 기존 분류기 평균과 다른 기준이다.',
        f"- 실제 새 분류기 {result['new_heads']}개, 새 optimizer 업데이트 {result['optimizer_steps_total']}회, 채점 작업 {result['scored_jobs']}개다. 기존 9개와 동일 학습행 12개는 재사용했다.",'',
        '## 같은 평가 범위에서의 비교','',
        '| 범위 | 학습 | 균형 정확도 평균 | 특이도 평균 | 파지 재현율 평균 | 그룹 평균 | 양·음성 그룹 / 전체 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    names={'old_only':'기존만','add_submitted_candidates':'새 답지 추가'}
    for scope in ('old216','new350','all566'):
        for c in CONDITIONS:
            s=[r['scopes'][scope] for r in rows if r['condition']==c]
            values=[np.mean([v['windows'][k] for v in s]) for k in ('balanced_accuracy','specificity','positive_recall')]
            macro=np.mean([v['group_macro_balanced_accuracy'] for v in s])
            lines.append(f"| {scope} | {names[c]} | "+' | '.join(f'{100*v:.2f}%' for v in values+[macro])+f" | {s[0]['both_class_groups']} / {s[0]['total_groups']} |")
    lines+=['','## 시드별 균형 정확도','', '| 시드 | 학습 | 기존 216 | 새 후보 350 | 전체 566 |','| --- | --- | ---: | ---: | ---: |']
    for r in rows:
        lines.append(f"| {r['seed']} | {names[r['condition']]} | "+' | '.join(f"{100*r['scopes'][k]['windows']['balanced_accuracy']:.2f}%" for k in ('old216','new350','all566'))+' |')
    lines+=['','## 해석 제한','',
        '- 분류기의 학습만 실제 수행했다. 선수 ID 유지, 가려진 무릎·발목 소유자 판별, 3D 회전·토크, 과신전, 부상 확률, 탭·해제 지연은 평가하지 않았다.',
        '- 새 후보의 BJJ/기술 의미, 원 게시자 권리, 선수·체육관·세션·재업로드 중복을 추가 확인해야 한다. 영상 ID와 파일 SHA의 정확한 중복 미발견은 독립성 증명이 아니다.',
        '- Portal 임시 그룹은 음성만 있어 균형 정확도와 파지 재현율을 산출하지 않는다. 신규 그룹 평균은 양·음성 있는 4개만 사용하고 5개 전체 평균이라고 주장하지 않는다.',
        '- 전체 566 점수는 기존 BJJ와 미확정 후보가 섞인 민감도 진단이다. 확인된 BJJ 정확도라고 제시하지 않는다.',
        '- 겹치는 창, 같은 원본의 클립, 시드 3개는 독립적인 연구 대상 수가 아니다. 통계적 우월성 또는 일반화 검증으로 해석하지 않는다.',
        '- 사람 답지와 운영 모델은 변경하지 않았다. 이번 후보를 자동 승격하지 않는다. 기존 실패 실험도 보존했다.','']
    path=out/'report.md';content='\n'.join(lines)
    if path.exists() and path.read_text(encoding='utf-8')!=content:raise ValueError('Report changed')
    if not path.exists():path.write_text(content,encoding='utf-8')
    write(out/'result_receipt.json',dict(outputs={n:sha(out/n) for n in ('protocol.json','data_plan.json','comparison.json','report.md')},
        optimizer_steps_total=result['optimizer_steps_total'],annotation_writes=0,production_model_modified=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--action',choices=('prepare','run','report'),required=True)
    a=p.parse_args()
    report(a.output) if a.action=='report' else {'prepare':prepare,'run':run}[a.action](a.root,a.output)
