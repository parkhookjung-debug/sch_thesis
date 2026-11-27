"""Source-balanced loss and within-source ranking, fixed exploratory ablation."""
import argparse
import hashlib
from pathlib import Path
import numpy as np

from heel_source_ablation_v52 import load as base_load, schedule, forward
from heel_contrast_ablation_v43 import score
from heel_data_ablation_v40 import verify
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_hook_rgb_probe_v1 import save_array

CONDITIONS=('v52_global_class','source_class_equal','source_class_equal_pair')
PROTOCOL=dict(schema='heel-source-balance-v53',conditions=list(CONDITIONS),seeds=[2701,2702,2703],
    steps=100,lr=.01,weight_decay=.01,parameters=1026,arm='temporal_mean',
    point_weight='1/(G * k_g * n_gc); each training source has equal total mass',
    pair_weight=.25,pair_loss='mean over both-class training sources of mean softplus(-(s_pos-s_neg))',
    score_definition='positive logit minus negative logit',
    split='same complete operational source-group exclusion as v52',
    training='v52 added-candidate rows; no auxiliary samples',
    study='exploratory follow-up after v52 source failures; NOT independent confirmation',
    new_domain='BJJ_candidate_unconfirmed',source_independence_verified=False,
    threshold_tuning=False,model_selection=False,independent_test=False,
    annotation_writes=0,encoder_updates=0,production_model_modified=False,clinical_results=None,
    references=['https://arxiv.org/abs/1911.08731',
        'https://www.microsoft.com/en-us/research/wp-content/uploads/2005/08/icml_ranking.pdf'],
    reproduction='simple fixed-weight loss and RankNet-style pair loss; NOT Group DRO or original RankNet reproduction')


def grouping(y,groups):
    y=np.asarray(y)
    if y.ndim!=1 or y.dtype.kind not in 'iu' or not np.isin(y,[0,1]).all() or len(y)!=len(groups) or not len(y):
        raise ValueError('Known integer training labels and matching source groups required')
    if any(not isinstance(g,str) or not g for g in groups):raise ValueError('Explicit source identity required')
    names=sorted(set(groups));weights=np.zeros(len(y),np.float32);pairs=[];counts=[]
    for group in names:
        rows=np.array([i for i,g in enumerate(groups) if g==group],np.int64)
        neg=rows[y[rows]==0];pos=rows[y[rows]==1];present=int(bool(len(neg)))+int(bool(len(pos)))
        for cls in (neg,pos):
            if len(cls):weights[cls]=1/(len(names)*present*len(cls))
        if len(neg) and len(pos):pairs.append((neg,pos))
        counts.append(dict(group=group,negative=len(neg),positive=len(pos),
            mass=float(weights[rows].sum()),pair_terms=len(neg)*len(pos)))
    return weights,pairs,counts


def pair_loss(scores,pairs):
    import torch
    if not pairs:raise ValueError('No within-source positive/negative pairs')
    losses=[torch.nn.functional.softplus(scores[neg][None,:]-scores[pos][:,None]).mean() for neg,pos in pairs]
    return torch.stack(losses).mean()


def pair_auc(y,scores):
    y=np.asarray(y);scores=np.asarray(scores)
    if y.ndim!=1 or scores.shape!=y.shape or not np.isin(y,[-100,0,1]).all() or not np.isfinite(scores).all():
        raise ValueError('Finite corresponding binary scores required')
    pos=scores[y==1];neg=scores[y==0]
    if not len(pos) or not len(neg):return None
    diff=pos[:,None]-neg[None,:]
    return float(((diff>0).sum()+.5*(diff==0).sum())/diff.size)


def fit_balanced(x,y,h,groups,seed,with_pair):
    import torch
    weights,pairs,counts=grouping(y,groups)
    if set(y)!={0,1}:raise ValueError('Both training classes required')
    x=np.asarray(x,np.float32);h=np.asarray(h,np.float32)
    if x.shape!=(len(y),512) or h.ndim!=2 or h.shape[1]!=512 or not np.isfinite(x).all() or not np.isfinite(h).all():
        raise ValueError('Finite 512-dimensional features required')
    if with_pair and not pairs:raise ValueError('Both-class training sources required for pair loss')
    torch.set_num_threads(1);torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    model=torch.nn.Linear(512,2);xx=torch.from_numpy(x);yy=torch.from_numpy(np.asarray(y,np.int64));hh=torch.from_numpy(h)
    ww=torch.from_numpy(weights);initial=hashlib.sha256(model.weight.detach().numpy().tobytes()+model.bias.detach().numpy().tobytes()).hexdigest()
    def loss():
        logits=model(xx);point=(torch.nn.functional.cross_entropy(logits,yy,reduction='none')*ww).sum()
        rank=pair_loss(logits[:,1]-logits[:,0],pairs) if with_pair else point*0
        return point+PROTOCOL['pair_weight']*rank,point,rank
    with torch.no_grad():initial_loss=float(loss()[0])
    optimizer=torch.optim.Adam(model.parameters(),lr=PROTOCOL['lr'],weight_decay=PROTOCOL['weight_decay'])
    for _ in range(PROTOCOL['steps']):
        optimizer.zero_grad();value,_,_=loss()
        if not torch.isfinite(value):raise ValueError('Nonfinite training loss')
        value.backward();optimizer.step()
    with torch.no_grad():
        value,point,rank=loss();logits=model(hh).numpy().copy()
    return dict(weight=model.weight.detach().numpy().copy(),bias=model.bias.detach().numpy().copy(),
        logits=logits,predictions=logits.argmax(1).astype(np.int64),initial_sha256=initial,
        initial_loss=initial_loss,final_loss=float(value),final_point_loss=float(point),final_pair_loss=float(rank),
        sample_weights=weights,training_groups=counts,steps=PROTOCOL['steps'])


def load(root):
    data=base_load(root);previous=root/'data/derived/two_athlete/heel_source_ablation_v52'
    plan=read(previous/'experiment/data_plan.json');result=read(previous/'deployment_receipt.json')
    for p,h in result['copied'].items():
        if sha(root/p)!=h:raise ValueError('Frozen v52 deployment changed')
        data['protected'][str(root/p)]=h
    data['protected'][str(previous/'deployment_receipt.json')]=sha(previous/'deployment_receipt.json')
    if plan['units']!=data['units'] or plan['targets']!=data['y'].tolist() or plan['folds']!=schedule(data['units'],data['y']):
        raise ValueError('Same v52 sample/fold mapping required')
    data['folds']=plan['folds'];data['baseline']=previous/'experiment'
    verify(data['protected']);return data


def prepare(root,out):
    data=load(root);out.mkdir(parents=True,exist_ok=True)
    code={Path(p).name:h for p,h in data['protected'].items() if Path(p).parent==Path(__file__).parent}
    for n in ('heel_source_balance_v53.py','heel_source_ablation_v52.py','heel_binary_core_v36.py',
        'heel_contrast_ablation_v43.py','heel_balanced_repeat_v37.py','heel_data_ablation_v40.py'):
        code[n]=sha(Path(__file__).with_name(n))
    write(out/'protocol.json',PROTOCOL)
    write(out/'data_plan.json',dict(protocol=PROTOCOL,units=data['units'],targets=data['y'].tolist(),
        folds=data['folds'],revision=data['revision'],code_sha256=code,
        protected={p:h for p,h in data['protected'].items() if Path(p).parent!=Path(__file__).parent},
        expected_optimizer_steps=4800,expected_new_heads=48,expected_scored_jobs=72))
    print(dict(prepared=True,centers=566,operational_groups=8,new_heads=48,expected_optimizer_steps=4800),flush=True)


def replay_job(job,plan,train,held,seed,condition,group,x):
    r=read(job/'receipt.json')
    required=dict(plan_sha256=sha(plan),train_indices=train,held_indices=held,seed=seed,condition=condition,group=group)
    if any(r[k]!=v for k,v in required.items()):raise ValueError('Checkpoint mapping changed')
    for n,h in r['arrays'].items():
        if sha(job/n)!=h:raise ValueError('Checkpoint array changed')
    logits=forward(x,np.load(job/'weight.npy',allow_pickle=False),np.load(job/'bias.npy',allow_pickle=False))
    if not np.array_equal(logits,np.load(job/'logits.npy',allow_pickle=False)) or not np.array_equal(logits.argmax(1),np.load(job/'predictions.npy',allow_pickle=False)):
        raise ValueError('Exact checkpoint forward replay differs')
    return logits


def diagnostics(y,logits):
    p=logits.argmax(1);neg=y==0;pos=y==1;known=y>=0
    return dict(within_source_auc=pair_auc(y,logits[:,1]-logits[:,0]),
        positive_centers=int(pos.sum()),negative_centers=int(neg.sum()),
        positive_blind=bool(pos.any() and not (p[pos]==1).any()),
        negative_blind=bool(neg.any() and not (p[neg]==0).any()),
        constant_known_output=bool(known.any() and len(set(p[known].tolist()))==1))


def run(root,out):
    data=load(root);plan=read(out/'data_plan.json')
    if read(out/'protocol.json')!=PROTOCOL or plan['protocol']!=PROTOCOL or plan['units']!=data['units'] or plan['targets']!=data['y'].tolist() or plan['folds']!=data['folds']:
        raise ValueError('Frozen experiment mapping changed')
    verify(plan['protected'])
    for n,h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n))!=h:raise ValueError('Sealed code changed')
    summaries=[];updates=0
    for seed in PROTOCOL['seeds']:
        for condition in CONDITIONS:
            groups=[];all_rows=[];all_p=[]
            for ordinal,fold in enumerate(plan['folds']):
                tr=fold['training']['add_submitted_candidates'];held=fold['held'];group=fold['group']
                job=out/'jobs'/str(seed)/condition/str(ordinal);job.mkdir(parents=True,exist_ok=True)
                if not (job/'receipt.json').exists():
                    reuse=None
                    baseline=data['baseline']/'jobs'/str(seed)/'add_submitted_candidates'/str(ordinal)
                    old=read(baseline/'receipt.json')
                    if old['train_indices']!=tr or old['held_indices']!=held or old['group']!=group:raise ValueError('Baseline rows differ')
                    if condition==CONDITIONS[0]:
                        for n,h in old['arrays'].items():
                            if sha(baseline/n)!=h:raise ValueError('Baseline arrays differ')
                        fitted={n:np.load(baseline/(n+'.npy'),allow_pickle=False) for n in ('weight','bias','logits','predictions')}
                        fitted.update(initial_sha256=old['initial_sha256'],initial_loss=old['initial_loss'],final_loss=old['final_loss'],steps=0)
                        reuse=str(baseline)
                    else:
                        train_groups=[data['units'][i]['source_group'] for i in tr]
                        fitted=fit_balanced(data['x'][tr],data['y'][tr],data['x'][held],train_groups,seed,condition==CONDITIONS[2])
                        updates+=fitted['steps']
                    if fitted['initial_sha256']!=old['initial_sha256']:raise ValueError('Not paired initialization')
                    names=['weight.npy','bias.npy','logits.npy','predictions.npy']
                    if condition!=CONDITIONS[0]:names.append('sample_weights.npy')
                    for n in names:save_array(job/n,fitted[n[:-4]])
                    write(job/'receipt.json',dict(plan_sha256=sha(out/'data_plan.json'),seed=seed,condition=condition,group=group,
                        train_indices=tr,held_indices=held,arrays={n:sha(job/n) for n in names},
                        initial_sha256=fitted['initial_sha256'],initial_loss=fitted['initial_loss'],final_loss=fitted['final_loss'],
                        final_point_loss=fitted.get('final_point_loss'),final_pair_loss=fitted.get('final_pair_loss'),
                        training_groups=fitted.get('training_groups'),optimizer_steps=fitted['steps'],reuse_source=reuse,
                        pair_weight=PROTOCOL['pair_weight'] if condition==CONDITIONS[2] else 0,
                        independent_test=False,annotation_writes=0,encoder_updates=0))
                logits=replay_job(job,out/'data_plan.json',tr,held,seed,condition,group,data['x'][held])
                pred=logits.argmax(1).astype(np.int64);all_rows+=held;all_p+=pred.tolist()
                groups.append(dict(group=group,cohort=data['units'][held[0]]['cohort'],scores=score(data,held,pred),
                    diagnostic=diagnostics(data['y'][held],logits)))
            scopes={}
            for scope in ('old216','new350','all566'):
                positions=[j for j,i in enumerate(all_rows) if scope=='all566' or data['units'][i]['cohort']==scope]
                selected=[g for g in groups if scope=='all566' or g['cohort']==scope]
                s=score(data,[all_rows[j] for j in positions],np.asarray(all_p,np.int64)[positions])
                b=[g['scores']['windows']['balanced_accuracy'] for g in selected if g['scores']['windows']['balanced_accuracy'] is not None]
                auc=[g['diagnostic']['within_source_auc'] for g in selected if g['diagnostic']['within_source_auc'] is not None]
                s.update(group_macro_balanced_accuracy=float(np.mean(b)),both_class_groups=len(b),total_groups=len(selected),
                    group_macro_auc=float(np.mean(auc)),worst_both_class_balanced_accuracy=float(min(b)),
                    positive_blind_groups=sum(g['diagnostic']['positive_blind'] for g in selected),
                    constant_both_class_groups=sum(g['diagnostic']['constant_known_output'] and g['diagnostic']['within_source_auc'] is not None for g in selected))
                scopes[scope]=s
            summaries.append(dict(seed=seed,condition=condition,scopes=scopes,groups=groups))
            print(dict(seed=seed,condition=condition,all_balanced=scopes['all566']['windows']['balanced_accuracy'],
                group_balanced=scopes['all566']['group_macro_balanced_accuracy'],group_auc=scopes['all566']['group_macro_auc'],
                positive_blind_groups=scopes['all566']['positive_blind_groups']),flush=True)
    jobs=list((out/'jobs').rglob('receipt.json'));total=sum(read(p)['optimizer_steps'] for p in jobs)
    if total!=4800 or len(jobs)!=72:raise ValueError('Job/optimizer accounting differs')
    verify(plan['protected'])
    write(out/'comparison.json',dict(protocol=PROTOCOL,summaries=summaries,optimizer_steps_total=total,new_heads=48,
        scored_jobs=72,reused_heads=24,encoder_updates=0,annotation_writes=0,independent_test=False,
        production_model_modified=False,source_independence_verified=False,new_domain_is_provisional=True,clinical_results=None))
    print(dict(complete=True,optimizer_steps_this_run=updates,optimizer_steps_total=total),flush=True)


def report(out):
    r=read(out/'comparison.json');rows=r['summaries'];names=dict(v52_global_class='v52 기준',
        source_class_equal='원본·상태 균형',source_class_equal_pair='원본·상태 균형 + 원본 내 쌍 비교')
    lines=['# 원본 균형 및 원본 내 파지·비파지 비교학습 v53','',
        '새 제출 답지의 기술 의미와 세션 독립성은 미확정이다. v52 실패를 확인한 뒤 설계한 탐색적 개발 비교이며 독립 검증이 아니다.','',
        '## 고정 방법','',
        '- v52의 새 자료 추가 조건을 기준으로 재사용한다. 같은 566개 중심, 8개 운영상 그룹 제외, 시드 3개, 같은 512→2 선형 분류기와 100회 업데이트다.',
        '- 원본·상태 균형: 학습 원본 각각에 같은 총 가중치를 주고, 원본 안에서는 존재하는 각 상태에 같은 가중치를 준다. 음성만 있는 원본에 가짜 양성을 만들지 않는다.',
        '- 쌍 비교: 같은 학습 원본 안의 양성 점수가 음성 점수보다 높도록 softplus(-(s_pos-s_neg))를 추가한다. 양·음성 있는 원본마다 같은 비중, 계수 0.25를 미리 고정했다.',
        '- 쌍 비교 항은 공통 점수 오프셋에 불변이지만 전체 분류 손실과 실제 영상 배경 전체에 불변인 모델은 아니다. 학습 정답의 오류도 해결하지 못한다.',
        '- 평가 원본의 영상·정답·양성 비율·평균 특징은 손실 계산과 학습 가중치에 사용하지 않는다. 평가 시 정답을 본 임계값 조정, 원본별 보정, 모델 선정은 하지 않는다.',
        '- 원본 내 AUC는 양성 점수와 음성 점수의 순서 진단이다. AUC가 높아도 기본 임계값에서 전부 놓칠 수 있으며 부상 확률 또는 경고 정확도가 아니다.',
        '- 실제 새 분류기 48개, 새 업데이트 4,800회, 기준 분류기 재사용 24개, 채점 작업 72개다. 인코더와 운영 모델은 그대로 보존했다.','',
        '## 같은 평가 범위','',
        '| 범위 | 방법 | 균형 정확도 | 특이도 | 파지 재현율 | 원본 평균 균형 정확도 | 원본 평균 AUC |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for scope in ('old216','new350','all566'):
        for c in CONDITIONS:
            s=[v['scopes'][scope] for v in rows if v['condition']==c]
            vals=[np.mean([v['windows'][k] for v in s]) for k in ('balanced_accuracy','specificity','positive_recall')]
            vals += [np.mean([v[k] for v in s]) for k in ('group_macro_balanced_accuracy','group_macro_auc')]
            lines.append(f'| {scope} | {names[c]} | '+' | '.join(f'{100*v:.2f}%' for v in vals)+' |')
    lines+=['','원본 평균은 양·음성 있는 기존 3개, 신규 4개, 전체 7개를 사용했다. 신규 음성 전용 원본 1개는 AUC·균형 정확도 미산출이며 특이도만 진단한다.','',
        '## 전체 범위의 시드별 실패','',
        '| 시드 | 방법 | 원본 평균 균형 정확도 | 파지 전부 미탐 원본 | 양·음성 원본에서 단일 상태 출력 | 최저 원본 균형 정확도 |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for v in rows:
        s=v['scopes']['all566']
        lines.append(f"| {v['seed']} | {names[v['condition']]} | {100*s['group_macro_balanced_accuracy']:.2f}% | {s['positive_blind_groups']} / 7 | {s['constant_both_class_groups']} / 7 | {100*s['worst_both_class_balanced_accuracy']:.2f}% |")
    lines+=['','## 원본별 확인 (시드 2701)','',
        '| 원본 | 방법 | TN | FP | FN | TP | 원본 내 AUC |', '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for v in rows:
        if v['seed']!=2701:continue
        for g in v['groups']:
            m=g['scores']['windows']['confusion'];a=g['diagnostic']['within_source_auc'];label=g['group']
            lines.append(f"| {label} | {names[v['condition']]} | {m[0][0]} | {m[0][1]} | {m[1][0]} | {m[1][1]} | "+('미산출' if a is None else f'{100*a:.2f}%')+' |')
    lines+=['','## 논문 연결 및 제한','',
        '평균 정확도만으로 그룹별 실패가 가려질 수 있다는 문제의식은 [Sagawa 등의 그룹 이동 연구](https://arxiv.org/abs/1911.08731)를 참고했다. 이번 구현은 고정 가중치 평균 손실이며 최대 그룹 손실을 최적화하는 Group DRO 재현이 아니다.',
        '점수 차이에 대한 로지스틱 쌍 손실은 [Burges 등의 RankNet 논문](https://www.microsoft.com/en-us/research/wp-content/uploads/2005/08/icml_ranking.pdf)의 아이디어를 단순 선형 분류기에 응용했다. 원 논문의 검색 데이터·네트워크·프로토콜 재현이나 BJJ에서 검증된 효과는 아니다.',
        '한 검토자가 AI 후보를 수정한 답지이고 양성 일부의 기술 의미가 미확정이다. 신규 도메인은 BJJ_candidate_unconfirmed를 유지한다. 추가 학습은 제출 정답에 대한 민감도 실험일 뿐 임상·독립 테스트 또는 확인된 힐훅 성능이라고 주장하지 않는다.',
        '선수 ID/관절 소유자, 가림 복원, 회전 토크, 과신전, 부상 확률, 탭-해제 지연 및 실시간 경고는 평가하지 않았다. 겹치는 중심·쌍·클립·시드는 독립 연구 표본 수가 아니다.',
        '방법과 계수는 이번 결과 산출 전에 고정했지만 v52 결과를 본 개발 선택이다. 같은 자료로 반복 비교한 결과를 확증적 우월성으로 제시하지 않는다. 기존 답지·운영 모델과 실패 실험을 보존한다.','']
    text='\n'.join(lines);p=out/'report.md'
    if p.exists() and p.read_text(encoding='utf-8')!=text:raise ValueError('Report changed')
    if not p.exists():p.write_text(text,encoding='utf-8')
    write(out/'result_receipt.json',dict(outputs={n:sha(out/n) for n in ('protocol.json','data_plan.json','comparison.json','report.md')},
        optimizer_steps_total=4800,encoder_updates=0,annotation_writes=0,production_model_modified=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--action',choices=('prepare','run','report'),required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();report(a.output) if a.action=='report' else {'prepare':prepare,'run':run}[a.action](a.root,a.output)
