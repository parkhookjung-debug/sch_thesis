"""Fixed residual spatial attention on a frozen temporal encoder; no contact truth."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from heel_videomae_compare_v54 import load as video_load
from heel_balanced_repeat_v37 import class_weights
from heel_source_balance_v53 import diagnostics
from heel_contrast_ablation_v43 import score
from heel_data_ablation_v40 import verify
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_hook_rgb_probe_v1 import save_array

CONDITIONS=('v54_frozen','head_continued','spatial_query_only','spatial_joint')
PROTOCOL=dict(schema='heel-spatial-attention-v55',conditions=list(CONDITIONS),seeds=[2701,2702,2703],
    steps=100,lr=.01,weight_decay=.01,alpha=.5,dimension=768,tiles=35,
    features='global + 0.5 * sum((attention - uniform) * normalized contextual tile)',
    attention='softmax(dot(tile, zero-initialized query))',
    warm_start='same held-source v54 ordered classifier; new Adam state, NOT uninterrupted continuation',
    split='same complete operational source-group exclusion and added-candidate rows as v52/v54',
    class_weights='known training classes only, N/(2*n_c)',trainable_parameters=dict(v54_frozen=0,
        head_continued=1538,spatial_query_only=768,spatial_joint=2306),
    encoder_updates=0,annotation_writes=0,independent_test=False,threshold_tuning=False,model_selection=False,
    contact_or_joint_owner_validated=False,new_domain_is_provisional=True,clinical_results=None,
    production_model_modified=False,offline_future_context=True,
    paper='https://proceedings.mlr.press/v80/ilse18a.html',
    reproduction='simple dot-query residual attention inspired by attention MIL; NOT original gated MIL network')


def spatial_forward(global_features,tiles,weight,bias,query):
    import torch
    attention=torch.softmax(tiles@query,dim=1)
    shifted=attention-torch.full_like(attention,1/tiles.shape[1])
    delta=torch.bmm(shifted.unsqueeze(1),tiles).squeeze(1)
    return torch.nn.functional.linear(global_features+PROTOCOL['alpha']*delta,weight,bias),attention


def fit(x,tiles,y,held,held_tiles,weight,bias,condition):
    import torch
    if condition not in CONDITIONS[1:]:raise ValueError('Trainable comparison condition required')
    x=np.asarray(x,np.float32);tiles=np.asarray(tiles,np.float32);held=np.asarray(held,np.float32);held_tiles=np.asarray(held_tiles,np.float32)
    if x.shape!=(len(y),768) or tiles.shape!=(len(y),35,768) or held.ndim!=2 or held.shape[1]!=768 or held_tiles.shape!=(len(held),35,768):
        raise ValueError('Matched global/tile features required')
    if any(not np.isfinite(a).all() for a in (x,tiles,held,held_tiles,weight,bias)):raise ValueError('Finite features/initial weights required')
    cw=class_weights(y);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    w=torch.nn.Parameter(torch.from_numpy(weight.copy()),requires_grad=condition!='spatial_query_only')
    b=torch.nn.Parameter(torch.from_numpy(bias.copy()),requires_grad=condition!='spatial_query_only')
    q=torch.nn.Parameter(torch.zeros(768),requires_grad=condition!='head_continued')
    initial=hashlib.sha256(w.detach().numpy().tobytes()+b.detach().numpy().tobytes()+q.detach().numpy().tobytes()).hexdigest()
    xx=torch.from_numpy(x);tt=torch.from_numpy(tiles);yy=torch.from_numpy(y.astype(np.int64));ww=torch.from_numpy(cw)
    params=[p for p in (w,b,q) if p.requires_grad]
    def loss():
        logits=torch.nn.functional.linear(xx,w,b) if condition=='head_continued' else spatial_forward(xx,tt,w,b,q)[0]
        return torch.nn.functional.cross_entropy(logits,yy,weight=ww)
    with torch.no_grad():initial_loss=float(loss())
    opt=torch.optim.Adam(params,lr=PROTOCOL['lr'],weight_decay=PROTOCOL['weight_decay'])
    for _ in range(PROTOCOL['steps']):
        opt.zero_grad();value=loss()
        if not torch.isfinite(value):raise ValueError('Nonfinite training loss')
        value.backward();opt.step()
    with torch.no_grad():
        logits,attention=spatial_forward(torch.from_numpy(held),torch.from_numpy(held_tiles),w,b,q)
        last=float(loss());logits=logits.numpy().copy();attention=attention.numpy().copy()
    return dict(weight=w.detach().numpy().copy(),bias=b.detach().numpy().copy(),query=q.detach().numpy().copy(),
        logits=logits,predictions=logits.argmax(1).astype(np.int64),attention=attention,
        initial_sha256=initial,initial_loss=initial_loss,final_loss=last,train_class_weights=cw.tolist(),
        trainable_parameters=sum(p.numel() for p in params),steps=100)


def replay(x,tiles,weight,bias,query):
    import torch
    torch.set_num_threads(1)
    with torch.no_grad():
        logits,attention=spatial_forward(*[torch.from_numpy(np.asarray(a,np.float32)) for a in (x,tiles,weight,bias,query)])
    return logits.numpy().copy(),attention.numpy().copy()


def load(root,tokens):
    previous=root/'data/derived/two_athlete/heel_videomae_v54'
    data=video_load(root,previous/'features');data['x']=data['features']['videomae_ordered']
    deployment=read(previous/'deployment_receipt.json')
    for n,h in deployment['copied'].items():
        if sha(root/n)!=h:raise ValueError('Deployed v54 changed')
        data['protected'][str(root/n)]=h
    data['protected'][str(previous/'deployment_receipt.json')]=sha(previous/'deployment_receipt.json')
    plan=read(tokens/'method_plan.json');record=read(tokens/'feature_receipt.json')
    if record['inference_plan_sha256']!=sha(tokens/'inference_plan.json') or record['array_sha256']!=sha(tokens/'tiles.npy') or record['global_replay_max_abs_error']>1e-5:
        raise ValueError('Token bank receipt/global replay differs')
    for i,(t,u) in enumerate(zip(plan['tasks'],data['units'])):
        if t['index']!=i or t['key']!=u['reference_set']+'_'+u['key']:raise ValueError('Exact token row mapping required')
    tiles=np.load(tokens/'tiles.npy',allow_pickle=False)
    if len(plan['tasks'])!=566 or tiles.shape!=(566,35,768) or not np.isfinite(tiles).all() or not np.allclose(np.linalg.norm(tiles,axis=-1),1,atol=1e-5):
        raise ValueError('Complete normalized token bank required')
    for p in tokens.rglob('*'):
        if p.is_file():data['protected'][str(p.resolve())]=sha(p)
    data['tiles']=tiles;data['previous']=previous/'comparison'
    verify(data['protected']);return data


def prepare(root,tokens,out):
    data=load(root,tokens);out.mkdir(parents=True,exist_ok=True)
    code={Path(p).name:h for p,h in data['protected'].items() if Path(p).parent==Path(__file__).parent}
    for n in ('heel_spatial_attention_v55.py','heel_spatial_tokens_v55.py','heel_videomae_compare_v54.py',
        'heel_source_balance_v53.py','heel_source_ablation_v52.py','heel_contrast_ablation_v43.py','heel_balanced_repeat_v37.py'):
        code[n]=sha(Path(__file__).with_name(n))
    write(out/'protocol.json',PROTOCOL)
    write(out/'data_plan.json',dict(protocol=PROTOCOL,units=data['units'],targets=data['y'].tolist(),folds=data['folds'],
        revision=data['revision'],code_sha256=code,protected={p:h for p,h in data['protected'].items() if Path(p).parent!=Path(__file__).parent},
        expected_optimizer_steps=7200,expected_new_heads=72,expected_scored_jobs=96))
    print(dict(prepared=True,windows=566,new_heads=72,optimizer_steps_expected=7200),flush=True)


def run(root,tokens,out):
    data=load(root,tokens);plan=read(out/'data_plan.json')
    if plan['protocol']!=PROTOCOL or read(out/'protocol.json')!=PROTOCOL or plan['units']!=data['units'] or plan['targets']!=data['y'].tolist() or plan['folds']!=data['folds']:
        raise ValueError('Frozen comparison mapping changed')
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
                base=data['previous']/'jobs'/str(seed)/'videomae_ordered'/str(ordinal);old=read(base/'receipt.json')
                if old['train_indices']!=tr or old['held_indices']!=held or old['group']!=group:raise ValueError('Warm start rows differ')
                for n,h in old['arrays'].items():
                    if sha(base/n)!=h:raise ValueError('Warm start changed')
                if not (job/'receipt.json').exists():
                    w=np.load(base/'weight.npy',allow_pickle=False);b=np.load(base/'bias.npy',allow_pickle=False)
                    if condition==CONDITIONS[0]:
                        logits,attention=replay(data['x'][held],data['tiles'][held],w,b,np.zeros(768,np.float32))
                        if not np.array_equal(logits,np.load(base/'logits.npy',allow_pickle=False)):raise ValueError('Zero-query baseline is not exact')
                        fitted=dict(weight=w,bias=b,query=np.zeros(768,np.float32),logits=logits,predictions=logits.argmax(1).astype(np.int64),attention=attention,
                            initial_sha256=hashlib.sha256(w.tobytes()+b.tobytes()+np.zeros(768,np.float32).tobytes()).hexdigest(),initial_loss=None,final_loss=None,
                            train_class_weights=old['train_class_weights'],trainable_parameters=0,steps=0)
                    else:
                        fitted=fit(data['x'][tr],data['tiles'][tr],data['y'][tr],data['x'][held],data['tiles'][held],w,b,condition)
                        updates+=fitted['steps']
                        paired=read(out/'jobs'/str(seed)/CONDITIONS[0]/str(ordinal)/'receipt.json')
                        if fitted['initial_sha256']!=paired['initial_sha256']:raise ValueError('Warm start not paired')
                    names=('weight.npy','bias.npy','query.npy','logits.npy','predictions.npy','attention.npy')
                    for n in names:save_array(job/n,fitted[n[:-4]])
                    write(job/'receipt.json',dict(plan_sha256=sha(out/'data_plan.json'),seed=seed,condition=condition,group=group,
                        train_indices=tr,held_indices=held,arrays={n:sha(job/n) for n in names},warm_start=str(base),
                        initial_sha256=fitted['initial_sha256'],initial_loss=fitted['initial_loss'],final_loss=fitted['final_loss'],
                        train_class_weights=fitted['train_class_weights'],trainable_parameters=fitted['trainable_parameters'],optimizer_steps=fitted['steps'],
                        encoder_updates=0,annotation_writes=0,independent_test=False,contact_ground_truth=False))
                r=read(job/'receipt.json')
                expected=dict(plan_sha256=sha(out/'data_plan.json'),seed=seed,condition=condition,group=group,train_indices=tr,held_indices=held)
                if any(r[k]!=v for k,v in expected.items()) or any(sha(job/n)!=h for n,h in r['arrays'].items()):raise ValueError('Job identity differs')
                logits,attention=replay(data['x'][held],data['tiles'][held],*[np.load(job/(n+'.npy'),allow_pickle=False) for n in ('weight','bias','query')])
                if not np.array_equal(logits,np.load(job/'logits.npy')) or not np.array_equal(attention,np.load(job/'attention.npy')) or not np.array_equal(logits.argmax(1),np.load(job/'predictions.npy')):
                    raise ValueError('Exact head/attention replay differs')
                pred=logits.argmax(1).astype(np.int64);all_rows+=held;all_p+=pred.tolist()
                groups.append(dict(group=group,cohort=data['units'][held[0]]['cohort'],scores=score(data,held,pred),diagnostic=diagnostics(data['y'][held],logits),
                    mean_max_tile_weight=float(attention.max(1).mean()),mean_attention_entropy=float(-(attention*np.log(np.maximum(attention,1e-30))).sum(1).mean())))
            scopes={}
            for scope in ('old216','new350','all566'):
                positions=[j for j,i in enumerate(all_rows) if scope=='all566' or data['units'][i]['cohort']==scope]
                selected=[g for g in groups if scope=='all566' or g['cohort']==scope]
                s=score(data,[all_rows[j] for j in positions],np.asarray(all_p,np.int64)[positions])
                values=[g['scores']['windows']['balanced_accuracy'] for g in selected if g['scores']['windows']['balanced_accuracy'] is not None]
                s.update(group_macro_balanced_accuracy=float(np.mean(values)),both_class_groups=len(values),total_groups=len(selected),
                    positive_blind_groups=sum(g['diagnostic']['positive_blind'] for g in selected))
                scopes[scope]=s
            summaries.append(dict(seed=seed,condition=condition,groups=groups,scopes=scopes))
            s=scopes['all566'];print(dict(seed=seed,condition=condition,balanced=s['windows']['balanced_accuracy'],
                group_balanced=s['group_macro_balanced_accuracy'],recall=s['windows']['positive_recall'],positive_blind=s['positive_blind_groups']),flush=True)
    jobs=list((out/'jobs').rglob('receipt.json'));total=sum(read(p)['optimizer_steps'] for p in jobs)
    if total!=7200 or len(jobs)!=96:raise ValueError('Optimizer/job accounting differs')
    verify(plan['protected'])
    write(out/'comparison.json',dict(protocol=PROTOCOL,summaries=summaries,new_heads=72,reused_heads=24,scored_jobs=96,
        optimizer_steps_total=total,encoder_updates=0,annotation_writes=0,production_model_modified=False,independent_test=False))
    print(dict(complete=True,optimizer_steps_this_run=updates,optimizer_steps_total=total),flush=True)


def report(out):
    r=read(out/'comparison.json');rows=r['summaries'];names=dict(v54_frozen='v54 영상 기준',head_continued='분류기 추가 학습',
        spatial_query_only='공간 가중치만 학습',spatial_joint='공간 가중치 + 분류기 학습')
    lines=['# 공간 토큰 잔차 attention 비교 v55','',
        '제출 답지 기반 탐색적 개발 실험이다. 기술 의미 및 신규 도메인·촬영 세션 독립성은 미확정이고 부상 예방 성능은 검증하지 않았다.','',
        '## 방법','',
        '- 관절 기반 crop 대신, 같은 VideoMAE의 문맥 토큰을 시간 평균하고 인접 2x2 공간 패치를 합쳤다. 전체 화면의 7x7 타일 중 영상 영역과 겹치는 35개를 사용했다.',
        '- 인코더는 고정했다. 영상 입력은 기존 224px이며 추가 확대나 해상도 개선이 아니다. 주목 영역은 손·뒤꿈치 접촉 정답 또는 선수·관절 소유자 증거가 아니다.',
        '- attention의 균등 가중치를 뺀 공간 잔차를 기존 영상 특징에 계수 0.5로 추가했다. query=0이면 기존 특징과 출력이 정확히 같다.',
        '- 각 원본 제외 모델의 v54 가중치에서 시작했다. 새 Adam 상태로 100회 학습한다. v54의 optimizer 상태를 이어받은 연속 학습은 아니다.',
        '- 기존 그대로 / 분류기만 추가 학습 / 공간 가중치만 학습 / 공간+분류기 학습을 비교했다. 분류기 추가 학습 대조로 단순 추가 업데이트와 공간 변화 효과를 구분한다.',
        '- 같은 566개 중심, 같은 학습·평가 행, 시드 3개다. 모든 조건에서 평가 원본 전체를 학습에서 제외했다. 임계값 조정과 모델 선정은 하지 않는다.',
        '- 학습 파라미터는 각각 0, 1538, 768, 2306개로 차이가 있다. 복잡한 gated MIL 네트워크나 기존 논문의 원 실험 재현이 아니다.',
        '- 새 분류기/attention 조합 72개, 새 비교 optimizer 업데이트 7200회, 기존 모델 재사용 24개, 채점 작업 96개다. 고정 인코더 566창과 반복 검사 2창을 추론했다.','',
        '## 시드 3개 평균','',
        '| 범위 | 방법 | 균형 정확도 | 특이도 | 파지 재현율 | 원본 평균 균형 정확도 |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for scope in ('old216','new350','all566'):
        for c in CONDITIONS:
            s=[v['scopes'][scope] for v in rows if v['condition']==c]
            values=[np.mean([v['windows'][k] for v in s]) for k in ('balanced_accuracy','specificity','positive_recall')]
            values.append(np.mean([v['group_macro_balanced_accuracy'] for v in s]))
            lines.append(f'| {scope} | {names[c]} | '+' | '.join(f'{100*v:.2f}%' for v in values)+' |')
    lines+=['','원본 평균은 양·음성 있는 기존 3개, 신규 4개, 혼합 7개를 사용한다. 음성 전용 1개는 균형 정확도·파지 재현율 미산출이다.','',
        '## 시드별 전체 미탐','', '| 시드 | 방법 | 원본 평균 | 파지 재현율 | 파지 전부 미탐 원본 |',
        '| --- | --- | ---: | ---: | ---: |']
    for v in rows:
        s=v['scopes']['all566'];lines.append(f"| {v['seed']} | {names[v['condition']]} | {100*s['group_macro_balanced_accuracy']:.2f}% | {100*s['windows']['positive_recall']:.2f}% | {s['positive_blind_groups']} / 7 |")
    lines+=['','## 논문 연결과 제한','',
        '[Attention-based Deep Multiple Instance Learning, ICML 2018](https://proceedings.mlr.press/v80/ilse18a.html)의 영역 가중 집계 아이디어를 단순 dot-query 잔차로 응용했다. 원 논문의 구조·데이터·효과 재현은 아니다.',
        'attention은 예측에 사용하는 내부 가중치이며 물리적인 접촉이나 인과 설명을 검증하지 않는다. 배경·도복에 주목할 수 있고 가려진 부위를 복원하지 않는다. 양성 일부의 의미가 논쟁적인 답지 오류도 해결하지 못한다.',
        '별도 짧은 재확인 화면은 기존 표시를 제안으로 복사한 새 버전이다. 이번 학습에는 새 재확인 결과를 반영하지 않았다. 기존 제출 답지를 자동 덮어쓰지 않는다.',
        '전체 566은 BJJ와 미확정 후보 혼합이다. 8개 독립 선수·체육관·촬영 세션이 확인된 것이 아니며 겹치는 창·타일·클립·시드는 독립 사례 수가 아니다.',
        '기존 결과를 보고 설계한 반복 개발 비교다. 독립·맹검 평가, 통계적 우월성, 부상 확률·회전 토크·과신전, 선수 ID/하체 소유자, 실시간 경고 및 탭-해제 지연을 입증하지 않는다. 후보를 자동 승격하지 않는다.','']
    content='\n'.join(lines);path=out/'report.md'
    if path.exists() and path.read_text(encoding='utf-8')!=content:raise ValueError('Report changed')
    if not path.exists():path.write_text(content,encoding='utf-8')
    write(out/'result_receipt.json',dict(outputs={n:sha(out/n) for n in ('protocol.json','data_plan.json','comparison.json','report.md')},
        optimizer_steps_total=7200,encoder_updates=0,annotation_writes=0,production_model_modified=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--tokens',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--action',choices=('prepare','run','report'),required=True);a=p.parse_args()
    report(a.output) if a.action=='report' else {'prepare':prepare,'run':run}[a.action](a.root,a.tokens,a.output)
