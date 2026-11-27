"""Fixed frozen-video feature comparison on the complete v52 held-source scope."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from heel_source_balance_v53 import load as base_load,diagnostics,replay_job
from heel_source_ablation_v52 import forward
from heel_contrast_ablation_v43 import score
from heel_balanced_repeat_v37 import class_weights
from heel_data_ablation_v40 import verify
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_hook_rgb_probe_v1 import save_array
from heel_videomae_prepare_v54 import VARIANTS

CONDITIONS=('v52_frame_mean',*VARIANTS)
PROTOCOL=dict(schema='heel-videomae-comparison-v54',conditions=list(CONDITIONS),seeds=[2701,2702,2703],
    steps=100,lr=.01,weight_decay=.01,class_weights='training known class counts only, N/(2*n_c)',
    source_split='same complete operational group exclusion as v52; added-candidate training rows',
    dimensions=dict(v52_frame_mean=512,videomae_ordered=768,videomae_static_center=768),
    parameters=dict(v52_frame_mean=1026,videomae_ordered=1538,videomae_static_center=1538),
    capacity_difference_disclosed=True,encoder_updates=0,annotation_writes=0,
    independent_test=False,production_model_modified=False,threshold_tuning=False,model_selection=False,
    offline_future_context=True,new_domain_is_provisional=True,clinical_results=None,
    study='exploratory feature replacement after v53 failures, not independent or official benchmark reproduction')


def fit(x,y,h,seed):
    import torch
    w=class_weights(y);x=np.asarray(x,np.float32);h=np.asarray(h,np.float32)
    if x.ndim!=2 or h.ndim!=2 or x.shape[0]!=len(y) or x.shape[1]!=h.shape[1] or x.shape[1] not in (512,768) or not np.isfinite(x).all() or not np.isfinite(h).all():
        raise ValueError('Finite matching feature dimensions required')
    torch.set_num_threads(1);torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    model=torch.nn.Linear(x.shape[1],2);xx=torch.from_numpy(x);yy=torch.from_numpy(y.astype(np.int64));hh=torch.from_numpy(h);ww=torch.from_numpy(w)
    initial=hashlib.sha256(model.weight.detach().numpy().tobytes()+model.bias.detach().numpy().tobytes()).hexdigest()
    def loss():return torch.nn.functional.cross_entropy(model(xx),yy,weight=ww)
    with torch.no_grad():start=float(loss())
    opt=torch.optim.Adam(model.parameters(),lr=PROTOCOL['lr'],weight_decay=PROTOCOL['weight_decay'])
    for _ in range(PROTOCOL['steps']):
        opt.zero_grad();l=loss()
        if not torch.isfinite(l):raise ValueError('Nonfinite training loss')
        l.backward();opt.step()
    with torch.no_grad():logits=model(hh).numpy().copy();last=float(loss())
    return dict(weight=model.weight.detach().numpy().copy(),bias=model.bias.detach().numpy().copy(),
        logits=logits,predictions=logits.argmax(1).astype(np.int64),initial_sha256=initial,
        initial_loss=start,final_loss=last,train_class_weights=w.tolist(),steps=100)


def load(root,features):
    data=base_load(root);method=read(features/'method_plan.json');record=read(features/'feature_receipt.json')
    if len(method['tasks'])!=len(data['units']):raise ValueError('Exact complete sample scope required')
    for i,(t,u) in enumerate(zip(method['tasks'],data['units'])):
        if t['index']!=i or t['key']!=u['reference_set']+'_'+u['key'] or t['source_group']!=u['source_group']:
            raise ValueError('Video feature mapping differs')
    if record['inference_plan_sha256']!=sha(features/'inference_plan.json'):raise ValueError('Inference receipt differs')
    data['features']={CONDITIONS[0]:data['x']}
    for v in VARIANTS:
        p=features/(v+'.npy');r=record['variants'][v]
        if sha(p)!=r['array_sha256'] or r['repeat_max_abs_error'] is None or r['repeat_max_abs_error']>1e-5:
            raise ValueError('Feature/repeat identity differs')
        a=np.load(p,allow_pickle=False)
        if a.shape!=(566,768) or not np.isfinite(a).all() or not np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-5):
            raise ValueError('Unit-normalized video features required')
        data['features'][v]=a
    for p in features.rglob('*'):
        if p.is_file():data['protected'][str(p.resolve())]=sha(p)
    data['protected'].update(method['protected'])
    verify(data['protected']);return data


def prepare(root,features,out):
    data=load(root,features);out.mkdir(parents=True,exist_ok=True)
    code={Path(p).name:h for p,h in data['protected'].items() if Path(p).parent==Path(__file__).parent}
    for n in ('heel_videomae_compare_v54.py','heel_source_balance_v53.py','heel_source_ablation_v52.py',
        'heel_contrast_ablation_v43.py','heel_balanced_repeat_v37.py','heel_binary_core_v36.py'):
        code[n]=sha(Path(__file__).with_name(n))
    write(out/'protocol.json',PROTOCOL)
    write(out/'data_plan.json',dict(protocol=PROTOCOL,units=data['units'],targets=data['y'].tolist(),folds=data['folds'],
        revision=data['revision'],protected={p:h for p,h in data['protected'].items() if Path(p).parent!=Path(__file__).parent},
        code_sha256=code,expected_new_heads=48,expected_optimizer_steps=4800,expected_scored_jobs=72))
    print(dict(prepared=True,native_windows=566,new_heads=48,optimizer_steps_expected=4800),flush=True)


def run(root,features,out):
    data=load(root,features);plan=read(out/'data_plan.json')
    if plan['protocol']!=PROTOCOL or read(out/'protocol.json')!=PROTOCOL or plan['units']!=data['units'] or plan['targets']!=data['y'].tolist() or plan['folds']!=data['folds']:
        raise ValueError('Sealed rows/protocol changed')
    verify(plan['protected'])
    for n,h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n))!=h:raise ValueError('Sealed comparison code changed')
    summaries=[];updates=0
    for seed in PROTOCOL['seeds']:
        for condition in CONDITIONS:
            x=data['features'][condition];groups=[];all_rows=[];all_p=[]
            for ordinal,fold in enumerate(plan['folds']):
                tr=fold['training']['add_submitted_candidates'];held=fold['held'];group=fold['group']
                job=out/'jobs'/str(seed)/condition/str(ordinal);job.mkdir(parents=True,exist_ok=True)
                if not (job/'receipt.json').exists():
                    reuse=None
                    if condition==CONDITIONS[0]:
                        old=data['baseline']/'jobs'/str(seed)/'add_submitted_candidates'/str(ordinal);r=read(old/'receipt.json')
                        if r['train_indices']!=tr or r['held_indices']!=held or r['group']!=group:raise ValueError('Baseline mapping differs')
                        for n,h in r['arrays'].items():
                            if sha(old/n)!=h:raise ValueError('Baseline array differs')
                        fitted={n:np.load(old/(n+'.npy'),allow_pickle=False) for n in ('weight','bias','logits','predictions')}
                        fitted.update(initial_sha256=r['initial_sha256'],initial_loss=r['initial_loss'],final_loss=r['final_loss'],train_class_weights=r['train_class_weights'],steps=0)
                        reuse=str(old)
                    else:
                        fitted=fit(x[tr],data['y'][tr],x[held],seed);updates+=fitted['steps']
                        if condition==VARIANTS[1]:
                            ordered=read(out/'jobs'/str(seed)/VARIANTS[0]/str(ordinal)/'receipt.json')
                            if fitted['initial_sha256']!=ordered['initial_sha256']:raise ValueError('Same-width order controls not paired')
                    names=('weight.npy','bias.npy','logits.npy','predictions.npy')
                    for n in names:save_array(job/n,fitted[n[:-4]])
                    write(job/'receipt.json',dict(plan_sha256=sha(out/'data_plan.json'),seed=seed,condition=condition,group=group,
                        train_indices=tr,held_indices=held,arrays={n:sha(job/n) for n in names},initial_sha256=fitted['initial_sha256'],
                        initial_loss=fitted['initial_loss'],final_loss=fitted['final_loss'],train_class_weights=fitted['train_class_weights'],
                        optimizer_steps=fitted['steps'],reuse_source=reuse,dimension=x.shape[1],parameters=2*x.shape[1]+2,
                        encoder_updates=0,annotation_writes=0,independent_test=False))
                logits=replay_job(job,out/'data_plan.json',tr,held,seed,condition,group,x[held])
                pred=logits.argmax(1).astype(np.int64);all_rows+=held;all_p+=pred.tolist()
                groups.append(dict(group=group,cohort=data['units'][held[0]]['cohort'],scores=score(data,held,pred),diagnostic=diagnostics(data['y'][held],logits)))
            scopes={}
            for scope in ('old216','new350','all566'):
                positions=[j for j,i in enumerate(all_rows) if scope=='all566' or data['units'][i]['cohort']==scope]
                selected=[g for g in groups if scope=='all566' or g['cohort']==scope]
                s=score(data,[all_rows[j] for j in positions],np.asarray(all_p,np.int64)[positions])
                b=[g['scores']['windows']['balanced_accuracy'] for g in selected if g['scores']['windows']['balanced_accuracy'] is not None]
                auc=[g['diagnostic']['within_source_auc'] for g in selected if g['diagnostic']['within_source_auc'] is not None]
                s.update(group_macro_balanced_accuracy=float(np.mean(b)),group_macro_auc=float(np.mean(auc)),both_class_groups=len(b),total_groups=len(selected),
                    positive_blind_groups=sum(g['diagnostic']['positive_blind'] for g in selected),
                    constant_both_class_groups=sum(g['diagnostic']['constant_known_output'] and g['diagnostic']['within_source_auc'] is not None for g in selected))
                scopes[scope]=s
            summaries.append(dict(seed=seed,condition=condition,groups=groups,scopes=scopes))
            s=scopes['all566'];print(dict(seed=seed,condition=condition,balanced=s['windows']['balanced_accuracy'],
                group_balanced=s['group_macro_balanced_accuracy'],recall=s['windows']['positive_recall'],positive_blind=s['positive_blind_groups']),flush=True)
    jobs=list((out/'jobs').rglob('receipt.json'));total=sum(read(p)['optimizer_steps'] for p in jobs)
    if total!=4800 or len(jobs)!=72:raise ValueError('Optimizer/job accounting differs')
    verify(plan['protected'])
    write(out/'comparison.json',dict(protocol=PROTOCOL,summaries=summaries,new_heads=48,reused_heads=24,scored_jobs=72,
        optimizer_steps_total=total,encoder_updates=0,annotation_writes=0,production_model_modified=False,independent_test=False))
    print(dict(complete=True,optimizer_steps_this_run=updates,optimizer_steps_total=total),flush=True)


def report(out):
    r=read(out/'comparison.json');rows=r['summaries']
    names=dict(v52_frame_mean='ResNet-18 시간 평균',videomae_ordered='VideoMAE 순서 유지',videomae_static_center='VideoMAE 중심 반복')
    lines=['# 논문 기반 영상 특징 교체 비교 v54','',
        '원본 제외 개발 비교다. 신규 양성의 기술 의미와 촬영 세션 독립성이 미확정이고 단일 검토자가 AI 제안을 수정했다. 독립 성능이나 부상 예방 검증이 아니다.','',
        '## 방법과 대조','',
        '- 같은 v52 중심 566개, 학습 행, 전체 원본 제외 분할과 시드 3개다. 삼보 보조 자료는 제외했다.',
        '- 공개 MCG-NJU/videomae-base-finetuned-ssv2, 고정 커밋 e3f23b7a9bcc6f6b0bbf44da097c0f94548c6ec5, 게시 LFS SHA-256 일치 가중치를 사용했다.',
        '- CC BY-NC 4.0 게시 모델이다. 이번에는 비상업 연구 비교만 수행했고 상업 배포 허용으로 해석하지 않는다.',
        '- VideoMAE 인코더와 fc_norm은 고정했다. 원래 174개 SSv2 분류기의 출력을 힐훅 정답으로 사용하지 않는다. 평균 토큰 특징 768차원만 추출했다.',
        '- 기존 네이티브 16프레임/1.28초 창과 전체 화면 letterbox224를 사용했다. 공식 TSN 균등 표집·센터 크롭·멀티뷰 평가 재현이 아니다. 중심 이후 프레임도 쓰는 오프라인 분석이다.',
        '- 순서 유지와 중심 프레임 16회 반복을 같은 인코더로 비교했다. 같은 차원에서 초기화를 짝지었다. 반복 프레임은 실제 시간 변화가 없는 입력 대조이지 단일 프레임 포즈 모델이 아니다.',
        '- 선형 분류기 100회, Adam lr=0.01/weight decay=0.01, 학습 행에서 계산한 클래스 비중을 고정했다. 평가 원본 정답으로 임계값을 바꾸지 않았다.',
        '- 기존 입력 512차원/1,026 파라미터, 영상 입력 768차원/1,538 파라미터로 용량 차이가 있다. 새 모델 효과를 시간 정보만의 인과 효과라고 주장하지 않는다.',
        '- 새 분류기 48개, 비교 학습 업데이트 4,800회, 기준 24개 재사용, 채점 72작업이다. 특징 추론 1,132개와 같은 배치 반복 검사 4개, 인코더 업데이트 0회다.',
        '- 첫 로드는 구형 q_bias/v_bias 키와 신형 라이브러리의 키 차이로 중단했다. 실패 준비 기록을 별도로 보존하고 24개 키의 값 보존 대응 후 완전 strict 로드를 수행했다. 누락 값을 무작위 초기화하지 않았다.','',
        '## 같은 범위 결과: 시드 3개 평균','',
        '| 범위 | 입력 | 균형 정확도 | 특이도 | 파지 재현율 | 원본 평균 균형 정확도 | 원본 평균 AUC |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for scope in ('old216','new350','all566'):
        for c in CONDITIONS:
            s=[v['scopes'][scope] for v in rows if v['condition']==c]
            values=[np.mean([v['windows'][k] for v in s]) for k in ('balanced_accuracy','specificity','positive_recall')]
            values+=[np.mean([v[k] for v in s]) for k in ('group_macro_balanced_accuracy','group_macro_auc')]
            lines.append(f'| {scope} | {names[c]} | '+' | '.join(f'{100*v:.2f}%' for v in values)+' |')
    lines+=['','원본 평균은 양·음성이 있는 기존 3개, 신규 4개, 혼합 7개로 계산했다. 신규 음성 전용 1개는 AUC/균형 정확도 미산출이다. 8개가 독립 세션으로 확인된 것은 아니다.','',
        '## 시드별 전체 미탐 진단','',
        '| 시드 | 입력 | 원본 평균 균형 정확도 | 파지 재현율 | 파지 전부 미탐 원본 | 양·음성 원본 단일 상태 출력 |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for v in rows:
        s=v['scopes']['all566'];lines.append(f"| {v['seed']} | {names[v['condition']]} | {100*s['group_macro_balanced_accuracy']:.2f}% | {100*s['windows']['positive_recall']:.2f}% | {s['positive_blind_groups']} / 7 | {s['constant_both_class_groups']} / 7 |")
    lines+=['','## 논문 연결 및 제한','',
        '[VideoMAE, NeurIPS 2022](https://arxiv.org/abs/2203.12602)는 마스킹 영상 사전학습을 다룬다. 이번에는 이미 사전학습·SSv2 미세학습된 인코더를 고정 사용했다. 우리 자료로 자기지도 사전학습을 실행한 것이 아니다.',
        '[DINOv2](https://arxiv.org/abs/2304.07193), [DINOv3](https://arxiv.org/abs/2508.10104), [접촉·상태 기반 행동 연구](https://openaccess.thecvf.com/content/WACV2024/html/Shiota_Egocentric_Action_Recognition_by_Capturing_Hand-Object_Contact_and_Object_State_WACV_2024_paper.html)도 검토했다. 이 논문들의 다른 데이터셋 점수를 BJJ의 인식률로 가져오지 않는다. DINOv3는 공식 접근 승인 문제로 실행하지 않았다. 접촉 연구의 1인칭 손-물체 환경은 3인칭 밀착 두 선수 환경과 다르다.',
        '특징 변경은 손-뒤꿈치 접촉 위치, 선수 ID, 관절 소유자나 가린 관절의 복원을 검증하지 않는다. 기술 의미 미확정 답지의 오류도 해결하지 못한다.',
        '전체 566 점수는 BJJ와 미확정 후보 혼합이며 확인된 BJJ 일반화 정확도가 아니다. 겹치는 창·클립·시드는 독립 연구 표본 수가 아니다.',
        '같은 개발 자료를 반복 사용한 방법 선택이다. 통계적 우월성, 실시간 경고, 토크·과신전·부상 확률, 탭-해제 지연을 주장하지 않는다. 사람 답지 및 기존 운영 모델은 보존하며 후보를 자동 승격하지 않는다.','']
    content='\n'.join(lines);path=out/'report.md'
    if path.exists() and path.read_text(encoding='utf-8')!=content:raise ValueError('Report changed')
    if not path.exists():path.write_text(content,encoding='utf-8')
    write(out/'result_receipt.json',dict(outputs={n:sha(out/n) for n in ('protocol.json','data_plan.json','comparison.json','report.md')},
        optimizer_steps_total=4800,encoder_updates=0,annotation_writes=0,production_model_modified=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--features',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--action',choices=('prepare','run','report'),required=True);a=p.parse_args()
    report(a.output) if a.action=='report' else {'prepare':prepare,'run':run}[a.action](a.root,a.features,a.output)
