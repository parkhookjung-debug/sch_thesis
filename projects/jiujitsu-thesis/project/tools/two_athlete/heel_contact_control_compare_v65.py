"""Same-window same-size spatial controls for the prior temporal ROI comparison."""
import argparse
from pathlib import Path
import numpy as np
from heel_contact_compare_v64 import load as base_load
from heel_contact_controls_v65 import METHOD, VARIANTS, check_plan, control_box
from heel_contact_infer_v64 import representations
from heel_binary_core_v36 import metrics
from heel_contrast_ablation_v43 import score
from heel_data_ablation_v40 import verify
from heel_dino_rank_v61 import scope_scores
from heel_hook_rgb_probe_v1 import save_array
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_source_ablation_v52 import forward
from heel_source_balance_v53 import diagnostics
from heel_videomae_compare_v54 import fit

REUSED=('global_baseline','contact_roi','global_plus_contact')
CONDITIONS=(*REUSED,'center_roi','offset_roi','global_plus_center','global_plus_offset')
PROTOCOL=dict(schema='heel-matched-contact-controls-v65',conditions=list(CONDITIONS),seeds=[2701,2702,2703],method=METHOD,
    steps=100,lr=.01,weight_decay=.01,dimensions=768,parameters=1538,
    split='same eight complete source exclusions and same added-candidate training rows as v64',
    availability='same 176 local/390 exact-global feature fallback rows in every crop arm',
    primary='contact candidate vs matched spatial controls; source macro balanced accuracy plus new350 recall/specificity',
    expected_new_heads=96,expected_reused_heads=72,expected_jobs=168,expected_updates=9600,
    negative_control_truth=False,source_tuning=False,threshold_tuning=False,model_selection=False,
    encoder_updates=0,new_pose_frames=0,annotation_writes=0,production_model_modified=False,
    independent_test=False,offline_future_context=True,new_domain_is_provisional=True,
    feature_fallback_not_prediction_fallback=True,contact_accuracy=None,owner_accuracy=None,clinical_results=None,
    references=['https://arxiv.org/abs/2203.12602'],official_reproduction=False)


def load(root,features):
    old=root/'data/derived/two_athlete/heel_contact_v64'; data=base_load(root,old/'features')
    for p,h in read(old/'deployment_receipt.json')['copied'].items():
        if sha(root/p)!=h: raise ValueError('Frozen v64 deployment differs')
        data['protected'][str(root/p)]=h
    data['protected'][str(old/'deployment_receipt.json')]=sha(old/'deployment_receipt.json')
    plan=check_plan(features); receipt=read(features/'feature_receipt.json')
    if read(features/'comparison_protocol.json')!=PROTOCOL or receipt['inference_plan_sha256']!=sha(features/'inference_plan.json') or receipt['mask_sha256']!=sha(features/'mask.npy'):
        raise ValueError('Sealed control feature identity differs')
    if not np.array_equal(data['mask'],np.load(features/'mask.npy',allow_pickle=False)): raise ValueError('Matched availability required')
    regions=read(old/'features/regions.json')
    if len(plan['tasks'])!=566 or len(plan['controls'])!=566: raise ValueError('Complete scope required')
    for i,(u,t,c,r) in enumerate(zip(data['units'],plan['tasks'],plan['controls'],regions)):
        if t['index']!=i or c['index']!=i or t['key']!=u['reference_set']+'_'+u['key'] or c['key']!=t['key'] or c['available']!=r['available'] or c['original_bounds']!=r['bounds']:
            raise ValueError('Control/source mapping differs')
        if c['available'] and any(c['boxes'][v]!=control_box(r['bounds'],v) for v in VARIANTS): raise ValueError('Matched size or deterministic location differs')
    for variant in VARIANTS:
        r=receipt['variants'][variant]
        if r['array_sha256']!=sha(features/f'{variant}.npy') or r['repeat_max_abs_error'] is None or r['repeat_max_abs_error']>1e-5: raise ValueError('Control feature verification differs')
        arms=representations(data['features']['global_baseline'],np.load(features/f'{variant}.npy',allow_pickle=False),data['mask'])
        data['features'][variant+'_roi']=arms['contact_roi']; data['features']['global_plus_'+variant]=arms['global_plus_contact']
    for p in features.rglob('*'):
        if p.is_file(): data['protected'][str(p.resolve())]=sha(p)
    data['protected'].update(plan['protected']); data['control_baseline']=old/'comparison'; verify(data['protected']); return data


def prepare(root,features,out):
    data=load(root,features); out.mkdir(parents=True,exist_ok=True)
    code={Path(p).name:h for p,h in data['protected'].items() if Path(p).parent==Path(__file__).parent}
    for n in ('heel_contact_control_compare_v65.py','heel_contact_controls_v65.py','heel_contact_compare_v64.py','heel_contact_infer_v64.py','heel_dino_rank_v61.py','heel_contrast_ablation_v43.py'):
        code[n]=sha(Path(__file__).with_name(n))
    write(out/'plan.json',dict(protocol=PROTOCOL,units=data['units'],targets=data['y'].tolist(),folds=data['folds'],code_sha256=code,
        protected={p:h for p,h in data['protected'].items() if Path(p).parent!=Path(__file__).parent}))
    print(dict(prepared=True,new_heads=96,reused_heads=72,expected_updates=9600),flush=True)


def run(root,features,out):
    data=load(root,features); plan=read(out/'plan.json')
    if plan['protocol']!=PROTOCOL or plan['units']!=data['units'] or plan['targets']!=data['y'].tolist() or plan['folds']!=data['folds']: raise ValueError('Sealed comparison differs')
    verify(plan['protected'])
    for n,h in plan['code_sha256'].items():
        if sha(Path(__file__).with_name(n))!=h: raise ValueError('Sealed code differs')
    summaries=[]; updates=0
    for seed in PROTOCOL['seeds']:
        for condition in CONDITIONS:
            x=data['features'][condition]; groups=[]; rows=[]; predictions=[]
            for ordinal,fold in enumerate(data['folds']):
                tr=fold['training']['add_submitted_candidates']; held=fold['held']; group=fold['group']
                job=out/'jobs'/str(seed)/condition/str(ordinal); job.mkdir(parents=True,exist_ok=True)
                identity=dict(plan_sha256=sha(out/'plan.json'),seed=seed,condition=condition,group=group,train_indices=tr,held_indices=held)
                if not (job/'receipt.json').exists():
                    old=data['control_baseline']/'jobs'/str(seed)/(condition if condition in REUSED else 'global_baseline')/str(ordinal); r=read(old/'receipt.json')
                    if any(r[k]!=identity[k] for k in ('seed','group','train_indices','held_indices')): raise ValueError('Paired rows differ')
                    if condition in REUSED:
                        if any(sha(old/n)!=h for n,h in r['arrays'].items()): raise ValueError('Reused arrays differ')
                        fitted={n:np.load(old/(n+'.npy'),allow_pickle=False) for n in ('weight','bias','logits','predictions')}
                        fitted.update({k:r[k] for k in ('initial_sha256','initial_loss','final_loss','train_class_weights')}); fitted['steps']=0
                    else: fitted=fit(x[tr],data['y'][tr],x[held],seed); updates+=100
                    if fitted['initial_sha256']!=r['initial_sha256'] or fitted['train_class_weights']!=r['train_class_weights']: raise ValueError('Paired initialization or class weights differ')
                    names=('weight.npy','bias.npy','logits.npy','predictions.npy')
                    for n in names: save_array(job/n,fitted[n[:-4]])
                    write(job/'receipt.json',dict(**identity,arrays={n:sha(job/n) for n in names},initial_sha256=fitted['initial_sha256'],
                        initial_loss=fitted['initial_loss'],final_loss=fitted['final_loss'],train_class_weights=fitted['train_class_weights'],optimizer_steps=fitted['steps'],
                        reused_source=str(old) if condition in REUSED else None,encoder_updates=0,annotation_writes=0))
                r=read(job/'receipt.json')
                if any(r[k]!=v for k,v in identity.items()) or any(sha(job/n)!=h for n,h in r['arrays'].items()): raise ValueError('Cached job differs')
                ll=forward(x[held],np.load(job/'weight.npy',allow_pickle=False),np.load(job/'bias.npy',allow_pickle=False)); pred=ll.argmax(1).astype(np.int64)
                if not np.array_equal(ll,np.load(job/'logits.npy',allow_pickle=False)) or not np.array_equal(pred,np.load(job/'predictions.npy',allow_pickle=False)): raise ValueError('Exact replay differs')
                groups.append(dict(group=group,cohort=data['units'][held[0]]['cohort'],scores=score(data,held,pred),diagnostic=diagnostics(data['y'][held],ll)))
                rows+=held; predictions+=pred.tolist()
            if sorted(rows)!=list(range(566)): raise ValueError('Complete unique scope required')
            scopes=scope_scores(data,rows,predictions,groups); strata={}
            for flag,name in ((True,'available_roi'),(False,'fallback')):
                pos=[j for j,i in enumerate(rows) if bool(data['mask'][i])==flag]
                strata[name]=metrics(data['y'][[rows[j] for j in pos]],np.asarray(predictions)[pos])
            summaries.append(dict(seed=seed,condition=condition,groups=groups,scopes=scopes,diagnostic_strata=strata))
            s=scopes['all566']; n=scopes['new350']
            print(dict(seed=seed,condition=condition,macro=s['group_macro_balanced_accuracy'],new_recall=n['windows']['positive_recall'],new_specificity=n['windows']['specificity']),flush=True)
    jobs=list((out/'jobs').rglob('receipt.json')); total=sum(read(p)['optimizer_steps'] for p in jobs)
    if len(jobs)!=168 or total!=9600: raise ValueError('Work accounting differs')
    verify(plan['protected'])
    write(out/'comparison.json',dict(protocol=PROTOCOL,summaries=summaries,new_heads=96,reused_heads=72,scored_jobs=168,
        optimizer_steps_total=9600,encoder_updates=0,annotation_writes=0,independent_test=False))
    print(dict(complete=True,optimizer_steps_this_run=updates,optimizer_steps_total=total),flush=True)


def report(out,features):
    a=read(out/'comparison.json'); plan=read(features/'method_plan.json')
    lines=['# 동일 크기·가용성 공간 대조 실험 v65','','접촉 후보 입력의 개선이 위치 선택과 관련되는지 점검하는 탐색적 개발 비교다. 대조 영역도 실제 접촉을 포함할 수 있으므로 비접촉 정답이 아니다.','',
        '## 통제 조건','','- 같은 176창의 확대 크기·입력 프레임·후보 누락 390창·학습 행·원본 제외·초기화·100회 업데이트를 유지했다.',
        '- 화면 중앙과 후보 중심에서 가장 먼 네 모서리 중 하나를 label 없이 결정한다. 실제 뒤꿈치 접촉 위치나 관절 소유자 정답을 만들지 않는다.',
        '- 선택한 구간/크기는 v64의 관절 후보에서 유래하므로 pose 기반 가용성 자체의 효과는 완전히 제거하지 못한다. 위치가 다른 동일 가용성의 crop 대조다.',
        '- 접촉 후보와 대조 영역의 중첩을 사후 제외하지 않는다. 영상 내용, 가림, 선수 영역과 배경의 비율도 달라진다. 이 실험만으로 접촉 의미의 순수한 인과 효과를 입증할 수 없다.',
        '- 같은 고정 [VideoMAE](https://arxiv.org/abs/2203.12602)를 사용한 동일 768D/1538파라미터 비교다. 후보 및 전체+후보 72개 기존 분류기를 재사용하고 대조 입력 96개를 9600회 새로 학습했다.',
        '- 새 포즈 추론이나 encoder 학습은 없다. 대조 영상 추론 352개와 같은 배치 반복 확인 4개만 추가했다. 임계값 조정·정답 수정·운영 교체는 없다.','',
        '## 공간 중첩','','| 대조 | 평균 IoU | 최대 IoU | 완전 동일 영역 수 |','| --- | ---: | ---: | ---: |']
    for variant in VARIANTS:
        ss=[c for c in plan['controls'] if c['available']]; overlap=[c['iou_with_candidate'][variant] for c in ss]
        lines.append(f"| {variant} | {np.mean(overlap):.4f} | {max(overlap):.4f} | {sum(c['boxes'][variant]==c['original_bounds'] for c in ss)} / 176 |")
    lines+=['','## 시드 3개 평균','','| 범위 | 입력 | 균형 정확도 | 원본 평균 | 파지 재현율 | 비파지 특이도 |','| --- | --- | ---: | ---: | ---: | ---: |']
    for scope in ('old216','new350','all566'):
        for condition in CONDITIONS:
            ss=[r['scopes'][scope] for r in a['summaries'] if r['condition']==condition]
            vals=[np.mean([s['windows']['balanced_accuracy'] for s in ss]),np.mean([s['group_macro_balanced_accuracy'] for s in ss]),np.mean([s['windows']['positive_recall'] for s in ss]),np.mean([s['windows']['specificity'] for s in ss])]
            lines.append(f'| {scope} | {condition} | '+' | '.join(f'{100*v:.2f}%' for v in vals)+' |')
    lines+=['','원본 평균은 양·음성 있는 전체 7개/신규 4개/기존 3개 운영상 그룹만 포함한다. 음성 전용 1개의 특이도는 계속 채점한다. 시드와 겹치는 창은 독립 연구 대상이 아니다.','',
        '## 한계','','같은 단일 검토자 AI 보조 답지의 반복 사용이다. 신규 기술 의미·권리·독립 세션은 미확정이고, 새로운 독립 원본 또는 전문가 합의 평가가 아니다.',
        '다른 crop이 비슷하거나 더 좋은 점수를 내면 접촉 위치 선택의 고유 기여를 주장하지 않는다. 대조가 낮더라도 실제 손-뒤꿈치 제어 정확도, 회전 토크, 부상 확률, 실시간 예방이나 탭-해제 지연은 검증되지 않는다.','']
    text='\n'.join(lines); p=out/'report.md'
    if p.exists() and p.read_text(encoding='utf-8')!=text: raise ValueError('Frozen report differs')
    if not p.exists(): p.write_text(text,encoding='utf-8')
    write(out/'result_receipt.json',dict(outputs={n:sha(out/n) for n in ('plan.json','comparison.json','report.md')},new_heads=96,optimizer_steps_total=9600,encoder_updates=0,annotation_writes=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU')); p.add_argument('--features',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--action',choices=('prepare','run','report'),required=True); a=p.parse_args()
    report(a.output,a.features) if a.action=='report' else {'prepare':prepare,'run':run}[a.action](a.root,a.features,a.output)
