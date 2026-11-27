"""Read-only retrospective comparison and paired prediction previews; no fitting."""
from pathlib import Path
import numpy as np
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_binary_core_v36 import metrics

ROOT = Path('D:/Assign/JIUJITSU')
BASE = ROOT/'data/derived/two_athlete'
MODELS = (
    ('resnet_baseline', 'ResNet-18', 'ResNet-18 시간 평균', 'heel_dino_v60/comparison'),
    ('video_baseline', 'VideoMAE full', 'VideoMAE 전체 장면', 'heel_dino_v60/comparison'),
    ('dino_center', 'DINOv2 CLS', 'DINOv2 448 중심 CLS', 'heel_dino_v60/comparison'),
    ('dino_patch_mean', 'DINOv2 patches', 'DINOv2 448 공간 평균', 'heel_dino_v60/comparison'),
    ('contact_roi', 'VideoMAE contact', 'VideoMAE 접촉 후보 v64', 'heel_contact_controls_v65/comparison'),
    ('global_plus_contact', 'VideoMAE full+contact', 'VideoMAE 전체+접촉 후보', 'heel_contact_controls_v65/comparison'),
)


def aggregate(rows, condition):
    rr = [r for r in rows if r['condition'] == condition]
    if sorted(r['seed'] for r in rr) != [2701,2702,2703]: raise ValueError('Three paired seeds required')
    result = {}
    for scope in ('old216','new350','all566'):
        ss = [r['scopes'][scope] for r in rr]
        def avg(k): return float(np.mean([s['windows'][k] for s in ss]))
        def constants(r):
            if 'constant_both_class_groups' in r['scopes'][scope]:
                return r['scopes'][scope]['constant_both_class_groups']
            groups = [g for g in r['groups'] if scope == 'all566' or g['cohort'] == scope]
            return sum(bool(g['diagnostic']['constant_known_output']) for g in groups
                       if g['diagnostic']['positive_centers'] > 0 and g['diagnostic']['negative_centers'] > 0)
        result[scope] = dict(balanced=avg('balanced_accuracy'), recall=avg('positive_recall'),
            specificity=avg('specificity'), accuracy=avg('accuracy'),
            source_macro=float(np.mean([s['group_macro_balanced_accuracy'] for s in ss])),
            constant_groups=float(np.mean([constants(r) for r in rr])))
    return result


def restore_predictions(folder, condition, plan):
    y = np.asarray(plan['targets']); result = np.full(len(y), -100, np.int64); seen = set()
    for ordinal, fold in enumerate(plan['folds']):
        job = folder/'jobs/2701'/condition/str(ordinal); r = read(job/'receipt.json')
        held = fold['held']
        if r['seed'] != 2701 or r['condition'] != condition or r['held_indices'] != held or r['group'] != fold['group']:
            raise ValueError('Held row identity differs')
        if seen.intersection(held): raise ValueError('Duplicated held rows')
        for name, h in r['arrays'].items():
            if sha(job/name) != h: raise ValueError('Saved model/prediction changed')
        pred = np.load(job/'predictions.npy', allow_pickle=False)
        logits = np.load(job/'logits.npy', allow_pickle=False)
        if pred.shape != (len(held),) or not np.array_equal(pred, logits.argmax(1)): raise ValueError('Saved predictions differ')
        result[held] = pred; seen.update(held)
    if seen != set(range(566)) or not np.isin(result,[0,1]).all(): raise ValueError('Complete unique OOF predictions required')
    return result


def selected_cases(y, pred, units, mask):
    rows = []
    for name, truth, answer in (('TP',1,1),('TN',0,0),('FP',0,1),('FN',1,0)):
        pool = [i for i,u in enumerate(units) if u['cohort'] == 'new350' and mask[i] and y[i] == truth and pred[i] == answer]
        rule = 'new350 ROI-available outcome stratum; middle row in native order'
        if not pool:
            pool = [i for i in range(len(units)) if y[i] == truth and pred[i] == answer]
            rule = 'all566 outcome stratum fallback; middle row in native order'
        if pool: rows.append(dict(outcome=name, index=pool[len(pool)//2], selection=rule))
    return rows


def build(out):
    if out.exists(): raise ValueError('Preserve prior overview; use a new directory')
    latest = BASE/'heel_contact_controls_v65/comparison'
    plan = read(latest/'plan.json')
    protected = dict(plan['protected'])
    for p,h in protected.items():
        if sha(Path(p)) != h: raise ValueError('Protected prior input changed')
    sources = {}; all_rows = []; predictions = {}
    for condition, name, korean, relative in MODELS:
        folder = BASE/relative; data = read(folder/'comparison.json')
        receipt = read(folder/'result_receipt.json')
        for n,h in receipt['outputs'].items():
            if sha(folder/n) != h: raise ValueError('Frozen comparison artifact changed')
        native = read(folder/('data_plan.json' if 'dino' in relative else 'plan.json'))
        if any(native[k] != plan[k] for k in ('units','targets','folds')): raise ValueError('Unmatched comparisons')
        s = aggregate(data['summaries'], condition)
        pred = restore_predictions(folder, condition, plan); predictions[condition] = pred
        expected = next(r for r in data['summaries'] if r['condition'] == condition and r['seed'] == 2701)
        if metrics(np.asarray(plan['targets']),pred)['confusion'] != expected['scopes']['all566']['windows']['confusion']:
            raise ValueError('Confusion replay differs')
        all_rows.append(dict(condition=condition, name=name, korean=korean, scores=s,
            weights_directory=str(folder/'jobs'), classifier_count=24, results_are_fold_collection=True,
            seed2701_confusion=expected['scopes']['all566']['windows']['confusion'],
            seed2701_new_confusion=expected['scopes']['new350']['windows']['confusion']))
        for n in ('comparison.json','result_receipt.json'):
            sources[str(folder/n)] = sha(folder/n)
    winners = dict(source_macro=max(all_rows,key=lambda r:r['scores']['all566']['source_macro'])['condition'],
        pooled_balanced=max(all_rows,key=lambda r:r['scores']['all566']['balanced'])['condition'],
        new_recall=max(all_rows,key=lambda r:r['scores']['new350']['recall'])['condition'])
    if winners != dict(source_macro='contact_roi',pooled_balanced='dino_patch_mean',new_recall='dino_center'):
        raise ValueError('Expected retrospective ranking differs')
    out.mkdir(parents=True)
    sensitivity = read(latest/'sensitivity.json')
    if sensitivity['comparison_sha256'] != sha(latest/'comparison.json'): raise ValueError('Sensitivity identity differs')
    write(out/'scores.json', dict(models=all_rows, winners=winners, recommendations_are_retrospective=True,
        source_hashes=sources, protected_files_checked=len(protected), same_566_center_scope=True,
        independent_test=False, training_steps=0, inference_examples=0, annotation_writes=0,
        production_model_modified=False, clinical_performance=None))
    chart(out, all_rows)
    cases(out, plan, predictions)
    report(out, all_rows)
    for p,h in protected.items():
        if sha(Path(p)) != h: raise ValueError('Protected input changed during audit')
    write(out/'receipt.json', dict(outputs={p.name:sha(p) for p in out.iterdir() if p.is_file()},
        script_sha256=sha(Path(__file__)), old_model_writes=0, annotation_writes=0,
        training_steps=0, inference_examples=0, protected_files_checked=len(protected)))
    print(dict(complete=True,winners=winners,protected_files_checked=len(protected),training_steps=0,inference_examples=0),flush=True)


def chart(out, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Malgun Gothic', 'font.size':11, 'axes.unicode_minus':False})
    fig, axes = plt.subplots(2,2,figsize=(16,10))
    titles = ('전체 출처별 평균 균형 정확도','전체 합산 균형 정확도','새 후보 영상의 파지 재현율','새 후보 영상의 비파지 특이도')
    fields = (('all566','source_macro'),('all566','balanced'),('new350','recall'),('new350','specificity'))
    colors = ['#687580','#3186bb','#cf5779','#429d79','#cb901f','#61999a']
    for ax,title,(scope,k) in zip(axes.flat,titles,fields):
        values = [100*r['scores'][scope][k] for r in rows]
        ax.barh(range(len(rows)),values,color=colors,height=.62)
        ax.set_yticks(range(len(rows)),[r['name'] for r in rows]); ax.invert_yaxis(); ax.set_xlim(0,103)
        ax.set_title(title,fontweight='bold',pad=13); ax.set_xlabel('%'); ax.set_axisbelow(True); ax.grid(axis='x',alpha=.18)
        for i,value in enumerate(values): ax.text(value+1,i,f'{value:.2f}%',va='center',fontsize=10)
        for spine in ('top','right'): ax.spines[spine].set_visible(False)
    fig.suptitle('같은 566개 중심 구간의 저장 결과 비교',fontsize=19,fontweight='bold',y=.98)
    fig.text(.5,.018,'시드 3개 평균 · 8개 운영상 출처 제외 분할 · 출처 평균은 양/음성이 있는 7개 · 독립 시험 또는 부상 예측 성능 아님',ha='center',fontsize=11)
    fig.tight_layout(rect=(0,.05,1,.94)); fig.savefig(out/'model_scores.png',dpi=130); plt.close(fig)


def cases(out, plan, predictions):
    from PIL import Image,ImageDraw,ImageFont
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    small = ImageFont.truetype('C:/Windows/Fonts/arial.ttf',15)
    features = BASE/'heel_contact_v64/features'; tasks = read(features/'method_plan.json')['tasks']; regions = read(features/'regions.json')
    mask = np.load(features/'mask.npy',allow_pickle=False); y = np.asarray(plan['targets'])
    chosen = selected_cases(y,predictions['contact_roi'],plan['units'],mask)
    canvas = Image.new('RGB',(1320,968),'white'); d = ImageDraw.Draw(canvas)
    d.text((12,8),'VideoMAE contact: success AND failure examples / fixed seed 2701',font=font,fill='black')
    d.text((12,34),'Selected by outcomes for diagnosis, NOT representative sampling or new expert truth.',font=small,fill='black')
    details = []
    for ordinal,item in enumerate(chosen):
        i = item['index']; u = plan['units'][i]; t = tasks[i]; f = t['frames'][8]
        if t['key'] != u['reference_set']+'_'+u['key'] or sha(Path(f['image'])) != f['image_sha256']: raise ValueError('Case frame mismatch')
        x = 12+660*(ordinal%2); top = 68+448*(ordinal//2)
        pred = int(predictions['contact_roi'][i]); ref = int(y[i]); correct = pred == ref
        color = '#167949' if correct else '#b23838'
        d.text((x,top),f"{item['outcome']} | {t['key']} | center {u['reference_time_s']:.2f}s",font=font,fill=color)
        d.text((x,top+24),f"Reviewer1 reference: {'heel control' if ref else 'other state'} | Contact model: {'heel control' if pred else 'other state'}",font=small,fill='black')
        values = [int(predictions[c][i]) for c in ('video_baseline','dino_patch_mean')]
        d.text((x,top+45),f"Full VideoMAE: {values[0]} | DINO patches: {values[1]} | 0=other, 1=control | ROI={bool(mask[i])}",font=small,fill='black')
        with Image.open(f['image']) as im: im=im.convert('RGB')
        if mask[i]: ImageDraw.Draw(im).rectangle(regions[i]['bounds'],outline='#f4c531',width=3)
        canvas.paste(im,(x,top+69))
        details.append(dict(**item,key=t['key'],image=f,reference=ref,prediction=pred,
            video_prediction=values[0],dino_prediction=values[1],source_group=u['source_group'],reference_time_s=u['reference_time_s'],
            roi_available=bool(mask[i]),roi_bounds=regions[i]['bounds']))
    canvas.save(out/'prediction_cases.png'); write(out/'prediction_cases.json',dict(seed=2701,examples=details,
        labels_are_single_reviewer_ai_assisted=True,selected_by_outcomes=True,independent_test=False))


def report(out, rows):
    lines = ['# 지금까지의 결과와 현재 가장 유망한 모델', '',
        '## 먼저 결론', '',
        '**후속 연구의 중심 후보: v64 VideoMAE 접촉 후보 모델. 전체 합산 균형 정확도 최고 기록: v60 DINOv2 448 공간 평균.**',
        '모든 기준을 동시에 이기는 모델은 없다. 이 선택은 이미 본 개발 결과를 이용한 사후 추천이며 운영 모델 교체 또는 독립 검증된 최종 모델 선정이 아니다.', '',
        '## 같은 조건의 비교', '',
        '같은 566개 중심(기존 216 + 신규 후보 350), 같은 출처 전체 제외 분할, 같은 제출 답지, 시드 2701/2702/2703의 지표 평균이다. 출처별 평균은 양·음성이 있는 7개 운영 그룹만 계산한다.',
        '균형 정확도는 (파지 재현율 + 비파지 특이도)/2다. 전체 합산은 모든 중심을 합친 뒤 계산하고, 출처 평균은 출처별로 계산한 값을 평균한다. 겹치는 창은 독립 표본이 아니다.', '',
        '| 모델 | 전체 합산 균형 정확도 | 전체 출처 평균 | 새 후보 재현율 | 새 후보 특이도 | 단일 상태 출력 출처 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        a,n=r['scores']['all566'],r['scores']['new350']
        lines.append(f"| {r['korean']} | {100*a['balanced']:.2f}% | {100*a['source_macro']:.2f}% | {100*n['recall']:.2f}% | {100*n['specificity']:.2f}% | {a['constant_groups']:.0f}/7 |")
    lines += ['', '## 왜 접촉 후보를 다음 중심으로 추천하는가', '',
        '손목과 상대 발목의 공간 근접이 여러 프레임에서 반복되는 작은 영역을 찾아, 같은 고정 VideoMAE의 16프레임 특징을 추출하고 2종 선형 분류기로 판별한다. 뒤꿈치 좌표 또는 실제 접촉 소유자의 검증된 추적은 아니다.',
        '566개 창 중 후보 영역을 쓴 것은 176개이고 나머지 390개는 전체 장면 특징을 사용했다. 후보가 없을 때 특징은 같아도 별도 분류기 때문에 최종 예측까지 기준과 같지는 않다.',
        '전체 출처 평균 61.65%는 기준 58.82%보다 2.83%p 높다. 신규 후보 파지 재현율은 28.92%에서 36.14%로 올랐지만 파지 중심 83개 중 30개만 맞히고 53개를 놓쳤다.',
        '위 30/83은 세 시드 모두 같은 값이다. 시드 2701 전체 혼동행렬은 TN=249, FP=98, FN=92, TP=127이며 시드 평균 표와 구분한다.',
        'v65의 중앙 crop 대조는 새 후보 양성 32/83으로 더 높았다. 음성 중심 1개뿐인 Battle 원본을 사후 진단에서 제외하면 접촉/중앙의 출처 평균 차이는 8.23%p에서 1.44%p로 줄었다. 해당 원본을 주 평가에서 제외하거나 이 사후 진단으로 주 평가를 바꾸지 않는다.',
        '따라서 손-뒤꿈치 의미를 고유하게 학습했다거나 확실한 우월성을 입증한 모델로 부르지 않는다.', '',
        '## DINOv2 최고 숫자의 해석', '',
        '공간 평균 모델은 전체 합산 76.63%, 새 후보 합산 64.41%, 새 후보 특이도 90.26%로 강점이 있다. 하지만 전체 양·음성 출처 7개 중 5개에서 모든 구간에 같은 상태를 출력했고, 출처 평균은 52.58%다.',
        'Taipei 후보 원본에서는 비파지 27/34, 파지 32/36으로 출처 균형 정확도 84.15%였지만 Monument/Andrea/livefor의 파지는 모두 놓쳤다. 가장 좋은 한 원본 점수를 전체 인식률이라고 보고하지 않는다.',
        'DINO 중심 CLS는 이 주요 모델 표에서 신규 파지 재현율 57.83%가 최고다. 이 모델 역시 단일 출력 5/7 때문에 파지 시작/종료 탐지용 최종 모델로 바로 채택할 수 없다.', '',
        '## 이전 단계 흐름', '',
        '- 초기 두 선수/하체 소유권: RTMO, RTMW, 상체 조건 포즈, 추적·가림 보완, 소유권 감독학습을 검토했다. 소규모 관절 정답 평가와 현재 566개 상태 분류는 다른 과제다. 가려진 관절과 선수 소유자를 안정적으로 복원했다는 결론은 확보하지 못했다.',
        '- v43~v48, 기존 216개 범위: 비파지 추가, R3D18/MViTv2, 부분 도메인 미세조정, 잔차 보정, 보류·합의를 비교했다. 일부 지표만 좋아지거나 미탐/오탐이 남아 전면 대체하지 않았다.',
        '- v52~v56: 신규 후보를 포함한 566개 범위, 원본 균형 손실, VideoMAE, 공간 attention, 답지 재확인을 수행했다. 전체 평균과 출처별 상태 구분이 다름을 확인했다.',
        '- v57~v59: 고정 확대, 중첩 SVM, 출력 결합은 전체 출처 구분 또는 신규 파지 미탐 개선을 동시에 달성하지 못했다.',
        '- v60~v63: DINO 공간 표현은 일부 지표 최고를 기록했으나 단일 상태 출력이 남았다. 순위 보조 손실은 개선하지 못했고, 특징 스케일 조정은 학습 점수를 높여도 제외 출처 성능을 개선하지 못했다.',
        '- v64~v65: 접촉 후보 VideoMAE와 크기/위치 대조를 비교했다. 전체 출처 평균의 가장 유망한 후보를 확보했지만 접촉 의미의 고유 기여는 아직 확정하지 못했다.',
        '- v66: RTMW 전신 포즈 32프레임 점검에서 16프레임 자동 두 박스, 6프레임 연결 후보가 나왔다. 이는 가용성 수치이지 정확도가 아니며 분류 성능 비교를 하지 않아 모델 순위에 넣지 않는다.', '',
        '## 실제 결과 확인', '',
        '![동일 범위 모델 점수](model_scores.png)', '',
        '![성공과 실패 사례](prediction_cases.png)', '',
        '예시는 접촉 후보 모델의 TP/TN/FP/FN별로 신규·ROI 가용 구간의 가운데 행을 우선 선택한 개발 진단이다. 무작위 대표 표본, 전문가 합의 또는 부상 정답이 아니다. 고정 시드 2701을 사용했고 최고 시드를 골라 보여주지 않았다.', '',
        '평가 결과는 시드×제외 출처별 24개 분류기 모음에서 얻었다. 전부 학습한 단일 배포 모델의 정확도가 아니다. 저장 가중치는 scores.json의 weights_directory 아래 jobs/<seed>/<condition>/<fold>/weight.npy와 bias.npy에 있다.', '',
        '## 논문에서 가능한 결론', '',
        '> 같은 개발 자료의 원본 제외 비교에서 시간 영상 표현과 사지 근접 후보 입력은 출처 평균 기준으로 유망했지만, 신규 환경에서 파지 미탐과 관절 소유권 오류가 남았다. 높은 합산 성능만으로 동일 영상 내 상태 전환 구분이나 부상 예방 효과를 주장할 수 없다.', '',
        '단일 검토자의 AI 보조 답지, 반복 사용한 개발 출처, 미확정 신규 도메인/권리/촬영 세션 독립성의 한계를 유지한다. 실제 토크·부상 확률·실시간 안전 경고·탭-해제 지연·독립 전문가 정확도는 미검증이다.',
        '이번 정리는 저장 결과와 예측을 읽고 해시를 검증한 감사다. 학습 0회, 모델 추론 0회, 기존 모델/답지 변경 0회다.', '']
    (out/'results_overview.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__ == '__main__':
    build(Path(__file__).resolve().parent/'output/heel_model_overview_20261007')
