"""Predeclared cross-encoder disagreement gate; agreement is not clinical confidence."""
import argparse
from pathlib import Path

import numpy as np

from heel_binary_core_v36 import metrics
from heel_setup_geometry_probe_v1 import read,sha,write

RULE=dict(schema='heel-video-agreement-rule-v45',models=['r3d_ordered','mvit_ordered'],
    output='retain only equal binary predictions; disagreements remain undetermined',
    threshold_search=False,calibrated=False,agreement_is_not_correctness=True,
    encoder_independence_claim=False,clinical_warning=False,independent_test=False)


def selective(y,a,b):
    y=np.asarray(y);a=np.asarray(a);b=np.asarray(b)
    if y.ndim!=1 or y.shape!=a.shape or y.shape!=b.shape or not np.isin(y,[-100,0,1]).all() or not np.isin(a,[0,1]).all() or not np.isin(b,[0,1]).all():
        raise ValueError('Corresponding known/unknown binary arrays required')
    known=y>=0;accepted=(a==b)&known
    rows={}
    for name,label in [('non_target',0),('target',1)]:
        mask=y==label
        rows[name]=dict(total=int(mask.sum()),retained=int((accepted&mask).sum()),
            retained_correct=int((accepted&mask&(a==y)).sum()),retained_wrong=int((accepted&mask&(a!=y)).sum()),
            undetermined=int((mask&~accepted).sum()))
    return dict(known_centers=int(known.sum()),retained_centers=int(accepted.sum()),
        undetermined_centers=int((known&~accepted).sum()),
        coverage=float(accepted.sum()/known.sum()) if known.any() else None,
        retained_only_metrics=metrics(y[accepted],a[accepted]),class_accounting=rows,
        undetermined_not_negative=True,calibrated=False,clinical_results=None)


def plan(out):
    write(out/'agreement_plan.json',dict(rule=RULE,code_sha256=sha(Path(__file__)),
        timing='rule fixed before v45 comparison scores, not tuned on held truth'))


def run(out):
    fixed=read(out/'agreement_plan.json')
    if fixed['rule']!=RULE or fixed['code_sha256']!=sha(Path(__file__)):raise ValueError('Frozen agreement rule differs')
    comparison=read(out/'comparison_plan.json');y=np.asarray(comparison['targets'])
    records=[]
    for seed in comparison['protocol']['seeds']:
        held=[];p={v:[] for v in RULE['models']};groups=[]
        for ordinal,fold in enumerate(comparison['folds']):
            rows=fold['held'];held.extend(rows);by_group={}
            for variant in RULE['models']:
                folder=out/'jobs'/str(seed)/variant/str(ordinal);record=read(folder/'receipt.json')
                if record['held_indices']!=rows or record['plan_sha256']!=sha(out/'comparison_plan.json'):
                    raise ValueError('Paired held mapping differs')
                if sha(folder/'predictions.npy')!=record['arrays']['predictions.npy']:raise ValueError('Frozen predictions differ')
                pred=np.load(folder/'predictions.npy',allow_pickle=False);p[variant].extend(pred.tolist());by_group[variant]=pred
            groups.append(dict(group=fold['group'],scores=selective(y[rows],by_group['r3d_ordered'],by_group['mvit_ordered'])))
        records.append(dict(seed=seed,all_BJJ=selective(y[held],p['r3d_ordered'],p['mvit_ordered']),per_group=groups))
    write(out/'agreement_result.json',dict(rule=RULE,records=records,optimizer_steps=0,
        input_comparison_sha256=sha(out/'comparison.json'),independent_test=False))
    lines=['# 영상 모델 간 불일치 보류 진단 v45','','두 모델이 다른 판단을 내린 중심은 판단 보류로 남겼다. '
        '일치가 실제 파지 또는 안전을 보증하지 않는다. 같은 시드의 원본 그룹 제외 예측을 사용했다.','',
        '| 시드 | 확인 중심 수 | 판단 유지 수 | 보류 수 | 판단 유지 비율 | 유지한 오탐 | 보류한 실제 파지 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in records:
        m=r['all_BJJ'];c=m['class_accounting']
        lines.append(f"| {r['seed']} | {m['known_centers']} | {m['retained_centers']} | {m['undetermined_centers']} | "
            f"{m['coverage']:.4f} | {c['non_target']['retained_wrong']} | {c['target']['undetermined']} |")
    lines+=['','- 보류한 실제 파지를 안전 또는 음성으로 처리하지 않는다. 보류는 미해결 상태다.',
        '- 유지 구간만의 정확도가 높아져도 보류 비율과 전체 클래스별 오류를 함께 보고한다.',
        '- 두 인코더 모두 일반 동작 사전학습에 의존하며 오류 독립성을 입증하지 않았다.',
        '- 확률 보정이나 임상 경고 임계값을 학습한 결과가 아니다. 서비스에는 적용하지 않았다.','']
    path=out/'agreement_report.md';content='\n'.join(lines)
    if path.exists() and path.read_text(encoding='utf-8')!=content:raise ValueError('Frozen agreement report differs')
    if not path.exists():path.write_text(content,encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--action',choices=('plan','run'),required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    {'plan':plan,'run':run}[a.action](a.output)
