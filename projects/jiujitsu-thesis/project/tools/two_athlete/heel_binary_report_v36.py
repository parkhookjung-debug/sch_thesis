"""Verify real optimizer receipts and disclose failed held-source generalization."""
import argparse
from pathlib import Path
import numpy as np

from heel_binary_core_v36 import ARMS, PROTOCOL, folds
from heel_setup_geometry_probe_v1 import read, sha, write


def audit(output):
    result=read(output/'comparison.json');units=read(output/'units.json');y=np.load(output/'targets.npy',allow_pickle=False)
    if result['protocol']!=PROTOCOL or result['independent_test'] is not False:
        raise ValueError('Exact development protocol required')
    schedule=folds(units,y);diagnostics=[];init={};steps=0
    for seed in PROTOCOL['seeds']:
        for arm in ARMS:
            for ordinal,fold in enumerate(schedule):
                folder=output/'jobs'/str(seed)/arm/str(ordinal);r=read(folder/'receipt.json')
                if r['parameters']!=1026 or r['optimizer_steps']!=100 or r['train_indices']!=fold['train'] or r['held_indices']!=fold['held']:
                    raise ValueError('Training receipt mismatch')
                if any(sha(folder/n)!=h for n,h in r['arrays'].items()):raise ValueError('Checkpoint differs')
                p=np.load(folder/'predictions.npy',allow_pickle=False)
                counts=np.bincount(y[fold['train']],minlength=2);held_counts=np.bincount(y[fold['held']][y[fold['held']]>=0],minlength=2)
                pred_counts=np.bincount(p,minlength=2);majority=int(counts.argmax())
                init.setdefault((seed,fold['group']),r['initial_sha256'])
                if init[(seed,fold['group'])]!=r['initial_sha256']:raise ValueError('Paired initialization differs')
                diagnostics.append(dict(seed=seed,arm=arm,held_group=fold['group'],
                    train_counts=counts.tolist(),held_counts=held_counts.tolist(),prediction_counts=pred_counts.tolist(),
                    held_predictions_constant=bool(np.all(p==p[0])),
                    identical_to_training_majority_predictions=bool(np.all(p==majority)),
                    initial_loss=r['initial_loss'],final_loss=r['final_loss'],parameters=r['parameters'],optimizer_steps=r['optimizer_steps']))
                steps+=r['optimizer_steps']
    if steps!=result['optimizer_steps_total']:raise ValueError('Optimizer ledger differs')
    details=dict(schema='heel-binary-diagnostics-v36',jobs=diagnostics,real_optimizer_steps=steps,
        real_jobs=len(diagnostics),independent_test=False,clinical_results=None,
        all_held_predictions_match_train_majority=all(d['identical_to_training_majority_predictions'] for d in diagnostics))
    write(output/'diagnostics.json',details)
    return result,details


def text_report(result,details,readiness,usage):
    def f(value):return '미산출' if value is None else f'{value:.4f}'
    lines=['# 교육 원본 기반 실제 분류기 비교 v36','','실험일: 2026-10-07.',
        '**실제 학습은 실행됐으나 이번 비교에서 인식 개선은 확인되지 않았다.**', '',
        '## 고정 실험 설정','',
        '- 사람 제출 답지 v34/v35를 사용했다. 시합 영상 case01·03·04는 이번 최적화에서 제외했다.',
        '- 교육 원본 두 개, 서로 다른 두 원본 그룹, 24.7075초. 모든 자료는 이전 개발에 사용된 자료다.',
        '- 상태는 파지와 관측 가능한 비파지로 명시적으로 변환했다. 판단 불가는 무시하며 다른 발 제어 구분 성능은 평가하지 않았다.',
        '- 고정 ImageNet ResNet18의 314개 원본 RGB 프레임 특징을 공통으로 사용했다. 인코더는 학습하지 않았다.',
        '- 단일 프레임: 같은 창의 실제 중심 프레임. 시간 문맥: 그 창의 16개 특징 평균. 모두 512→2 선형 분류기, 1,026개 학습 파라미터다.',
        '- 원본 한 개를 학습하고 다른 원본을 평가하는 두 분리, seed 2701·2702·2703, 방법별 100 Adam 업데이트.',
        f"- 실제 학습 작업 {details['real_jobs']}개, 업데이트 합계 {details['real_optimizer_steps']}회. 단위 테스트의 합성 학습은 이 수에 포함하지 않았다.",
        '- 첫 등간격 준비는 끝부분 비파지 중심 표본이 없어 학습을 거부했다. 모델 결과를 보기 전에 모든 영상에 끝에 맞춘 1.28초 창을 추가했다. 최초 실패 자료도 보존한다.',
        '- 평균은 시간 순서를 학습하지 않고 미래 프레임도 본다. 실시간 선행 경고나 순서 민감 시간 모델로 해석하지 않는다.', '',
        '## 실제 결과','',
        '| seed | 방법 | 중심 창 정확도 | 균형 정확도 | 파지 F1(중심) | 사건 F1 | 파지 시간 재현율 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for row in result['summaries']:
        w,a=row['windows'],row['aggregate']
        lines.append(f"| {row['seed']} | {row['arm']} | {f(w['accuracy'])} | {f(w['balanced_accuracy'])} | {f(w['positive_f1'])} | {f(a['event_f1'])} | {f(a['target_time_recall'])} |")
    lines+=['','사건 F1은 tIoU≥0.5 기준이다. 모델별 매 seed의 사건 집계는 JSON에 TP/FP/FN으로 기록했다.',
        '서로 겹치는 창과 seed 반복은 독립 영상 표본이 아니다. 유의성 검정이나 일반화 신뢰구간을 만들지 않았다.', '',
        '## 기준선 대조','',
        '| seed | 방법 | 무학습 초기 사건 F1 | 학습 원본 다수 클래스 사건 F1 |',
        '|---|---|---:|---:|']
    for row in result['summaries']:
        lines.append(f"| {row['seed']} | {row['arm']} | {f(row['zero_update_aggregate']['event_f1'])} | {f(row['train_majority_aggregate']['event_f1'])} |")
    lines+=['',
        '- 다수 클래스 기준선은 평가 답지가 아니라 학습 원본의 클래스 수로만 결정했다. 원본별 다수 클래스가 서로 다르므로 통합 자료의 항상 파지 기준선과 같지 않다.',
        '- 초기 무학습 모델의 우연한 점수가 학습 모델보다 높은 seed도 있다. 이를 무학습 모델의 실용적 우월성으로 해석하지 않는다.', '',
        '## 실패 양상','',
        '| 평가 원본 | 학습 파지 / 비파지 중심 수 | 평가 파지 / 비파지 중심 수 |',
        '|---|---:|---:|']
    for d in details['jobs'][:2]:
        # First seed and first arm cover the two source folds.
        lines.append(f"| {d['held_group']} | {d['train_counts'][1]} / {d['train_counts'][0]} | {d['held_counts'][1]} / {d['held_counts'][0]} |")
    lines += ['',f"- 모든 평가 출력이 학습 원본의 다수 클래스 선택과 동일: {details['all_held_predictions_match_train_majority']}.",
        '- 학습 손실은 감소했지만 다른 원본의 평가 출력은 각각 한 상태로 고정됐다. 손실 감소를 인식 개선으로 보고하지 않는다.',
        '- 한 원본은 파지 50 / 비파지 1, 다른 원본은 파지 6 / 비파지 15 중심 표본이다. 원본별 상태 분포가 반대이며 자료가 매우 불균형하다.',
        '- 전체 장면 특징이 촬영 환경·선수·시연 단계에 의존했을 가능성은 추론이다. 본 실험만으로 배경 편향이 원인임을 확정하지 않는다.',
        '- 검토 라벨은 단일 검토자의 AI 보조 답지다. 실제 기술·부상 정답이나 전문가 합의는 아니다.', '',
        '## 다음 개선 우선순위','',
        '1. 같은 원본 안에서 파지 전·파지 중·파지 후가 모두 충분히 관측되는 연속 구간을 확보한다. 다른 발 제어도 별도로 사람이 확인한다.',
        '2. 현재 결과를 고정하고, 학습 자료로만 정한 클래스 가중치와 선수/상호작용 영역 특징을 후속 탐색적 비교로 검토한다.',
        '3. 새 원본 그룹을 시험용으로 분리한 뒤 선택된 방법을 평가한다. 이 두 영상에 반복 튜닝한 점수를 독립 시험 점수로 쓰지 않는다.', '',
        '## 사용 근거와 출처','',
        '게시자의 공개 CC Attribution 표시를 메타데이터로 재확인한 로컬 개발 실험이다. '
        '이 기록은 사람의 사용 승인을 대신해 위조한 기록이나 권리 사슬의 법적 인증이 아니다. 기존 v30 승인 기록과 봉인은 변경하지 않았다.', '']
    for source in usage['sources']:
        lines.append(f"- [{source['title']}]({source['url']}) — {source['author']}; {source['license_signal']}. 원본 프레임 추출·리사이즈·특징 추출·로컬 분류기 학습에 이용. 원본 및 모델 재배포 없음.")
    lines+=['',
        '- [YouTube 라이선스 안내](https://support.google.com/youtube/answer/2797468), [Creative Commons 출처 표기 안내](https://creativecommons.org/reusing-cc-licensed-content/).',
        '- [Torchvision ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html): 사전학습 모델 출처. ImageNet 성능을 주짓수 성능으로 가져오지 않았다.', '',
        '## 논문에 넣을 수 있는 결론','',
        '두 교육 원본의 개발용 원본 분리 실험에서, 동일 특징과 동일 용량의 분류기에 시간 평균을 추가해도 '
        '단일 프레임 대비 구간 탐지 개선이 나타나지 않았다. 원본별 상태 분포 불균형과 원본 변경 시 상수 예측이 확인되어, '
        '학습 손실 감소만으로 인식 개선을 주장할 수 없었다. 이 결과는 후속 데이터 균형화와 상호작용 영역 특징 실험의 필요성을 제시하지만, '
        '일반적인 시간 모델의 무효성이나 부상 예방 가능성에 대한 결론은 아니다.', '']
    return '\n'.join(lines)


def build(output):
    result,details=audit(output)
    text=text_report(result,details,read(output/'data_readiness.json'),read(output/'usage_basis.json'))
    path=output/'report.md'
    if path.exists() and path.read_text(encoding='utf-8')!=text:raise ValueError('Frozen report differs')
    if not path.exists():path.write_text(text,encoding='utf-8')
    write(output/'result_receipt.json',dict(comparison_sha256=sha(output/'comparison.json'),
        diagnostics_sha256=sha(output/'diagnostics.json'),report_sha256=sha(path),
        code_sha256=sha(Path(__file__)),real_optimizer_steps=details['real_optimizer_steps'],
        human_revision=result['revision'],independent_test=False,clinical_results=None))
    print(dict(report_ready=True,real_optimizer_steps=details['real_optimizer_steps'],
        all_held_outputs_match_train_majority=details['all_held_predictions_match_train_majority']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();build(a.output)
