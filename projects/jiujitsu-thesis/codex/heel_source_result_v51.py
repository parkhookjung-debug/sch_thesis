"""Freeze submitted model-assisted candidate reference; no training or relabeling."""
import argparse
from pathlib import Path
import re
import numpy as np

from heel_binary_core_v36 import targets, metrics, features_for_arms, interval_metrics, aggregate_duration
from heel_semantic_v34 import LABELS, validate, export_reference, packet_id
from heel_setup_geometry_probe_v1 import read, sha, write
from heel_hook_rgb_probe_v1 import save_array


def resolve_protection(root, prepared, protected):
    result = {}
    for name, digest in protected.items():
        p = Path(name)
        if not p.is_absolute():
            if p != Path('output/heel_source_review_v50/screen/receipt.json'):
                raise ValueError('Unrecognized relative protected path')
            p = prepared.parent/'screen/receipt.json'
        result[str(p)] = digest
    return result


def analyze(packet, review, sources, units, predictions):
    status = validate(review, packet, '1', False)
    if not status['submitted'] or status['pending_segments']:
        raise ValueError('Complete submitted real review required')
    ids = {c['id'] for c in packet['clips']}; by_id = {s['id']: s for s in sources}
    if len(ids) != len(packet['clips']) or len(by_id) != len(sources) or set(by_id) != ids or {u['clip'] for u in units} != ids:
        raise ValueError('Exact clip/source/unit mapping required')
    if len({u['key'] for u in units}) != len(units) or len({(u['clip'], u['reference_time_s']) for u in units}) != len(units):
        raise ValueError('Unique native centers required')
    if any(u['source_group'] != by_id[u['clip']]['source_group'] for u in units):
        raise ValueError('Source group identity differs')
    if any(s['domain'] != 'BJJ_candidate_unconfirmed' for s in sources):
        raise ValueError('Do not silently promote provisional domain identity')
    y = targets(packet, review, units); p = np.asarray(predictions); metrics(y, p)
    labels = [s for s in LABELS if s != 'unreviewed']
    seconds = {label: 0. for label in labels}; clips = []
    for c in packet['clips']:
        d = review['clips'][c['id']]; selected = [i for i,u in enumerate(units) if u['clip'] == c['id']]
        durations = {label: sum(s['end_s']-s['start_s'] for s in d['segments'] if s['label'] == label) for label in labels}
        for label in labels: seconds[label] += durations[label]
        diag = interval_metrics(c, review, [units[i] for i in selected], p[selected]) if d['scene'] == 'two_target_athletes' else None
        clips.append(dict(id=c['id'], source_group=by_id[c['id']]['source_group'], video_id=by_id[c['id']]['video_id'],
            domain=by_id[c['id']]['domain'], scene=d['scene'], label_seconds=durations,
            known_center_classes=np.bincount(y[selected][y[selected]>=0], minlength=2).tolist(),
            center_metrics=metrics(y[selected],p[selected]), interval_diagnostic=diag,
            events_status=d['events_status'], marked_events=len(d['events'])))
    groups = []
    for group in sorted({s['source_group'] for s in sources}):
        selected = [i for i,u in enumerate(units) if u['source_group'] == group]
        counts = np.bincount(y[selected][y[selected]>=0],minlength=2).tolist()
        groups.append(dict(group=group, source_group_status='provisional original session audit pending',
            class_counts=counts, both_classes=all(counts), center_metrics=metrics(y[selected],p[selected]),
            source_clips=[c['id'] for c in clips if c['source_group'] == group]))
    comparisons = {name: metrics(y, a) for name,a in dict(frozen_pre_review=p,
        always_positive=np.ones(len(y),np.int64),always_negative=np.zeros(len(y),np.int64)).items()}
    intervals = aggregate_duration([c['interval_diagnostic'] for c in clips if c['interval_diagnostic']])
    non_target = intervals['duration_counts']['tn_s']+intervals['duration_counts']['fp_s']
    return dict(schema='heel-source-result-v51', submitted=True, clips=clips, groups=groups,
        total_clips=len(clips), total_seconds=status['covered_s'], segment_counts=status['counts'],
        label_seconds=seconds, centers=len(units), class_counts=np.bincount(y[y>=0],minlength=2).tolist(),
        unknown_centers=int((y<0).sum()), comparisons=comparisons, interval_diagnostic=intervals,
        non_target_time_specificity=intervals['duration_counts']['tn_s']/non_target if non_target else None,
        both_class_provisional_groups=sum(g['both_classes'] for g in groups),
        negative_only_provisional_groups=sum(g['class_counts'][0]>0 and not g['class_counts'][1] for g in groups),
        events=sum(c['marked_events'] for c in clips),
        reviewer_count=1, reviewer_name_exported=False, annotation_source='human_model_assisted',
        prediction_exposure=True, independent_test=False, verified_source_groups=0,
        domain_is_provisional=True, clinical_results=None, optimizer_steps=0, annotation_writes=0,
        readiness=dict(reference_submitted=True, binary_class_coverage=all(np.bincount(y[y>=0],minlength=2)),
            supervised_training_executed=False, automatic_training_approved=False,
            reason='Submitted reference available; source/domain/technique validity audit still pending.',
            multiclass_validated=False, independent_evaluation_ready=False, tap_release_delay_ready=False))


def report(result):
    names=dict(heel_control_visible='힐훅 형태 파지',entanglement='하체 얽힘',
        other_foot_control='다른 발 제어',other_or_none='기타 동작',unassessable='판단 불가',unreviewed='미검토')
    fmt=lambda value: '미산출' if value is None else f'{100*value:.2f}%'
    lines=['# 새 원본 제출 답지와 검토 전 모델 진단 v51','',
        f"검토자 1의 전체 제출을 확인했다. {result['total_clips']}개 클립, {result['total_seconds']:.6f}초다.",
        '기존 답지·모델·새 제출 답지는 수정하지 않았다. 검토자의 이름과 접근 토큰은 내보내지 않는다.', '',
        '## 제출된 표시', '', '| 상태 | 확인 구간 | 시간(초) |','| --- | ---: | ---: |']
    for label,value in result['label_seconds'].items():
        lines.append(f"| {names[label]} | {result['segment_counts'][label]} | {value:.3f} |")
    lines += ['',
        f"350개 중심점의 이진 표시: 비파지 {result['class_counts'][0]}, 파지 {result['class_counts'][1]}, 판단 불가 {result['unknown_centers']}.",
        '겹치는 시간 창의 중심점, 같은 원본에서 잘라낸 두 클립, 사람 확인 구간은 독립 표본 수가 아니다.', '',
        '## 검토 전 출력의 비교', '',
        '제출 전에 저장한 v43 세 분류기의 평균 로짓 출력이다. 이번 답지로 재학습하거나 기준을 조정하지 않았다. 상수 출력은 진단용 기준이지 학습 모델이 아니다.',
        '| 출력 | 균형 정확도 | 파지 재현율 | 비파지 특이도 | 오탐 중심 | 미탐 중심 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    display=dict(frozen_pre_review='검토 전 AI',always_positive='항상 파지',always_negative='항상 비파지')
    for name,m in result['comparisons'].items():
        lines.append(f"| {display[name]} | {fmt(m['balanced_accuracy'])} | {fmt(m['positive_recall'])} | {fmt(m['specificity'])} | {m['confusion'][0][1]} | {m['confusion'][1][0]} |")
    d=result['interval_diagnostic']['duration_counts']
    lines += ['',f"구간 시간 진단: 오탐 {d['fp_s']:.3f}초, 미탐 {d['fn_s']:.3f}초. 상태 구간 진단이며 부상 사건이나 탭 사건 점수가 아니다.",
        'AI 제안을 본 뒤 사람이 수정한 개발 답지다. 독립·맹검 평가 및 전문가 간 합의가 아니다. 모델이 제시한 4초 내외 블록 경계를 그대로 확인한 부분에서 정확한 발생 시각 탐지의 증거를 주장하지 않는다.',
        '기존 3그룹 개발 점수 58.1%와 이번 점수는 영상·정답 분포가 다르다. 직접적인 학습 개선/퇴보 비교가 아니다.', '',
        '## 임시 원본별 분포', '',
        '| 임시 원본 그룹 | 비파지 중심 | 파지 중심 | 균형 정확도 |', '| --- | ---: | ---: | ---: |']
    for g in result['groups']:
        lines.append(f"| {g['group']} | {g['class_counts'][0]} | {g['class_counts'][1]} | {fmt(g['center_metrics']['balanced_accuracy'])} |")
    lines += ['',
        f"임시 원본 {len(result['groups'])}개 중 양성·음성이 함께 있는 것은 {result['both_class_provisional_groups']}개이며, 음성만 있는 것은 {result['negative_only_provisional_groups']}개다.",
        'Portal Vouts 원본에 파지 양성이 없어 그 원본의 균형 정확도·파지 재현율은 미산출이다. 비파지 특이도 100%를 힐훅 탐지 정확도 100%로 해석하지 않는다.',
        '두 원본(Monument, Andrea)에서는 전 중심점을 파지로 출력해 비파지 특이도가 0%였다. 사용자 표시는 그대로 유지하고 모델 실패로 기록한다.', '',
        '## 학습 전 확인', '',
        '1. 제출된 표시를 확정된 버전으로 보존한다. 제목·AI·다른 관절기 설명만으로 사람 표시를 덮어쓰지 않는다.',
        '2. 뒤꿈치 제어가 다른 발목·무릎 제어와 혼동되지 않았는지 의미를 점검한다. 논쟁적 구간은 별도 검토 요청으로 남기며 자동 재라벨링하지 않는다.',
        '3. BJJ 도메인, 단일 촬영 구간, 추가 인물, 원 게시자의 권리, 선수·체육관·재업로드·세션 중복을 확인한다. 새 영상 ID 5개는 독립 원본 5개가 확정됐다는 뜻이 아니다.',
        '4. 학습 실험 시 기존 학습만 사용한 기준과 신규 자료 추가군을 같은 원본 제외 분할·같은 평가 범위에서 비교한다. 새 평가 답지로 학습한 뒤 같은 영상의 점수를 성능 향상으로 제시하지 않는다.',
        '5. 다른 발 제어는 3개 구간·12초뿐이다. 이 상태의 별도 다중 분류 정확도가 검증됐다고 쓰지 않는다.', '',
        '탭·해제 사건 검토는 모두 미검토이며 사건 0개가 실제 탭이 없다는 뜻은 아니다. 반응 지연, 토크, 과신전·부상 확률, 선수 ID·하체 소유자 정확도는 산출하지 않았다.',
        '이번 단계는 답지 버전 보존과 진단이다. 추가 학습 0회, 사용자 답지 쓰기 0회, 운영 모델 교체 없음.', '']
    return '\n'.join(lines)


def freeze(root,out):
    prepared=root/'data/derived/two_athlete/heel_source_review_v50/review'
    store=root/'data/annotations/heel_source_review_v50';head=store/'reviewer_1/head.json'
    revision=read(head)['revision']
    if not isinstance(revision,str) or not re.fullmatch('[0-9a-f]{64}',revision):raise ValueError('Invalid revision')
    human=head.parent/'revisions'/(revision+'.json')
    if sha(human)!=revision:raise ValueError('Review revision hash differs')
    review=read(human)['review'];packet=read(prepared/'packet/packet.json')
    raw=dict(packet);ident=raw.pop('packet_id')
    if packet_id(raw)!=ident:raise ValueError('Packet identity differs')
    access=read(store/'access.json')
    if access['qa'] or access['packet_id']!=ident or review['qa_fixture']:raise ValueError('Real matching non-QA review required')
    status=validate(review,packet,'1',False)
    if not status['submitted']:raise ValueError('Review not submitted')
    plan=read(prepared/'data_plan.json');protected=resolve_protection(root,prepared,plan['protected'])
    for folder in (prepared,prepared.parent/'screen'):
        for p in folder.rglob('*'):
            if p.is_file():protected[str(p)]=sha(p)
    for p in (head,human,store/'access.json',prepared.parent/'deployment_receipt.json'):protected[str(p)]=sha(p)
    def verify():
        if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Source/model/review changed')
    verify()
    units=read(prepared/'units.json');sources=read(prepared/'sources.json')
    r=read(prepared/'preparation_receipt.json');features=np.load(prepared/'frame_features.npy',allow_pickle=False)
    for n,key in (('packet/packet.json','packet_sha256'),('sources.json','sources_sha256'),('frame_features.npy','features_sha256')):
        if sha(prepared/n)!=r[key]:raise ValueError('Prepared artifact changed')
    x=features_for_arms(features,units)['temporal_mean'];logits=[]
    for h in plan['heads']:
        folder=prepared/'heads'/h;receipt=read(folder/'receipt.json')
        for name in ('weight.npy','bias.npy'):
            if sha(folder/name)!=receipt['arrays'][name]:raise ValueError('Frozen head changed')
        logits.append(x@np.load(folder/'weight.npy',allow_pickle=False).T+np.load(folder/'bias.npy',allow_pickle=False))
    stacked=np.stack(logits).astype(np.float32);mean=stacked.mean(0);p=mean.argmax(1).astype(np.int64)
    if not np.array_equal(stacked,np.load(prepared/'head_logits.npy',allow_pickle=False)) or not np.array_equal(mean,np.load(prepared/'draft_logits.npy',allow_pickle=False)) or not np.array_equal(p,np.load(prepared/'draft_predictions.npy',allow_pickle=False)):
        raise ValueError('Pre-review prediction replay differs')
    result=analyze(packet,review,sources,units,p);result['revision']=revision
    target=out/revision;target.mkdir(parents=True,exist_ok=True)
    write(target/'reference.json',export_reference(packet,review))
    write(target/'summary.json',result);write(target/'units.json',units);write(target/'sources.json',sources)
    save_array(target/'targets.npy',targets(packet,review,units));save_array(target/'pre_review_predictions.npy',p)
    path=target/'report.md';text=report(result)
    if path.exists() and path.read_text(encoding='utf-8')!=text:raise ValueError('Frozen report differs')
    if not path.exists():path.write_text(text,encoding='utf-8')
    verify()
    files=('reference.json','summary.json','units.json','sources.json','targets.npy','pre_review_predictions.npy','report.md')
    write(target/'receipt.json',dict(revision=revision,packet_id=ident,protected=protected,
        outputs={n:sha(target/n) for n in files},code_sha256={n:sha(Path(__file__).with_name(n)) for n in
            ('heel_source_result_v51.py','heel_binary_core_v36.py','heel_semantic_v34.py')},
        exact_pre_review_replay=True,optimizer_steps=0,annotation_writes=0,reviewer_name_exported=False,
        domain_is_provisional=True,independent_test=False,verified_source_groups=0))
    print(dict(submitted=True,revision=revision,clips=10,segments=sum(status['counts'].values()),
        seconds=result['total_seconds'],classes=result['class_counts'],
        balanced_accuracy=result['comparisons']['frozen_pre_review']['balanced_accuracy'],optimizer_steps=0),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();freeze(a.root,a.output)
