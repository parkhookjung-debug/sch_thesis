"""Freeze submitted review revisions and report the fixed development comparison."""
import argparse
from datetime import datetime, timezone
from itertools import combinations, permutations
import math
from pathlib import Path
import shutil

from small_expert_review_app.server import Store, read, sha
from small_expert_review_v1 import canonical, evaluate, references, SETTINGS


def brute_matches(predictions,targets):
    """Independent distance-matching check for groups with at most two candidates."""
    n=min(len(predictions),len(targets))
    if not n:return []
    best=None
    for rows in combinations(range(len(predictions)),n):
        for columns in permutations(range(len(targets)),n):
            distances=[math.dist(predictions[i]['xy'],targets[j][1]) for i,j in zip(rows,columns)]
            cost=sum(distances)
            if best is None or cost<best[0]:best=(cost,distances)
    return best[1]


def verify_metrics(packet,ref,predictions,evaluation):
    for method,metric in evaluation['metrics'].items():
        total=hits=matched=missing=0;error=0.
        for frame in packet['frames']:
            key=frame['key'];r=ref['frames'][key]
            if not r['owner_eligible']:continue
            human=r['athletes'];anchors=predictions[key]['target_noses']
            costs=[[math.dist(x,human[a]['nose']) for a in ('A','B')] for x in anchors]
            mapping=min(permutations((0,1)),key=lambda m:sum(costs[i][m[i]] for i in (0,1)))
            eligible=all(costs[i][j]<=SETTINGS['owner_nose_max_px']
                and costs[i][1-j]-costs[i][j]>=SETTINGS['owner_assignment_margin_px']
                and costs[1-i][j]-costs[i][j]>=SETTINGS['owner_assignment_margin_px'] for i,j in enumerate(mapping))
            for index,athlete in enumerate(('A','B')):
                for kind in ('knee','ankle'):
                    gt=[(j,xy) for j,xy in human[athlete].items() if j.endswith('_'+kind)]
                    pred=[p for p in predictions[key]['conditions'][method]
                        if eligible and mapping[p['owner']]==index and p['kind']==kind]
                    distances=brute_matches(pred,gt)
                    total+=len(gt);matched+=len(distances);missing+=len(gt)-len(distances)
                    hits+=sum(d<=SETTINGS['hit_px'] for d in distances);error+=sum(distances)
        for key,value in dict(eligible_visible_points=total,hits_at_10px=hits,matched_points=matched,missing_points=missing).items():
            if metric[key]!=value:raise ValueError(f'Independent matching check failed: {method}/{key}')
        if not math.isclose(metric['matched_error_sum_px'],error,abs_tol=1e-8):raise ValueError('Independent error sum differs')


def summarize(packet,loaded,predictions):
    reviews=[loaded[s]['review'] for s in ('1','2')]
    evaluation=evaluate(packet,*reviews,predictions)
    if evaluation['metrics'] is None:raise ValueError('Both submitted eligible reviews are required for this result report')
    ref=references(packet,*reviews);verify_metrics(packet,ref,predictions,evaluation)
    maps={m:{(f['frame'],p['athlete'],p['joint']):p['distance_px']
        for f in evaluation['frame_details'] if f['method']==m for p in f['matches']} for m in packet['methods']}
    retained=maps['cross_model_temporal'];base=maps['RTMO'];common=sorted(set(retained)&set(base))
    shared=dict(points=len(common),rtmo_hits=sum(base[k]<=SETTINGS['hit_px'] for k in common),
        temporal_hits=sum(retained[k]<=SETTINGS['hit_px'] for k in common),
        rtmo_mean_px=sum(base[k] for k in common)/len(common) if common else None,
        temporal_mean_px=sum(retained[k] for k in common)/len(common) if common else None)
    rows=[]
    for f in packet['frames']:
        key=f['key']
        for a in ('A','B'):
            for joint,xy in ref['frames'][key]['athletes'][a].items():
                if joint=='nose' or not ref['frames'][key]['owner_eligible']:continue
                k=(key,a,joint);rows.append(dict(frame=key,athlete=a,joint=joint,
                    method_errors_px={m:maps[m].get(k) for m in packet['methods']}))
    disagreements=[]
    for d in ref['disagreements']:
        row=dict(d)
        p,q=[r['frames'][d['frame']]['athletes'][d['athlete']]['points'][d['joint']] for r in reviews]
        row['distance_px']=math.dist(p['xy'],q['xy']) if p['xy'] is not None and q['xy'] is not None else None
        disagreements.append(row)
    excluded=[]
    for f in packet['frames']:
        for a in ('A','B'):
            for j,p in reviews[0]['frames'][f['key']]['athletes'][a]['points'].items():
                q=reviews[1]['frames'][f['key']]['athletes'][a]['points'][j]
                if j!='nose' and p['state']==q['state'] and p['state']!='visible':
                    excluded.append(dict(frame=f['key'],athlete=a,joint=j,state=p['state']))
    metrics=evaluation['metrics'];best=max(m['hits_at_10px'] for m in metrics.values())
    leaders=[m for m,s in metrics.items() if s['hits_at_10px']==best]
    result=dict(schema=1,created_at=datetime.now(timezone.utc).isoformat(),packet_id=packet['packet_id'],
        review_revisions={s:loaded[s]['revision'] for s in ('1','2')},
        reviewer_declarations={s:dict(validation=loaded[s]['validation'],expert_confirmed=loaded[s]['review']['expert_confirmed'],
            prediction_exposure=loaded[s]['review']['prediction_exposure']) for s in ('1','2')},
        distinct_declared_names=reviews[0]['reviewer_name'].strip().casefold()!=reviews[1]['reviewer_name'].strip().casefold(),
        real_independence_verified=False,reference_not_adjudicated=True,independent_arithmetic_check=True,
        fixed_evaluation=evaluation,same_matched_reference_points=shared,per_point_comparison=rows,
        coordinate_disagreements=disagreements,shared_nonvisible_lower_points=excluded,
        best_observed_primary_methods=leaders,
        conclusion=f"Best observed primary hit count: {', '.join(leaders)}. Small adapted development segment only; no general superiority claim.",
        training_steps=0,model_changes=0,clinical_warning=None)
    return result


def markdown(result):
    ev=result['fixed_evaluation'];ref=ev['reference_summary'];shared=result['same_matched_reference_points']
    denominator=ref['eligible_lower_points']
    names={'BUCTD_independent80':'BUCTD 독립 후보','RTMO':'RTMO','PMPose_no_mask':'PMPose (무마스크)',
        'cross_model':'현재 프레임 다모델 합의','cross_model_temporal':'다모델 + 시간 합의'}
    progress=' / '.join(f"검토자 {s}: {v['validation']['reviewed']}항목, 보이는 점 {v['validation']['visible']}개" for s,v in result['reviewer_declarations'].items())
    regressions=[r for r in result['per_point_comparison'] if r['method_errors_px']['RTMO'] is not None
        and r['method_errors_px']['RTMO']<=SETTINGS['hit_px'] and r['method_errors_px']['cross_model_temporal'] is not None
        and r['method_errors_px']['cross_model_temporal']>SETTINGS['hit_px']]
    lines=['# 원본 3장 검토 후 고정 조건 비교 결과','',
        '## 평가 범위','',
        f'- 두 검토본 모두 제출: {progress}. 서로 다른 검토자 이름·전문가 확인·AI 예측 사전 노출 없음으로 저장되어 있다. 실제 서로 다른 전문가인지와 독립성은 입력 선언만으로 검증한 것이 아니다.',
        f"- 잠정 합의 하체 점 {denominator}/{ref['possible_lower_points']}; 평가 가능 선수 소유권 기준 프레임 {ref['eligible_owner_frames']}/3. 두 검토자가 공통 비가시성으로 표시한 하체 {len(result['shared_nonvisible_lower_points'])}점과 합의 기준을 통과하지 못한 항목 {len(result['coordinate_disagreements'])}개를 별도로 기록했다.",
        '- 기존 모델 출력·중복 제거 규칙·8px 합의/10px 적중 기준을 바꾸지 않았다. 새로운 추론·학습·모델 교체는 하지 않았다. 제출본의 좌표를 수정하거나 AI 답지로 대체하지 않았다.',
        '- 선수별 무릎/발목 종류 안에서 좌우를 구분하지 않은 위치 매칭이다. 640×360 분석 좌표의 10px 적중률이며 전체 영상 인식률·COCO AP·임상 안전 지표가 아니다.',
        '', '## 결과','', f'| 방법 | 10px 이내 적중 / {denominator}점 | 미검출·보류 | 매칭 점 평균 오차 |',
        '|---|---:|---:|---:|']
    for m in ('BUCTD_independent80','RTMO','PMPose_no_mask','cross_model','cross_model_temporal'):
        s=ev['metrics'][m]
        error=f"{s['mean_error_of_matched_points_px']:.2f}px" if s['mean_error_of_matched_points_px'] is not None else '미산출'
        lines.append(f"| {names[m]} | {s['hits_at_10px']}/{denominator} ({s['owner_conditioned_sidefree_hit_fraction_at_10px']*100:.1f}%) | {s['missing_points']} | {error} ({s['matched_points']}점) |")
    lines.extend(['','## 해석','',
        f"- 이번 구간에서 가장 많은 점을 맞춘 방법: {', '.join(names[m] for m in result['best_observed_primary_methods'])}. 다모델 합의/시간 합의 적중 수는 각각 {ev['metrics']['cross_model']['hits_at_10px']}/{ev['metrics']['cross_model_temporal']['hits_at_10px']}다.",
        f"- 시간 합의 방식은 {ev['metrics']['cross_model_temporal']['missing_points']}점을 보류했다. 서로 다른 매칭 점 수로 계산한 평균 오차를 직접 비교해서 인식 성능이 향상됐다고 주장하면 안 된다.",
        f"- 공통 매칭 {shared['points']}점에서도 RTMO {shared['rtmo_hits']}/{shared['points']}점, 시간 합의 {shared['temporal_hits']}/{shared['points']}점 적중. 평균 오차는 각각 {shared['rtmo_mean_px']:.2f}px, {shared['temporal_mean_px']:.2f}px다. 이번 표본은 합의 방법의 우월성을 지지하지 않는다.",
        f'- RTMO는 맞췄으나 시간 합의 방식은 틀린 공통 매칭 점 {len(regressions)}개를 상세 JSON에 기록했다. 모든 평가점의 모델별 오차도 보존했다.',
        '- 상대 선수 합의점 근처 후보 수는 상세 JSON에 보존했다. 후보 수가 줄어들어 수치가 낮아질 수 있으므로 이 수치만으로 선수 식별 정확도가 개선됐다고 할 수 없다.',
        '', '## 검토자 간 차이','', '| 프레임 | 선수 | 관절 | 표시 간 거리 |','|---|---|---|---:|'])
    korean={'left_knee':'왼 무릎','left_ankle':'왼 발목','right_ankle':'오른 발목'}
    for d in result['coordinate_disagreements']:
        distance=f"{d['distance_px']:.2f}px" if d['distance_px'] is not None else '좌표 비교 불가'
        lines.append(f"| {d['frame']} | {d['athlete']} | {korean.get(d['joint'],d['joint'])} | {distance} |")
    lines.extend(['','8px 기준을 약간 넘은 점도 그대로 제외했다. 높은 점수를 얻기 위해 기준을 바꾸거나 두 표시 중 모델에 가까운 쪽을 선택하지 않았다. 이후 필요하면 전문가 조정으로 별도의 참조 버전을 만들되, 이번 동결 결과를 보존해야 한다.',
        '', '## 다음 개선의 우선순위','',
        '1. RTMO를 기준 비교 모델로 유지하고, 현재 합의 방법을 더 좋은 운영 모델로 승격하지 않는다.',
        '2. 정확한 점까지 버리는 보류와, RTMO 좌표를 PMPose 좌표로 대체하면서 생기는 오류를 분리해 개선한다. 현재 자료에 맞춰 임계값을 조절한 결과는 독립 검증으로 부르지 않는다.',
        '3. 이번 3장과 다른 두 사람 단일 카메라 구간에서 동일 규칙을 고정한 채 검증한다. 더 깊은 가림에서는 선수 소유권과 관절 위치의 평가 가능 비율도 함께 보고한다.',
        '', '## 보관과 제한','',
        f"- 검토본 1 revision: `{result['review_revisions']['1']}`",
        f"- 검토본 2 revision: `{result['review_revisions']['2']}`",
        f"- 패킷: `{result['packet_id']}`",
        '- 평가 JSON, 점별 비교 JSON, 제출 당시 원본 revision 파일을 보관한다. 원본 검토자 이름이 들어가는 revision 스냅샷은 로컬 연구용으로만 다룬다.',
        '- 두 검토자 잠정 합의이며 제3자 조정이 끝난 정답이 아니다. 3장은 같은 짧은 개발 구간이고 기존 중복 제거 적응에 사용한 출처이므로 독립 테스트나 유의한 일반화 결과가 아니다.',
        '- 부상 발생/과신전 경고/3D 회전/각속도/ROM/힘을 이 평가로 검증하지 않았다. 영상 학습·재배포 권한도 여전히 미확인이다.', ''])
    return '\n'.join(lines)


def run(packet_path,reviews_path,output):
    packet_path,reviews_path,output=Path(packet_path),Path(reviews_path),Path(output)
    if output.exists():raise ValueError('Refusing to overwrite a frozen result directory')
    for s in ('1','2'):
        if not (reviews_path/f'reviewer_{s}/head.json').is_file():raise ValueError('Missing existing reviewer head')
    store=Store(packet_path,reviews_path)
    loaded={s:store.load(s) for s in ('1','2')}
    result=summarize(store.packet,loaded,store.predictions)
    expected={s:loaded[s]['revision'] for s in ('1','2')}
    if {s:read(reviews_path/f'reviewer_{s}/head.json')['revision'] for s in ('1','2')}!=expected:
        raise ValueError('Reviews changed during evaluation; rerun with stable submissions')
    output.mkdir(parents=True);(output/'review_snapshots').mkdir()
    for s,rev in expected.items():
        src=reviews_path/f'reviewer_{s}/revisions/{rev}.json'
        if sha(src)!=rev:raise ValueError('Submitted revision was altered')
        shutil.copyfile(src,output/'review_snapshots'/f'reviewer_{s}_{rev}.json')
    (output/'evaluation.json').write_bytes(canonical({**result['fixed_evaluation'],'packet_id':result['packet_id'],'review_revisions':expected}))
    (output/'comparison.json').write_bytes(canonical(result))
    (output/'report.md').write_text(markdown(result),encoding='utf-8')
    receipt=dict(review_revisions=expected,packet_id=result['packet_id'],
        files={str(p.relative_to(output)):sha(p) for p in sorted(output.rglob('*')) if p.is_file()},
        actual_reviews_modified=False,independent_arithmetic_check=True,model_changes=0,training_steps=0)
    (output/'receipt.json').write_bytes(canonical(receipt));print(result['conclusion'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,required=True)
    p.add_argument('--reviews',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.packet,a.reviews,a.output)
