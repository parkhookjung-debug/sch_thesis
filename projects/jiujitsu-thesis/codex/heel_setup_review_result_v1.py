"""Freeze submitted interval reviews; agreement is never model accuracy."""
import argparse
from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path
from heel_setup_video_v1 import LABELS,canonical,interval_reference,packet_id,validate_review


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def summarize(packet,heads):
    if set(heads)!={'1','2'}:raise ValueError('Two reviewer heads required')
    summaries={}
    for slot,h in heads.items():
        r=h['review'];v=validate_review(r,packet,slot)
        summaries[slot]=dict(revision=h['revision'],submitted=r['submitted'],interval_count=v['interval_count'],
            expert_confirmed=r['expert_confirmed'],prediction_exposure=r['prediction_exposure'],
            two_people_single_camera_confirmed=r['two_people_single_camera_confirmed'])
    ref=interval_reference(packet,heads['1']['review'],heads['2']['review'])
    result=dict(schema=1,packet_id=packet['packet_id'],source_title=packet['source_title'],
        source_start_s=packet['source_start_s'],source_end_s=packet['source_end_s'],duration_s=packet['duration_s'],
        reviews=summaries,reference=ref,ground_truth_approved=False,expert_independence_verified=False,
        agreement=None,positive_segments=[],model_accuracy=None,clinical_warning=None,injury_probability=None,
        new_model_calls=0,training_steps=0,scope='previously used competition development source; not held-out test')
    if ref['status']!='provisional_setup_intervals_not_adjudicated':return result
    durations={k:0. for k in LABELS}
    for row in ref['consensus']:durations[row['label']]+=row['end_s']-row['start_s']
    same=sum(durations.values());disagree=sum(x['end_s']-x['start_s'] for x in ref['disagreements']);duration=packet['duration_s']
    assessable=sum(v for k,v in durations.items() if k!='unassessable')
    result['agreement']=dict(agreed_duration_s=same,disagreement_duration_s=disagree,
        all_label_role_agreement_pct=100*same/duration,agreed_label_duration_s=durations,
        agreed_assessable_s=assessable,agreed_assessable_pct=100*assessable/duration,
        agreed_target_negative_s=durations['other_leg_control']+durations['no_visible_setup'],
        is_model_accuracy=False,denominator='clip time, not independent frame samples')
    for row in ref['consensus']:
        if row['label']!='heel_hook_setup_visible':continue
        previous=next((p for p in ref['consensus'] if p['end_s']==row['start_s']),None)
        if row['start_s']==0:onset='clip_start_censored'
        elif previous is None:onset='preceding_disagreement_or_uncovered_reference'
        elif previous['label']=='unassessable':onset='preceding_unassessable_not_confirmed_onset'
        else:onset='annotated_visible_transition_not_mechanical_onset'
        following=next((p for p in ref['consensus'] if p['start_s']==row['end_s']),None)
        if row['end_s']==duration:offset='clip_end_censored'
        elif following is None:offset='following_disagreement_or_uncovered_reference'
        elif following['label']=='unassessable':offset='following_unassessable_not_confirmed_offset'
        else:offset='annotated_visible_transition_not_mechanical_release'
        result['positive_segments'].append(dict(**copy.deepcopy(row),source_start_s=packet['source_start_s']+row['start_s'],
            source_end_s=packet['source_start_s']+row['end_s'],onset_status=onset,offset_status=offset,
            warning_latency_evaluable=False,injury_outcome_verified=False))
    return result


def markdown(r):
    lines=['# 실제 경기 구간 검토 결과','',f"- 클립 길이: {r['duration_s']:.3f}초",'- 자료: Garry Tonon–Shinya Aoki 경기의 기존 개발 구간',
        '- 전문가 독립성: 서로 다른 이름/전문가/AI 미노출 선언은 확인했지만 실제 독립성은 별도 검증되지 않음',
        '- 구간 합의는 잠정 참조이며 조정된 확정 정답이 아님','',f"상태: `{r['reference']['status']}`",'']
    for s,h in r['reviews'].items():lines.append(f"검토자 {s}: 제출 {h['submitted']}, {h['interval_count']}개 구간, revision `{h['revision']}`")
    if r['agreement'] is None:
        return '\n'.join(lines+['','제출/독립 검토 선언 조건이 충족되지 않아 합의 통계를 산출하지 않았다.','모델 성능과 부상 경고는 미산출.',''])
    a=r['agreement']
    lines+=['','## 잠정 일치 구간','','|클립 시간|상태|시전자 → 대상자|다리|','|---|---|---|---|']
    names={'heel_hook_setup_visible':'힐훅 설정 확인','other_leg_control':'다른 하체 제어','no_visible_setup':'설정 미확인','unassessable':'판단 불가'}
    for x in r['reference']['consensus']:
        role=f"{x['actor']} → {x['target']}" if x['label']=='heel_hook_setup_visible' else '-'
        side={'left':'왼쪽','right':'오른쪽','unknown':'미확인'}[x['side']]
        lines.append(f"|{x['start_s']:.3f}–{x['end_s']:.3f}초|{names[x['label']]}|{role}|{side}|")
    lines+=['',f"- 전체 시간의 라벨·선수·다리 일치: {a['all_label_role_agreement_pct']:.2f}% (모델 정확도 아님)",
        f"- 일치한 판단 가능 시간: {a['agreed_assessable_s']:.3f}초 / {r['duration_s']:.3f}초 ({a['agreed_assessable_pct']:.2f}%)",
        f"- 일치한 힐훅 비해당 시간: {a['agreed_target_negative_s']:.3f}초",
        f"- 검토자 불일치 시간: {a['disagreement_duration_s']:.3f}초",'',
        'A는 Shinya Aoki(검은 긴팔·파란 반바지), B는 Garry Tonon(노란 반팔)다. 선수 구분은 사람이 표시한 참조이며 자동 추적 성공을 증명하지 않는다.',
        '판단 불가 구간을 자동으로 힐훅 없음/안전/정상 관절 상태로 채우지 않는다.','',
        '## 경계의 한계','']
    for x in r['positive_segments']:
        lines.append(f"- 양성 구간 source PTS: {x['source_start_s']:.3f}–{x['source_end_s']:.3f}초; onset `{x['onset_status']}`, offset `{x['offset_status']}`.")
    lines+=['','판단 불가 뒤에 처음 확인된 시점을 실제 기술 시작으로 간주하지 않는다. 클립 끝에서 잘린 양성 구간을 실제 해제나 탭 시점으로 간주하지 않는다. 이 참조로 조기 경고 선행 시간이나 부상 예측 성공을 계산하지 않았다.',
        '', '## 다음 비교의 조건','',
        '현재 자료에서는 확인된 양성 구간과 판단 불가 구간만 존재할 수 있다. 비힐훅으로 확실히 판단 가능한 구간이 없으면 오탐률·특이도와 균형 잡힌 분류 성능을 입증할 수 없다. 확인 가능한 비해당 구간, 양성 전후 맥락, 다른 선수·경기 그룹이 필요하다.',
        '새 평가 계획을 모델 출력 전에 고정하고 원본 경기 단위 split과 이용 조건을 확인한다. 이 구간으로 기준을 조정하면 개발 적응으로 기록한다. 실제 경기 결과/영상의 탭만으로 부상 발생이나 예방 효과를 단정하지 않는다.',
        '', '새 모델 추론 0회, 학습 0회. 기존 설명 영상의 기하 진단 결과를 이 경기의 탐지 정확도로 전용하지 않았다. 사람 답안은 수정하지 않았다.','']
    return '\n'.join(lines)


def freeze(packet_path,annotations,output):
    packet=read(packet_path/'packet.json');original=copy.deepcopy(packet);ident=original.pop('packet_id')
    if packet_id(original)!=ident or sha(packet_path/'context.mp4')!=packet['context_sha256']:raise ValueError('Packet/video integrity failure')
    for row in packet['frames']:
        if sha(packet_path/'frames'/f"{row['key']}.png")!=row['image_sha256']:raise ValueError('Raw frame changed')
    heads={};snapshots={};before={}
    for s in ('1','2'):
        h=annotations/f'reviewer_{s}/head.json';before[s]=sha(h);rev=read(h)['revision']
        if not isinstance(rev,str) or len(rev)!=64 or any(x not in '0123456789abcdef' for x in rev):raise ValueError('Invalid revision')
        path=annotations/f'reviewer_{s}/revisions/{rev}.json'
        if sha(path)!=rev:raise ValueError('Revision integrity failure')
        commit=read(path);heads[s]=dict(revision=rev,review=commit['review']);snapshots[s]=path.read_bytes()
    result=summarize(packet,heads)
    if output.exists():raise ValueError('Frozen output exists; use new revision output')
    for s,h in before.items():
        if sha(annotations/f'reviewer_{s}/head.json')!=h:raise ValueError('Reviews changed during read')
    output.mkdir(parents=True);(output/'private_review_snapshots').mkdir()
    for s,raw in snapshots.items():(output/'private_review_snapshots'/f'reviewer_{s}.json').write_bytes(raw)
    (output/'summary.json').write_bytes(canonical(result));(output/'report.md').write_text(markdown(result),encoding='utf-8')
    files={str(p.relative_to(output)):sha(p) for p in output.rglob('*') if p.is_file()}
    (output/'receipt.json').write_bytes(canonical(dict(packet_id=ident,packet_sha256=sha(packet_path/'packet.json'),
        reviewer_heads_sha256=before,review_revisions={s:h['revision'] for s,h in heads.items()},
        output_hashes=files,script_sha256=sha(Path(__file__)),reference_core_sha256=sha(Path(__file__).with_name('heel_setup_video_v1.py')),
        annotation_modified=False,private_snapshots_local_only=True,new_model_calls=0,training_steps=0)))
    print(json.dumps({k:result[k] for k in ('reference','agreement','positive_segments')},ensure_ascii=True,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packet',type=Path,required=True);p.add_argument('--annotations',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();freeze(a.packet,a.annotations,a.output)
