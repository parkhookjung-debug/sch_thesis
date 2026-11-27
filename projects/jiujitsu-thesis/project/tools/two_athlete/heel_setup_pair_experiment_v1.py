"""Frozen three-clip missingness ablation; coverage is not detection accuracy."""
import argparse
from collections import Counter
import json
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_setup_upper_pair_v1 import UpperPairCandidates,VARIANT
from heel_setup_video_v1 import InteractionCandidates,SETTINGS
from upper_duplicate_v1 import suppress

ROOT=Path('D:/Assign/JIUJITSU')
LOCAL=Path(__file__).parent
OUT=LOCAL/'output/heel_setup_pair_comparison_v1'
CLIPS=[('tonon_reviewed','heel_setup_pair_tonon_positive_plan_v1'),
       ('tonon_guard_candidate','heel_setup_pair_tonon_guard_plan_v1'),
       ('polaris_pair_candidate','heel_setup_pair_polaris_plan_v1')]


def protected():
    from small_expert_review_install_v1 import PROTECTED
    paths=[ROOT/p for p in PROTECTED]
    for store in ('small_expert_review_v1','heel_setup_intervals_v1','heel_setup_tonon_match_intervals_v1'):
        paths += [ROOT/'data/annotations'/store/f'reviewer_{s}/head.json' for s in ('1','2')]
    paths += [ROOT/'data/derived/two_athlete/models/rtmo_l_body7_640/end2end.onnx']
    return {str(p):sha(p) for p in paths}


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    files=['heel_setup_upper_pair_v1.py','heel_setup_pair_experiment_v1.py','heel_setup_pair_plan_v1.py',
           'heel_setup_video_v1.py','upper_duplicate_v1.py','heel_setup_geometry_probe_v1.py']
    reference=ROOT/'data/derived/two_athlete/heel_setup_tonon_review_results_v1/summary.json'
    write(OUT/'frozen_plan.json',dict(code_hashes={n:sha(LOCAL/n) for n in files},
          protected_before=protected(),baseline_settings=SETTINGS,variant_settings=VARIANT,
          reference_path=str(reference),reference_sha256=sha(reference),
          comparison_frozen_before_new_model_outputs=True,training_steps=0,
          labels_known_development=True,held_out_test=False,
          clips=[dict(name=n,plan=str(LOCAL/'output'/p),plan_sha256=sha(LOCAL/'output'/p/'plan.json'),
                      inference=str(LOCAL/'output'/f'{n}_pair_inference_v1')) for n,p in CLIPS]))
    print('Frozen comparison plan; expert answers unchanged')


def row_summary(rows):
    return dict(samples=len(rows),statuses=dict(Counter(r['status'] for r in rows)),
                geometry_available=sum(r['status']=='geometry_only_unverified' for r in rows),
                continued_samples=sum(r.get('continued',False) for r in rows),
                temporal_candidate_frames=sum(any(x['pair_relational_temporal'] is True for x in r['rows']) for r in rows),
                fully_unknown_proxy_frames=sum(not r['rows'] or all(x['pair_relational_temporal'] is None for x in r['rows']) for r in rows))


def analyze():
    frozen=read(OUT/'frozen_plan.json')
    if protected()!=frozen['protected_before']:raise ValueError('Protected heads or models changed')
    for name,digest in frozen['code_hashes'].items():
        if sha(LOCAL/name)!=digest:raise ValueError('Frozen code changed: '+name)
    reference=read(Path(frozen['reference_path']))
    if sha(Path(frozen['reference_path']))!=frozen['reference_sha256']:raise ValueError('Reference changed')
    results=[];all_rows=[];elapsed=[]
    for clip in frozen['clips']:
        plan_path=Path(clip['plan']);out=Path(clip['inference'])
        plan=read(plan_path/'plan.json');receipt=read(out/'inference_receipt.json')
        if sha(plan_path/'plan.json')!=clip['plan_sha256'] or receipt['plan_sha256']!=clip['plan_sha256']:
            raise ValueError('Plan changed')
        if receipt['packet_id']!=plan['packet_id'] or len(receipt['cache'])!=len(plan['tasks']):raise ValueError('Incomplete inference')
        baseline,variant=InteractionCandidates(),UpperPairCandidates()
        counts,kept=Counter(),Counter();old,new=[],[];clip_rows=[]
        for task,cache in zip(plan['tasks'],receipt['cache']):
            path=out/'cache'/f"{task['key']}.json"
            if cache['key']!=task['key'] or sha(path)!=cache['sha256']:raise ValueError('Cache mismatch')
            sample=read(path)
            if sample['task']!=task:raise ValueError('Task mismatch')
            people=suppress(sample['people'])['candidates']
            counts[len(sample['people'])]+=1;kept[len(people)]+=1
            a=baseline.step(people,task['time_s']);b=variant.step(people,task['time_s'])
            old.append(a);new.append(b);elapsed.append(sample['elapsed_s'])
            clip_rows.append(dict(clip=clip['name'],task=task,baseline=a,variant=b))
        result=dict(name=clip['name'],packet_id=plan['packet_id'],candidate_counts=dict(counts),
                    kept_candidate_counts=dict(kept),baseline=row_summary(old),variant=row_summary(new),
                    labels='two-reviewer provisional reference' if clip['name']=='tonon_reviewed' else 'unreviewed candidate; no event GT',
                    model_accuracy=None,false_positive_rate=None,warning_latency=None,injury_probability=None)
        if clip['name']=='tonon_reviewed':
            positives=reference['positive_segments']
            selected=[i for i,t in enumerate(plan['tasks']) if any(p['start_s']<=t['time_s']<p['end_s'] for p in positives)]
            result['within_provisional_positive']=dict(sampled_frames=len(selected),
                baseline=row_summary([old[i] for i in selected]),variant=row_summary([new[i] for i in selected]),
                interpretation='geometry/candidate availability only; unverified actor, target and side; not recall',
                real_onset_known=False,clip_end_censored=True)
        results.append(result);all_rows.extend(clip_rows)
    summary=dict(clips=results,total_new_pose_calls=len(all_rows),extra_pose_calls_for_variant=0,
                 inference_mean_s=sum(elapsed)/len(elapsed),timing_scope='CPU preprocessing/forward/decode; not realtime end-to-end',
                 training_steps=0,model_accuracy=None,injury_probability=None,
                 protected_unchanged=protected(),limitations=[
                     'Coverage and two-candidate counts are not pose or event accuracy',
                     'Skeleton ownership, physical IDs, side and heel grip unverified',
                     'No independently labeled negative footage or held-out evaluation',
                     'Native gray change is a cut diagnostic, not a cut-free certification',
                     'Publication and training rights for public video unverified',
                     'Alternative upper gate was designed after reviewing development problems'])
    write(OUT/'samples.json',all_rows);write(OUT/'summary.json',summary)
    report=['# 경기 영상 상체 연결점 비교 진단','',
            '코 필수 기존 방식과 가시 어깨·골반 체인 방식. 같은 RTMO 캐시를 사용한 개발 비교이며 정확도 검증이 아니다.','',
            '| 구간 | 표본 | 기존 계산 가능 | 대안 계산 가능 | 기존/대안 지속 후보 프레임 |',
            '|---|---:|---:|---:|---:|']
    for r in results:
        a,b=r['baseline'],r['variant']
        report.append(f"| {r['name']} | {a['samples']} | {a['geometry_available']} | {b['geometry_available']} | {a['temporal_candidate_frames']}/{b['temporal_candidate_frames']} |")
    report += ['',f"실제 새 포즈 추론 {len(all_rows)}회. 추가 학습 0회. 대안 비교를 위한 추가 포즈 추론 0회.",
               '기존 양성 구간은 직전 8초 판정불가, 이후 2.12초 잠정 합의이며 실제 시작·해제 시점은 확인되지 않았다.',
               '새 두 구간은 정답 미작성. 음성 후보를 자동 음성으로, 하체 얽힘을 자동 힐훅으로 처리하지 않는다.',
               '공격자·대상·좌우 관절 대응이 검증되지 않아 재현율, 오경보율, 조기 경고 시간을 계산하지 않는다.',
               '코 누락을 처리해도 하체 가림·잘못된 스켈레톤 연결은 해결된 것이 아니다.',
               '', '## 참고 방향',
               '[RTMO (CVPR 2024)](https://openaccess.thecvf.com/content/CVPR2024/html/Lu_RTMO_Towards_High-Performance_One-Stage_Real-Time_Multi-Person_Pose_Estimation_CVPR_2024_paper.html): 기존 포즈 백본 사용.',
               '[SkeleTR (ICCV 2023)](https://openaccess.thecvf.com/content/ICCV2023/html/Duan_SkeleTR_Towards_Skeleton-based_Action_Recognition_in_the_Wild_ICCV_2023_paper.html): 짧은 스켈레톤 시퀀스와 사람 간 상호작용을 다루는 방향 참고. SkeleTR 학습·재현은 하지 않았으며 이번 규칙을 해당 논문 알고리즘으로 주장하지 않는다.','']
    path=OUT/'report.md';raw='\n'.join(report).encode('utf-8')
    if path.exists() and path.read_bytes()!=raw:raise ValueError('Frozen report exists')
    if not path.exists():path.write_bytes(raw)
    write(OUT/'receipt.json',dict(plan_sha256=sha(OUT/'frozen_plan.json'),
          artifacts={n:sha(OUT/n) for n in ('summary.json','samples.json','report.md')},protected_unchanged=protected()))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','analyze']);a=p.parse_args()
    (freeze if a.stage=='freeze' else analyze)()
