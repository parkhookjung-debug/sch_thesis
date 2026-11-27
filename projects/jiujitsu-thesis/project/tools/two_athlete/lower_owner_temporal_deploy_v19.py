"""Install two bounded seed ablations and reproduce scores without GPU reruns."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run

FILES=('lower_owner_temporal_v19.py','lower_owner_temporal_prepare_v19.py','lower_owner_temporal_raw_prepare_v19.py',
       'lower_owner_temporal_infer_v19.py','lower_owner_temporal_analyze_v19.py','lower_owner_temporal_report_v19.py',
       'lower_owner_temporal_deploy_v19.py','test_lower_owner_temporal_v19.py','test_lower_owner_temporal_raw_v19.py')
PHASES=('lower_owner_temporal_v19','lower_owner_temporal_raw_v19','lower_owner_temporal_comparison_v19')


def install():
    stage=Path(__file__).parent.resolve();root=Path('D:/Assign/JIUJITSU');base=root/'data/derived/two_athlete';tools=root/'tools/two_athlete'
    outputs={n:base/n for n in PHASES};record=outputs[PHASES[2]]/'deployment_receipt.json'
    if record.exists():raise ValueError('Completed phase exists')
    protected={}
    for n in PHASES[:2]:
        plan=read(stage/'output'/n/'plan.json');protected.update(plan['protected'])
        if any(sha(stage/f)!=h for f,h in plan['code_sha256'].items()):raise ValueError('Sealed code changed')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Protected artifact changed')
    old=(root/'RESUME.md').read_bytes();old_sha=sha(root/'RESUME.md');copied={}
    def copy(source,target):
        copy_checked(source,target);copied[str(target.relative_to(root))]=sha(target)
    for name in FILES:copy(stage/name,tools/name)
    for name in PHASES:
        source=stage/'output'/name
        for p in sorted(source.rglob('*')):
            if p.is_file():
                if p.suffix in ('.lock','.partial','.tmp'):raise ValueError('Incomplete output')
                copy(p,outputs[name]/p.relative_to(source))
    folder=outputs[PHASES[2]]
    copy(stage/'lower_owner_temporal_visual_v19.md',folder/'report/visual_notes.md')
    copy(stage/'lower_owner_temporal_visual_v19.md',root/'docs/lower_owner_temporal_visual_v19.md')
    copy(stage/'output'/PHASES[2]/'report/report.md',root/'docs/lower_owner_temporal_v19.md')
    python=root/'.venv-maskpose/Scripts/python.exe';tracking=root/'.venv-tracking/Scripts/python.exe';topdown=root/'.venv-topdown/Scripts/python.exe'
    for label,cwd in (('C',stage),('D',tools)):
        text=run([python,'-B','-m','unittest','test_lower_owner_reference_v15','test_lower_owner_server_v15',
            'test_small_expert_review_v1','test_small_expert_review_result_v1','test_lower_owner_evaluate_v16',
            'test_lower_owner_partial_v17','test_lower_owner_reassociate_v18','test_lower_owner_temporal_v19',
            'test_lower_owner_temporal_raw_v19'],cwd,folder/f'tests_{label}.txt')
        if 'Ran 177 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Regression failure')
    for name in PHASES[:2]:
        text=run([tracking,'-B',tools/'lower_owner_temporal_infer_v19.py','--phase',outputs[name]],tools,folder/(name+'_cache_replay_D.txt'))
        if "'new_model_calls_this_run': 0" not in text or "'new_lk_calls_this_run': 0" not in text:raise ValueError('Inference cache missed')
        run([python,'-B',tools/'lower_owner_temporal_analyze_v19.py','--phase',outputs[name]],tools,folder/(name+'_analysis_replay_D.txt'))
    run([topdown,'-B',tools/'lower_owner_temporal_report_v19.py','--strict',outputs[PHASES[0]],'--raw',outputs[PHASES[1]],
         '--output',folder/'report'],tools,folder/'report_replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copied/replayed bytes differ')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Human/model/cache source changed')
    if sha(root/'RESUME.md')!=old_sha:raise ValueError('Concurrent resume edit')
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not old.startswith(marker):raise ValueError('Resume marker mismatch')
    entry='''## 2026-10-06: RGB외형·시간적 소유권 v19 (CoTracker GPU실행/개선 없음)

사용자 해봐 승인. 같은v17 12장/26visible하체/4장10ownerGT/후보80 유지. 과거<=1초 마지막3자동쌍 RGB prefix, LK와공식CoTracker3 FP32 GPU forward+역prefixreturn 각1비교. 최대32frames/48queries; 미래0/queryGT0/새영상0/새RTMO·RTMW0/학습0/답지변경0. CoTracker pointtracker를owner classifier라고하지않음. 원본modelSHA2670d456... 및vendorcommit82e02e... 확인. 상체부터v18현재modelanchor대응,lowerpatchHSV192sqrt/Hellinger/12px거리/.25margin. 이동좌표측정fillX/aux16점ownerunknown 유지.

agreement seed RTMO/RTMW12px/.3/상대margin8, eligible7/총lowerquery22. 실제CoTracker14call/LK144. 추적coverage후GT채점전에rawRTMWpositive현재시작점별도plan등록(개발ablation/not사전등록), 같은prefix/고정문턱/raweligible8/152lowerquery, 실제CoTracker16call/LK152. 합계본30GPU modelcalls/296LK/optimizer0. 새의미classifier학습X/실시간FPSX/공식onlineAPI아님offlineprefixonly. queryframeoverwrite는채점X/supportgrid제외. visibility>.9/confidence>=.6/왕복1.5px은anatomicalvisibility아님.

두seed군 input_slot/LKmotion/LKRGB/CoTrackerRGB fallback모두位置19/26·owner3/10(20px4/10)/슬롯변경0. selective agreement0/10(64소유권보류),raw1/10(50보류). 후보80/모든현재좌표exact/분모유지. raw152query중LK97/CT104왕복생존은독립관절/정답수X; agreement양쪽17생존. primarycase03 sample1CTlower4/sample2 11생존 but양쪽상체대응불가 usable0. case04 sample1 8usable2current소유권제안/sample2 20usable5제안모두기존slot지지. 소유권개선없음/보류를precision개선으로주장X/운영승격X/경고0/각도ROM그립탭부상X.

4그림 rawRGBoldseed/currentGT/baseline/CTpixels/LKRGB/CTselective 비교. oldpinkgreen inputslot/notA/B; currentyellowcyan owner가설/grayunknown, CTpixel은관절semantic아님. docs/lower_owner_temporal_v19.md,visual. C/D각177tests(skip0),D두track캐시 model추가0/LK추가0/분석·4PNG exact재현. GPU전체fresh재추론감사아님(cache 재현 범위명시). 원humanheads·v16/v17/v18·자동cache·sourceRGB·modelhash 불변/이력보존.

CoTracker3 ICCV2025/CVF논문및공식github, OpenCV공식LK참고. 기존점추적이query의관절종류/owner정답을새로알아내지않음. 상체대응실패와seed의semantic/owner가병목후보/인과원인증명아님. 다음은pointtracker반복추가보다 관절의미·선수귀속학습자료/표현을분리준비. 현재evalGT학습한다면개발학습명시/다른원본·선수세션holdout필요; AI예측을답지삼아평가X. 사용자다음승인후.

'''
    (root/'RESUME.md').write_bytes(marker+b'\n\n'+entry.encode('utf-8')+old[len(marker):].lstrip(b'\r\n'))
    summaries={n:read(outputs[n]/'analysis/summary.json') for n in PHASES[:2]}
    write(record,dict(status='pixel_tracking_without_ownership_improvement',tests_C=177,tests_D=177,
        actual_original_cotracker_calls=30,actual_original_lk_calls=296,cached_new_model_calls=0,cached_new_lk_calls=0,
        training_steps=0,current_coordinate_changes=0,model_promoted=False,production_alerts=0,
        methods={n:s['methods'] for n,s in summaries.items()},copied_replay_exact=True,copied=copied,
        protected_unchanged=protected,resume_history_preserved=True,fresh_full_gpu_reinference_audited=False))
    print(dict(installed=True,tests_C=177,tests_D=177,actual_model_calls=30,owner_improvement=False))


if __name__=='__main__':install()
