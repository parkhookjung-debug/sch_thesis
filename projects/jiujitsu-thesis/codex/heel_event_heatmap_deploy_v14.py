"""Install isolated raw-map audit, verify regressions, preserve earlier results."""
import os
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run
from heel_event_reference_deploy_v4 import DATA_TESTS,MODEL_TESTS
from heel_event_rotation_deploy_v10 import EXTRA_DATA_TESTS

FILES=('heel_event_heatmap_v14.py','test_heel_event_heatmap_v14.py','heel_event_heatmap_infer_v14.py',
       'heel_event_heatmap_analyze_v14.py','heel_event_heatmap_report_v14.py','heel_event_heatmap_deploy_v14.py')


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/heel_event_heatmap_v14';output=root/'data/derived/two_athlete/heel_event_heatmap_v14'
    if (output/'deployment_receipt.json').exists():raise ValueError('Completed phase already installed')
    plan=read(source/'plan.json');summary=read(source/'analysis/summary.json');protected=plan['protected']
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Prior model/review changed')
    if any(sha(stage/n)!=h for n,h in plan['code_sha256'].items()):raise ValueError('Sealed code changed')
    previous=(root/'RESUME.md').read_bytes();resume_sha=sha(root/'RESUME.md');copied={}
    def copy(p,target):
        copy_checked(p,target);copied[str(target.relative_to(root))]=sha(target)
    for name in FILES:copy(stage/name,tools/name)
    for p in sorted(source.rglob('*')):
        if p.is_file():
            if p.suffix in ('.lock','.partial','.tmp'):raise ValueError('Unfinished capture')
            copy(p,output/p.relative_to(source))
    copy(source/'report/report.md',root/'docs/heel_event_heatmap_v14.md')
    copy(stage/'heel_event_heatmap_visual_v14.md',root/'docs/heel_event_heatmap_visual_v14.md')
    copy(stage/'heel_event_heatmap_visual_v14.md',output/'report/visual_notes.md')
    python=root/'.venv-maskpose/Scripts/python.exe';tracking=root/'.venv-tracking/Scripts/python.exe'
    topdown=root/'.venv-topdown/Scripts/python.exe'
    os.environ['BUCTD_VENDOR']=str(root/'data/derived/two_athlete/vendor/BUCTD')
    os.environ['BUCTD_RUNTIME']=str(root/'data/derived/two_athlete/runtime/buctd_v1')
    for label,cwd in (('C',stage),('D',tools)):
        text=run([python,'-B','-m','unittest',*DATA_TESTS,*EXTRA_DATA_TESTS,'test_heel_event_flow_v11',
             'test_heel_event_fallback_v12','test_heel_event_condition_v13','test_heel_event_heatmap_v14',
             'test_buctd_core','test_buctd_orientation','test_buctd_audit'],cwd,output/f'data_tests_{label}.txt')
        if 'Ran 523 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
            raise ValueError('Data/vendor regression failure')
        text=run([tracking,'-B','-m','unittest',*MODEL_TESTS,'test_heel_event_consistency_model_v6'],
                  cwd,output/f'model_tests_{label}.txt')
        if 'Ran 33 tests' not in text or '\nOK\n' not in text:raise ValueError('Model regression failure')
    text=run([tracking,'-B',tools/'heel_event_heatmap_infer_v14.py','--phase',output],tools,output/'capture_replay_D.txt')
    if "'new_paired_model_forwards_this_run': 0" not in text:raise ValueError('Unexpected replay model inference')
    run([python,'-B',tools/'heel_event_heatmap_analyze_v14.py','--phase',output],tools,output/'analysis_replay_D.txt')
    run([topdown,'-B',tools/'heel_event_heatmap_report_v14.py','--phase',output],tools,output/'report_replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copied/replayed bytes differ')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Protected source modified')
    if sha(root/'RESUME.md')!=resume_sha:raise ValueError('Concurrent resume edit')
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not previous.startswith(marker):raise ValueError('Resume header mismatch')
    entry='''## 2026-10-05: 복수 히트맵 영역·수치 모호도 보존 v14

사용자 다음 승인. heel_event_heatmap_v14 설치. v13 현재선택61프레임/2공식모델의 own_torso 입력 전체 재실행, 실제244 paired forward/488person RGB examples. full122 x (2,17,96,72) 평균heatmap+공식inverseaffine 저장. 원 v13 input SHA동일/좌표repeat두모델61/61 exact. 51미선택/case02검출실패시험X. 새학습/영상/정답/경고0. 코드/settings 새maps전 SHA고정, 개발자료/notindependent.

기존 joint_shank/bodychain 강제 후보 배정/MaskPosecodec과 다르게 95%상대응답8-connected영역과 절대1e-6+상대1e-6수치동점영역 보존. 최대4표시/전체count·잘림유지,격자span>3넓은분포보류. 서로다른영역평균X,확률/가시성/소유정답X. single_region도measurementFalse. 공식geometry원decode976관절 교차오차0.

preNet488관절: single355/multimodal131/broad2. CoAM488: single334/multimodal150/broad4. 총287/976복수·넓은후보(not정확도/검출률). ownmaps±1e-7 checkerboard에 argmax10px초과변화0/대표영역집합변화0 두모델. v13 blank case03_w0016 joint14 사후수치예외만별도: 원slot거리58.243px,3영역[35,44]/[32,48]/[24,51] 여섯perturb조건모두보존·uniqueNone. 수치오류확정방지only/올바른무릎선택·실제2선수분리X. 원cache·주추적·답안불변/기본승격X.

5case중앙x2모델10그림+numerical1 저장. case06CoAM 시각확인 single인팔/상체무릎발목오류남음=>모호도는모든해부학오류포착못함. 시각메모NOTGT/not학습. DARK/UDP CVPR2020공식논문참고 디코딩/geometry문제의식only; DARKTaylor/UDPcodec완전재현X,COCOAP차용X. docs/heel_event_heatmap_v14.md 및 visual.md.

C/D각523data(vendor41skip0포함)+33torch=556관련tests. Dcapturecache추가forward0/analysis·report11png bytesexact. 보호과거모델/원영상/답안SHA불변. accuracy/physicalID/그립탭/임상예측null. 아래이력보존.

다음은 single영역인잘못된팔/상대관절까지구별할수있는 현재RGB상체-하체귀속근거를 비교하는 방향. 후보수/보류율을정확도로쓰지말것. 새로운 학습·소유권증거 필요성과 독립관절기준 부족 유지. 사용자 다음승인후후속.

'''
    (root/'RESUME.md').write_bytes(marker+b'\n\n'+entry.encode('utf-8')+previous[len(marker):].lstrip(b'\r\n'))
    write(output/'deployment_receipt.json',dict(status='multiregion_numeric_ambiguity_audit_not_verified_recognition',
         data_tests_C=523,data_tests_D=523,model_tests_C=33,model_tests_D=33,vendor_skipped=0,
         actual_original_paired_forwards=244,actual_person_examples=488,cached_new_forwards=0,
         architectures=summary['architectures'],numeric_exception=summary['numerical_exception'],
         protected_unchanged=protected,copied_replay_exact=True,copied=copied,
         resume_previous_sha256=resume_sha,resume_history_preserved=True,
         independent_accuracy=None,primary_pose_model_promoted=False,training_steps=0,production_alerts=0))
    print('Installed v14; C/D556 tests; 122 full maps; numeric ambiguity withheld, anatomy unresolved')


if __name__=='__main__':install()
