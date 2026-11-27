"""Install conditional-generation controls and preserve default models/review history."""
import os
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run
from heel_event_reference_deploy_v4 import DATA_TESTS,MODEL_TESTS
from heel_event_rotation_deploy_v10 import EXTRA_DATA_TESTS

FILES = ('heel_event_condition_v13.py','heel_event_condition_infer_v13.py','heel_event_condition_analyze_v13.py',
         'heel_event_condition_audit_v13.py','heel_event_condition_report_v13.py','heel_event_condition_deploy_v13.py',
         'test_heel_event_condition_v13.py')


def install():
    stage = Path(__file__).resolve().parent
    root = Path('D:/Assign/JIUJITSU')
    tools = root/'tools/two_athlete'
    source = stage/'output/heel_event_condition_v13'
    output = root/'data/derived/two_athlete/heel_event_condition_v13'
    if (output/'deployment_receipt.json').exists():
        raise ValueError('Completed conditional comparison exists')
    plan = read(source/'inference/plan.json')
    protected = plan['protected']
    if any(sha(Path(p))!=h for p,h in protected.items()):
        raise ValueError('Previous artifact changed')
    for name,digest in plan['code_sha256'].items():
        if sha(stage/name)!=digest:
            raise ValueError('Sealed model-input code changed')
    old_resume = (root/'RESUME.md').read_bytes()
    resume_sha = sha(root/'RESUME.md')
    copied = {}

    def copy(path,target):
        copy_checked(path,target)
        copied[str(target.relative_to(root))] = sha(target)

    for name in FILES:
        copy(stage/name,tools/name)
    for path in sorted(source.rglob('*')):
        if path.is_file():
            if path.suffix in ('.lock','.partial','.tmp'):
                raise ValueError('Unfinished conditional experiment')
            copy(path,output/path.relative_to(source))
    copy(source/'report/report.md',root/'docs/heel_event_condition_v13.md')
    copy(stage/'heel_event_condition_visual_v13.md',root/'docs/heel_event_condition_visual_v13.md')
    copy(stage/'heel_event_condition_visual_v13.md',output/'report/visual_notes.md')
    python = root/'.venv-maskpose/Scripts/python.exe'
    tracking = root/'.venv-tracking/Scripts/python.exe'
    topdown = root/'.venv-topdown/Scripts/python.exe'
    os.environ['BUCTD_VENDOR'] = str(root/'data/derived/two_athlete/vendor/BUCTD')
    os.environ['BUCTD_RUNTIME'] = str(root/'data/derived/two_athlete/runtime/buctd_v1')
    for label,cwd in (('C',stage),('D',tools)):
        text = run([python,'-B','-m','unittest',*DATA_TESTS,*EXTRA_DATA_TESTS,'test_heel_event_flow_v11',
                    'test_heel_event_fallback_v12','test_heel_event_condition_v13',
                    'test_buctd_core','test_buctd_orientation','test_buctd_audit'],cwd,output/f'data_tests_{label}.txt')
        if 'Ran 499 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:
            raise ValueError('Unexpected data/vendor regression tests')
        text = run([tracking,'-B','-m','unittest',*MODEL_TESTS,'test_heel_event_consistency_model_v6'],
                   cwd,output/f'model_tests_{label}.txt')
        if 'Ran 33 tests' not in text or '\nOK\n' not in text:
            raise ValueError('Unexpected model tests')
    text = run([tracking,'-B',tools/'heel_event_condition_infer_v13.py','--output',output/'inference'],tools,output/'cached_inference_D.txt')
    if "'new_paired_model_forwards_this_run': 0" not in text:
        raise ValueError('Finished model cache repeated inference')
    run([python,'-B',tools/'heel_event_condition_analyze_v13.py','--phase',output],tools,output/'analysis_replay_D.txt')
    text = run([tracking,'-B',tools/'heel_event_condition_audit_v13.py','--phase',output],tools,output/'audit_replay_D.txt')
    if "'new_model_forwards_this_run': 0" not in text:
        raise ValueError('Numerical audit unnecessarily repeated inference')
    run([topdown,'-B',tools/'heel_event_condition_report_v13.py','--phase',output],tools,output/'report_replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()):
        raise ValueError('Copied/replayed result differs')
    if any(sha(Path(p))!=h for p,h in protected.items()):
        raise ValueError('Prior model/review modified')
    if sha(root/'RESUME.md')!=resume_sha:
        raise ValueError('Concurrent resume edit')
    marker = '# 다음 작업 재개 지점'.encode('utf-8')
    if not old_resume.startswith(marker):
        raise ValueError('Resume header mismatch')
    summary = read(source/'analysis/summary.json')
    audit = read(source/'numerical_audit/summary.json')
    entry = '''## 2026-10-05: 동일 RGB 상체 조건부 하체 생성 대조 v13

사용자 다음 승인. heel_event_condition_v13 설치. 단순 후보 통합이 아니라 공식 원본 COCO-BUCTD preNet/CoAM 포즈 모델에 어깨5/6·골반11/12 조건을 실제 입력했다. v12 현재선택61쌍 전체, 112중51미선택 제외/case02복구시험X. 두 슬롯에 동일 현재bbox합집합 RGB, blank/own_torso/swapped_torso3조건. 무릎13/14·발목15/16·얼굴·손 조건0; hip은입력앵커라정확도평가타깃X. 이전 individual crop/current0~10조건·weak domain학습과 다르게 동일RGB/조건교환 통제. 이전학습head 미사용, 새학습/optimizer/다운로드/영상/정답/수동박스0.

원본weights 크기MD5/SHA와 vendor commit dc635742f8fd7a44d9639f2d925e03559cbc3c70/trackedSHA/strict tensoronly load검증. 기존RTX5070Laptop torch2.11cu128/float32 TF32off cudnn deterministic. 본실제pairedforward732/personRGB1464, numericalaudit2/personRGB4=>총734forward/1468examples. pairedbatch2·flip원본+반전2call hook계수. 모델 trainingX. code조건새출력전SHA고정 but이미개발자료/notblind/publicpreregX.

own upper자기근접선호 preNet97/122,CoAM105/122; swapped15/10. 조건교환=원출력row반전 두모델61/61 좌표exact, own→swap 무릎발목 평균변화 preNet59.668px/CoAM99.491px. 같은하체6px근접 blank243/244→own50/244(preNet),244→17(CoAM). 조건에따라하체가달라지는통로확인 only/not정확한소유권·인식률·오류율. 현재RTMO무릎발목agreement own3/244·2/244이고 RTMO도오류라GT아님. 각도·ROM·velocity·heel/toes/손21측정/그립·탭·부상경고활성X. 모델변경·승격X,primary(v9/v12)·검토답안·맹검UI불변.

blank 동일슬롯 CoAM61/61, preNet60/61. preNet case03_w0016 joint14에서 input6채널SHA동일한데 decoded좌표차이생김. 사후같은입력2forward+rawjoint14 heatmapaudit: avgmap pairdiff2.980232e-7, argmax[48,32]vs[51,24], 거의동점두peak 선택다름→58.243px Euclidean차이(최대성분55.254px). 감사repeatdecoded 원결과exact. 수치예외이지실제2선수분리X/모든가림원인X. 원cache수정X. summary.condition_response_observed 엄격전체flagFalse(blank1예외포함); condition routing반응과총대조완전일관성 구별.

sameRGBslot366/crossarmRGB122/fullinputswap122/lowerinputexclusion366 SHA검사. 각선택case중앙2arch10 + firstaux3*2=6 그림/heatmapexception1 저장. 개발자 case06중앙CoAM/case05firstauxpreNet 시각확인: 입력조건반응하지만 팔영역에무릎발목/상체가로지르는다리연결혼동남음. visual_notes.md NOTGT/not학습타깃. docs/heel_event_condition_v13.md/visual.md, rawheatmap NPZ/수치receipt보존. ICCV2023BUCTD arxiv2306.07879/공식repo 실제가중치·prompt/flip/decoder활용; 원AP/MOTA/FPS차용X/완전OCHuman재현X.

C/D각499data(새25+기존vendor41포함skip0)+33torch=532관련tests. D완성cache 추가forward0/numericalaudit추가0, analysis/report17그림 bytesexact. source/v12/원모델/답안SHA불변. 실제관절/ID정답0/accuracy null/경고0. 아래재개기록보존.

다음은 argmax1좌표로확정하기전 모델heatmap의복수후보/모호도를보존해 체인/선수소유권을비교하는방향. 이전 joint_shank/bodychain decoder와중복여부먼저검토. 상체응답·좌표분리만정확도로쓰지말것. 별도학습과독립평가기준미확보 한계유지. 사용자다음승인후후속단계.

'''
    (root/'RESUME.md').write_bytes(marker+b'\n\n'+entry.encode('utf-8')+old_resume[len(marker):].lstrip(b'\r\n'))
    write(output/'deployment_receipt.json',dict(status='shared_rgb_condition_response_audit_completed_not_verified_recognition',
          data_tests_C=499,data_tests_D=499,model_tests_C=33,model_tests_D=33,vendor_tests_skipped=0,
          original_main_paired_forwards=732,original_numerical_audit_forwards=2,total_actual_paired_forwards=734,
          total_actual_person_rgb_examples=1468,new_training_steps=0,cached_new_forwards=0,cached_new_audit_forwards=0,
          eligible_pair_frames=61,excluded_frames=51,control_checks=summary['control_checks'],
          counterfactual=summary['counterfactual'],near_tied_argmax_observed=audit['near_tied_argmax_observed'],
          primary_pose_model_promoted=False,independent_accuracy=None,measurements_enabled=False,production_alerts=0,
          copied_replay_exact=True,protected_unchanged=protected,copied=copied,
          resume_previous_sha256=resume_sha,resume_history_preserved=True))
    print('Installed v13; C/D532 tests; actual734 paired forwards; conditional response verified but anatomy/ownership unresolved')


if __name__=='__main__':
    install()
