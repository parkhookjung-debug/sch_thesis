"""Install event-first research redesign without altering labels or prior results."""
from pathlib import Path
import subprocess
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_setup_pair_experiment_v1 import protected
from small_expert_review_install_v1 import copy_checked


if __name__=='__main__':
    stage=Path(__file__).parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    output=root/'data/derived/two_athlete/heel_hook_event_rebuild_v2'
    if (output/'deployment_receipt.json').exists():raise ValueError('Phase already installed')
    before=protected()
    for store in ('heel_setup_tonon_guard_intervals_v1','heel_setup_polaris_pair_intervals_v1'):
        for slot in ('1','2'):
            file=root/'data/annotations'/store/f'reviewer_{slot}/head.json';before[str(file)]=sha(file)
    resume=root/'RESUME.md';resume_before=resume.read_bytes();resume_sha=sha(resume)
    codes=('heel_hook_event_candidates_v2.py','heel_hook_event_prepare_v2.py','heel_hook_event_verify_v2.py',
           'test_heel_hook_event_candidates_v2.py','heel_hook_event_deploy_v2.py','heel_hook_event_protocol_v2.json')
    copied={}
    for name in codes:
        copy_checked(stage/name,tools/name);copied[str((tools/name).relative_to(root))]=sha(tools/name)
    copy_checked(stage/'heel_hook_event_protocol_v2.json',root/'config/heel_hook_event_protocol_v2.json')
    copy_checked(stage/'heel_hook_event_research_v2.md',root/'docs/heel_hook_event_research_v2.md')
    source=stage/'output/heel_hook_event_rebuild_v2_checked'
    for file in sorted(source.rglob('*')):
        if file.is_file():
            target=output/file.relative_to(source);copy_checked(file,target);copied[str(target.relative_to(root))]=sha(target)
    python=root/'.venv-maskpose/Scripts/python.exe'
    modules=['test_heel_hook_event_candidates_v2','test_heel_setup_upper_pair_v1','test_heel_setup_review_result_v1',
             'test_heel_setup_launch_v1','test_heel_setup_video_v1','test_small_expert_review_result_v1',
             'test_small_expert_review_v1','test_cross_model_temporal_v1','test_upper_duplicate_v1']
    for label,cwd in (('C',stage),('D',tools)):
        result=subprocess.run([str(python),'-B','-m','unittest',*modules],cwd=cwd,capture_output=True,text=True)
        (output/f'tests_{label}.txt').write_text(result.stdout+result.stderr,encoding='utf-8')
        if result.returncode or 'Ran 161 tests' not in result.stderr or '\nOK\n' not in result.stderr:raise ValueError('Regression tests failed '+label)
    result=subprocess.run([str(python),'-B',str(tools/'heel_hook_event_verify_v2.py'),'--output',str(output)],
                          cwd=tools,capture_output=True,text=True)
    (output/'verification_D.txt').write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode:raise ValueError('Input verification failed')
    fresh=output/'fresh_D_rebuild'
    result=subprocess.run([str(python),'-B',str(tools/'heel_hook_event_prepare_v2.py'),'--output',str(fresh)],
                          cwd=tools,capture_output=True,text=True)
    (output/'fresh_D_rebuild.txt').write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode:raise ValueError('Native input rebuild failed')
    original=read(output/'receipt.json');replayed=read(fresh/'receipt.json')
    if original!=replayed:raise ValueError('C/D rebuilt artifacts differ')
    for file,digest in before.items():
        if sha(Path(file))!=digest:raise ValueError('Prior answer or model changed')
    if sha(resume)!=resume_sha:raise ValueError('Concurrent resume edit')
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not resume_before.startswith(marker):raise ValueError('Resume header mismatch')
    entry='''## 2026-10-05: 사용자 요청으로 이벤트 중심 논문·구현 방향 재설계

사용자는 매번 구간판단/답지입력을 먼저 하는 방식을 원하지 않음. 기본을 영상입력→자동후보/이벤트→상황안내로 변경. 기존 검토링크 완료를 더 요구하지 말 것. 이전 모든human답안/UI/결과 보존. 최종논문성능은 소규모독립전문가이벤트평가가 필요하며 의사라벨을GT로승격금지.

권장제목: 단일카메라 주짓수 경기영상에서 RGB–포즈 융합을 이용한 힐훅 수행단계 및 시각적 탭 동작의 시간적 탐지. 진입시도·그립관찰·visualtap 개별head, 해제/중단맥락보조. 반드시entry→grip→tap순서강요X, refereeentry!=tap, handankleproximity!=heelgrip, grip!=injury, posemissing!=negative. 전신track은지원입력, RGB분기필수, 임상부상예측·실시간경고 완료주장금지. docs/heel_hook_event_research_v2.md에 연구질문/가설/모델후보/공정비교/지표/초록계획안/결론작성조건/참고문헌정리.

기존Tonon마무리context[458,474)16초 nativeRGB400장 준비,43pose캐시재사용·253프레임pastpose참조·147pose없는프레임도RGB보존,32native/8hop 47창. 심판포함마무리는별도challenge/development이며primarytwo-athlete로재분류X. 시작부터다리제어보일수있어실제entryonset미확인. `heel_hook_event_rebuild_v2` protocol,RGB/pose/windowindex,4자동기하가설,semantic확정event0/notification0. 모델헤드미학습/이용권미확인/독립평가없음. motion!=tap, officialfinish결과로frameGT만들지않음. 새NN/encoder/학습0.

eventcandidatecore12tests 추가, C/D161통과. Dproducer로400native+43pose+47window 재생성receipt전체C/D동일. 모든priorold/newstorehead와가중치hash보존. 코드와sourcehash스냅샷 보존. RGB인코더 R3D18 기준+작은VideoMAE후보, ActionFormer/SkeleTR는공식자료참고만재현아님.

다음 승인 후: RGB특징추출기실제구현→RGB전용/pose전용/융합 공통head 비교. 학습권한/독립split/이벤트학습자료 필요. 이번연구계획을 완성논문/탭탐지완료라고말하지않음. 아래과거기록보존.

'''
    history=resume_before[len(marker):].lstrip(b'\r\n')
    resume.write_bytes(marker+b'\n\n'+entry.encode('utf-8')+history)
    write(output/'deployment_receipt.json',dict(status='event_first_research_and_inputs_installed',tests_C=161,tests_D=161,
          prior_heads_and_weights_unchanged=before,copied=copied,native_input_rebuild_exact=True,
          native_rgb_frames=400,semantic_event_detections=0,user_frame_labels_requested=0,
          new_model_calls=0,training_steps=0,clinical_warning=None,
          resume_previous_sha256=resume_sha,resume_history_preserved=True,
          research_doc_sha256=sha(root/'docs/heel_hook_event_research_v2.md')))
    print('Event-first research design and native inputs installed; C/D exact; all expert answers preserved')
