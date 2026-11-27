"""Install only new phase artifacts, preserve old annotations and resume history."""
from pathlib import Path
import subprocess
from heel_setup_geometry_probe_v1 import read,write,sha
from heel_setup_pair_experiment_v1 import protected,CLIPS
from small_expert_review_install_v1 import copy_checked
from heel_setup_interval_server_v1 import Store

STAGE=Path(__file__).parent
ROOT=Path('D:/Assign/JIUJITSU')
DEST=ROOT/'data/derived/two_athlete/heel_setup_pair_expansion_v1'
TOOLS=ROOT/'tools/two_athlete'
CODE=['heel_setup_upper_pair_v1.py','test_heel_setup_upper_pair_v1.py','heel_setup_pair_plan_v1.py',
      'heel_setup_pair_experiment_v1.py','heel_setup_pair_replay_v1.py','heel_setup_pair_preview_v1.py','heel_setup_pair_deploy_v1.py']
FOLDERS=['heel_setup_next_intake_v1','heel_setup_next_polaris_intake_v1',
         'heel_setup_next_scout_tonon_v1','heel_setup_next_scout_mikey_v1',
         'heel_setup_next_scout_polaris_v1','heel_setup_next_scout_polaris_v2',
         'heel_setup_tonon_guard_packet_v1','heel_setup_polaris_pair_packet_v1',
         'heel_setup_pair_comparison_v1','heel_setup_pair_preview_v2']
FOLDERS += [p for _,p in CLIPS]+[f'{n}_pair_inference_v1' for n,_ in CLIPS]
MODULES=['test_heel_setup_upper_pair_v1','test_heel_setup_review_result_v1','test_heel_setup_launch_v1',
         'test_heel_setup_video_v1','test_small_expert_review_result_v1','test_small_expert_review_v1',
         'test_cross_model_temporal_v1','test_upper_duplicate_v1']


def deploy():
    if (DEST/'install_receipt.json').exists():raise ValueError('Already installed')
    baseline=read(STAGE/'output/heel_setup_pair_comparison_v1/frozen_plan.json')['protected_before']
    if protected()!=baseline:raise ValueError('Prior heads or models changed')
    resume=ROOT/'RESUME.md';old=resume.read_bytes();oldhash=sha(resume)
    DEST.mkdir(parents=True,exist_ok=True);copies={}
    for name in CODE:
        copy_checked(STAGE/name,TOOLS/name);copies[str((TOOLS/name).relative_to(ROOT))]=sha(TOOLS/name)
    for folder in FOLDERS:
        source=STAGE/'output'/folder
        if not source.is_dir():raise ValueError('Missing artifact '+folder)
        for file in sorted(source.rglob('*')):
            if file.is_file():
                target=DEST/folder/file.relative_to(source)
                copy_checked(file,target);copies[str(target.relative_to(ROOT))]=sha(target)
    for name in ('heel_setup_next_sources_v1.json','heel_setup_next_polaris_v1.json','heel_setup_pair_expansion_v1.md'):
        copy_checked(STAGE/name,DEST/name);copies[str((DEST/name).relative_to(ROOT))]=sha(DEST/name)
    copy_checked(STAGE/'heel_setup_pair_expansion_v1.md',ROOT/'docs/heel_setup_pair_expansion_v1.md')
    python=ROOT/'.venv-maskpose/Scripts/python.exe'
    for label,cwd in (('C',STAGE),('D',TOOLS)):
        proc=subprocess.run([str(python),'-B','-m','unittest',*MODULES],cwd=cwd,capture_output=True,text=True)
        (DEST/f'tests_{label}.txt').write_text(proc.stdout+proc.stderr,encoding='utf-8')
        if proc.returncode or 'Ran 149 tests' not in proc.stderr or '\nOK\n' not in proc.stderr:raise ValueError('Tests failed '+label)
    proc=subprocess.run([str(python),'-B',str(TOOLS/'heel_setup_pair_replay_v1.py'),'--artifacts',str(DEST)],
                        cwd=TOOLS,capture_output=True,text=True)
    (DEST/'fresh_replay_log.txt').write_text(proc.stdout+proc.stderr,encoding='utf-8')
    if proc.returncode:raise ValueError('Deployed cached replay failed')
    heads={}
    for packet,store in (('heel_setup_tonon_guard_packet_v1','heel_setup_tonon_guard_intervals_v1'),
                         ('heel_setup_polaris_pair_packet_v1','heel_setup_polaris_pair_intervals_v1')):
        s=Store(DEST/packet,ROOT/'data/annotations'/store)
        if any(s.load(slot)['review']['intervals'] or s.load(slot)['review']['submitted'] for slot in ('1','2')):
            raise ValueError('Unexpected new production labels')
        heads[store]={slot:sha(s.directory(slot)/'head.json') for slot in ('1','2')}
    if protected()!=baseline:raise ValueError('Protected artifacts changed')
    if sha(resume)!=oldhash:raise ValueError('Concurrent resume edit')
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not old.startswith(marker):raise ValueError('Resume header mismatch')
    entry='''## 2026-10-05: 경기 상체 연결점 게이트 비교와 새 원본 구간 준비

`heel_setup_pair_expansion_v1` 실제 RTMO CPU120회, 학습0, 같은캐시의 기존코양어깨필수 vs 가시어깨골반체인 비교. 토넌마무리 geometry23/43→41/43; 잠정양성9표본0→7(지속근접후보3, NOT recall). 토넌가드1/42→10/42; Polaris0/35→18/35. 가드후보인원불명29/42·Polaris16/35, 무릎/발목 소유권 의심 남음. 계산coverage != 정확도/안전성. 실시간/경고지연/임상미검증.

공식FloGrappling Musumeci–Pinheiro 132초,8.4MB intake: 마무리심판으로 two-athlete평가제외,추론0. 공식Polaris Jones–Shields509초12.6MB intake: [223.06,230)6.94초 두선수후보, 이벤트GT미작성. 기존Tonon–Aoki[110,120)10초 가드후보GT미작성. 새store `heel_setup_tonon_guard_intervals_v1`/`heel_setup_polaris_pair_intervals_v1` 각각별도blank, 이전제출답안유지. 원본샘플만검토UI,새구간AI표시노출금지. 기존마무리모델비교영상은 이미검토한구간only·samplehold영상이지native25fps추론아님.

C/D149tests, D fresh120samplecache replayexact/새모델0. protected모델과기존모든headSHA유지. docs/heel_setup_pair_expansion_v1.md 및 신규phase folder report/summary/frozenplan/receipt. 원본권한미확인 로컬개발only, 개발군/선수/재게시중복 때문에 독립test로 주장금지. RTMO/SkeleTR primary공식초록참고; SkeleTR학습·재현아님.

다음: 새원본이벤트검토 후 평가가능양성/음성확보. 상체연결availability 개선을 하체소유권정확도로 주장금지. 다음승인전 추가phase넘어가지않음. 아래과거기록보존.

'''
    history=old[len(marker):].lstrip(b'\r\n')
    resume.write_bytes(marker+b'\n\n'+entry.encode('utf-8')+history)
    write(DEST/'install_receipt.json',dict(status='installed_and_cache_replayed',tests_C=149,tests_D=149,
          protected_unchanged={str(Path(p).relative_to(ROOT)):h for p,h in baseline.items()},
          deployed=copies,new_model_calls=120,training_steps=0,actual_new_intervals=0,new_store_heads=heads,
          clinical_warning=None,model_accuracy=None,resume_previous_sha256=oldhash,resume_history_preserved=True))
    print('Installed new phase only; prior expert heads unchanged')


if __name__=='__main__':deploy()
