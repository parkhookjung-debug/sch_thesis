"""Install competition packets separately; preserve every prior reviewer head."""
from pathlib import Path
import subprocess
from small_expert_review_install_v1 import PROTECTED,copy_checked,sha
from small_expert_review_app.server import read
from heel_setup_video_v1 import canonical
from heel_setup_interval_server_v1 import Store


if __name__=='__main__':
    stage=Path(__file__).parent;project=Path('D:/Assign/JIUJITSU');tools=project/'tools/two_athlete'
    audit=project/'data/derived/two_athlete/heel_setup_match_audit_v1'
    if (audit/'install_receipt.json').exists():raise ValueError('Already installed')
    protected=dict(PROTECTED)
    for folder in ('small_expert_review_v1','heel_setup_intervals_v1'):
        for slot in ('1','2'):
            name=f'data/annotations/{folder}/reviewer_{slot}/head.json';protected[name]=sha(project/name)
    for name,h in protected.items():
        if sha(project/name)!=h:raise ValueError('Prior protected baseline changed')
    resume=project/'RESUME.md';old=resume.read_bytes();resumehash=sha(resume);audit.mkdir(parents=True,exist_ok=True);copies={};before={}
    for name in ('index.html','app.js'):
        dest=tools/'heel_setup_interval_app'/name
        before[name]=sha(dest);copy_checked(dest,audit/'previous_assets'/name)
        dest.write_bytes((stage/'heel_setup_interval_app'/name).read_bytes());copies[str(dest.relative_to(project))]=sha(dest)
    for name in ('heel_setup_match_prepare_v1.py','heel_setup_match_install_v1.py','heel_setup_browser_qa_v1.cjs'):
        dest=tools/name
        if dest.exists():copy_checked(dest,audit/'previous_code'/name)
        dest.write_bytes((stage/name).read_bytes());copies[str(dest.relative_to(project))]=sha(dest)
    for folder in ('heel_setup_tonon_match_packet_v3','heel_setup_tonon_match_context_v1','heel_setup_kade_match_packet_v1'):
        src=stage/'output'/folder;dest=project/'data/derived/two_athlete'/folder
        for p in sorted(src.rglob('*')):
            if p.is_file():
                target=dest/p.relative_to(src);copy_checked(p,target);copies[str(target.relative_to(project))]=sha(target)
    copy_checked(stage/'heel_setup_match_v1.md',project/'docs/heel_setup_match_v1.md')
    for name in ('receipt.json','desktop.png','mobile.png'):
        copy_checked(stage/'output/heel_setup_match_browser_qa_v2'/name,audit/'browser_qa'/name)
    for folder in ('heel_setup_kade_match_scout_v2','heel_setup_tonon_match_scout_v1'):
        src=stage/'output'/folder
        for name in ('selection.json','raw_screen_01.jpg','raw_screen_02.jpg','raw_screen_03.jpg'):
            copy_checked(src/name,audit/'screening'/folder/name)
    python=project/'.venv-maskpose/Scripts/python.exe'
    modules=['test_heel_setup_launch_v1','test_heel_setup_video_v1','test_small_expert_review_result_v1','test_small_expert_review_v1','test_cross_model_temporal_v1','test_upper_duplicate_v1']
    for label,cwd in (('C',stage),('D',tools)):
        result=subprocess.run([str(python),'-m','unittest',*modules,'-v'],cwd=cwd,capture_output=True,text=True)
        (audit/f'tests_{label}.txt').write_text(result.stdout+result.stderr,encoding='utf-8')
        if result.returncode or 'Ran 123 tests' not in result.stderr or '\nOK\n' not in result.stderr:raise ValueError('Tests failed '+label)
    store=Store(project/'data/derived/two_athlete/heel_setup_tonon_match_packet_v3',project/'data/annotations/heel_setup_tonon_match_intervals_v1')
    if any(store.load(s)['review']['intervals'] or store.load(s)['review']['submitted'] for s in ('1','2')):raise ValueError('Production labels unexpectedly present')
    for name,h in protected.items():
        if sha(project/name)!=h:raise ValueError('Prior annotation changed')
    if sha(resume)!=resumehash:raise ValueError('Concurrent resume edit')
    marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not old.startswith(marker):raise ValueError('Resume header changed')
    entry='''## 2026-10-05: 연결 복구 및 사용자 요청으로 실제 경기 검토 자료 준비

사용자: 기존 Brian Glick 클립에는 힐훅이 안 걸리므로 시합 영상 요청. 기존 클립을 양성 평가에서 제외하되 원본/답안/revisions 보존. 피드백을 자동 구간 GT로 만들지 않는다.

공식 ONE Garry Tonon vs Shinya Aoki(2017) 개발 원본 aX0xVlO-MjU 재사용. 새 primary `heel_setup_tonon_match_packet_v3` source[458,468.12)10.12초, A아오키검은긴팔/파란반바지 B토넌노란반팔, 두선수raw화면 확인. 끝을 심판 진입 전에 잘랐으므로 탭/종료를 포함하지 않는다. 모든native 인물수/컷 전문가 확정아님. `heel_setup_tonon_match_context_v1`[458,474)16초는 탭/심판맥락 참고only. `heel_setup_kade_match_packet_v1`[257.2,271.2)14초는 실제 heelhook 피니시 경기이나 심판 있어 two-athlete 평가 제외. 리플레이 독립 표본으로 계산금지.

새 저장소 `data/annotations/heel_setup_tonon_match_intervals_v1`, 별도8791 시작/actualserver_state 확인. 이전8770/8790 답안·token 불변. 앱선수규칙packet별표시,25fps프레임이동 확인. C/D123tests,합성QA별도store/실제label0. source권한미확인 로컬개발검토only/독립test아님/새다운로드·NN·학습0. 공식경기결과는 frame별 GT/부상증거 아님. 상세docs/heel_setup_match_v1.md.

연결오류원인: 이전서버deadPID/lock잔존. launcher deadPID+동일store+lock 확인후만복구,active/unverifiable 거부. hidden breakaway Windows가능시 적용;venv프로세스 PID와 실제서버 PID 다른 경우 새state변경+sessionstore확인으로처리. 재부팅자동시작 아님. 최신launcher C/D 동일, recoverytests6추가; 이전실행기audit connection_recovery_v1 백업. 기존installreceipt의launcherhash는패치전스냅샷이므로현재hash는matchaudit 참조.

다음: 사용자가 경기클립 직접 확인 후 독립 전문가 구간 검토. 고정 개발 분석28/56밖에되지않은 이전 결과를 경기 성능으로 적용하지 않는다. 아직 setup정확도/부상예방/실시간경고검증없음. 아래 과거 기록 보존.

'''
    history=old[len(marker):].lstrip(b'\r\n');resume.write_bytes(marker+b'\n\n'+entry.encode('utf-8')+history)
    (audit/'install_receipt.json').write_bytes(canonical(dict(status='competition_packets_installed',tests_C=123,tests_D=123,
        prior_heads_and_weights_unchanged=protected,previous_ui_assets=before,deployed=copies,
        current_launcher_sha256=sha(tools/'heel_setup_interval_launch_v1.py'),
        raw_primary_packet_id=store.packet['packet_id'],expert_intervals=0,clinical_warning=None,setup_accuracy=None,
        new_downloads=0,new_model_calls=0,training_steps=0,resume_previous_sha256=resumehash,resume_history_preserved=True)))
    print('competition_packets_installed')
