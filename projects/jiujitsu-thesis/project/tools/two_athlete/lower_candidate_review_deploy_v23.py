"""Install submitted-review audit, replay snapshot, preserve live annotations."""
from pathlib import Path

from heel_setup_geometry_probe_v1 import read,sha,write
from lower_candidate_review_audit_v23 import analyze
from lower_candidate_deploy_v21 import TESTS
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/lower_candidate_review_result_v23';output=root/'data/derived/two_athlete/lower_candidate_review_result_v23'
    if (output/'deployment_receipt.json').exists():raise ValueError('Already complete')
    protected=read(source/'plan.json')['protected']
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Protected revision/image changed')
    copied={}
    def cp(p,target):copy_checked(p,target);copied[str(target.relative_to(root))]=sha(target)
    for n in ('lower_candidate_review_audit_v23.py','lower_candidate_review_report_v23.py',
        'lower_candidate_review_deploy_v23.py','test_lower_candidate_review_audit_v23.py'):
        cp(stage/n,tools/n)
    for p in source.rglob('*'):
        if p.is_file():cp(p,output/p.relative_to(source))
    cp(source/'report_readable/report.md',root/'docs/lower_candidate_review_result_v23.md')
    tests=(*TESTS,'test_lower_candidate_correction_v22','test_lower_candidate_review_audit_v23')
    for label,cwd in (('C',stage),('D',tools)):
        text=run([root/'.venv-maskpose/Scripts/python.exe','-B','-m','unittest',*tests],cwd,output/f'tests_{label}.txt')
        if 'Ran 254 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Regression failed')
    snap=read(output/'snapshot.json');result=analyze(snap['packet'],snap['review'])
    if result!=read(output/'analysis.json'):raise ValueError('Snapshot audit replay differs')
    run([root/'.venv-maskpose/Scripts/python.exe','-B',tools/'lower_candidate_review_report_v23.py',
        '--phase',output,'--packet',root/'data/derived/two_athlete/lower_candidate_correction_v22/packet'],tools,output/'report_replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Copy/replay changed')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Original review changed')
    prior=(root/'RESUME.md').read_bytes();marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not prior.startswith(marker):raise ValueError('Resume format')
    entry=('## 2026-10-06: 검토자1 v22 완료 답지 고정 및 품질 감사 v23\n\n'
        '사용자 검토완료. submittedTrue revision592409c75d50f368ec298e21b6e6135a52d08b081e6048f79efc37c7a39a67a8 snapshot고정. '
        '6frame1source52판정=무릎26발목21제외5; retained47모두accepted_ai_draft/위치kindowner변경0/추가0. '
        'ownerAB36/unknown11/nonjoint명시0. 수용이독립정확도X/동일AI좌표100%자기일치평가X. '
        'QA나expertconsensusGT승격X/사람좌표·submitted 상태불변.\n\n'
        '3번220초6knees4ankles총10 for두선수→개수·근접중복가능성audit경고. '
        '해당framepositive10만학습준비목록분리/not자동삭제·판정·denominator개선. '
        '남은5frame37positive/owner확인33 준비후보만. optimizerFalse/재사용권한미확인, '
        'nonjoint0/source1/수정대상signal부족/품질경고 때문에신규학습0·추론0·새영상0. '
        '초기export출력폴더없음FileNotFound0파일→폴더생성후동일리비전완료. '
        'report첫그림label밀집보존/report_readable label간략·배치개선6PNG만/답지값불변.\n\n'
        'C/D254tests각 skip0/새12, Dsnapshot분석exact+6읽기쉬운PNGbytesexact. '
        'docs/lower_candidate_review_result_v23.md,derived/v23 snapshot/export/analysis/candidate_export/report_readable. '
        '최종정확도·학습전후우월성·clinical 경고미계산. 다음은v22화면3번만중복·종류·소유권재확인; '
        '모르는것제외/notnonjoint자동음성. user전체답지재작성강요X/검토자2강요X. '
        '향후explicit비관절확인과다른원본분리/권한자료선별후기존모델기반소형학습비교.\n\n').encode('utf-8')
    (root/'RESUME.md').write_bytes(marker+b'\n\n'+entry+prior[len(marker):].lstrip(b'\r\n'))
    write(output/'deployment_receipt.json',dict(installed=True,tests_C=254,tests_D=254,
        revision=snap['revision'],protected=protected,copied=copied,snapshot_replay_exact=True,
        readable_report_replay_exact=True,summary=result['summary'],new_training_steps=0,
        answers_changed=False,independent_accuracy=None))
    print(dict(installed=True,tests_C=254,tests_D=254,positive_labels=47,quarantined_frame_count=1,training_steps=0))


if __name__=='__main__':install()
