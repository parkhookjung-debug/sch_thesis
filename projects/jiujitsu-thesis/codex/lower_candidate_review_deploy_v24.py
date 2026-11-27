"""Install the new human revision audit without modifying earlier research records."""
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from lower_candidate_review_audit_v23 import analyze
from lower_candidate_deploy_v21 import TESTS
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/lower_candidate_review_result_v24';output=root/'data/derived/two_athlete/lower_candidate_review_result_v24'
    previous=root/'data/derived/two_athlete/lower_candidate_review_result_v23'
    if (output/'deployment_receipt.json').exists():raise ValueError('Already installed')
    protected=dict(read(source/'plan.json')['protected'])
    for p in previous.rglob('*'):
        if p.is_file():protected[str(p)]=sha(p)
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Protected artifact changed')
    copied={}
    def cp(p,target):copy_checked(p,target);copied[str(target.relative_to(root))]=sha(target)
    for n in ('lower_candidate_review_revision_v24.py','lower_candidate_review_deploy_v24.py',
        'test_lower_candidate_review_revision_v24.py'):cp(stage/n,tools/n)
    for p in source.rglob('*'):
        if p.is_file():cp(p,output/p.relative_to(source))
    cp(source/'report/report.md',root/'docs/lower_candidate_review_result_v24.md')
    tests=(*TESTS,'test_lower_candidate_correction_v22','test_lower_candidate_review_audit_v23','test_lower_candidate_review_revision_v24')
    for label,cwd in (('C',stage),('D',tools)):
        text=run([root/'.venv-maskpose/Scripts/python.exe','-B','-m','unittest',*tests],cwd,output/f'tests_{label}.txt')
        if 'Ran 262 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Regression failed')
    snap=read(output/'snapshot.json')
    if analyze(snap['packet'],snap['review'])!=read(output/'analysis.json'):raise ValueError('Audit replay differs')
    run([root/'.venv-maskpose/Scripts/python.exe','-B',tools/'lower_candidate_review_revision_v24.py',
        '--phase',output,'--previous',previous,'--packet',root/'data/derived/two_athlete/lower_candidate_correction_v22/packet'],
        tools,output/'replay_D.txt')
    if any(sha(root/p)!=h for p,h in copied.items()):raise ValueError('Replay bytes differ')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Original revision/audit changed')
    summary=read(output/'analysis.json')['summary'];diff=read(output/'revision_diff.json')
    prior=(root/'RESUME.md').read_bytes();marker='# 다음 작업 재개 지점'.encode('utf-8')
    if not prior.startswith(marker):raise ValueError('Resume format')
    entry=('## 2026-10-06: 수정 답지 재검증 v24 (3번 개수 경고 해소)\n\n'
        '사용자 했어다시해봐. 최신submittedTrue revisionbf2da3ca59e083284945d4f3bde9dc3a18a4f26e7c03f7f6b4f05fbce62f4f4e '
        '고정, v23旧592409c7...와동일패킷/동일QC비교. 3번만4표시추가제외(rtmo0_14/2_13/2_14/2_16), '
        '좌표kindowner다른변경0/추가점0. 최신52판정=무릎23발목20보류9, positive43=accepted_ai_draft43 '
        'ownerAB35/unknown8/nonjoint명시0. 3번무릎3발목3합6→QC경고전체0/분리해제/준비후보43, '
        '37→43은수동답지+frame포함변화/not인식률향상·독립정확도.\n\n'
        '새snapshot/export/analysis/candidate_export/revision_diff/전후3번그림, '
        'docs/lower_candidate_review_result_v24.md. C/D262tests각skip0/새8, '
        'D스냅샷분석+diff+그림bytesexact. 원본live humanrev 및oldv23 전체불변/이력보존. '
        '개수경고해소는실제관절·owner정답보증X/남은43좌표전부AI원값/AI입력노출단일자확인notblindGT.\n\n'
        '이번신규학습0/추론0/새영상0. owner불명8·explicit nonjoint0·source1·권한/optimizerFalse남음. '
        '9보류를nonjoint음성X/목적·승인플래그자동변경X. 사용자이기존답지재작성요구안함. '
        '다음승인시기존모델유지하며다른원본/허가된학습자료·명시비관절예시·독립평가를분리준비. '
        '현재결과를성능개선/부상경고로주장X.\n\n').encode('utf-8')
    (root/'RESUME.md').write_bytes(marker+b'\n\n'+entry+prior[len(marker):].lstrip(b'\r\n'))
    write(output/'deployment_receipt.json',dict(installed=True,tests_C=262,tests_D=262,protected_unchanged=protected,
        copied=copied,replay_exact=True,current_revision=snap['revision'],diff=diff,summary=summary,
        answers_changed_by_agent=False,training_steps=0,independent_accuracy=None))
    print(dict(installed=True,tests_C=262,tests_D=262,warning_frames=len(summary['quarantine_frames']),positive_labels=43))


if __name__=='__main__':install()
