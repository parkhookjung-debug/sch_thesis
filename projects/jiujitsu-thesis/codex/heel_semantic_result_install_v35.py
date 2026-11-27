"""Install frozen human results, without changing the review or old experiments."""
from pathlib import Path

from heel_comparison_deploy_v30 import MODULES
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run


def install():
    stage=Path(__file__).resolve().parent; root=Path('D:/Assign/JIUJITSU'); tools=root/'tools/two_athlete'
    source=stage/'output/heel_semantic_result_v35'; out=root/'data/derived/two_athlete/heel_semantic_result_v35'
    if (out/'deployment_receipt.json').exists(): raise ValueError('Already installed')
    revisions=[p for p in source.iterdir() if p.is_dir()]
    if len(revisions)!=1: raise ValueError('Exactly one frozen reviewed revision required')
    revision=revisions[0].name; receipt=read(revisions[0]/'receipt.json')
    protected=receipt['protected']
    if any(sha(Path(p))!=h for p,h in protected.items()): raise ValueError('Protected input differs')
    tests=(*MODULES,'test_heel_review_result_v31','test_heel_sensitivity_v33',
           'test_heel_semantic_v34','test_heel_semantic_result_v35')
    text=run([root/'.venv-maskpose/Scripts/python.exe','-B','-m','unittest',*tests],stage,source/'tests_C.txt')
    if 'Ran 418 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Stage regression failed')
    copied={}
    def cp(p,d):
        copy_checked(p,d); copied[str(d.relative_to(root))]=sha(d)
    for name in ('heel_semantic_result_v35.py','test_heel_semantic_result_v35.py','heel_semantic_result_install_v35.py'):
        cp(stage/name,tools/name)
    for p in sorted(source.rglob('*')):
        if p.is_file(): cp(p,out/p.relative_to(source))
    cp(revisions[0]/'report.md',root/'docs/heel_semantic_result_v35.md')
    run([root/'.venv-maskpose/Scripts/python.exe','-B',tools/'heel_semantic_result_v35.py',
         '--root',root,'--output',out],tools,out/'replay_D.txt')
    text=run([root/'.venv-maskpose/Scripts/python.exe','-B','-m','unittest',*tests],tools,out/'tests_D.txt')
    if 'Ran 418 tests' not in text or '\nOK\n' not in text or 'skipped=' in text: raise ValueError('Project regression failed')
    if any(sha(Path(p))!=h for p,h in protected.items()) or any(sha(root/p)!=h for p,h in copied.items()):
        raise ValueError('Old human input or installed result changed')
    write(out/'deployment_receipt.json',dict(installed=True,revision=revision,tests_C=418,tests_D=418,
        copied=copied,protected=protected,annotation_writes=0,optimizer_steps=0,
        independent_test=False,old_reference_preserved=True,full_review_submitted=True))
    print(dict(installed=True,submitted=True,revision=revision,tests=418,annotation_writes=0,optimizer_steps=0))


if __name__=='__main__': install()
