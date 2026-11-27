"""Install bounded search/intake and exploratory repeat without changing truth."""
from pathlib import Path

from heel_comparison_deploy_v30 import MODULES
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    out=root/'data/derived/two_athlete/heel_youtube_cycle_v37';summary=stage/'output/heel_youtube_cycle_v37'
    if (out/'deployment_receipt.json').exists():raise ValueError('Already installed')
    balanced=stage/'output/heel_balanced_repeat_v37'
    protected=read(balanced/'input_identity.json')['protected']
    for p in (root/'data/derived/two_athlete/heel_binary_comparison_v36/deployment_receipt.json',
              root/'data/derived/two_athlete/heel_comparison_v30/input_seal.json',
              root/'data/annotations/heel_interval_v26/reviewer_1/head.json'):
        protected[str(p)]=sha(p)
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Original experiment/human truth changed')
    step_sum=sum(read(p)['optimizer_steps'] for p in (balanced/'jobs').rglob('receipt.json'))
    if step_sum!=1200 or read(balanced/'comparison.json')['optimizer_steps_total']!=step_sum:
        raise ValueError('Actual optimizer ledger differs')
    tests=(*MODULES,'test_heel_review_result_v31','test_heel_sensitivity_v33','test_heel_semantic_v34',
           'test_heel_semantic_result_v35','test_heel_binary_core_v36','test_heel_balanced_repeat_v37')
    text=run([root/'.venv-maskpose/Scripts/python.exe','-B','-m','unittest',*tests],stage,summary/'tests_C.txt')
    if 'Ran 431 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Stage regression failed')
    copied={}
    def cp(p,d):
        copy_checked(p,d);copied[str(d.relative_to(root))]=sha(d)
    names=('heel_youtube_search_v37.py','heel_youtube_search_extra_v37.py','heel_youtube_intake_v37.py',
        'heel_youtube_intake_extra_v37.py','heel_balanced_repeat_v37.py','test_heel_balanced_repeat_v37.py',
        'heel_youtube_cycle_report_v37.py','heel_youtube_cycle_install_v37.py')
    for name in names:cp(stage/name,tools/name)
    for name in ('heel_youtube_search_v37','heel_youtube_search_extra_v37','heel_youtube_intake_v37',
                 'heel_youtube_intake_extra_v37','heel_balanced_repeat_v37'):
        for p in sorted((stage/'output'/name).rglob('*')):
            if p.is_file():cp(p,out/name/p.relative_to(stage/'output'/name))
    for p in sorted(summary.rglob('*')):
        if p.is_file():cp(p,out/p.relative_to(summary))
    cp(summary/'report.md',root/'docs/heel_youtube_cycle_v37.md')
    text=run([root/'.venv-maskpose/Scripts/python.exe','-B',tools/'heel_balanced_repeat_v37.py',
        '--base',root/'data/derived/two_athlete/heel_binary_comparison_v36',
        '--output',out/'heel_balanced_repeat_v37'],tools,out/'replay_D.txt')
    if "'new_optimizer_steps': 0" not in text:raise ValueError('Replay retrained unexpectedly')
    text=run([root/'.venv-maskpose/Scripts/python.exe','-B','-m','unittest',*tests],tools,out/'tests_D.txt')
    if 'Ran 431 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Project regression failed')
    if any(sha(root/p)!=h for p,h in copied.items()) or any(sha(Path(p))!=h for p,h in protected.items()):
        raise ValueError('Copied output or protected human/source input changed')
    write(out/'deployment_receipt.json',dict(installed=True,tests_C=431,tests_D=431,copied=copied,protected=protected,
        supervised_repeat_steps=1200,new_video_supervised_steps=0,new_video_count=3,
        new_human_labels=0,annotation_writes=0,replay_new_steps=0,independent_test=False,clinical_results=None))
    print(dict(installed=True,new_videos=3,repeat_steps=1200,new_video_supervised_steps=0,tests=431))


if __name__=='__main__':install()
