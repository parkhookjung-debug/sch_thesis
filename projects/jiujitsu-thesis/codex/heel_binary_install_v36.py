"""Preserve actual failed comparison, checkpoints, source audits and replay."""
from pathlib import Path
import numpy as np

from heel_comparison_deploy_v30 import MODULES
from heel_binary_core_v36 import targets
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked
from youtube_event_deploy_v1 import run


def install():
    stage=Path(__file__).resolve().parent;root=Path('D:/Assign/JIUJITSU');tools=root/'tools/two_athlete'
    source=stage/'output/heel_binary_comparison_v36_end_context';out=root/'data/derived/two_athlete/heel_binary_comparison_v36'
    if (out/'deployment_receipt.json').exists():raise ValueError('Already installed')
    original=stage/'output/heel_binary_comparison_v36'
    snapshot=read(source/'human_snapshot.json')
    grid_units=[u for u in read(source/'units.json') if not u['key'].endswith('_w_end')]
    # The refused preparation stopped before writing a data plan; reconstruct centers only.
    old_y=targets(snapshot['packet'],snapshot['review'],grid_units)
    grid_counts=[]
    for group in sorted({u['source_group'] for u in grid_units}):
        chosen=[i for i,u in enumerate(grid_units) if u['source_group']==group]
        grid_counts.append(dict(group=group,counts=np.bincount(old_y[chosen],minlength=2).tolist()))
    write(source/'pretraining_amendment.json',dict(original_plan_written=False,
        grid_reconstruction='current shared native center windows with end-context removed; not a historical plan replay',
        retained_original_metadata={p.name:sha(p) for p in original.glob('*.json')},
        original_grid_windows=len(old_y),original_group_counts=grid_counts,original_optimizer_steps=0,
        refusal='Both training classes required in every group fold',
        new_rule='end-anchored fixed context appended for every nonaligned clip',
        changed_before_any_model_results=True,original_preparation_retained=True))
    protected=dict(read(source/'data_plan.json')['protected'])
    for p in (root/'data/derived/two_athlete/heel_comparison_v30/input_seal.json',
        root/'data/derived/two_athlete/heel_semantic_result_v35/deployment_receipt.json',
        root/'data/annotations/heel_interval_v26/reviewer_1/head.json'):
        protected[str(p)]=sha(p)
    tests=(*MODULES,'test_heel_review_result_v31','test_heel_sensitivity_v33',
        'test_heel_semantic_v34','test_heel_semantic_result_v35','test_heel_binary_core_v36')
    stage_log=source/'tests_C.txt'
    text=stage_log.read_text(encoding='utf-8') if stage_log.exists() else run(
        [root/'.venv-maskpose/Scripts/python.exe','-B','-m','unittest',*tests],stage,stage_log)
    if 'Ran 428 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Stage regression failed')
    copied={}
    def cp(p,d):
        copy_checked(p,d);copied[str(d.relative_to(root))]=sha(d)
    for name in ('heel_binary_core_v36.py','heel_binary_experiment_v36.py','heel_binary_report_v36.py',
                 'test_heel_binary_core_v36.py','heel_binary_install_v36.py'):
        cp(stage/name,tools/name)
    for p in sorted(source.rglob('*')):
        if p.is_file():cp(p,out/p.relative_to(source))
    for name in ('protocol.json','usage_basis.json','metadata_OB5Z-2nZnzg.json','metadata_NltrDyH8PLQ.json'):
        cp(original/name,out/'aborted_grid_prepare'/name)
    cp(source/'report.md',root/'docs/heel_binary_comparison_v36.md')
    # Replay uses existing heads and creates zero additional research updates.
    text=run([root/'.venv-maskpose/Scripts/python.exe','-B',tools/'heel_binary_experiment_v36.py',
        '--action','run','--output',out],stage,out/'replay_D.txt')
    if "'new_optimizer_steps': 0" not in text:raise ValueError('Replay unexpectedly trained new heads')
    run([root/'.venv-maskpose/Scripts/python.exe','-B',tools/'heel_binary_report_v36.py','--output',out],tools,out/'report_replay_D.txt')
    text=run([root/'.venv-maskpose/Scripts/python.exe','-B','-m','unittest',*tests],tools,out/'tests_D.txt')
    if 'Ran 428 tests' not in text or '\nOK\n' not in text or 'skipped=' in text:raise ValueError('Project regression failed')
    if any(sha(root/p)!=h for p,h in copied.items()) or any(sha(Path(p))!=h for p,h in protected.items()):
        raise ValueError('Installed result or protected human/source input changed')
    result=read(out/'comparison.json')
    write(out/'deployment_receipt.json',dict(installed=True,tests_C=428,tests_D=428,
        research_optimizer_steps=result['optimizer_steps_total'],research_jobs=12,replay_new_optimizer_steps=0,
        annotation_writes=0,old_v30_gate_modified=False,independent_test=False,
        copied=copied,protected=protected,clinical_results=None,
        replay_path_scope='same machine; original stage working directory resolves retained relative audit paths; not a portable dataset export',
        replay_working_directory=str(stage)))
    print(dict(installed=True,tests=428,research_optimizer_steps=1200,replay_optimizer_steps=0,independent_test=False))


if __name__=='__main__':install()
