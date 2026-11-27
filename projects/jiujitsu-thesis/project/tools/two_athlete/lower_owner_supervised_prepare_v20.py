"""Preserve the evaluation-only original; register a new local supervised pilot."""
import argparse
from pathlib import Path
from heel_setup_geometry_probe_v1 import read,sha,write
from lower_owner_supervised_v20 import SETTINGS,ARMS,group_folds
from heel_event_reference_prepare_v4 import SOURCES
from buctd_core import COMMIT,WEIGHTS,verify_weight

ROOT=Path('D:/Assign/JIUJITSU');BASE=ROOT/'data/derived/two_athlete'
SOURCE=BASE/'lower_owner_compare_v16';PARTIAL=BASE/'lower_owner_partial_v17'
CODE=('lower_owner_supervised_v20.py','lower_owner_supervised_prepare_v20.py','lower_owner_supervised_features_v20.py','lower_owner_supervised_train_v20.py')


def verify(phase):
    plan=read(phase/'plan.json')
    if plan['settings']!=SETTINGS or plan['arms']!=list(ARMS):raise ValueError('Sealed training specification changed')
    if any(sha(Path(p))!=h for p,h in plan['protected'].items()):raise ValueError('Frozen source changed')
    if any(sha(Path(__file__).parent/n)!=h for n,h in plan['code_sha256'].items()):raise ValueError('Sealed learner changed')
    return plan


def prepare(phase):
    if (phase/'plan.json').exists():verify(phase);return
    phase.mkdir(parents=True,exist_ok=True);prior=read(PARTIAL/'plan.json');protected=dict(prior['protected'])
    for folder in (SOURCE,PARTIAL,BASE/'lower_owner_reassociate_v18',BASE/'lower_owner_temporal_comparison_v19'):
        for p in folder.rglob('*'):
            if p.is_file():protected[str(p)]=sha(p)
    for p in (ROOT/'data/annotations').rglob('head.json'):protected[str(p)]=sha(p)
    raw_packet=read(SOURCE/'private/packet.json');review=read(SOURCE/'private/reviewer1_revision.json')['review']
    if raw_packet['training_approved'] or review['purpose']!='development_evaluation_not_training':raise ValueError('Original annotation provenance changed')
    rows=read(SOURCE/'analysis/frames.json');images={t['frame']['key']:t['image'] for t in prior['tasks']};records=[]
    for row in rows:
        if not row['reference']['owner_reference_eligible']:continue
        f=row['frame'];source=SOURCES['polaris' if f['case']=='case03' else 'kneebar' if f['case']=='case04' else 'unexpected']
        source_sha=sha(source['path']);protected[str(source['path'])]=source_sha
        path=BASE/'heel_event_fallback_v12/inference/cache'/(f['source_task_key']+'.json');pair=read(path)
        mapping=row['owner_association']['60.0']['mapping']
        if len(pair['selected_people'])!=2 or mapping is None:raise ValueError('Owner supervision needs existing input correspondence')
        records.append(dict(key=f['key'],frame=f,image=images[f['key']],pair_path=str(path),
            source_group=source['group'],source_url=source['url'],source_sha256=source_sha,source_rights=source['rights'],
            people=pair['selected_people'],reference=row['reference'],fixed_input_owner_mapping=mapping))
    if len(records)!=4 or sum(len(r['reference']['points']) for r in records)!=10:raise ValueError('Changed human supervision scope')
    model=BASE/'models/buctd_v1'/WEIGHTS['prenet'][0];protected[str(model)]=verify_weight(model,'prenet')
    vendor=BASE/'vendor/BUCTD';manifest=read(vendor/'vendor_manifest.json')
    if manifest['commit']!=COMMIT:raise ValueError('Original BUCTD revision')
    protected[str(vendor/'vendor_manifest.json')]=sha(vendor/'vendor_manifest.json')
    for n,h in manifest['files'].items():protected[str(vendor/n)]=h
    write(phase/'plan.json',dict(records=records,folds=group_folds(records),settings=SETTINGS,arms=list(ARMS),
        protected=protected,code_sha256={n:sha(Path(__file__).parent/n) for n in CODE},
        model_path=str(model),model_sha256=protected[str(model)],vendor=str(vendor),vendor_commit=COMMIT,
        runtime=str(BASE/'runtime/buctd_v1'),reference_revision=read(SOURCE/'plan.json')['review_revision'],
        original_annotation_purpose=review['purpose'],original_training_approved=False,
        derived_use='user_authorized_local_supervised_development_pilot_2026-10-06',
        media_training_rights_certified=False,original_labels_modified=False,expert_consensus=False,
        protocol_after_repeated_development_results=True,independent_test=False,
        split_axis='original media hash/source group; athlete/session independence not established',
        gt_query_diagnostic_is_oracle_location=True,model_inputs_use_gt_coordinates=False,
        trainable_scope='small owner/knee-ankle heads only; no nonjoint or invisible negatives'))
    print(dict(frames=4,visible_supervision_points=10,folds=group_folds(records),independent_test=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=Path,required=True);prepare(p.parse_args().phase)
