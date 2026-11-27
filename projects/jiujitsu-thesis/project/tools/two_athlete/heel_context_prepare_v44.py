"""Label-free crop tasks on exactly the v43 BJJ center/frame schedule."""
import argparse
import hashlib
import json
from pathlib import Path

from heel_interaction_roi_v41 import SETTINGS as ROI_SETTINGS
from heel_setup_geometry_probe_v1 import read, sha, write

METHOD = dict(schema='heel-context-method-v44', region_settings=ROI_SETTINGS,
    frame_wh=[640,360], crop_fixed_within_window=True, geometry_from='native window center only',
    crop_variants=['global_scene','interaction_context','global_context_mean'],
    fusion='0.5 * global feature + 0.5 * context feature, no learned weights',
    fallback='exact existing global features, no crop encoding when region unavailable/full frame',
    pose_association_verified=False, physical_identity_verified=False, contact_verified=False,
    temporal_tracking=False, new_human_labels=False, encoder_frozen=True,
    paper_relationship='inspired by actor/context representations, NOT an ACRN reproduction',
    comparison_condition='v43 add_contrast_BJJ; auxiliary not trained or scored',
    independent_test=False, clinical_results=None)


def valid_box(box):
    if len(box)!=4 or any(type(v) is not int for v in box):
        raise ValueError('Integer source box required')
    x1,y1,x2,y2=box
    if not 0<=x1<x2<=640 or not 0<=y1<y2<=360:
        raise ValueError('Box outside native image')
    return box


def crop_key(image_sha256, box):
    valid_box(box)
    return hashlib.sha256(json.dumps(dict(image_sha256=image_sha256, bounds=box,
        transform='v27-letterbox224-normalized-RGB'),sort_keys=True).encode('ascii')).hexdigest()


def prepare(root,out):
    from heel_contrast_ablation_v43 import load
    data=load(root)
    source=root/'data/derived/two_athlete'
    previous=source/'heel_contrast_ablation_v43'
    recorded=read(previous/'data_plan.json')
    if recorded['units']!=data['units'] or recorded['targets']!=data['y'].tolist():
        raise ValueError('Exact v43 rows required')
    locations=dict(old=source/'heel_binary_comparison_v36',new=source/'heel_new_review_v38',
                   contrast=source/'heel_hard_negative_v41/review')
    frames={name:read(folder/'data_plan.json')['frames'] for name,folder in locations.items()}
    tasks=[]
    protected=dict(recorded['protected'])
    for p in previous.rglob('*'):
        if p.is_file(): protected[str(p)]=sha(p)
    for name,folder in locations.items():
        protected[str(folder/'data_plan.json')]=sha(folder/'data_plan.json')
    for i,u in enumerate(data['units']):
        if u['domain']!='BJJ': continue
        rows=frames[u['reference_set']]
        selected=[dict(image=rows[j]['image'],image_sha256=rows[j]['image_sha256']) for j in u['frame_rows']]
        if len(selected)!=16 or u['center_frame_row']!=u['frame_rows'][8]:
            raise ValueError('Fixed 16-frame contract differs')
        for r in selected:
            if sha(Path(r['image']))!=r['image_sha256']: raise ValueError('Native RGB differs')
            protected[r['image']]=r['image_sha256']
        tasks.append(dict(index=i,key=u['reference_set']+'_'+u['key'],clip=u['clip'],
            reference_set=u['reference_set'],source_group=u['source_group'],
            reference_time_s=u['reference_time_s'],center=selected[8],frames=selected))
    if len(tasks)!=216 or len({t['index'] for t in tasks})!=216:
        raise ValueError('Expected frozen 216 BJJ centers')
    model=source/'models/rtmo_l_body7_640/end2end.onnx'
    from environment_pose_probe import RTMO_SHA
    if sha(model)!=RTMO_SHA: raise ValueError('Retained pose model differs')
    protected[str(model)]=RTMO_SHA
    encoder=source/'heel_new_review_v38/model/resnet18-f37072fd.pth'
    encoder_receipt=encoder.parent/'receipt.json'
    protected[str(encoder)]=sha(encoder);protected[str(encoder_receipt)]=sha(encoder_receipt)
    out.mkdir(parents=True,exist_ok=True)
    modules=('heel_context_prepare_v44.py','heel_context_pose_v44.py','heel_context_infer_v44.py',
        'heel_context_compare_v44.py','heel_interaction_roi_v41.py','heel_frame_infer_v27.py')
    write(out/'method_plan.json',dict(method=METHOD,tasks=tasks,protected=protected,
        pose_model=str(model),encoder_model=str(encoder),encoder_sha256=sha(encoder),
        code_sha256={n:sha(Path(__file__).with_name(n)) for n in modules},
        human_label_inputs=False,source_group_split=True,optimizer_steps=0))
    print(dict(prepared=True,BJJ_centers=len(tasks),human_label_inputs=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();prepare(a.root,a.output)
