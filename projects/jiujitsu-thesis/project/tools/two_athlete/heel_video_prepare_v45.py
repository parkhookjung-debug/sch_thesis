"""Public official video weights and unchanged label-free 16-frame BJJ inputs."""
import argparse
from pathlib import Path

from heel_setup_geometry_probe_v1 import read,sha,write

MVIT_URL='https://download.pytorch.org/models/mvit_v2_s-ae3be167.pth'
MVIT_PREFIX='ae3be167'
VARIANTS=('frame_mean','r3d_ordered','mvit_ordered','mvit_reversed','mvit_static_center')
SETTINGS=dict(schema='heel-video-method-v45',variants=list(VARIANTS),frames=16,
    same_native_frame_schedule_as_v43=True,full_scene=True,pose_crop=False,
    sequence_sampling='existing native PTS windows, approximately 12.5 Hz; not official 7.5 Hz recipe',
    transform='full-scene letterbox, model-specific official mean/std; NOT official resize/center crop',
    context='offline 1.28s window, future frames relative to center label',
    encoder_updates=0,training_condition='v43 add_contrast_BJJ',auxiliary_training=False,
    order_controls='train and evaluate identical encoder with ordered, reversed, repeated center inputs',
    control_interpretation='perturbation comparison, not causal proof of motion reasoning',
    head_dimensions=dict(frame_mean=512,r3d_ordered=512,mvit_ordered=768,mvit_reversed=768,mvit_static_center=768),
    head_capacity_difference_disclosed=True,independent_test=False,clinical_results=None)


def frame_order(variant):
    if variant in ('r3d_ordered','mvit_ordered'):return list(range(16))
    if variant=='mvit_reversed':return list(range(15,-1,-1))
    if variant=='mvit_static_center':return [8]*16
    raise ValueError('Unknown video variant')


def download(out):
    import torch
    from torchvision.models.video import MViT_V2_S_Weights
    if MViT_V2_S_Weights.KINETICS400_V1.url!=MVIT_URL:raise ValueError('Installed official URL differs')
    folder=out/'model';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'mvit_v2_s-ae3be167.pth'
    if not path.exists():torch.hub.download_url_to_file(MVIT_URL,str(path),hash_prefix=MVIT_PREFIX,progress=False)
    digest=sha(path)
    if not digest.startswith(MVIT_PREFIX):raise ValueError('Published filename digest prefix differs')
    write(folder/'receipt.json',dict(model='torchvision MViT_V2_S_Weights.KINETICS400_V1',url=MVIT_URL,
        sha256=digest,bytes=path.stat().st_size,published_filename_hash_prefix=MVIT_PREFIX,
        full_digest_status='local receipt, not separately published full digest',
        scope='frozen pretrained encoder, not BJJ label or injury model'))
    print(dict(downloaded_or_retained=True,bytes=path.stat().st_size,sha256=digest),flush=True)


def prepare(root,out):
    previous=root/'data/derived/two_athlete'
    old=previous/'heel_context_v44/method_plan.json';packet=read(old)
    if len(packet['tasks'])!=216 or packet['human_label_inputs'] is not False:
        raise ValueError('Frozen complete BJJ frame schedule required')
    protected=dict(packet['protected']);protected[str(old)]=sha(old)
    reference=previous/'heel_contrast_ablation_v43'
    for p in reference.rglob('*'):
        if p.is_file():protected[str(p)]=sha(p)
    folder=previous/'models/r3d18_kinetics400_v1'
    receipt=read(folder/'receipt.json');r3d=folder/'r3d_18-b3b3357e.pth'
    if sha(r3d)!=receipt['sha256'] or receipt['url']!='https://download.pytorch.org/models/r3d_18-b3b3357e.pth':
        raise ValueError('Retained official R3D model differs')
    protected[str(r3d)]=sha(r3d);protected[str(folder/'receipt.json')]=sha(folder/'receipt.json')
    mvit=out/'model/mvit_v2_s-ae3be167.pth';mvit_receipt=read(out/'model/receipt.json')
    if sha(mvit)!=mvit_receipt['sha256'] or mvit_receipt['url']!=MVIT_URL:raise ValueError('MViT provenance differs')
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Prior source changed')
    write(out/'method_plan.json',dict(settings=SETTINGS,tasks=packet['tasks'],protected=protected,
        r3d_model=str(r3d),r3d_sha256=sha(r3d),mvit_model='model/mvit_v2_s-ae3be167.pth',mvit_sha256=sha(mvit),
        human_label_inputs=False,independent_test=False,encoder_updates=0,
        code_sha256={n:sha(Path(__file__).with_name(n)) for n in
            ('heel_video_prepare_v45.py','heel_video_infer_v45.py','heel_video_compare_v45.py')}))
    print(dict(prepared=True,BJJ_centers=216,video_variants=4,human_label_inputs=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--action',choices=('download','prepare'),required=True)
    p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'));p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.action=='download':download(a.output)
    else:prepare(a.root,a.output)
