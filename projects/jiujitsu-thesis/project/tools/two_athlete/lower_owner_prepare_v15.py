"""Uniform raw-frame selection from all cases, including detector failures."""
from pathlib import Path
from PIL import Image
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
from lower_owner_reference_v15 import packet_id

ROOT=Path('D:/Assign/JIUJITSU')
BASE=ROOT/'data/derived/two_athlete'


def prepare(stage):
    stage=Path(stage);stage.mkdir(parents=True,exist_ok=True)
    prior=BASE/'heel_event_fallback_v12/inference/plan.json'
    plan=read(prior);frames=[];media={};protected={str(prior):sha(prior)}
    inputs=BASE/'heel_event_reference_v4/inputs'
    # Selection reads task metadata only, never model outputs or candidate scores.
    for case in sorted({e['task']['case'] for e in plan['tasks']}):
        tasks=sorted((e['task'] for e in plan['tasks'] if e['task']['case']==case),key=lambda t:t['source_time_s'])
        index=read(inputs/case/'rgb_index.json');start=min(v['source_pts_s'] for v in index.values())
        video=BASE/'heel_event_reference_v4/review_v2/media'/(case+'.mp4')
        copy_checked(video,stage/'media'/(case+'.mp4'));protected[str(video)]=sha(video)
        media[case]=dict(video='media/'+case+'.mp4',sha256=sha(video))
        for ordinal,fraction in enumerate((1/3,2/3),1):
            t=tasks[round((len(tasks)-1)*fraction)];image=Path(t['image'])
            if sha(image)!=t['image_sha256']:raise ValueError('Native image changed')
            key=case+f'_sample{ordinal}';copy_checked(image,stage/'frames'/(key+'.png'));protected[str(image)]=sha(image)
            with Image.open(image) as img:
                if img.size!=(640,360):raise ValueError('Image dimensions')
            frames.append(dict(key=key,case=case,width=640,height=360,image_sha256=sha(image),
                source_task_key=t['key'],source_frame_index=t['source_frame_index'],source_time_s=t['source_time_s'],
                context_time_s=t['source_time_s']-start,source_group='tonon_aoki' if case in ('case01','case02') else case))
    packet=dict(schema='lower-owner-packet-v15',frames=frames,media=media,
        selection='two uniformly positioned task frames per case, no model filtering',
        independent_test=False,scope='reused development sources; not a final benchmark',
        no_prefilled_model_coordinates=True,anatomical_side_required=False,training_approved=False,
        source_permission='existing local research material; redistribution permission not verified')
    packet['packet_id']=packet_id(packet);write(stage/'packet.json',packet)
    write(stage/'selection_receipt.json',dict(protected=protected,selected_frames=len(frames),
        source_groups=len({f['source_group'] for f in frames}),new_model_forwards=0,new_training_steps=0,
        code_sha256=sha(Path(__file__)),packet_sha256=sha(stage/'packet.json')))
    print(dict(frames=len(frames),source_groups=5,model_filter=False,independent_test=False))


if __name__=='__main__':prepare(Path(__file__).parent/'output/lower_owner_packet_v15')
