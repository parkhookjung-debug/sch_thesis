"""Pinned public VideoMAE weights and label-independent native frame tasks."""
import argparse
import json
from pathlib import Path
import urllib.request

from heel_setup_geometry_probe_v1 import read,sha,write

REPO='MCG-NJU/videomae-base-finetuned-ssv2'
REVISION='e3f23b7a9bcc6f6b0bbf44da097c0f94548c6ec5'
MODEL_SHA='b960dafd7b3051e8be4ce7ca1bcbc051012eee2a0767f22dd6b7ca77507b82fb'
MODEL_BYTES=345503629
VARIANTS=('videomae_ordered','videomae_static_center')


def order(variant):
    if variant==VARIANTS[0]:return list(range(16))
    if variant==VARIANTS[1]:return [8]*16
    raise ValueError('Unknown fixed order condition')


def download(out):
    folder=out/'model';folder.mkdir(parents=True,exist_ok=True)
    url=f'https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true'
    meta=json.load(urllib.request.urlopen(url,timeout=60))
    if meta['sha']!=REVISION or meta.get('gated') or meta.get('cardData',{}).get('license')!='cc-by-nc-4.0':
        raise ValueError('Pinned public license/revision differs; do not bypass access controls')
    files={r['rfilename']:r for r in meta['siblings']}
    if files['pytorch_model.bin']['lfs']['sha256']!=MODEL_SHA or files['pytorch_model.bin']['size']!=MODEL_BYTES:
        raise ValueError('Published weight identity differs')
    for name in ('config.json','preprocessor_config.json','README.md','pytorch_model.bin'):
        target=folder/name
        if not target.exists():
            partial=folder/(name+'.partial')
            if partial.exists():raise ValueError('Preserve prior partial download before a separate retry')
            with urllib.request.urlopen(f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}',timeout=180) as src,partial.open('xb') as dst:
                while True:
                    chunk=src.read(1024*1024)
                    if not chunk:break
                    dst.write(chunk)
                    if dst.tell()>files[name]['size']:raise ValueError('Oversize model download')
            if partial.stat().st_size!=files[name]['size']:raise ValueError('Incomplete model download')
            if name=='pytorch_model.bin' and sha(partial)!=MODEL_SHA:raise ValueError('Published model SHA differs')
            partial.rename(target)
        if target.stat().st_size!=files[name]['size']:raise ValueError('Retained model file size differs')
    if sha(folder/'pytorch_model.bin')!=MODEL_SHA:raise ValueError('Retained model SHA differs')
    write(folder/'metadata.json',meta)
    write(folder/'receipt.json',dict(repo=REPO,revision=REVISION,license='cc-by-nc-4.0',gated=False,
        file_sha256={n:sha(folder/n) for n in ('config.json','preprocessor_config.json','README.md','pytorch_model.bin','metadata.json')},
        published_weight_sha256=MODEL_SHA,bytes=MODEL_BYTES,encoder_frozen=True,
        BJJ_model=False,clinical_model=False,commercial_use_approved=False))
    print(dict(downloaded_or_retained=True,repo=REPO,revision=REVISION,bytes=MODEL_BYTES),flush=True)


def frame_tasks(units,locations):
    tasks=[]
    for index,u in enumerate(units):
        rows=locations[u['reference_set']]
        frames=[dict(image=rows[j]['image'],image_sha256=rows[j]['image_sha256']) for j in u['frame_rows']]
        if len(frames)!=16 or u['center_frame_row']!=u['frame_rows'][8]:raise ValueError('Frozen 16-frame contract differs')
        tasks.append(dict(index=index,key=u['reference_set']+'_'+u['key'],clip=u['clip'],
            reference_set=u['reference_set'],source_group=u['source_group'],frames=frames))
    if len({t['key'] for t in tasks})!=len(tasks):raise ValueError('Unique frame task keys required')
    return tasks


def prepare(root,out):
    base=root/'data/derived/two_athlete';previous=base/'heel_source_ablation_v52'
    plan=read(previous/'experiment/data_plan.json');protected={str(previous/'experiment/data_plan.json'):sha(previous/'experiment/data_plan.json')}
    paths=dict(old=base/'heel_binary_comparison_v36',new=base/'heel_new_review_v38',
        contrast=base/'heel_hard_negative_v41/review',v50=base/'heel_source_review_v50/review')
    locations={k:read(v/'data_plan.json')['frames'] for k,v in paths.items()}
    tasks=frame_tasks(plan['units'],locations)
    if len(tasks)!=566:raise ValueError('Same complete v52 sample scope required')
    for folder in paths.values():protected[str(folder/'data_plan.json')]=sha(folder/'data_plan.json')
    for t in tasks:
        for f in t['frames']:
            if sha(Path(f['image']))!=f['image_sha256']:raise ValueError('Native RGB changed')
            protected[f['image']]=f['image_sha256']
    if any(sha(Path(p))!=h for p,h in protected.items()):raise ValueError('Frame source changed')
    runtime=Path(__file__).parent/'output/sapiens2_runtime_v1'
    if not (runtime/'transformers/models/videomae/modeling_videomae.py').exists():raise ValueError('Existing isolated Transformers runtime missing')
    write(out/'method_plan.json',dict(schema='heel-videomae-method-v54',tasks=tasks,variants=list(VARIANTS),
        runtime=str(runtime.resolve()),runtime_video_code_sha256=sha(runtime/'transformers/models/videomae/modeling_videomae.py'),
        model='model/pytorch_model.bin',model_sha256=MODEL_SHA,model_receipt_sha256=sha(out/'model/receipt.json'),
        protected=protected,encoder_updates=0,human_label_inputs=False,new_human_labels=False,
        input='native 16-frame schedule, 1.28s offline future context; full-scene letterbox224',
        sampling='NOT official TSN uniform sampling or official multi-crop evaluation',
        preprocessing='model mean/std/rescale, no center crop to avoid clipping athletes',
        feature='classification mean pooling + pretrained fc_norm, L2 normalize 768 dimensions',
        controls='identical encoder; ordered versus repeated center frame, no held-label input',
        code_sha256={n:sha(Path(__file__).with_name(n)) for n in ('heel_videomae_prepare_v54.py','heel_videomae_infer_v54.py','heel_videomae_checkpoint_v54.py')}))
    print(dict(prepared=True,native_windows=566,variants=2,labels_used_for_frame_selection=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--action',choices=('download','prepare'),required=True)
    a=p.parse_args();download(a.output) if a.action=='download' else prepare(a.root,a.output)
