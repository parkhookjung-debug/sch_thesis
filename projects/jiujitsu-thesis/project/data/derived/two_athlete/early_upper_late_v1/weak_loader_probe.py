"""Official crop/codec/loss wiring on weak candidates; no network or optimizer."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

from maskpose_probe import COMMIT, MODEL_HASH, load_model
from publisher_weak_data import FLIP17, load_candidates, flip_sample, prepare_official
from recovery_probe import atomic_json, digest, read

CODE = ('weak_loader_probe.py','publisher_weak_data.py','maskpose_probe.py','topdown_pose_probe.py','recovery_probe.py')


def diagnostic_image(image, row, weights, data, output):
    original = Image.fromarray(image[:,:,::-1])
    draw = ImageDraw.Draw(original)
    draw.rectangle(row['bbox_xyxy'],outline='yellow',width=2)
    for j, point in enumerate(row['keypoints']):
        x,y = point['xy']
        if 0 <= x < row['width'] and 0 <= y < row['height']:
            color = 'cyan' if weights[0,j] else 'red'
            draw.ellipse((x-3,y-3,x+3,y+3),fill=color)
            draw.text((x+4,y),str(j),fill=color)
    inputs = data['inputs'][0].detach().cpu().numpy().transpose(1,2,0)
    rgb = np.clip(inputs*np.array([58.395,57.12,57.375])+np.array([123.675,116.28,103.53]),0,255).astype(np.uint8)
    actual = Image.fromarray(rgb)
    sample = data['data_samples'][0]
    heatmaps = sample.gt_fields.heatmaps.detach().cpu().numpy()
    encoded = sample.gt_instance_labels.keypoint_weights.detach().cpu().numpy()[0]
    marks = ImageDraw.Draw(actual)
    for j in range(17):
        if encoded[j] > 0:
            y,x = np.unravel_index(np.argmax(heatmaps[j]),heatmaps[j].shape)
            x,y = x*191/47,y*255/63
            marks.ellipse((x-2,y-2,x+2,y+2),fill='cyan')
    canvas = Image.new('RGB',(1200,650),'white')
    header = ImageDraw.Draw(canvas)
    header.text((10,10),row['sample_id']+' | developer crop; weak targets NOT independent GT',fill='black')
    header.text((10,28),'Cyan=trial loss mask; red=held. Right=actual normalized input reconstructed with target heatmap peaks.',fill='black')
    original.thumbnail((790,560))
    canvas.paste(original,((800-original.width)//2,60+(560-original.height)//2))
    canvas.paste(actual.resize((384,512)),(808,85))
    header.text((10,630),'No model prediction or optimization. These overlapping boxes do not prove athlete separation.',fill='black')
    canvas.save(output,quality=95)


def verify(output, progress):
    for name, sha in progress['provenance']['code_hashes'].items():
        if Path(name).name != name or digest(output/name) != sha:
            raise ValueError('Changed code snapshot')
    for key, sha in progress['completed'].items():
        if key not in progress['provenance']['sample_ids']:
            raise ValueError('Unexpected sample cursor')
        number = progress['provenance']['sample_ids'].index(key)
        path = output/f'sample_{number:02d}.json'
        if digest(path) != sha:
            raise ValueError('Changed sample report')
        for name, expected in read(path)['files'].items():
            if Path(name).name != name or digest(output/name) != expected:
                raise ValueError('Changed prepared tensor/image')
    for name, sha in progress.get('artifacts',{}).items():
        if Path(name).name != name or digest(output/name) != sha:
            raise ValueError('Changed final artifact')
    if progress['status'] == 'complete' and set(progress['completed']) != set(progress['provenance']['sample_ids']):
        raise ValueError('Incomplete completion marker')


def run(args):
    root = args.root.resolve()
    packet = root/'data/derived/two_athlete/ground_candidates_v1'
    review_path = root/'config/weak_crop_review_v1.json'
    rows, images, review = load_candidates(packet,review_path)
    vendor = root/'data/derived/two_athlete/vendor/BBoxMaskPose'
    model_path = root/'data/derived/two_athlete/models/MaskPose-s-1.1.0.pth'
    if digest(model_path) != MODEL_HASH:
        raise ValueError('Base model changed')
    git = lambda *p: subprocess.check_output(['git','-C',str(vendor),*p],text=True).strip()
    if git('rev-parse','HEAD') != COMMIT or git('status','--porcelain','--untracked-files=no'):
        raise ValueError('Vendor changed')
    provenance = dict(review_sha256=digest(review_path), source_manifest_sha256=digest(packet/'manifest.json'),
                      code_hashes={n:digest(Path(__file__).with_name(n)) for n in CODE},
                      model_sha256=MODEL_HASH,vendor_commit=COMMIT,sample_ids=[r['sample_id'] for r in rows],
                      packages={n:importlib.metadata.version(n) for n in ('torch','numpy','mmcv','mmengine')},
                      mmpose_source='vendored_under_verified_commit_not_installed_distribution',
                      purpose='codec_loss_wiring_only_no_prediction_no_optimizer',conditions=['original','horizontal_flip'])
    progress_path = args.output/'progress.json'
    if progress_path.exists():
        progress = read(progress_path)
        if progress['provenance'] != provenance:
            raise ValueError('Input/runtime/code changed; use new output')
        verify(args.output,progress)
        if progress['status'] == 'complete':
            print('Weak loader verified offline; model not constructed, no optimization.')
            return
    else:
        if any(p.name != '.running.lock' for p in args.output.iterdir()):
            raise ValueError('Nonempty output without progress')
        for name in CODE:
            shutil.copyfile(Path(__file__).with_name(name),args.output/name)
        atomic_json(args.output/'review_snapshot.json',review)
        progress = dict(provenance=provenance,completed={},status='in_progress',
                        artifacts={'review_snapshot.json':digest(args.output/'review_snapshot.json')})
        atomic_json(progress_path,progress)
    sys.path.insert(0,str(vendor))
    import torch
    from mmengine.dataset import Compose
    model = load_model(vendor,model_path)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    pipeline = Compose([dict(type='LoadImage'),dict(type='GetBBoxCenterScale'),
                        dict(type='TopdownAffine',input_size=(192,256),use_udp=True),
                        dict(type='GenerateTarget',encoder=dict(model.cfg.codec)),dict(type='PackPoseInputs')])
    pending = [r for r in rows if r['sample_id'] not in progress['completed']]
    for row in pending[:args.max_samples]:
        i = provenance['sample_ids'].index(row['sample_id'])
        reports, files = [], {}
        for condition in provenance['conditions']:
            sample_row, image = row, images[row['sample_id']]
            if condition == 'horizontal_flip':
                sample_row,image = flip_sample(row,image)
            data,weights,reasons = prepare_official(model,pipeline,sample_row,image,review['score_threshold'])
            sample = data['data_samples'][0]
            targets = sample.gt_fields.heatmaps.unsqueeze(0)
            encoded = sample.gt_instance_labels.keypoint_weights
            # Differentiate only a zero-valued dummy output, never the model.
            dummy = torch.zeros_like(targets,requires_grad=True)
            loss = model.head.loss_module(dummy,targets,encoded)
            loss.backward()
            mask = encoded[0] > 0
            if (not torch.isfinite(loss) or not torch.isfinite(dummy.grad).all()
                    or dummy.grad[0,~mask].count_nonzero().item()
                    or any(not dummy.grad[0,j].count_nonzero().item() for j in range(23) if mask[j])):
                raise ValueError('Official masked loss gradient contract failed')
            name = f'tensors_{i:02d}_{condition}.npz'
            np.savez_compressed(args.output/name,inputs=data['inputs'].detach().cpu().numpy(),
                                heatmaps=targets.detach().cpu().numpy(),weights=encoded.detach().cpu().numpy(),
                                source_weights=weights,dummy_output_gradient=dummy.grad.detach().cpu().numpy())
            files[name] = digest(args.output/name)
            name = f'preview_{i:02d}_{condition}.jpg'
            diagnostic_image(image,sample_row,weights,data,args.output/name)
            files[name] = digest(args.output/name)
            reports.append(dict(condition=condition,trial_channels=np.flatnonzero(weights[0]).tolist(),
                                encoded_channels=torch.nonzero(mask).flatten().tolist(),
                                exclusion_reasons=reasons, dummy_loss=float(loss.detach()),
                                masked_channel_gradient_nonzero=0,extra_six_gradient_nonzero=0))
        if reports[1]['trial_channels'] != [j for j in range(17) if FLIP17[j] in reports[0]['trial_channels']]:
            raise ValueError('Horizontal flip changed selection beyond left/right permutation')
        result = dict(sample_id=row['sample_id'],bbox_xyxy=row['bbox_xyxy'],owner_hypothesis=row['owner_hypothesis'],
                      conditions=reports,files=files,identity_verified=False,visibility_verified=False,
                      independent_ground_truth=False,training_eligible=False)
        path = args.output/f'sample_{i:02d}.json'
        atomic_json(path,result)
        progress['completed'][row['sample_id']] = digest(path)
        atomic_json(progress_path,progress)
        print(f"Prepared {i+1}/{len(rows)} {row['sample_id']}: {len(reports[0]['trial_channels'])} weak channels",flush=True)
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError('Model unexpectedly received gradients')
    if len(progress['completed']) == len(rows):
        reports = [read(args.output/f'sample_{i:02d}.json') for i in range(len(rows))]
        original = [r['conditions'][0]['trial_channels'] for r in reports]
        summary = dict(status='complete_loader_validation',images=len(images)//2,person_samples=len(rows),
                       input_variants=len(rows)*2,trial_body_points=sum(map(len,original)),
                       trial_lower_body_points=sum(sum(j>=11 for j in values) for values in original),
                       held_points=17*len(rows)-sum(map(len,original)),
                       model_prediction_forwards=0,optimizer_steps=0,training_eligible=0,accuracy=None,
                       model_gradients=False,source_visibility_rewritten=False,
                       dummy_loss_is_not_model_accuracy=True,source_review='AI_developer_nonblind_not_expert',
                       remaining=['usage_scope_review','separate_weak_optimizer_runner','independent_BJJ_evaluation'])
        atomic_json(args.output/'summary.json',summary)
        progress['artifacts']['summary.json'] = digest(args.output/'summary.json')
        progress['status'] = 'complete'
        atomic_json(progress_path,progress)
    print(f"{progress['status']}: {len(progress['completed'])}/{len(rows)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,default=Path('data/derived/two_athlete/weak_loader_v1'))
    parser.add_argument('--max-samples',type=int,default=5)
    args = parser.parse_args()
    if not 1 <= args.max_samples <= 10:
        parser.error('max-samples must be 1..10')
    args.output.mkdir(parents=True,exist_ok=True)
    lock = args.output/'.running.lock'
    with lock.open('x',encoding='ascii') as stream:
        stream.write(str(os.getpid()))
    try:
        run(args)
    finally:
        lock.unlink()
