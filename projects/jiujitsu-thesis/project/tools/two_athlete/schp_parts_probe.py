"""Author-provided SCHP Pascal-Part checkpoint on 12 predetermined BJJ frames."""
import argparse
from collections import Counter
from html.parser import HTMLParser
import os
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import requests
import torch
from PIL import Image, ImageDraw

from body_part_semantics import PARTS, family_maps, surface_evidence
from schp_inference_adapter import source_module, load_architecture
from recovery_probe import read, digest, atomic_json
from environment_pose_probe import read_image
from upper_hypothesis_groups import group_candidates
from limb_hypothesis_tracker import SIDES, limb_candidates

COMMIT = 'eb84c432cc697f494d99662a05f2335eb2f26095'
SOURCE = 'https://raw.githubusercontent.com/GoGoDuck912/Self-Correction-Human-Parsing/'+COMMIT+'/'
FILE_ID = '1E5YwNKW2VOEayK9mWCS3Kpsxf-3z04ZE'
WEIGHT_NAME = 'exp-schp-201908270938-pascal-person-part.pth'
DOWNLOAD = 'https://drive.usercontent.google.com/download'
SOURCE_FILES = ('networks/AugmentCE2P.py', 'utils/transforms.py', 'LICENSE', 'README.md',
                'simple_extractor.py', 'datasets/simple_extractor_dataset.py',
                'modules/bn.py', 'modules/src/inplace_abn_cpu.cpp', 'modules/src/inplace_abn_cuda.cu')


class DownloadForm(HTMLParser):
    def __init__(self):
        super().__init__(); self.active = False; self.params = {}
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'form': self.active = a.get('id') == 'download-form' and a.get('action') == DOWNLOAD
        if self.active and tag == 'input' and a.get('type') == 'hidden':
            self.params[a['name']] = a['value']
    def handle_endtag(self, tag):
        if tag == 'form': self.active = False


def prepare_model(folder):
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder/'provenance.json'
    if manifest.exists():
        state = read(manifest)
        if state['commit'] != COMMIT or state['author_drive_id'] != FILE_ID: raise ValueError('Changed model source')
        for name, sha in state['files'].items():
            if digest(folder/name) != sha: raise ValueError('Changed SCHP model/source')
        return state
    for name in SOURCE_FILES:
        path = folder/name; path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(SOURCE+name, timeout=30); r.raise_for_status()
        path.write_bytes(r.content)
    weight = folder/WEIGHT_NAME
    if not weight.exists():
        session = requests.Session()
        r = session.get(DOWNLOAD, params={'id': FILE_ID, 'export': 'download'}, stream=True, timeout=60)
        r.raise_for_status()
        if 'text/html' in r.headers.get('Content-Type', ''):
            form = DownloadForm(); form.feed(r.text); r.close()
            if form.params.get('id') != FILE_ID or form.params.get('confirm') != 't':
                raise ValueError('Not an anonymous official Drive download confirmation')
            r = session.get(DOWNLOAD, params=form.params, stream=True, timeout=60); r.raise_for_status()
        if 'text' in r.headers.get('Content-Type', ''): raise ValueError('Checkpoint download returned HTML')
        temporary = weight.with_suffix('.download'); total = 0; last = 0
        with temporary.open('wb') as handle:
            for block in r.iter_content(1024*1024):
                handle.write(block); total += len(block)
                if total-last >= 50*1024*1024:
                    print(f'SCHP author checkpoint: {total/1024**2:.0f} MiB', flush=True); last = total
            handle.flush(); os.fsync(handle.fileno())
        r.close()
        if not 200_000_000 <= total <= 400_000_000: raise ValueError('Unexpected checkpoint size')
        temporary.replace(weight)
    state = dict(commit=COMMIT, author_drive_id=FILE_ID, download_url=DOWNLOAD,
                 model_name=WEIGHT_NAME, source=SOURCE, upstream_published_full_hash=False,
                 files={name: digest(folder/name) for name in (*SOURCE_FILES, WEIGHT_NAME)},
                 checkpoint_bytes=weight.stat().st_size)
    atomic_json(manifest, state)
    return state


def run(a):
    common = a.root/'data/derived/two_athlete'
    planpath = common/'upper_sequence_frames_v1/sequence_plan.json'
    plan = read(planpath)
    model_folder = common/'models/schp_pascal_part'
    provenance = prepare_model(model_folder)
    tasks = [(clip['name'], index, clip['observations'][index]) for clip in plan['clips']
             for index in (range(len(clip['observations'])) if a.all_frames else (0, 10, 20))]
    code_names = ('schp_parts_probe.py', 'schp_inference_adapter.py', 'body_part_semantics.py',
                  'limb_hypothesis_tracker.py', 'upper_hypothesis_groups.py', 'environment_pose_probe.py', 'recovery_probe.py')
    contract = dict(plan_sha256=digest(planpath), model_provenance_sha256=digest(model_folder/'provenance.json'),
                    code={name: digest(Path(__file__).parent/name) for name in code_names},
                    samples=[dict(clip=c, index=i, task=o['task']) for c, i, o in tasks],
                    taxonomy=list(PARTS), native_input_size=[512, 512], precision='float32',
                    surface_rule='5 shank interior samples at .15..85; arm>=.6 and leg<.25 incompatible; leg>=.5 supported',
                    dataset_role='development_only', independent_ground_truth=False,
                    torch_version=torch.__version__, numpy_version=np.__version__, opencv_version=cv2.__version__,
                    reused_checkpoint_sha256=digest(a.reuse_pilot/'checkpoint.json') if a.reuse_pilot else None)
    reuse = None
    if a.reuse_pilot:
        reuse = read(a.reuse_pilot/'checkpoint.json')
        if reuse['status'] != 'complete': raise ValueError('Incomplete reuse pilot')
        for name, sha in reuse['files'].items():
            if digest(a.reuse_pilot/name) != sha: raise ValueError('Changed reuse pilot')
        old = reuse['contract']
        for key in ('plan_sha256', 'model_provenance_sha256', 'taxonomy', 'native_input_size', 'precision',
                    'surface_rule', 'torch_version', 'numpy_version', 'opencv_version'):
            if old[key] != contract[key]: raise ValueError('Reuse inference contract mismatch')
        for name in code_names:
            if name != 'schp_parts_probe.py' and old['code'][name] != contract['code'][name]:
                raise ValueError('Changed reused inference implementation')
    a.output.mkdir(parents=True, exist_ok=True); cp = a.output/'checkpoint.json'
    if cp.exists():
        state = read(cp)
        if state['contract'] != contract: raise ValueError('Changed experiment; use another directory')
        for name, sha in state['files'].items():
            if digest(a.output/name) != sha: raise ValueError('Changed semantics artifact')
        if state['status'] == 'complete': print('SCHP pilot verified; no inference.'); return
    else:
        if any(a.output.iterdir()): raise ValueError('Nonempty output without checkpoint')
        state = dict(contract=contract, files={}, completed={}, status='in_progress')
        for name in code_names:
            shutil.copyfile(Path(__file__).parent/name, a.output/name); state['files'][name] = digest(a.output/name)
        atomic_json(cp, state)
    if not torch.cuda.is_available(): raise ValueError('CUDA required for this pilot')
    architecture = load_architecture(model_folder/'networks/AugmentCE2P.py')
    transforms = source_module(model_folder/'utils/transforms.py', 'frozen_schp_transforms')
    model = architecture.resnet101(num_classes=7, pretrained=None)
    saved = torch.load(model_folder/WEIGHT_NAME, map_location='cpu', weights_only=True)
    weights = saved['state_dict']
    if not all(name.startswith('module.') for name in weights): raise ValueError('Unexpected checkpoint keys')
    model.load_state_dict({name[7:]: value for name, value in weights.items()}, strict=True)
    model = model.eval().cuda()
    state['runtime'] = dict(device=torch.cuda.get_device_name(0), strict_state_dict=True,
                            parameters=sum(p.numel() for p in model.parameters()), adapter='eval abs(weight)+eps; no training/custom CUDA')
    atomic_json(cp, state)
    def infer(frame):
        h, w = frame.shape[:2]; extent = max(w-1, h-1)
        center = np.array([(w-1)/2, (h-1)/2], dtype=np.float32)
        scale = np.array([extent, extent], dtype=np.float32)
        trans = transforms.get_affine_transform(center, scale, 0, [512, 512])
        resized = cv2.warpAffine(frame, trans, (512, 512), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        normalized = (resized.astype(np.float32)/255-np.array([.406, .456, .485], dtype=np.float32))/np.array([.225, .224, .229], dtype=np.float32)
        tensor = torch.from_numpy(normalized.transpose(2, 0, 1).copy())[None].cuda()
        logits = model(tensor)[0][-1]
        logits = torch.nn.functional.interpolate(logits, size=[512, 512], mode='bilinear', align_corners=True)
        restored = transforms.transform_logits(logits[0].permute(1, 2, 0).cpu().numpy(), center, scale, w, h, [512, 512])
        exp = np.exp(restored-restored.max(axis=2, keepdims=True))
        return exp/exp.sum(axis=2, keepdims=True)
    first = read_image(tasks[0][2]['task']['image'])
    with torch.inference_mode():
        for _ in range(3): infer(first)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        for clip, index, obs in tasks:
            key = f'{clip}_{index:02d}'
            if key in state['completed']: continue
            task = obs['task']
            if digest(Path(task['image'])) != task['image_sha256']: raise ValueError('Changed frozen image')
            if reuse and key in reuse['completed']:
                cached = read(a.reuse_pilot/(key+'.json'))
                if cached['task'] != task: raise ValueError('Wrong reused frame')
                for suffix in ('.npz', '.json', '.png'):
                    shutil.copyfile(a.reuse_pilot/(key+suffix), a.output/(key+suffix))
                    state['files'][key+suffix] = digest(a.output/(key+suffix))
                state['completed'][key] = dict(**reuse['completed'][key], reused=True)
                atomic_json(cp, state); print(key, 'exact pilot cache reused', flush=True)
                continue
            path = Path(obs['result']) if obs['reused'] else common/'upper_sequence_rtmo_v1'/f'case_{obs["result_index"]:03d}.json'
            if obs['reused'] and digest(path) != obs['result_sha256']: raise ValueError('Changed reused pose')
            people = read(path)['candidates']; frame = read_image(task['image'])
            groups = group_candidates(people, task['width'], task['height'])['groups']
            torch.cuda.synchronize(); start = time.perf_counter()
            probabilities = infer(frame); torch.cuda.synchronize()
            elapsed = (time.perf_counter()-start)*1000
            maps = family_maps(probabilities); labels = probabilities.argmax(axis=2).astype(np.uint8)
            chains = []
            for group in groups:
                for side, indices in SIDES.items():
                    for candidate in limb_candidates(people, group, task['width'], task['height'], side):
                        evidence = surface_evidence(maps, candidate['points'][indices[1]], candidate['points'][indices[2]])
                        chains.append(dict(group_index=group['group_index'], side=side, **candidate, evidence=evidence))
            temp = a.output/(key+'.npz.tmp')
            with temp.open('wb') as handle:
                np.savez_compressed(handle, labels=labels, **{n: m.astype(np.float16) for n, m in maps.items()})
                handle.flush(); os.fsync(handle.fileno())
            temp.replace(a.output/(key+'.npz'))
            atomic_json(a.output/(key+'.json'), dict(task=task, source_result_sha256=digest(path), chains=chains,
                         timing_ms=elapsed, accuracy=None, model_output_is_ground_truth=False))
            colors = np.array([[0, 0, 0], [245, 215, 40], [40, 180, 200], [240, 90, 90], [175, 65, 65], [100, 220, 100], [40, 145, 40]], dtype=np.uint8)
            original = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            overlay = (.6*original+.4*colors[labels]).astype(np.uint8)
            panel = Image.new('RGB', (1280, 425), 'white')
            panel.paste(Image.fromarray(original), (0, 40)); panel.paste(Image.fromarray(overlay), (640, 40))
            draw = ImageDraw.Draw(panel)
            for chain in chains:
                inds = SIDES[chain['side']]; knee, ankle = [chain['points'][j] for j in inds[1:]]
                status = chain['evidence']['status']
                color = (255, 30, 30) if status == 'incompatible_arm_surface' else (30, 230, 50) if status == 'leg_surface_supported_unverified' else (255, 220, 0)
                draw.line([tuple(knee), tuple(ankle)], fill=color, width=2)
                draw.text(tuple(ankle), f's{chain["source_index"]}{chain["side"][0]}', fill=color, stroke_width=1, stroke_fill='black')
            draw.text((8, 4), f'SCHP Pascal-Part | {clip} f{task["frame"]} | independent current surface evidence', fill='black')
            draw.text((8, 20), 'Chain: red=arm surface; green=leg surface; yellow=indeterminate. None proves ownership/visibility.', fill='black')
            draw.text((8, 403), 'Surface overlay: red=arms, green=legs, cyan=torso, yellow=head. All model predictions, not reference labels.', fill='black')
            panel.save(a.output/(key+'.png'))
            for suffix in ('.npz', '.json', '.png'): state['files'][key+suffix] = digest(a.output/(key+suffix))
            state['completed'][key] = dict(timing_ms=elapsed, counts=dict(Counter(c['evidence']['status'] for c in chains)), reused=False)
            atomic_json(cp, state); print(key, f'{elapsed:.1f}ms', state['completed'][key]['counts'], flush=True)
    counts = Counter()
    for row in state['completed'].values(): counts.update(row['counts'])
    times = [row['timing_ms'] for row in state['completed'].values()]
    fresh_times = [row['timing_ms'] for row in state['completed'].values() if not row.get('reused', False)]
    atomic_json(a.output/'summary.json', dict(frames=len(times), chain_hypotheses=sum(counts.values()), counts=dict(counts),
                median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)),
                reused_frames=sum(row.get('reused', False) for row in state['completed'].values()),
                new_model_forwards=len(fresh_times), fresh_median_ms=float(np.median(fresh_times)) if fresh_times else None,
                fresh_p95_ms=float(np.percentile(fresh_times, 95)) if fresh_times else None,
                torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(), warmup_calls_per_process=3,
                training_steps=0, new_human_labels=0, accuracy=None, identity_verified=False,
                scope='Single full-frame SCHP incl preprocessing/transfer/restoration; excludes pose/tracking/render/camera'))
    state['files']['summary.json'] = digest(a.output/'summary.json'); state['status'] = 'complete'; atomic_json(cp, state)
    print(read(a.output/'summary.json'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'output'): p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--all-frames', action='store_true')
    p.add_argument('--reuse-pilot', type=Path)
    run(p.parse_args())
