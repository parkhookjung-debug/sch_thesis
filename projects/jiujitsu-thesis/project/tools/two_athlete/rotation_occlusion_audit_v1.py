"""Reproduce RGB cache, real optimizer continuation and assembled model outputs."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import rotation_occlusion_v1 as exp
from buctd_core import condition_points, prepare_inputs
from buctd_domain import verify, seed
from recovery_probe import read, digest, atomic_json


def exact(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(exact(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return type(a) == type(b) and len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
    return a == b


def run(a):
    provenance, rest = exp.contract(a)
    cp = verify(a.output/'cache', provenance)
    if cp['status'] != 'complete' or len(cp['completed']) != 28 or cp['actual_full_model_forwards'] != 28:
        raise ValueError('Incomplete accepted RGB cache')
    manifest = read(a.output/'report_manifest.json')
    if manifest['contract'] != provenance:
        raise ValueError('Different report contract')
    for name, sha in manifest['files'].items():
        if digest(a.output/name) != sha:
            raise ValueError('Changed report')
    doc = read(a.output/'prepared.json')
    api, official = exp.prior.load_official(a)
    regions = hidden = covered = 0
    fresh_calls = 0; largest = 0.
    for index, name in enumerate(doc['clean_inputs']):
        row = torch.load(a.cache/'cache'/name, weights_only=True)
        rgb, boxes, xy, valid, points = exp.reconstruct(a, row, rest)
        clean = prepare_inputs(rgb, boxes, xy, valid, api, 'prenet')
        if [exp.array_sha(v) for v in clean[0]] != row['input_sha256']:
            raise ValueError('Changed clean RGB input')
        original_maps = exp.maps_for_points(points, clean, api)
        if not exact(original_maps['targets'], row['targets']) or not exact(original_maps['mask'], row['mask']):
            raise ValueError('Original annotation transform does not reproduce')
        rgb, boxes, xy, valid, points, meta = exp.augmented_pixels(rgb, boxes, xy, valid, points, index)
        inputs = prepare_inputs(rgb, boxes, xy, valid, api, 'prenet')
        augmented = torch.load(a.output/'cache'/doc['augmented_inputs'][index], weights_only=True)
        expected = exp.maps_for_points(points, inputs, api)
        for key in ('targets', 'mask', 'points'):
            if not exact(augmented[key], expected[key]):
                raise ValueError('Augmented visible label regeneration failed')
        if meta != augmented['augmentation'] or exp.array_sha(rgb) != augmented['rgb_sha256']:
            raise ValueError('Different RGB augmentation')
        if [exp.array_sha(v) for v in inputs[0]] != augmented['input_sha256']:
            raise ValueError('Different upper-conditioned input')
        keep = exp.anchor_keep(meta['occluder_xyxy'], inputs, api)
        if not torch.equal(keep, augmented['anchor_keep']) or valid[:,11:].any():
            raise ValueError('Hidden anchor or lower-prompt leakage')
        regions += len(points); hidden += len(meta['dropped_regions']); covered += len(meta['covered_upper_prompts'])
        if index in (0, 12, 26):
            fresh = exp.prior.capture(official, inputs[0]); fresh_calls += 1
            for key in ('features', 'teacher'):
                largest = max(largest, float((fresh[key]-augmented[key]).abs().max()))
            for x, y in zip(fresh['branches'], augmented['branches']):
                largest = max(largest, float((x-y).abs().max()))
    del official; torch.cuda.empty_cache()
    if largest > 1e-6:
        raise ValueError('Accepted RGB cache does not reproduce frozen preNet')
    results = {}; verification_updates = 0; heads = []; modules = []
    for arm in exp.ARMS:
        cp = verify(a.output/arm, exp.train_provenance(a, provenance, arm))
        if cp['step'] != 80 or cp['status'] != 'complete':
            raise ValueError('Incomplete optimizer arm')
        final = torch.load(a.output/arm/cp['state_file'], weights_only=True)
        history = final['history']; order = exp.schedule(len(doc['clean_inputs']))
        if len(history) != 80 or [h['input_index'] for h in history] != order:
            raise ValueError('Unequal base input order')
        if [h['augmented'] for h in history] != [arm == 'module_augmented' and i%2 == 1 for i in range(80)]:
            raise ValueError('Changed augmented input budget')
        changed = cp['initial_module_fingerprint'] != cp['final_module_fingerprint']
        if changed != (arm != 'head_clean'):
            raise ValueError('Wrong actual model update scope')
        heads.append(cp['initial_head_fingerprint']); modules.append(cp['initial_module_fingerprint'])
        model, _ = exp.component(a, arm); opt = exp.optimizer(model, arm)
        start = torch.load(a.output/arm/'state_020.pt', weights_only=True)
        model.restore(start['learned']); opt.load_state_dict(start['optimizer'])
        frozen = exp.prior.frozen_fingerprint(model)
        replay_history = list(start['history'])
        for step in range(20,40):
            index = order[step]; aug = arm == 'module_augmented' and step%2 == 1
            row = exp.training_row(a, doc, index, aug)
            parts = exp.update(model, opt, row, arm); verification_updates += 1
            replay_history.append(dict(step=step+1, input_index=index, image_id=row['image_id'],
                augmented=aug, regions=len(row['points']), **parts))
        expected = torch.load(a.output/arm/'state_040.pt', weights_only=True)
        if not exact(model.learned_state(), expected['learned']) or not exact(opt.state_dict(), expected['optimizer']) or replay_history != expected['history']:
            raise ValueError('Optimizer continuation failed exact reproduction')
        if exp.prior.frozen_fingerprint(model) != frozen:
            raise ValueError('Frozen parameters/BN buffers changed')
        results[arm] = dict(trainable_parameters=cp['trainable_parameters'],
            actual_main_updates=80, module_changed=changed, exact_resume_20_to_40=True,
            augmented_updates=sum(h['augmented'] for h in history),
            total_visible_regions_used=sum(h['regions'] for h in history), frozen_BN_preserved=True)
        del model, opt, start, expected, final; torch.cuda.empty_cache()
    if len(set(heads)) != 1 or len(set(modules)) != 1:
        raise ValueError('Unequal initial model states')
    task = rest[-1]['tasks'][2]; probes = {}
    for arm in exp.ARMS:
        api, official = exp.prior.load_official(a)
        state = torch.load(a.output/arm/'state_080.pt', weights_only=True)['learned']
        official.stage4[-1].load_state_dict(state['module'], strict=True)
        official.final_layer = exp.OwnerHead(official.final_layer).cuda()
        official.final_layer.load_state_dict(state['head'], strict=True); official.eval()
        xy, valid = condition_points(task, 'rtmo_upper', None)
        inputs = prepare_inputs(np.asarray(Image.open(task['image']).convert('RGB')),
            np.asarray([s['detector_box'] for s in task['slots']]), xy, valid, api, 'prenet')
        cond = api[2].flip_hm(torch.from_numpy(inputs[0][:,3:]).clone(), api[1],
            torch.from_numpy(inputs[3]).clone(), torch.from_numpy(inputs[4]).clone())
        flipped = np.concatenate((inputs[0][:,:3,:,:,][:,:,:,::-1].copy(), cond.numpy()), axis=1)
        model, _ = exp.loaded(a, arm, provenance); diffs = []
        with torch.no_grad():
            for flip, tensors in enumerate((inputs[0], flipped)):
                output = official(torch.from_numpy(tensors).cuda()).cpu(); fresh_calls += 1
                row = torch.load(a.cache/'cache'/f'eval_002_{flip}.pt', weights_only=True)
                if [exp.array_sha(v) for v in tensors] != row['input_sha256']:
                    raise ValueError('Fresh development RGB/prompt mismatch')
                diffs.append(float((model(row, arm != 'head_clean').cpu()-output).abs().max()))
        if max(diffs) > 1e-6:
            raise ValueError('Assembled adapted full model differs from component')
        probes[arm] = dict(actual_full_model_forwards=2, max_map_delta=max(diffs))
        del official, model, state; torch.cuda.empty_cache()
    protected = rest[-1]['protected']
    for name, sha in protected.items():
        if digest(a.root/name) != sha:
            raise ValueError('Protected original changed')
    a.audit_output.mkdir(parents=True, exist_ok=True)
    atomic_json(a.audit_output/'audit.json', dict(accepted_RGB_inputs=28, augmented_visible_regions=regions,
        dropped_augmented_regions=hidden, covered_upper_prompts_removed=covered,
        regenerated_original_and_augmented_targets=True, lower_prompt_leakage=False,
        fresh_RGB_cache_max_delta=largest, additional_fresh_full_model_forwards=fresh_calls,
        main_optimizer_updates=240, additional_disposable_resume_updates=verification_updates,
        arms=results, fresh_assembled_models=probes,
        original_model_sha256=provenance['base_contract']['official_model_sha256'],
        protected_originals_unchanged=True, default_pipeline_changed=False, independent_accuracy=None,
        summary_sha256=digest(a.output/'summary.json'), audit_code_sha256=digest(Path(__file__))))
    print(read(a.audit_output/'audit.json'), flush=True)


if __name__ == '__main__':
    p = exp.defaults(); p.add_argument('--audit-output', type=Path, default=Path('output/rotation_occlusion_audit_v1'))
    run(p.parse_args())
