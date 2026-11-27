"""Resume, fresh RGB assembly, frozen-state and report reproducibility audit."""
from pathlib import Path
import torch
import heatmap_focus_v1 as exp
from rotation_occlusion_audit_v1 import exact
from recovery_probe import read, digest, atomic_json
from buctd_domain import verify


def run(a):
    prov, doc, packet = exp.contract(a)
    report = read(a.experiment/'report_manifest.json')
    if report['contract'] != prov:
        raise ValueError('Report provenance differs')
    for name, sha in report['files'].items():
        if digest(a.experiment/name) != sha:
            raise ValueError('Changed report')
    cache = verify(a.experiment/'demo_cache', prov)
    if cache['status'] != 'complete' or len(cache['completed']) != 4:
        raise ValueError('Expected two paired held-out frames and their flips')
    initials = []; arms = {}; updates = 0
    for arm in exp.ARMS:
        cp = verify(a.experiment/arm, exp.train_prov(a, prov, arm))
        if cp['step'] != 80 or cp['status'] != 'complete':
            raise ValueError('Incomplete arm')
        final = torch.load(a.experiment/arm/cp['state_file'], weights_only=True)
        if [h['input_index'] for h in final['history']] != exp.prior.input_order('expanded18'):
            raise ValueError('Unequal input order')
        if sum(h['group'] == 'new' for h in final['history']) != 20:
            raise ValueError('Changed weak-data exposure budget')
        initials.append(cp['initial_fingerprints'])
        model, _ = exp.prior.component(a); opt = exp.prior.base.optimizer(model, 'module_clean')
        if opt.state:
            raise ValueError('Optimizer is not fresh at initialization')
        before = torch.load(a.experiment/arm/'state_020.pt', weights_only=True)
        expected = torch.load(a.experiment/arm/'state_040.pt', weights_only=True)
        model.restore(before['learned']); opt.load_state_dict(before['optimizer'])
        frozen = exp.prior.base.prior.frozen_fingerprint(model)
        history = list(before['history'])
        for step in range(20, 40):
            index = exp.prior.input_order('expanded18')[step]
            entry = exp.prior.row(a, doc['jobs'][index])
            parts = exp.update(model, opt, entry, arm); updates += 1
            history.append(dict(step=step+1, input_index=index, image_id=entry['image_id'],
                                group=doc['jobs'][index]['group'], **parts))
        if not exact(model.learned_state(), expected['learned']) or not exact(opt.state_dict(), expected['optimizer']) or history != expected['history']:
            raise ValueError('Resume 20->40 differs')
        if exp.prior.base.prior.frozen_fingerprint(model) != frozen:
            raise ValueError('Frozen state/BN changed')
        if arm == 'mse':
            old = torch.load(a.output/'expanded18/state_080.pt', weights_only=True)
            if not exact(final['learned'], old['learned']) or not exact(final['optimizer'], old['optimizer']):
                raise ValueError('MSE control does not reproduce previous baseline')
        arms[arm] = dict(main_updates=80, exact_resume_20_to_40=True,
                         trainable_parameters=cp['trainable_parameters'], frozen_BN_unchanged=True)
        del model, opt, final, before, expected; torch.cuda.empty_cache()
    if not all(i == initials[0] for i in initials):
        raise ValueError('Unequal initial model')
    refs = [r for r in read(a.demo_upper/'upper.json')['rows'] if r['eligible']]
    ref = refs[0]; calls = 0; cache_delta = 0.; probes = {}
    api, official = exp.prior.base.prior.load_official(a)
    _, tensors = exp.demo_inputs(a, ref, api)
    for flip, tensor in enumerate(tensors):
        fresh = exp.prior.base.prior.capture(official, tensor); calls += 1
        cached = torch.load(a.experiment/'demo_cache'/f"demo_{ref['frame']:06d}_{flip}.pt", weights_only=True)
        if [exp.prior.base.array_sha(v) for v in tensor] != cached['input_sha256']:
            raise ValueError('Changed RGB/upper-only condition')
        for key in ('features', 'teacher'):
            cache_delta = max(cache_delta, float((fresh[key]-cached[key]).abs().max()))
        for x, y in zip(fresh['branches'], cached['branches']):
            cache_delta = max(cache_delta, float((x-y).abs().max()))
    if cache_delta > 1e-6:
        raise ValueError('Fresh full model cache mismatch')
    del official; torch.cuda.empty_cache()
    for arm in exp.ARMS:
        api, official = exp.prior.base.prior.load_official(a)
        state = torch.load(a.experiment/arm/'state_080.pt', weights_only=True)['learned']
        official.stage4[-1].load_state_dict(state['module'], strict=True)
        official.final_layer = exp.prior.base.OwnerHead(official.final_layer).cuda()
        official.final_layer.load_state_dict(state['head'], strict=True); official.eval()
        model, _ = exp.loaded(a, arm, prov); deltas = []
        with torch.no_grad():
            for flip, tensor in enumerate(tensors):
                full = official(torch.from_numpy(tensor).cuda()).cpu(); calls += 1
                cached = torch.load(a.experiment/'demo_cache'/f"demo_{ref['frame']:06d}_{flip}.pt", weights_only=True)
                deltas.append(float((full-model(cached, True).cpu()).abs().max()))
        if max(deltas) > 1e-6:
            raise ValueError('Actual RGB assembled learned model differs')
        probes[arm] = dict(full_model_forwards=2, max_map_delta=max(deltas))
        del official, model, state; torch.cuda.empty_cache()
    for name, sha in packet['protected'].items():
        if digest(a.root/name) != sha:
            raise ValueError('Protected model or human annotations changed')
    a.audit_output.mkdir(parents=True, exist_ok=True)
    exp.report(a)
    replay_manifest = read(a.experiment/'report_manifest.json')
    if replay_manifest != report:
        raise ValueError('Recomputed report is not exact')
    atomic_json(a.audit_output/'audit.json', dict(main_optimizer_updates=240,
        disposable_resume_updates=updates, additional_fresh_full_model_forwards=calls,
        fresh_cache_max_delta=cache_delta, arms=arms, fresh_assembled_models=probes,
        previous_expanded18_MSE_reproduced_exactly=True, common_initial_model_identical=True,
        report_recomputed_exactly=True, new_video_optimizer_frames=0,
        protected_originals_unchanged=True, independent_accuracy=None, risk_warning=None,
        summary_sha256=digest(a.experiment/'summary.json'), audit_code_sha256=digest(Path(__file__))))
    print(read(a.audit_output/'audit.json'), flush=True)


if __name__ == '__main__':
    p = exp.defaults()
    p.add_argument('--audit-output', type=Path, default=Path('output/heatmap_focus_audit_v1'))
    run(p.parse_args())
