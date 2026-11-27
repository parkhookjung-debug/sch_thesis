"""Rebuild paired features, replay optimizer state and check assembled RGB output."""
from pathlib import Path
import torch
import paired_decoder_experiment_v1 as exp
from paired_decoder_v1 import ARMS, SETTINGS, RuntimeHead
from rotation_occlusion_audit_v1 import exact
from buctd_domain import verify
from bjj_head_train import fingerprint
from recovery_probe import read, digest, atomic_json
from ai_owner_train import merged


def run(a):
    torch.set_num_threads(4)
    prov, doc, packet = exp.contract(a)
    cache = verify(a.pair_output/'cache', prov)
    prepared = read(a.pair_output/'prepared.json')
    jobs, _ = exp.plan(a, doc, packet)
    if cache['status'] != 'complete' or len(cache['completed']) != 52 or prepared['jobs'] != jobs:
        raise ValueError('Incomplete or changed paired input plan')
    if prepared['contract'] != prov or prepared['final_step_fixed'] != 80:
        raise ValueError('Changed protocol')
    manifest = read(a.pair_output/'report_manifest.json')
    if manifest['contract'] != prov:
        raise ValueError('Changed report provenance')
    for name, sha in manifest['files'].items():
        if digest(a.pair_output/name) != sha:
            raise ValueError('Changed reported artifact')
    model, api = exp.prior.loaded(a, 'fusion_robust', prov['prior'])
    model.requires_grad_(False)
    frozen = fingerprint(model.state_dict())
    if frozen != cache['frozen_fingerprint']:
        raise ValueError('Changed frozen model')
    for index, job in enumerate(jobs):
        row = torch.load(a.run/'inputs'/f"{job['key']}.pt", weights_only=True)
        fresh = exp.capture(model, row, api, job['role']=='development_only' and job['flip'])
        fresh.update(role=job['role'], group=job.get('group', 'development'))
        saved = torch.load(a.pair_output/'cache'/f"{job['key']}.pt", weights_only=True)
        if not exact(fresh, saved):
            raise ValueError(f"Fresh feature reconstruction differs: {job['key']}")
        print(f'RGB feature replay {index+1}/52', flush=True)
    if fingerprint(model.state_dict()) != frozen:
        raise ValueError('Capture changed backbone or BN')
    del model
    torch.cuda.empty_cache()
    order = exp.prior.focus.prior.input_order('expanded18')
    arms = {}; initial_states = []; updates = 0
    for arm in ARMS:
        cp = verify(a.pair_output/arm, exp.training_contract(a, prov, arm))
        final = torch.load(a.pair_output/arm/cp['state_file'], weights_only=True)
        if cp['status'] != 'complete' or cp['step'] != 80 or len(final['history']) != 80:
            raise ValueError('Incomplete decoder training')
        if [h['input_index'] for h in final['history']] != order:
            raise ValueError('Different optimizer input order')
        model = exp.decoder(a, arm)
        initial_states.append(fingerprint(model.state_dict()))
        if initial_states[-1] != cp['initial_fingerprint'] or cp['initial_fingerprint'] == cp['final_fingerprint']:
            raise ValueError('Wrong initialization or unchanged decoder')
        if fingerprint(final['learned']) != cp['final_fingerprint']:
            raise ValueError('Final decoder fingerprint differs')
        if not all(h['peer_block_gradient_norm'] > 0 for h in final['history']):
            raise ValueError('Added feature block received no learning gradient')
        opt = torch.optim.AdamW(model.parameters(), lr=SETTINGS['learning_rate'], weight_decay=0.)
        before = torch.load(a.pair_output/arm/'state_020.pt', weights_only=True)
        expected = torch.load(a.pair_output/arm/'state_040.pt', weights_only=True)
        model.load_state_dict(before['learned']); opt.load_state_dict(before['optimizer'])
        history = list(before['history'])
        for step in range(20, 40):
            row = torch.load(a.pair_output/'cache'/f'train_{order[step]:03d}_clean.pt', weights_only=True)
            history.append(dict(step=step+1, input_index=order[step], **exp.update(model, opt, row)))
            updates += 1
        if not exact(model.state_dict(), expected['learned']) or not exact(opt.state_dict(), expected['optimizer']) or history != expected['history']:
            raise ValueError('Optimizer continuation differs')
        arms[arm] = dict(parameters=cp['parameters'], main_updates=80,
            exact_resume_20_to_40=True, added_block_gradients_nonzero=True)
        del model, opt, final, before, expected
        torch.cuda.empty_cache()
    if initial_states[0] != initial_states[1]:
        raise ValueError('Unequal arm initialization')
    maps = torch.load(a.pair_output/'report_maps.pt', weights_only=True)
    model, _ = exp.prior.loaded(a, 'fusion_robust', prov['prior'])
    model.requires_grad_(False)
    original = model.final_layer
    for arm in ('initial', *ARMS):
        decoder = exp.decoder(a, 'independent' if arm=='initial' else arm).eval()
        if arm != 'initial':
            saved = torch.load(a.pair_output/arm/'state_080.pt', weights_only=True)
            decoder.load_state_dict(saved['learned'])
        for case in prepared['cases']:
            key = case['key']; raw = []
            for flip in (0, 1):
                row = torch.load(a.run/'inputs'/f'{key}_clean_{flip}.pt', weights_only=True)
                geometry = exp.image_geometry(row['centers'].numpy(), row['scales'].numpy(), api[2], bool(flip))
                model.final_layer = RuntimeHead(original.base, decoder, geometry).eval()
                with torch.inference_mode():
                    raw.append(model(row['tensor'].cuda()).cpu().clone())
            if not torch.equal(merged(*raw), maps[f'{arm}/{key}']):
                raise ValueError(f'Assembled RGB differs from cached decoder: {arm}/{key}')
        print(f'{arm}: eight assembled RGB pairs exact', flush=True)
    model.final_layer = original
    if fingerprint(model.state_dict()) != frozen:
        raise ValueError('Runtime replay changed frozen model')
    del model, original, decoder
    torch.cuda.empty_cache()
    exp.report(a)
    if read(a.pair_output/'report_manifest.json') != manifest:
        raise ValueError('Report recomputation differs')
    summary = read(a.pair_output/'summary.json')
    fit = summary['weak_training_fit_only']
    if fit['independent']['peer_replaced_by_own_RMS'] != 0 or fit['paired']['peer_replaced_by_own_RMS'] <= 0:
        raise ValueError('Appearance-independent control or paired sensitivity failed')
    for name, sha in packet['protected'].items():
        if digest(a.root/name) != sha:
            raise ValueError('Changed protected model or annotation')
    a.pair_audit.mkdir(parents=True, exist_ok=True)
    atomic_json(a.pair_audit/'audit.json', dict(
        execution_source=str(Path(__file__).resolve()), experiment=str(a.pair_output.resolve()),
        reconstructed_full_RGB_features=52, assembled_full_RGB_forwards=48,
        total_audit_full_RGB_forwards=100, cached_report_decoder_calls=228,
        disposable_resume_updates=updates, main_optimizer_updates=160,
        fresh_features_exact=True, assembled_RGB_maps_exact=True, report_exact=True,
        equal_initial_states=True, frozen_encoder_and_BN_unchanged=True, arms=arms,
        protected_originals_unchanged=True, new_expert_labels=0,
        independent_accuracy=None, risk_warning=None, automatic_deployment=False,
        summary_sha256=digest(a.pair_output/'summary.json'),
        audit_code_sha256=digest(Path(__file__))))
    print(read(a.pair_audit/'audit.json'), flush=True)


if __name__ == '__main__':
    parser = exp.defaults()
    parser.add_argument('--pair-audit', type=Path, default=Path('output/paired_decoder_audit_v1'))
    run(parser.parse_args())
