"""Procedural-only optimization/resume verification; never a BJJ model."""
import argparse
import hashlib
from pathlib import Path
import os
import torch
from heel_hook_event_model_v1 import EventHead, masked_loss
from heel_setup_geometry_probe_v1 import read, sha, write


def fingerprint(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode('ascii'))
        digest.update(str((array.shape, array.dtype)).encode('ascii'))
        digest.update(array.tobytes())
    return digest.hexdigest()


def run(output):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=True)
    provenance = dict(mode='synthetic_fixture_only', torch=torch.__version__, steps=24,
                      code_hashes={n: sha(Path(__file__).with_name(n)) for n in
                                   ('heel_hook_event_model_v1.py', 'heel_hook_event_model_smoke_v1.py')},
                      bjj_domain_training_steps=0, deployment_allowed=False)
    write(output / 'plan.json', provenance)
    if (output / 'summary.json').exists():
        receipt = read(output / 'receipt.json')
        if sha(output / 'summary.json') != receipt['summary_sha256'] or sha(output / 'synthetic_step_12.pt') != receipt['checkpoint_sha256']:
            raise ValueError('Completed smoke evidence changed')
        print('Synthetic verification already complete; new optimization steps0')
        return
    generator = torch.Generator().manual_seed(20261005)
    x = torch.randn(3, 16, 512, generator=generator)
    y = (x[:, :, :4] > 0).float()
    mask = torch.rand(y.shape, generator=generator) > .2

    def initialize():
        torch.manual_seed(721)
        model = EventHead(512)
        return model, torch.optim.Adam(model.parameters(), lr=.01)

    def steps(model, optimizer, count):
        for _ in range(count):
            optimizer.zero_grad(set_to_none=True)
            loss = masked_loss(model(x), y, mask)
            loss.backward()
            optimizer.step()

    full, optimizer = initialize()
    initial = float(masked_loss(full(x), y, mask).detach())
    steps(full, optimizer, 24)
    final = float(masked_loss(full(x), y, mask).detach())
    interrupted, interrupted_optimizer = initialize()
    steps(interrupted, interrupted_optimizer, 12)
    path = output / 'synthetic_step_12.pt'
    payload = dict(model=interrupted.state_dict(), optimizer=interrupted_optimizer.state_dict(),
                   step=12, purpose='synthetic_only_not_deployable', plan_sha256=sha(output / 'plan.json'))
    if not path.exists():
        partial = path.with_suffix('.partial')
        with partial.open('wb') as file:
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(partial, path)
    loaded = torch.load(path, map_location='cpu', weights_only=True)
    if loaded['purpose'] != 'synthetic_only_not_deployable' or loaded['step'] != 12 or loaded['plan_sha256'] != sha(output / 'plan.json'):
        raise ValueError('Wrong smoke checkpoint')
    resumed, resumed_optimizer = initialize()
    resumed.load_state_dict(loaded['model'], strict=True)
    resumed_optimizer.load_state_dict(loaded['optimizer'])
    if fingerprint(resumed) != fingerprint(interrupted):
        raise ValueError('Interrupted checkpoint differs')
    steps(resumed, resumed_optimizer, 12)
    if fingerprint(resumed) != fingerprint(full) or not final < initial:
        raise ValueError('Optimization/resume verification failed')
    write(output / 'summary.json', dict(status='procedural_optimization_and_exact_resume_passed',
          initial_synthetic_loss=initial, final_synthetic_loss=final,
          actual_synthetic_optimizer_steps=48, uninterrupted_steps=24, interruption_at=12,
          resumed_parameter_fingerprint=fingerprint(resumed), uninterrupted_parameter_fingerprint=fingerprint(full),
          real_BJJ_training_steps=0, semantic_accuracy=None, deployment_allowed=False,
          scope='Software mechanics only; synthetic targets are not grappling events'))
    write(output / 'receipt.json', dict(summary_sha256=sha(output / 'summary.json'),
          checkpoint_sha256=sha(path), plan_sha256=sha(output / 'plan.json')))
    print('Procedural48 optimizer steps; exact resume; real BJJ training0')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
