"""Restart from step30 into a new directory; compare with frozen step60 results."""
import argparse
from pathlib import Path
import shutil
from heel_setup_geometry_probe_v1 import read, sha, write
from recovery_probe import atomic_json
from youtube_event_train_v1 import run, ARMS


def verify(inputs, features, training, output):
    if not output.exists():
        output.mkdir(parents=True)
        shutil.copyfile(training / 'plan.json', output / 'plan.json')
        for arm in ARMS:
            folder = output / arm
            folder.mkdir()
            name = 'weak_step_030.pt'
            shutil.copyfile(training / arm / name, folder / name)
            progress = read(training / arm / 'progress.json')
            progress.update(step=30, checkpoint=name, checkpoint_sha256=sha(folder / name), losses=progress['losses'][:30])
            atomic_json(folder / 'progress.json', progress)
    run(inputs, features, output)
    for arm in ARMS:
        original = read(training / arm / 'summary.json')
        replayed = read(output / arm / 'summary.json')
        if replayed['parameter_fingerprint'] != original['parameter_fingerprint'] or replayed['final_weak_training_loss'] != original['final_weak_training_loss']:
            raise ValueError('Real-video weak resume differs: ' + arm)
        if read(output / arm / 'scores.json') != read(training / arm / 'scores.json'):
            raise ValueError('Weak resume scores differ')
    write(output / 'resume_verification.json', dict(restart_step=30, final_step=60,
          remaining_updates_if_new_output=90, parameters_and_scores_exact=True,
          independent_accuracy=None, production_model_promoted=False))
    print('Real-video weak training step30 restart matches step60 parameters and scores')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify(args.inputs, args.features, args.training, args.output)
