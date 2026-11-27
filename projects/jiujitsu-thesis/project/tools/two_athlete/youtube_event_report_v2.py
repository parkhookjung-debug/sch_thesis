"""Auditable plots for a weak-label source-diversity experiment, not event accuracy."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from heel_setup_geometry_probe_v1 import read, sha, write
from youtube_event_diversity_v2 import ARMS

COLORS = dict(sequence='#007f9c', window_reset='#cc4654', window_cross_source='#27824e', prior='#777777')
NAMES = dict(sequence='Sequence GRU', window_reset='Window-reset GRU',
             window_cross_source='Reset + cross-source contrast', prior='Prior single-source GRU')


def ranges(rows):
    return {clip: dict(windows=sum(r['clip'] == clip for r in rows),
                       minimum=min(r['weak_grip_score'] for r in rows if r['clip'] == clip),
                       maximum=max(r['weak_grip_score'] for r in rows if r['clip'] == clip),
                       mean=float(np.mean([r['weak_grip_score'] for r in rows if r['clip'] == clip])),
                       independent_accuracy=None) for clip in sorted({r['clip'] for r in rows})}


def report(phase, output):
    training = phase / 'training'
    summary = read(training / 'summary.json')
    for name, digest in read(training / 'receipt.json')['files'].items():
        if sha(training / name) != digest:
            raise ValueError('Training report input changed')
    labels = read(phase / 'inputs/weak_labels_snapshot.json')
    transfer_receipt = read(phase / 'transfer/receipt.json')
    competition = {}
    tutorial = {}
    for arm in ARMS:
        path = phase / 'transfer' / (arm + '_scores.json')
        if sha(path) != transfer_receipt['models'][arm]['scores_sha256']:
            raise ValueError('Transfer report input changed')
        competition[arm] = read(path)
        tutorial[arm] = read(training / 'all_sources' / arm / 'scores.json')
    competition['prior'] = read(phase / 'transfer/prior_single_source_scores.json')
    tutorial['prior'] = read(training / 'prior_single_source_scores.json')
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout='constrained')
    held = [m for m in summary['models'] if m['held_group'] and not m['alias_of']]
    groups = sorted({m['held_group'] for m in held})
    for axis, group in zip(axes, groups):
        rows = [m for m in held if m['held_group'] == group]
        values = [r['diagnostics']['held_source']['weak_label_BCE'] for r in rows]
        axis.bar([NAMES[r['arm']] for r in rows], values, color=[COLORS[r['arm']] for r in rows], width=.55)
        for i, value in enumerate(values):
            axis.text(i, value + .03, f'{value:.3f}', ha='center')
        axis.set(title='Held session: ' + ('BattleBeetle' if 'battle' in group else 'Strong For Life'),
                 ylabel='Unweighted BCE vs AI weak estimates', ylim=(0, 1.45))
    fig.suptitle('Held-session weak-label agreement ONLY; lower BCE does NOT establish detection accuracy', fontsize=12)
    fig.savefig(output / 'held_source_diagnostic.png', dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), layout='constrained')
    for axis, key in zip(axes, ('battle_first', 'battle_repeat')):
        clip = next(c for c in labels['clips'] if c['key'] == key)
        for interval in clip['intervals']:
            positive = interval['state'] == 'positive'
            axis.axvspan(interval['start_s'], interval['end_s'], alpha=.12,
                         color='#27824e' if positive else '#777777',
                         label='AI weak positive' if positive else 'AI weak negative')
        for arm, data in tutorial.items():
            rows = [r for r in data if r['clip'] == key]
            axis.plot([r['source_center_s'] for r in rows], [r['weak_grip_score'] for r in rows],
                      color=COLORS[arm], label=NAMES[arm], linestyle='--' if arm == 'prior' else '-')
        axis.set(title=key + ' | current models trained here, NOT a held-out test',
                 xlabel='Original source time (s)', ylabel='Uncalibrated weak grip score', ylim=(-.03, 1.03))
        axis.legend(loc='upper left', ncol=2, fontsize=8)
    fig.suptitle('New tutorial training fit: prior vs multi-source models; exact lock semantics uncertain', fontsize=12)
    fig.savefig(output / 'new_source_training_fit.png', dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), layout='constrained')
    for axis, clip in zip(axes, sorted({r['clip'] for r in competition['sequence']})):
        for arm, data in competition.items():
            rows = [r for r in data if r['clip'] == clip]
            axis.plot([r['source_center_s'] for r in rows], [r['weak_grip_score'] for r in rows],
                      color=COLORS[arm], label=NAMES[arm], linestyle='--' if arm == 'prior' else '-')
        axis.set(title=clip + ' | prior development footage, no event ground truth',
                 xlabel='Original source time (s)', ylabel='Uncalibrated weak grip score', ylim=(-.03, 1.03))
        axis.legend(loc='upper right', fontsize=8, ncol=2)
    fig.suptitle('Competition transfer: higher scores may be false positives; no accuracy/clinical claims', fontsize=12)
    fig.savefig(output / 'competition_transfer.png', dpi=130)
    plt.close(fig)
    write(output / 'analysis.json', dict(held_source_weak_diagnostics=held,
          tutorial_ranges={arm: ranges(rows) for arm, rows in tutorial.items()},
          competition_ranges={arm: ranges(rows) for arm, rows in competition.items()},
          fitted_models=7, original_optimizer_steps=420, independent_accuracy=None,
          calibrated=False, trained_tap=False, notifications=[],
          training_receipt_sha256=sha(training / 'receipt.json'),
          transfer_receipt_sha256=sha(phase / 'transfer/receipt.json'), code_sha256=sha(Path(__file__)),
          figure_sha256={name: sha(output / name) for name in
                        ('held_source_diagnostic.png', 'new_source_training_fit.png', 'competition_transfer.png')}))
    print('Weak held-session diagnostics and training/competition plots complete; no best-model claim')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report(args.phase, args.output)
