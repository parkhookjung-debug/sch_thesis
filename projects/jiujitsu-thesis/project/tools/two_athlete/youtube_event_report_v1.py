"""Plot frozen weak-learning results without converting scores into accuracy."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from heel_setup_geometry_probe_v1 import read, sha, write

COLORS = {'global': '#007f9c', 'global_dense': '#cc4654',
          'shuffled_label_control': '#777777'}
NAMES = {'global': 'Global RGB', 'global_dense': 'Global + six tiles',
         'shuffled_label_control': 'Shuffled-label control'}


def ranges(rows):
    result = {}
    for clip in sorted({r['clip'] for r in rows}):
        values = [r['weak_grip_score'] for r in rows if r['clip'] == clip]
        result[clip] = dict(windows=len(values), minimum=min(values), maximum=max(values),
                            mean=sum(values) / len(values), independent_accuracy=None)
    return result


def report(phase, output):
    inputs, training, transfer = (phase / n for n in ('inputs_native', 'training', 'transfer'))
    labels = read(inputs / 'weak_labels_snapshot.json')
    summary = read(training / 'summary.json')
    if summary['independent_ground_truth'] or summary['trained_tap'] or summary['calibrated']:
        raise ValueError('Unexpected change to weak-only scope')
    receipt = read(training / 'receipt.json')
    data = {}
    for arm, digest in receipt['scores'].items():
        path = training / arm / 'scores.json'
        if sha(path) != digest:
            raise ValueError('Training score changed')
        data[arm] = read(path)
    transfer_receipt = read(transfer / 'receipt.json')
    competition = {}
    for arm, model in transfer_receipt['models'].items():
        path = transfer / (arm + '_scores.json')
        if sha(path) != model['records_sha256'] or model['checkpoint_sha256'] != receipt['final_models'][arm]:
            raise ValueError('Transfer score/model differs')
        competition[arm] = read(path)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), layout='constrained')
    for arm in data:
        losses = read(training / arm / 'progress.json')['losses']
        axes[0].plot(range(1, len(losses) + 1), losses, label=NAMES[arm], color=COLORS[arm])
    axes[0].set(title='Training fit only: AI weak-label loss, NOT accuracy',
                xlabel='Adam step per arm', ylabel='Weighted BCE (weight 0.35)')
    axes[0].legend(loc='upper right')
    for axis, clip in zip(axes[1:], labels['clips']):
        for interval in clip['intervals']:
            positive = interval['state'] == 'positive'
            axis.axvspan(interval['start_s'], interval['end_s'], alpha=.15,
                         color='#259461' if positive else '#828282',
                         label='AI weak positive' if positive else 'AI weak negative')
        for arm in ('global', 'global_dense'):
            rows = [r for r in data[arm] if r['clip'] == clip['key']]
            axis.plot([r['source_center_s'] for r in rows], [r['weak_grip_score'] for r in rows],
                      label=NAMES[arm], color=COLORS[arm])
        axis.set(title=clip['key'] + ' | ' + clip['role'] + ' | no expert GT',
                 xlabel='Original source time (s)', ylabel='Uncalibrated weak grip score', ylim=(-.03, 1.03))
        axis.legend(loc='upper left', ncol=2)
    fig.suptitle('YouTube pilot: one training source, no tap model, no clinical warning', fontsize=14)
    fig.savefig(output / 'youtube_weak_learning.png', dpi=130)
    plt.close(fig)
    clips = sorted({r['clip'] for r in competition['global']})
    fig, axes = plt.subplots(len(clips), 1, figsize=(12, 9), layout='constrained')
    for axis, clip in zip(axes, clips):
        for arm in competition:
            rows = [r for r in competition[arm] if r['clip'] == clip]
            axis.plot([r['source_center_s'] for r in rows], [r['weak_grip_score'] for r in rows],
                      color=COLORS[arm], label=NAMES[arm])
        axis.set(title=clip + ' | development transfer, NOT an independent test',
                 xlabel='Original source time (s)', ylabel='Uncalibrated weak grip score', ylim=(-.03, 1.03))
        axis.legend(loc='upper right')
    fig.suptitle('Competition transfer: event GT unavailable, scores are NOT accuracy', fontsize=14)
    fig.savefig(output / 'competition_transfer.png', dpi=130)
    plt.close(fig)
    result = dict(training_fit=summary['arms'], tutorial_score_ranges={a: ranges(r) for a, r in data.items()},
                  competition_score_ranges={a: ranges(r) for a, r in competition.items()},
                  independent_accuracy=None, calibrated=False, trained_tap=False,
                  production_alerts=0, source_training_groups=1,
                  training_summary_sha256=sha(training / 'summary.json'),
                  transfer_receipt_sha256=sha(transfer / 'receipt.json'),
                  figure_sha256={n: sha(output / n) for n in
                                 ('youtube_weak_learning.png', 'competition_transfer.png')},
                  code_sha256=sha(Path(__file__)))
    write(output / 'analysis.json', result)
    print('Weak training fit and competition transfer plotted; no accuracy/alert claims')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report(args.phase, args.output)
