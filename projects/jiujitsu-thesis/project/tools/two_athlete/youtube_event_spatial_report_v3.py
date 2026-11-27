"""Spatial weak diagnostics and native-frame priority previews; never semantic boxes."""
import argparse
from pathlib import Path
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from heel_setup_geometry_probe_v1 import read, sha, write
from youtube_event_spatial_v3 import ARMS, FINE_TILES
from youtube_event_spatial_data_v3 import ROOT

COLORS = dict(global_baseline='#777777', coarse_uniform='#222222', coarse_attention='#007f9c',
              fine_uniform='#be6b1e', fine_attention='#27824e')
NAMES = dict(global_baseline='Global baseline', coarse_uniform='6 regions: uniform',
             coarse_attention='6 regions: attention', fine_uniform='20 regions: uniform',
             fine_attention='20 regions: attention')


def ranges(rows):
    return {clip: dict(minimum=min(r['weak_grip_score'] for r in rows if r['clip'] == clip),
                       maximum=max(r['weak_grip_score'] for r in rows if r['clip'] == clip),
                       mean=float(np.mean([r['weak_grip_score'] for r in rows if r['clip'] == clip])))
            for clip in sorted({r['clip'] for r in rows})}


def preview(phase, output):
    tutorial_windows = read(phase / 'inputs/windows.json')
    tutorial_scores = read(phase / 'training/all_sources/fine_attention/scores.json')
    competition_windows = read(ROOT / 'heel_hook_rgb_tiles_v1/inputs_ready/windows.json')
    competition_scores = read(phase / 'transfer/fine_attention_scores.json')
    requests = [('sweep_first', 13.3, 'tutorial'), ('battle_first', 82., 'tutorial'),
                ('polaris_pair', 226.8, 'competition')]
    canvas = Image.new('RGB', (1300, 1420), '#ffffff')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 19)
    title = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', 23)
    draw.text((12, 10), 'Native RGB and learned region weights: NOT verified hand/heel localization', font=title, fill='#222222')
    references = []
    for ordinal, (clip, time, dataset) in enumerate(requests):
        rows = tutorial_scores if dataset == 'tutorial' else competition_scores
        window_rows = tutorial_windows if dataset == 'tutorial' else competition_windows
        row = min((r for r in rows if r['clip'] == clip), key=lambda r: abs(r['source_center_s'] - time))
        window = next(w for w in window_rows if w['key'] == row['key'])
        base = (ROOT / 'youtube_event_diversity_v2/inputs' if dataset == 'tutorial' else
                ROOT / 'heel_hook_rgb_tiles_v1/inputs_ready')
        index = read(base / clip / 'rgb_index.json')[str(window['native_indices'][8])]
        file_key, hash_key = ('file', 'sha256') if dataset == 'tutorial' else ('rgb_file', 'rgb_sha256')
        path = base / clip / index[file_key]
        if sha(path) != index[hash_key]:
            raise ValueError('Preview native frame changed')
        with Image.open(path) as raw:
            pixels = raw.convert('RGB').copy()
        overlay = pixels.copy()
        grid = ImageDraw.Draw(overlay)
        small = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 13)
        for i, (x1, y1, x2, y2) in enumerate(FINE_TILES):
            grid.rectangle((x1, y1, x2-1, y2-1), outline='#aaaaaa', width=1)
            grid.text((x1 + 4, y1 + 4), f'{i}: {row["region_weights"][i]:.3f}', fill='#ffffff',
                      font=small, stroke_width=1, stroke_fill='#222222')
        y = 78 + ordinal * 442
        actual_time = index['source_local_s'] if dataset == 'tutorial' else index['source_pts_s']
        draw.text((12, y-27), f'{clip} | native {actual_time:.3f}s | {dataset} development', font=font, fill='#333333')
        canvas.paste(pixels, (8, y))
        canvas.paste(overlay, (652, y))
        detail = row['region_priority']
        draw.text((12, y+367), f'Weak uncalibrated grip score {row["weak_grip_score"]:.3f}; no event/part ground truth', font=font, fill='#333333')
        draw.text((12, y+391), f'Distinct region priority: {detail["priority_distinct"]}; max weight {detail["top_weight"]:.3f}, uniform=0.050',
                  font=font, fill='#333333')
        references.append(dict(key=row['key'], native_frame_sha256=sha(path), source_time_s=actual_time,
                               region_priority=detail, independent_ground_truth=False,
                               selection='developer fixed sample times, nonblind diagnostic, not evaluation'))
    canvas.save(output / 'native_region_priority.png')
    return references


def report(phase):
    output = phase / 'reports'
    output.mkdir(parents=True, exist_ok=True)
    training = read(phase / 'training/summary.json')
    for name, digest in read(phase / 'training/receipt.json')['files'].items():
        if sha(phase / 'training' / name) != digest:
            raise ValueError('Frozen spatial result changed')
    control = read(phase / 'coarse_uniform_control/summary.json')
    rows = [dict(m, label=m['arm']) for m in training['models'] if m['held_group']]
    rows.extend(dict(m, label='coarse_uniform') for m in control['models'] if m['held_group'])
    rows.extend(dict(m, label='global_baseline') for m in training['reused_global_baselines'] if m['held_group'])
    order = ['global_baseline', 'coarse_uniform', 'coarse_attention', 'fine_uniform', 'fine_attention']
    groups = sorted({r['held_group'] for r in rows})
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout='constrained')
    for axis, group in zip(axes, groups):
        data = [next(r for r in rows if r['held_group'] == group and r['label'] == label) for label in order]
        values = [r['held_diagnostic']['weak_label_BCE'] for r in data]
        axis.bar(range(5), values, color=[COLORS[label] for label in order])
        for i, value in enumerate(values):
            axis.text(i, value+.025, f'{value:.3f}', ha='center')
        axis.set_xticks(range(5), ['Global', '6 uniform', '6 attention', '20 uniform', '20 attention'], rotation=20)
        axis.set(title='Held session: ' + ('BattleBeetle' if 'battle' in group else 'Strong For Life'),
                 ylabel='BCE vs AI weak labels (lower is closer)', ylim=(0, 1.))
    fig.suptitle('Source-held development diagnostics, NOT independent accuracy; uniform22,884 / attention31,101 params', fontsize=12)
    fig.savefig(output / 'spatial_weak_diagnostic.png', dpi=130)
    plt.close(fig)
    competition = {}
    receipt = read(phase / 'transfer/receipt.json')
    for arm, model in receipt['models'].items():
        path = phase / 'transfer' / (arm + '_scores.json')
        if sha(path) != model['scores_sha256']:
            raise ValueError('Transfer scores changed')
        competition[arm] = read(path)
    competition['global_baseline'] = read(phase / 'transfer/global_baseline_scores.json')
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), layout='constrained')
    for axis, clip in zip(axes, sorted({r['clip'] for r in competition['fine_attention']})):
        for arm in order:
            data = [r for r in competition[arm] if r['clip'] == clip]
            axis.plot([r['source_center_s'] for r in data], [r['weak_grip_score'] for r in data], color=COLORS[arm],
                      label=NAMES[arm], linestyle='--' if arm == 'global_baseline' else '-')
        axis.set(title=clip + ' | prior development footage, event GT unavailable',
                 ylabel='Uncalibrated weak grip score', xlabel='Original source time (s)', ylim=(-.03, 1.03))
        axis.legend(ncol=3, loc='upper right', fontsize=8)
    fig.suptitle('Spatial comparison: score changes are NOT detection improvement or injury warnings', fontsize=12)
    fig.savefig(output / 'competition_spatial_scores.png', dpi=130)
    plt.close(fig)
    attention = {r['arm']: dict(mean_entropy=r['mean_attention_entropy'],
                    maximum_entropy=math.log(6 if r['arm'] == 'coarse_attention' else 20),
                    distinct_priority_windows=r['distinct_priority_windows'],
                    semantic_part_localization_accuracy=None) for r in training['models'] if not r['held_group']}
    references = preview(phase, output)
    feature_receipts = {dataset: read(phase / 'features' / dataset / 'receipt.json') for dataset in ('tutorial', 'competition')}
    write(output / 'analysis.json', dict(held_source_weak_diagnostics=rows,
          all_source_attention=attention, competition_ranges={arm: ranges(data) for arm, data in competition.items()},
          preview_references=references, feature_examples=sum(r['original_model_examples'] for r in feature_receipts.values()),
          new_original_optimizer_steps=720, new_fitted_models=12,
          independent_accuracy=None, attention_localization_accuracy=None, production_notifications=0,
          training_receipt_sha256=sha(phase / 'training/receipt.json'),
          control_summary_sha256=sha(phase / 'coarse_uniform_control/summary.json'),
          code_sha256=sha(Path(__file__)), figure_sha256={n: sha(output / n) for n in
          ('spatial_weak_diagnostic.png', 'competition_spatial_scores.png', 'native_region_priority.png')}))
    print('Spatial diagnostic plots/native priority previews complete; no semantic localization/accuracy claims')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', type=Path, required=True)
    report(parser.parse_args().phase)
