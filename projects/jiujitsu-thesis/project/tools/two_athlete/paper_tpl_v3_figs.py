"""Column-width (81 mm) versions of the two wide figures for the template paper v3 (.venv): failure stages stacked vertically, forest plot with the
two panels stacked. Same numbers as paper_tpl_v2_figs.py / paper_figs_v95.py. Output: data/derived/two_athlete/paper_tpl_v2/{fig_stages_v.png, fig9_forest_v.png}"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_tpl_v2_figs as V2

OUT = V2.OUT; B = V2.F.B


def stages():
    fig, ax = plt.subplots(figsize=(5.2, 6.4)); ax.set_xlim(0, 5.2); ax.set_ylim(0, 6.4); ax.axis('off')
    boxes = [(4.35, '1  Person detection', 'Two athletes merged into one person or one athlete missed', 'GT body boxes: missing 51 → 0, accuracy 0.622 → 0.695', '#4C78A8'),
             (2.25, '2  Athlete linking', 'A predicted person linked to the wrong athlete', 'GT one-to-one re-selection: opponent swaps 369 → 100', '#E45756'),
             (0.15, '3  Legs mixed in one person', "The opponent's leg is mixed into the right person's prediction", 'Swaps left after re-selection: 100', '#F58518')]
    for y, t, d, n, c in boxes:
        ax.add_patch(FancyBboxPatch((0.1, y), 5.0, 1.85, boxstyle='round,pad=0.03,rounding_size=0.1', fc='white', ec=c, lw=2.5))
        ax.add_patch(FancyBboxPatch((0.1, y + 1.35), 5.0, 0.5, boxstyle='round,pad=0.03,rounding_size=0.1', fc=c, ec=c, lw=2.5))
        ax.text(2.6, y + 1.6, t, ha='center', va='center', color='white', fontsize=12, fontweight='bold')
        ax.text(2.6, y + 0.95, d, ha='center', va='center', fontsize=10, wrap=True)
        ax.text(2.6, y + 0.4, n, ha='center', va='center', fontsize=9.5, color='#333')
    for y in (4.35, 2.25): ax.annotate('', xy=(2.6, y - 0.2), xytext=(2.6, y + 0.02), arrowprops=dict(arrowstyle='-|>', lw=2, color='#555'))
    fig.savefig(OUT/'fig_stages_v.png', dpi=200, bbox_inches='tight', facecolor='white'); plt.close(fig)


def forest():
    w = json.loads((B/'results/why_hard.json').read_text(encoding='utf-8'))
    fig, axs = plt.subplots(2, 1, figsize=(5.2, 7.2), sharex=True)
    for ax, (kk, lab, ttl) in zip(axs, (('y|M3 + 가림·실전·크기·겹침·관절 종류', 'Odds ratio (log scale)', 'Correct'), ('swap|M3 + 가림·실전·크기·겹침·관절 종류', 'Odds ratio (log scale)', 'Opponent swap'))):
        m = w[kk]['terms']; names = list(m); ys = np.arange(len(names))[::-1]
        for yv, nm in zip(ys, names):
            lo, hi = m[nm]['OR_ci_boot']; ax.plot([lo, hi], [yv, yv], color='#4C78A8', lw=2)
            ax.plot(m[nm]['OR'], yv, 'o', color='#E45756' if (hi < 1 or lo > 1) else '#4C78A8')
        ax.axvline(1, color='gray', ls='--', lw=1); ax.set_xscale('log'); t = [0.1, 0.2, 0.5, 1, 2, 5, 10]; ax.set_xticks(t, [str(x) for x in t]); ax.minorticks_off(); ax.set_xlim(0.08, 12)
        ax.set_yticks(ys, [V2.tr(x) for x in names], fontsize=8.5); ax.set_title(ttl, fontsize=10)
    axs[1].set_xlabel('Odds ratio (log scale)')
    fig.tight_layout(); fig.savefig(OUT/'fig9_forest_v.png', dpi=200, bbox_inches='tight', facecolor='white'); plt.close(fig)


if __name__ == '__main__':
    plt.rcParams['font.family'] = 'Malgun Gothic'; stages(); forest(); print('ok')
