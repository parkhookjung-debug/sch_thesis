"""v107s (.venv): tables (markdown) + one figure from grid.json / stats.json (no re-scoring).
Output: data/derived/two_athlete/supp_v107s/{tables.md, fig_sensitivity.png}"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import eda_v98 as EDA

OUT = HERE.parent.parent.parent/'data/derived/two_athlete/supp_v107s'
MODELS = ['rtmo_rtmw', 'vitpose_b', 'pmpose_s', 'rtmo_l', 'bmp_v2', 'rtmo_dwpose', 'yolo11x_pose']
NM = dict(rtmo_rtmw='RTMW', vitpose_b='ViTPose-B', pmpose_s='PMPose-S', rtmo_l='RTMO-L', bmp_v2='BMPv2', rtmo_dwpose='DWPose-L', yolo11x_pose='YOLO11x')
LN = dict(iou='IoU', center='중심', kpin='관절포함')
TS = [0.0, 0.1, 0.2, 0.3, 0.5]; LS = ['iou', 'center', 'kpin']; PS = [0.05, 0.1]
f3 = lambda x: f'{x:.3f}'


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    g = json.loads((OUT/'grid.json').read_text(encoding='utf-8')); s = json.loads((OUT/'stats.json').read_text(encoding='utf-8'))
    L = []
    # F1: RTMW per setting
    L += ['표 F1. 설정별 RTMW 결과와 주요 결론(판정 관절 대비 비율; 무릎각은 오차 중앙값)', '',
          '| T | 연결 | P | 정확도 | 혼입 | 이탈 | L0 / L1 / L2 | 무릎각 자기/상대 | 상대 무릎각 | 가림 순서 모델 | C1–C4 |',
          '| ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |']
    for P in PS:
        for Ln in LS:
            for T in TS:
                v = g[f'T={T}|L={Ln}|P={P}']; r = v['models']['rtmo_rtmw']; o = r['occ']; k = v['knee_rtmw']; C = v['conclusions']
                bad = [NM[m] for m in MODELS if not (v['models'][m]['occ']['L0'] > v['models'][m]['occ']['L1'] > v['models'][m]['occ']['L2'])]
                dflt = '**(기본)**' if (T, Ln, P) == (0.3, 'iou', 0.05) else ''
                L.append(f"| {T} | {LN[Ln]} | {int(P*100)}%{dflt} | {f3(r['accuracy'])} | {f3(r['swap'])} | {f3(r['drift'])} | {o['L0']:.3f}/{o['L1']:.3f}/{o['L2']:.3f} | "
                         f"{k['own']:.1f}°/{k['opp']:.1f}° | {k['opp_rate']*100:.1f}% | {C['C2_models']}/7{'*' if bad else ''} | "
                         + ('모두 참' if all(C[c] for c in ('C1', 'C2', 'C3', 'C4')) else ' '.join('참' if C[c] else '거짓' for c in ('C1', 'C2', 'C3', 'C4'))) + ' |')
    # F2: all models accuracy (rank)
    L += ['', '표 F2. 설정별 7개 모델의 소유권+위치 정확도(괄호는 순위)', '',
          '| T | 연결 | P | ' + ' | '.join(NM[m] for m in MODELS) + ' |', '| ---: | --- | ---: |' + ' ---: |' * 7]
    for P in PS:
        for Ln in LS:
            for T in TS:
                v = g[f'T={T}|L={Ln}|P={P}']
                L.append(f"| {T} | {LN[Ln]} | {int(P*100)}% | " + ' | '.join(f"{v['models'][m]['accuracy']:.3f} ({v['ranks_ours'][m]})" for m in MODELS) + ' |')
    # paired
    L += ['', '표 P. 기본 설정에서 RTMW와 비교 모델의 정확도 차이(짝지은 그룹 bootstrap 2,000회, Holm 보정)', '',
          '| 비교 모델 | 정확도 | 차이(RTMW − 모델) | 95% 구간 | 보정 p |', '| --- | ---: | ---: | --- | ---: |']
    for m in MODELS[1:]:
        c = s['paired'][m]; p = '< 0.001' if c['p_holm'] < 0.001 else f"{c['p_holm']:.3f}"
        L.append(f"| {NM[m]} | {s['accuracy_full'][m]:.3f} | +{c['diff']:.3f} | {c['lo']:.3f}–{c['hi']:.3f} | {p} |")
    (OUT/'tables.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    # figure
    EDA.setup_font()
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    col = dict(iou='#4C78A8', center='#F58518', kpin='#54A24B')
    for Ln in LS:
        for P, ls in ((0.05, '-'), (0.1, '--')):
            axs[0].plot(TS, [g[f'T={T}|L={Ln}|P={P}']['models']['rtmo_rtmw']['accuracy'] for T in TS], ls, marker='o', color=col[Ln], label=f'{LN[Ln]}, {int(P*100)}%')
        axs[1].plot(TS, [g[f'T={T}|L={Ln}|P=0.05']['models']['rtmo_rtmw']['swap'] for T in TS], '-', marker='o', color=col[Ln], label=f'상대 혼입 ({LN[Ln]})')
        axs[1].plot(TS, [g[f'T={T}|L={Ln}|P=0.05']['models']['rtmo_rtmw']['drift'] for T in TS], ':', marker='s', color=col[Ln], label=f'위치 이탈 ({LN[Ln]})')
    axs[0].set_title('RTMW 정확도', fontsize=10); axs[1].set_title('RTMW 상대 혼입 대 위치 이탈 (5% 기준)', fontsize=10)
    for a in axs: a.set_xlabel('관절 신뢰도 문턱 T'); a.set_xticks(TS); a.axvline(0.3, color='gray', lw=0.8, ls='--')
    axs[0].set_ylabel('판정 관절 대비 비율'); axs[0].legend(fontsize=7.5, ncol=2); axs[1].legend(fontsize=7.5, ncol=2); axs[1].set_ylim(0, 0.3)
    fig.suptitle('그림 S1. 설정 30개에서 RTMW 결과(회색 점선 = 기본 문턱 0.3)', fontsize=10)
    fig.tight_layout(); fig.savefig(OUT/'fig_sensitivity.png', dpi=200, facecolor='white', bbox_inches='tight'); plt.close(fig)
    print('ok')


if __name__ == '__main__':
    main()
