"""v98 EDA (.venv): exploratory description of the main evaluation sample (v88 merged human labels: 174 frames, 28 groups =
YouTube CC 25 [leg entanglement 17, comparison 8] + ViCoS live sparring 3). Labels only (no model outputs), except nothing.
Outputs: data/derived/two_athlete/eda_v98/{eda.json, fig_*.png} -> summarised in docs/eda_v98.md.
Figures use Malgun Gothic (Korean) and a fixed, colour-blind-safe palette."""
import collections
import json
import math
from pathlib import Path
import statistics
import sys
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v77 as ev
import eval_v78 as e8
import box_fix_v88 as BF

ROOT = HERE.parent.parent
D = ROOT/'data/derived/two_athlete'
OUT = D/'eda_v98'
PK = D/'eval_keyframes_v79/packets'
POINTS = ROOT/'data/annotations/eval_v79'
# overridable by a wrapper (e.g. eda_v99 for the 38-group merge); defaults = v98 (174 frames)
PK_EXTRA = []                       # further packet roots searched after PK
TIME_STORES = [POINTS]
META_PATH = D/'segment_selection_v76/group_meta_v82.json'
ANN_ROOT = None                     # None -> BF.MERGED
CONDS = ['leg_entanglement', 'comparison', 'vicos_live_sparring']


def pk(g):
    for r in [PK] + PK_EXTRA:
        if (r/g/'manifest.json').exists(): return r/g
    raise FileNotFoundError(g)
JOINTS = ['left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle']
JT = {'hip': '엉덩이', 'knee': '무릎', 'ankle': '발목'}
OCC = ['L0', 'L1', 'L2', 'L3']
OCC_KO = {'L0': 'L0 보임', 'L1': 'L1 자기 가림', 'L2': 'L2 상대 가림', 'L3': 'L3 판단 불가'}
OCC_COL = {'L0': '#4C78A8', 'L1': '#F2A541', 'L2': '#E45756', 'L3': '#BAB0AC'}
COND = {'leg_entanglement': '다리 얽힘', 'comparison': '비교군', 'vicos_live_sparring': 'ViCoS 실전 스파링', 'holdout_live': '홀드아웃 실전'}
COND_COL = {'leg_entanglement': '#4C78A8', 'comparison': '#59A14F', 'vicos_live_sparring': '#B07AA1', 'holdout_live': '#F28E2B'}
ACT = {'demo': '시연·드릴', 'live': '실전'}
ATT = {'gi': '도복(기)', 'no_gi': '노기', 'mixed': '혼합', 'see_frames': '복장 미기록'}


def setup_font():
    f = Path('C:/Windows/Fonts/malgun.ttf')
    if f.exists():
        font_manager.fontManager.addfont(str(f)); plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(f)).get_name()
    plt.rcParams.update({'axes.unicode_minus': False, 'figure.dpi': 150, 'savefig.dpi': 200, 'axes.spines.top': False, 'axes.spines.right': False,
                         'font.size': 10, 'axes.titlesize': 11})


def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT/name, bbox_inches='tight', facecolor='white'); plt.close(fig)


def annotation_times():
    """Per-frame completion time from the append-only revision history of annotator 1 (data/annotations/eval_v79):
    the first save at which each frame became 'complete'; intervals between consecutive completions (same sitting,
    gap <= 10 min) approximate the time per frame."""
    stamps = []
    for gd in sorted(x for st in TIME_STORES for x in st.glob('*/reviewer_1/revisions')):
        seen = set(); revs = []
        for p in gd.glob('*.json'):
            d = json.loads(p.read_text(encoding='utf-8'))
            if d.get('saved_at') in (None, 'PSEUDO_GT'): continue
            revs.append((d['saved_at'], d['review']))
        for t, r in sorted(revs, key=lambda x: x[0]):
            for f in r['frames']:
                k = (gd.parent.parent.name, f['source_frame_index'])
                if f['review_status'] == 'complete' and k not in seen:
                    seen.add(k); stamps.append(datetime.fromisoformat(t))
    stamps.sort()
    gaps = [(b - a).total_seconds() for a, b in zip(stamps, stamps[1:])]
    work = [g for g in gaps if 0 < g <= 600]
    return dict(frames_with_time=len(stamps), intervals=len(work), median_s=statistics.median(work) if work else None,
                mean_s=statistics.mean(work) if work else None, q1=float(np.quantile(work, .25)) if work else None, q3=float(np.quantile(work, .75)) if work else None,
                total_active_h=sum(work) / 3600 if work else None, first=stamps[0].isoformat() if stamps else None, last=stamps[-1].isoformat() if stamps else None,
                sittings=1 + sum(g > 600 for g in gaps)), work


def main():
    sys.stdout.reconfigure(encoding='utf-8'); setup_font(); OUT.mkdir(parents=True, exist_ok=True)
    meta = {g: v for g, v in json.loads(Path(META_PATH).read_text(encoding='utf-8'))['groups'].items() if v['decision'] == 'include'}
    ann = {g: r for g, r in e8.load_slot(ANN_ROOT or BF.MERGED, 1).items() if any(f['review_status'] == 'complete' for f in r['frames'])}
    res = {}
    # ---------- frames & joints ----------
    frames, joints, athletes = [], [], []
    res_by_group = {}
    for g, r in sorted(ann.items()):
        man = json.loads((pk(g)/'manifest.json').read_text(encoding='utf-8'))
        size = {im['source_frame_index']: (im['width'], im['height']) for im in man['images']}
        m = meta[g]
        for f in r['frames']:
            if f['review_status'] != 'complete': continue
            W, H = size[f['source_frame_index']]; idiag = math.hypot(W, H)
            A = {a['athlete_id']: a for a in f['athletes']}
            boxes = {k: (a['body_box'] if a['identity_visibility'] == 'identifiable' and a['body_box'] else None) for k, a in A.items()}
            iou = ev.iou(boxes['A'], boxes['B']) if boxes['A'] and boxes['B'] else None
            occ = collections.Counter()
            for aid, a in A.items():
                if boxes[aid]:
                    athletes.append(dict(group=g, condition=m['condition'], box_rel=ev.diag(boxes[aid]) / idiag, box_px=ev.diag(boxes[aid]),
                                         box_h_rel=(boxes[aid][3] - boxes[aid][1]) / H))
                for n in JOINTS:
                    p = a['keypoints'][n]; occ[p['occlusion']] += 1
                    joints.append(dict(group=g, condition=m['condition'], activity=m['activity'], attire=m['attire'], joint=n.split('_')[1], occ=p['occlusion'],
                                       frame=f['source_frame_index'], athlete=aid, transition=f['shot_or_replay_transition'] is True))
            frames.append(dict(group=g, condition=m['condition'], activity=m['activity'], attire=m['attire'], W=W, H=H, iou=iou, position=f.get('position_name'),
                               n_l2=occ['L2'], n_l3=occ['L3'], transition=f['shot_or_replay_transition'] is True,
                               identity_uncertain=sum(a['identity_visibility'] != 'identifiable' for a in f['athletes'])))
    conds = list(CONDS)
    # sample table
    samp = {}
    for c in conds + ['all']:
        fs = [x for x in frames if c == 'all' or x['condition'] == c]; js = [x for x in joints if c == 'all' or x['condition'] == c]
        samp[c] = dict(groups=len({x['group'] for x in fs}), frames=len(fs), joints=len(js), judgeable=sum(x['occ'] != 'L3' for x in js),
                       frames_per_group=dict(collections.Counter(collections.Counter(x['group'] for x in fs).values())))
    res['sample'] = samp
    # crosstab condition x activity x attire (groups / frames)
    ct = collections.defaultdict(lambda: [0, 0])
    for g in ann:
        m = meta[g]; ct[(m['condition'], m['activity'], m['attire'])][0] += 1
    for x in frames: ct[(x['condition'], x['activity'], x['attire'])][1] += 1
    res['crosstab'] = [dict(condition=k[0], activity=k[1], attire=k[2], groups=v[0], frames=v[1]) for k, v in sorted(ct.items())]
    # occlusion by joint type
    occ_jt = {t: dict(collections.Counter(x['occ'] for x in joints if x['joint'] == t)) for t in JT}
    occ_cond = {c: dict(collections.Counter(x['occ'] for x in joints if x['condition'] == c)) for c in conds}
    res['occlusion_by_joint'] = occ_jt; res['occlusion_by_condition'] = occ_cond; res['occlusion_all'] = dict(collections.Counter(x['occ'] for x in joints))
    # per-group occlusion share
    per_group = {}
    for g in sorted(ann):
        js = [x for x in joints if x['group'] == g]; c = collections.Counter(x['occ'] for x in js)
        per_group[g] = dict(condition=meta[g]['condition'], activity=meta[g]['activity'], attire=meta[g]['attire'], frames=sum(x['group'] == g for x in frames),
                            joints=len(js), **{o: c[o] / len(js) for o in OCC}, l2_of_judgeable=c['L2'] / max(1, c['L0'] + c['L1'] + c['L2']))
    res['per_group'] = per_group
    # resolution, box size, IoU, L2 per frame
    res['resolution'] = dict(collections.Counter(f"{x['W']}x{x['H']}" for x in frames))
    res['resolution_groups'] = dict(collections.Counter(f"{x['W']}x{x['H']}" for x in {x['group']: x for x in frames}.values()))
    q = lambda v: dict(n=len(v), median=float(np.median(v)), q1=float(np.quantile(v, .25)), q3=float(np.quantile(v, .75)), min=float(min(v)), max=float(max(v))) if v else None
    res['box_rel_diag'] = {c: q([a['box_rel'] for a in athletes if a['condition'] == c]) for c in conds}
    res['box_rel_diag']['all'] = q([a['box_rel'] for a in athletes])
    res['box_px_diag'] = q([a['box_px'] for a in athletes])
    res['iou'] = {c: q([x['iou'] for x in frames if x['condition'] == c and x['iou'] is not None]) for c in conds}
    res['iou']['all'] = q([x['iou'] for x in frames if x['iou'] is not None])
    res['iou_bins'] = {c: dict(collections.Counter(('0' if x['iou'] == 0 else '<0.2' if x['iou'] < .2 else '0.2-0.4' if x['iou'] < .4 else '>=0.4')
                                                   for x in frames if x['condition'] == c and x['iou'] is not None)) for c in conds}
    res['l2_per_frame'] = {c: dict(sorted(collections.Counter(x['n_l2'] for x in frames if x['condition'] == c).items())) for c in conds}
    res['l2_per_frame_mean'] = {c: float(np.mean([x['n_l2'] for x in frames if x['condition'] == c])) for c in conds}
    res['frames_with_any_l2'] = {c: sum(x['n_l2'] > 0 for x in frames if x['condition'] == c) for c in conds}
    res['positions'] = dict(collections.Counter(x['position'] for x in frames))
    res['transition_frames'] = sum(x['transition'] for x in frames)
    res['identity_uncertain_athletes'] = sum(x['identity_uncertain'] for x in frames)
    # annotation time & agreement
    t, work = annotation_times(); res['annotation_time'] = t
    agr = json.loads((D/'agreement_v89/agreement.json').read_text(encoding='utf-8'))
    res['agreement'] = {k: agr[k] for k in agr if k in ('frames_compared', 'groups', 'ab_label_swaps', 'identity_exact', 'transition_exact')}
    res['agreement']['occlusion'] = {k: agr['occlusion'][k] for k in ('n', 'exact', 'kappa', 'kappa_linear')}
    for k in agr:
        if k not in res['agreement'] and k != 'annotator2_id' and not isinstance(agr[k], (list,)): res['agreement'][k] = agr[k] if not isinstance(agr[k], dict) or len(json.dumps(agr[k])) < 2000 else '(생략)'
    (OUT/'eda.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding='utf-8')

    # ================= figures =================
    # 1 sample composition: condition x activity x attire (frames)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    labels, demo, live = [], [], []
    for c in conds:
        for att in ('no_gi', 'gi', 'mixed', 'see_frames'):
            d_ = sum(x['condition'] == c and x['attire'] == att and x['activity'] == 'demo' for x in frames)
            l_ = sum(x['condition'] == c and x['attire'] == att and x['activity'] == 'live' for x in frames)
            if d_ + l_ == 0: continue
            labels.append(f"{COND[c]}\n{ATT[att]}"); demo.append(d_); live.append(l_)
    xs = np.arange(len(labels))
    ax.bar(xs, demo, color='#4C78A8', label='시연·드릴'); ax.bar(xs, live, bottom=demo, color='#E45756', label='실전')
    for i, (a, b) in enumerate(zip(demo, live)): ax.text(i, a + b + 1, str(a + b), ha='center', fontsize=8)
    ax.set_xticks(xs, labels, fontsize=8); ax.set_ylabel('프레임 수'); ax.set_title(f'그림 E1. 평가 표본 구성({len(frames)}장, {len(ann)}그룹): 장면 × 복장 × 활동 유형')
    ax.legend(frameon=False); save(fig, 'fig_e1_sample_composition.png')
    # 2 occlusion by joint type (stacked %, with counts)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw=dict(wspace=0.45))
    for ax, (groups_, key, title) in zip(axs, ((list(JT), 'joint', '관절 종류별'), (conds, 'condition', '장면별'))):
        left = np.zeros(len(groups_))
        tot = [sum(x[key] == gname for x in joints) for gname in groups_]
        for o in OCC:
            v = np.array([sum(x[key] == gname and x['occ'] == o for x in joints) for gname in groups_]) / np.array(tot)
            ax.barh(range(len(groups_)), v, left=left, color=OCC_COL[o], label=OCC_KO[o])
            for i, (l, w) in enumerate(zip(left, v)):
                if w > 0.06: ax.text(l + w / 2, i, f'{w*100:.0f}%', ha='center', va='center', fontsize=8, color='white' if o != 'L3' else 'black')
            left += v
        ax.set_yticks(range(len(groups_)), [(JT[gname] if key == 'joint' else COND[gname]) + f'\n(n={t})' for gname, t in zip(groups_, tot)], fontsize=8)
        ax.set_xlim(0, 1); ax.set_xlabel('관절 비율'); ax.set_title(f'{title} 가림 수준'); ax.invert_yaxis()
    h, l = axs[0].get_legend_handles_labels()
    fig.suptitle('그림 E2. 가림 수준 분포(관절 2,088개)', fontsize=11, y=0.98); fig.subplots_adjust(left=0.1, right=0.97, top=0.82, bottom=0.27, wspace=0.45)
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(OUT/'fig_e2_occlusion_distribution.png', bbox_inches='tight', facecolor='white'); plt.close(fig)
    # 3 per-group occlusion share (sorted by L2 among judgeable)
    gs = sorted(per_group, key=lambda g: (conds.index(per_group[g]['condition']), -per_group[g]['l2_of_judgeable']))
    fig, ax = plt.subplots(figsize=(10, 3.6)); bottom = np.zeros(len(gs))
    for o in OCC:
        v = np.array([per_group[g][o] for g in gs]); ax.bar(range(len(gs)), v, bottom=bottom, color=OCC_COL[o], label=OCC_KO[o], width=0.8); bottom += v
    ax.set_xticks(range(len(gs)), gs, rotation=90, fontsize=7)
    for i, g in enumerate(gs): ax.text(i, 1.01, {'leg_entanglement': '얽', 'comparison': '비', 'vicos_live_sparring': 'V', 'holdout_live': 'H'}[per_group[g]['condition']] + ('*' if per_group[g]['activity'] == 'live' else ''), ha='center', fontsize=7)
    ax.set_ylim(0, 1.08); ax.set_ylabel('그룹 안 관절 비율'); ax.legend(ncol=4, frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.2))
    ax.set_title('그림 E3. 그룹별 가림 수준 비율 (얽=다리 얽힘, 비=비교군, V=ViCoS' + (', H=홀드아웃 실전' if 'holdout_live' in conds else '') + ', *=실전; 장면 안에서 상대 가림 비율 순)')
    save(fig, 'fig_e3_group_occlusion.png')
    # 4 box size & IoU distributions by condition
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    data = [[a['box_rel'] for a in athletes if a['condition'] == c] for c in conds]
    bp = axs[0].boxplot(data, patch_artist=True, widths=0.55, medianprops=dict(color='black'))
    for b, c in zip(bp['boxes'], conds): b.set_facecolor(COND_COL[c]); b.set_alpha(.75)
    axs[0].set_xticks(range(1, len(conds) + 1), [COND[c] for c in conds], fontsize=8); axs[0].set_ylabel('몸 박스 대각선 / 화면 대각선'); axs[0].set_title('선수 크기(카메라 거리 대용)')
    data = [[x['iou'] for x in frames if x['condition'] == c and x['iou'] is not None] for c in conds]
    bp = axs[1].boxplot(data, patch_artist=True, widths=0.55, medianprops=dict(color='black'))
    for b, c in zip(bp['boxes'], conds): b.set_facecolor(COND_COL[c]); b.set_alpha(.75)
    for i, d_ in enumerate(data): axs[1].scatter(np.random.default_rng(98).normal(i + 1, 0.05, len(d_)), d_, s=5, color='black', alpha=.35, zorder=3)
    axs[1].set_xticks(range(1, len(conds) + 1), [COND[c] for c in conds], fontsize=8); axs[1].set_ylabel('두 선수 몸 박스 IoU'); axs[1].set_title('두 선수 겹침(프레임별)')
    fig.suptitle('그림 E4. 선수 크기와 두 선수 겹침 분포', fontsize=11); save(fig, 'fig_e4_size_overlap.png')
    # 5 L2 joints per frame
    fig, ax = plt.subplots(figsize=(7, 3.2)); width = 0.8 / len(conds); mx = max(x['n_l2'] for x in frames)
    for i, c in enumerate(conds):
        fs = [x for x in frames if x['condition'] == c]; cnt = collections.Counter(x['n_l2'] for x in fs)
        ax.bar(np.arange(mx + 1) + (i - (len(conds) - 1) / 2) * width, [cnt[k] / len(fs) for k in range(mx + 1)], width, color=COND_COL[c], label=f'{COND[c]} ({len(fs)}장)')
    ax.set_xticks(range(mx + 1)); ax.set_xlabel('프레임당 상대 가림(L2) 관절 수 (12관절 중)'); ax.set_ylabel('프레임 비율'); ax.legend(frameon=False, fontsize=8)
    ax.set_title('그림 E5. 프레임당 상대 가림 관절 수'); save(fig, 'fig_e5_l2_per_frame.png')
    # 6 annotation time
    if work:
        fig, ax = plt.subplots(figsize=(6, 3)); ax.hist(np.clip(work, 0, 300), bins=30, color='#4C78A8')
        ax.axvline(t['median_s'], color='black', ls='--', lw=1); ax.text(t['median_s'] + 3, ax.get_ylim()[1] * .9, f"중앙값 {t['median_s']:.0f}초", fontsize=8)
        ax.set_xlabel('프레임 완료 간격(초, 300초 이상은 300으로 표시)'); ax.set_ylabel('프레임 수'); ax.set_title('그림 E6. 1차 정답 표시 시간(저장 이력 기반 추정)')
        save(fig, 'fig_e6_annotation_time.png')
    print(json.dumps({k: res[k] for k in ('sample', 'occlusion_all', 'occlusion_by_joint', 'resolution_groups', 'box_rel_diag', 'iou', 'l2_per_frame_mean', 'frames_with_any_l2', 'annotation_time', 'positions', 'transition_frames', 'identity_uncertain_athletes')}, ensure_ascii=False, indent=1, default=float))


if __name__ == '__main__':
    main()
