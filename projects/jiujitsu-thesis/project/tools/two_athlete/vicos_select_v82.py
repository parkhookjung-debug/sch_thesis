"""v82 (prepared, not run for annotation): pick ViCoS BJJ frames for a controlled live-sparring subset, by official position
label and frame index only (no image viewing, no model output), fixed seed. Frames already used in earlier project stages
(data/external/vicos_bjj_v1/{subset_v1,expansion_v1}) are excluded.
Image-name prefix = recording (session x camera): 00-02 guards, 03-05 half guard + 50-50, 06-08 side control/mount,
09-10 turtle, 11-13 standing/takedown, 14-15 back (observed from annotations.json label counts).
Design: 50-50 (leg entanglement) 10 per camera in session 03-05 = 30; comparison = half guard 10 (same session),
closed guard 10 (session 00-02), mount/side control 10 (session 06-08). Within each (prefix, label) frames are spread evenly
over the sorted frame list (stratified), then a seeded jitter picks one frame per stratum. Minimum gap between picks = 30 frames."""
import json
from pathlib import Path
import random

V = Path('D:/Assign/JIUJITSU/data/external/vicos_bjj_v1')
OUT = V/'selection_v82'
SEED = 82
PLAN = [  # (condition, labels, prefixes, n per prefix or total)
    ('leg_entanglement_5050', ['5050_guard'], ['03', '04', '05'], 10),
    ('comparison_half_guard', ['half_guard1', 'half_guard2'], ['03', '04', '05'], (4, 3, 3)),
    ('comparison_closed_guard', ['closed_guard1', 'closed_guard2'], ['00', '01', '02'], (4, 3, 3)),
    ('comparison_mount_side', ['mount1', 'mount2', 'side_control1', 'side_control2'], ['06', '07', '08'], (4, 3, 3)),
]
MIN_GAP = 30


def main():
    ann = json.loads((V/'annotations.json').read_text(encoding='utf-8'))
    seen = {p.stem for d in ('subset_v1', 'expansion_v1') for p in (V/d).glob('*.jpg')}
    rng = random.Random(SEED)
    picks = []
    for cond, labels, prefixes, n in PLAN:
        counts = n if isinstance(n, tuple) else (n,) * len(prefixes)
        for prefix, k in zip(prefixes, counts):
            rows = sorted((r for r in ann if r['image'][:2] == prefix and r['position'] in labels and r['image'] not in seen
                           ), key=lambda r: r['frame'])   # no pose-availability filter (would bias toward detector-easy frames)
            if len(rows) < k: raise ValueError(f'not enough frames for {cond} {prefix}')
            chosen = []
            for i in range(k):
                lo, hi = i * len(rows) // k, (i + 1) * len(rows) // k
                for _ in range(50):
                    r = rows[rng.randrange(lo, hi)]
                    if all(abs(r['frame'] - c['frame']) >= MIN_GAP for c in chosen): break
                chosen.append(r)
            picks += [dict(image=r['image'], recording=prefix, frame=r['frame'], position=r['position'], condition=cond,
                           release_pose_count=sum(1 for k in ('pose1', 'pose2') if r.get(k))) for r in chosen]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'selection.json').write_text(json.dumps(dict(
        seed=SEED, plan=PLAN, min_gap=MIN_GAP, excluded_seen=sorted(seen), picks=picks,
        rule='label/frame-index only; images not viewed; release poses are automatic (not ground truth) and are NOT used',
        license='CC BY-NC-SA 4.0 (ViCoS); non-commercial research; figures inherit share-alike',
        independence='sessions are the independent units: 50-50 and half guard share one session (03-05); descriptive only'),
        ensure_ascii=False, indent=1), encoding='utf-8')
    from collections import Counter
    print(len(picks), Counter(p['condition'] for p in picks), Counter(p['recording'] for p in picks))


if __name__ == '__main__':
    main()
