"""v76 final segment table: screening decisions + automatic proxies recomputed on the final windows."""
import csv
import json
from collections import Counter

from segment_select_v76 import OUT, KEY, sample_features

screen = json.loads((OUT/'visual_screen_v76.json').read_text(encoding='utf-8'))
rows = []
for g in screen['groups']:
    scan = json.loads((OUT/'scan'/(g['video_id']+'.json')).read_text(encoding='utf-8'))
    W, H = scan['width'], scan['height']
    f = [sample_features(s, W, H) for s in scan['samples'] if g['start_s'] <= s['t'] < g['end_s']]
    n = max(1, len(f))
    g = dict(g, width=W, height=H, duration_s=round(g['end_s']-g['start_s'], 2),
             proxy_two_main_frac=round(sum(x['two'] for x in f)/n, 3),
             proxy_box_overlap_frac=round(sum(x['ios'] >= 0.3 for x in f)/n, 3),
             proxy_hidden_lower_in_overlap_frac=round(sum(x['hidden_lower'] >= 2 for x in f)/n, 3),
             proxy_background_person_frac=round(sum(x['bg'] > 0 for x in f)/n, 3),
             proxy_standing_third_person_frac=round(sum(x['referee_like'] > 0 for x in f)/n, 3),
             keyframes=len(list((KEY/'packets'/g['source_group']/'frames').glob('*.png'))) if g['decision'] == 'include' else 0)
    rows.append(g)
cols = ['source_group', 'decision', 'condition', 'segment_id', 'video_id', 'start_s', 'end_s', 'duration_s', 'screen_round', 'keyframes',
        'opponent_occlusion_seen_in_sheet', 'heel_hook_seen', 'flags', 'proxy_two_main_frac', 'proxy_box_overlap_frac',
        'proxy_hidden_lower_in_overlap_frac', 'proxy_background_person_frac', 'proxy_standing_third_person_frac',
        'width', 'height', 'channel', 'title', 'url', 'license', 'note']
with open(OUT/'segments_v76.csv', 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.writer(fh); w.writerow(cols)
    for r in sorted(rows, key=lambda r: ({'include': 0, 'reserve': 1, 'exclude': 2}[r['decision']], r['condition'] or '', r['source_group'])):
        w.writerow([';'.join(r[c]) if isinstance(r[c], list) else r[c] for c in cols])
inc = [r for r in rows if r['decision'] == 'include']
summary = dict(
    decisions=Counter(r['decision'] for r in rows), included_by_condition=Counter(r['condition'] for r in inc),
    included_keyframes=sum(r['keyframes'] for r in inc), included_duration_s=round(sum(r['duration_s'] for r in inc), 1),
    opponent_occlusion_seen=Counter(str(r['opponent_occlusion_seen_in_sheet']) for r in inc),
    proxy_hidden_lower_any=sum(r['proxy_hidden_lower_in_overlap_frac'] > 0 for r in inc),
    proxy_hidden_lower_by_condition={c: sum(r['proxy_hidden_lower_in_overlap_frac'] > 0 for r in inc if r['condition'] == c) for c in ('leg_entanglement', 'comparison')},
    heel_hook_seen=sum(r['heel_hook_seen'] for r in inc), flags=Counter(f for r in inc for f in r['flags']),
    groups_without_automatic_segment=screen['groups_without_automatic_segment'])
json.dump(summary, open(OUT/'segments_v76_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False, indent=1))
for r in inc: print(r['source_group'], r['condition'], r['duration_s'], r['proxy_box_overlap_frac'], r['proxy_hidden_lower_in_overlap_frac'], r['proxy_background_person_frac'])
