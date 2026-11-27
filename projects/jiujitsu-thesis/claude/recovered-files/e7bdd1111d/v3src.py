import re
p = 'D:/Assign/JIUJITSU/docs/paper_template_v3_src.md'; s = open(p, encoding='utf-8').read()
s = s.replace('<!--wide-->\n', '')


def table(cap_start, keep, header=None):
    """keep only the given column indexes of the markdown table under the caption that starts with cap_start"""
    global s
    i = s.index(cap_start); j = s.index('\n\n', s.index('\n|', i)); block = s[i:j].split('\n'); out = [block[0], block[1]]
    rows = [r for r in block[2:]]
    for k, r in enumerate(rows):
        c = [x.strip() for x in r.strip().strip('|').split('|')]; c = [c[m] for m in keep]
        if k == 0 and header: c = header
        out.append('| ' + ' | '.join(c) + ' |')
    s = s[:i] + '\n'.join(out) + s[j:]


table('Table 1.', [0, 1, 2, 3, 4], ['Scene', 'Groups', 'Frames', 'Demo / live', 'Joints'])
table('Table 2.', [0, 1, 4, 5, 6], ['Model', 'Accuracy (95% CI)', 'Swap', 'Drift', 'Missing'])
table('Table 3.', [0, 1, 2, 3, 4], ['Occlusion', 'Joints', 'Accuracy (95% CI)', 'Swap', 'Drift'])
table('Table 4.', [0, 1, 2, 3, 4], ['Setting', 'Accuracy (95% CI)', 'Swap', 'Drift', 'Missing'])
table('Table 5.', [0, 2, 4, 5], ['Model', 'Median error', 'Opponent joint used', 'L2 median error'])
table('Table 6.', [0, 1, 2, 3], ['Model', 'AP', 'Accuracy', 'Opponent joint in OKS ≥0.5 passes'])
s = s.replace('Table 2. Accuracy and error types by model (automatic athlete linking, 1,764 scorable joints, 38 groups)',
              'Table 2. Ownership-aware accuracy and error counts by model (@0.05·s, 1,764 scorable joints, 38 groups)')
s = s.replace('Table 6. Standard metric (OKS-based AP) versus ownership-aware accuracy (rank in parentheses)',
              'Table 6. OKS-based AP versus ownership-aware accuracy (rank in parentheses)')
s = s.replace('| Ground-truth one-to-one re-selection |', '| GT one-to-one re-selection |').replace('| Ground-truth boxes and linking |', '| GT boxes and linking |') \
     .replace('| Ground-truth body boxes |', '| GT body boxes |').replace('| Automatic (RTMO boxes, IoU linking) |', '| Automatic (RTMO, IoU) |')
s = s.replace('Table 4. Automatic linking versus diagnostic ground-truth inputs (main model, @0.05·s)', 'Table 4. Automatic linking versus diagnostic ground-truth (GT) inputs (main model, @0.05·s)')
s = s.replace('fig_stages.png', 'fig_stages_v.png').replace('fig9_forest.png', 'fig9_forest_v.png')
open(p, 'w', encoding='utf-8').write(s); print('ok')
