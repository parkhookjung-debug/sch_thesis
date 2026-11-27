import sys
sys.path.insert(0, 'D:/Assign/JIUJITSU/tools/two_athlete')
import paper_tpl_v4_place as P
bl = P.R.blocks()
for it in range(5):
    doc = P.render(bl); boxes, bad = P.badly_placed(doc, bl)
    caps = [P.cap_of(b)[:8] for b in bl if b[0] in ('fig', 'table')]
    print(it, 'bad', [b[:8] for b in bad], 'found', len(boxes), 'in bl', caps)
    if not bad: break
    c = bad[0]; P.move_to_column_top(bl, c, doc, boxes)
    k = next(i for i, b in enumerate(bl) if b[0] in ('fig', 'table') and P.cap_of(b) == c)
    print('   moved', c[:9], 'to', k, [(b[0], (b[1] if isinstance(b[1], str) else '')[:25]) for b in bl[k - 1:k + 2]])
