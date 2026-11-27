import sys
sys.path.insert(0, 'D:/Assign/JIUJITSU/tools/two_athlete')
import paper_tpl_v4_place as P
bl = P.R.blocks(); doc = P.render(bl); boxes, bad = P.badly_placed(doc, bl)
c = bad[0]; pi, col, y0, y1 = boxes[c]; print(c[:20], boxes[c])
pg = doc[pi]; mid = pg.rect.width / 2
L = [(r, t) for r, t in P.text_lines(pg, boxes, pi) if (r.x0 < mid) == (col == 0)]
for r, t in L:
    if r.y1 <= y0 + 1: print('ABOVE', round(r.y0), t[:30])
print([ (round(r.y0), t[:20]) for r, t in L if r.y0 >= y1 - 1][:3])
P.move_to_column_top(bl, c, doc, boxes)
k = next(i for i, b in enumerate(bl) if b[0] == 'fig' and b[2] == c); print('inserted at', k, [ (b[0], (b[1] if isinstance(b[1], str) else '')[:30]) for b in bl[k-1:k+2]])
doc = P.render(bl); boxes, bad = P.badly_placed(doc, bl); print(boxes[c], c in bad)
