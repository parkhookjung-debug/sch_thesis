import sys, glob
sys.path.insert(0, 'D:/Assign/JIUJITSU/tools/two_athlete')
import paper_tpl_v4_place as P, fitz
f = sorted(glob.glob('D:/Assign/JIUJITSU/data/derived/two_athlete/paper_tpl_v2/_place/pass_*.pdf'))[-1]
doc = fitz.open(f); bl = P.R.blocks()
boxes = P.float_boxes(doc, bl)
for c in ('Table 3.', 'Table 4.', 'Fig. 4.'):
    k = next(x for x in boxes if x.startswith(c)); pi, col, y0, y1 = boxes[k]; print(k[:12], boxes[k])
    pg = doc[pi]; mid = pg.rect.width / 2
    L = [(r, t) for r, t in P.text_lines(pg, boxes, pi) if (r.x0 < mid) == (col == 0)]
    print('  above', [(round(r.y0), t[:18]) for r, t in L if r.y1 <= y0 + 1][:4], ' below', [(round(r.y0), t[:18]) for r, t in L if r.y0 >= y1 - 1][:2])
doc[2].get_pixmap(dpi=60).save('C:/Users/parkh/AppData/Local/Temp/claude/5d2bb04fe7994dca/5ea866ed-06bb-4db5-97cd-6ee914951cb8/scratchpad/dbg_p3.png')
