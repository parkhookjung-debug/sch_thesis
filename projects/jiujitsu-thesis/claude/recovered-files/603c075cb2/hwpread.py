"""Read an HWP 5 file: stream list, preview text, and every paragraph's text from BodyText (records parsed, zlib raw deflate)."""
import struct, sys, zlib
import olefile

f = olefile.OleFileIO(sys.argv[1])
print('streams', ['/'.join(s) for s in f.listdir()])
hdr = f.openstream('FileHeader').read(); comp = hdr[36] & 1; print('compressed', comp)
print('--- PrvText ---'); print(f.openstream('PrvText').read().decode('utf-16le', 'replace'))


def recs(b):
    i = 0
    while i + 4 <= len(b):
        h = struct.unpack('<I', b[i:i + 4])[0]; tag, lvl, size = h & 0x3ff, (h >> 10) & 0x3ff, h >> 20; i += 4
        if size == 0xfff: size = struct.unpack('<I', b[i:i + 4])[0]; i += 4
        yield tag, lvl, b[i:i + size]; i += size


def para_text(d):
    out = []; i = 0
    while i + 2 <= len(d):
        c = struct.unpack('<H', d[i:i + 2])[0]
        if c < 32:
            if c in (0, 10, 13, 24, 25, 26, 27, 28, 29, 30, 31): i += 2; out.append('\n' if c in (10, 13) else ''); continue
            i += 16; out.append({9: '\t', 11: '[OBJ]', 15: '[HID]', 16: '[HDR]', 17: '[FN]', 2: '[SEC]', 3: '[FLD]', 4: '[/FLD]', 8: '[IDX]', 21: '[PGNUM]', 22: '[BOOK]', 23: '[OVR]', 1: '', 5: '', 6: '', 7: '', 12: '', 14: '', 18: '', 19: '', 20: ''}.get(c, ''))
            continue
        out.append(chr(c)); i += 2
    return ''.join(out)


for s in f.listdir():
    if s[0] == 'BodyText':
        raw = f.openstream(s).read(); b = zlib.decompress(raw, -15) if comp else raw
        print('---', '/'.join(s), len(b))
        for tag, lvl, d in recs(b):
            if tag == 67: print(lvl, repr(para_text(d)))
            elif tag == 77: print(lvl, '[TABLE]', struct.unpack('<HH', d[4:8]) if len(d) >= 8 else '')
            elif tag == 73: print(lvl, '[PAGEDEF]', [round(x / 283.465, 1) for x in struct.unpack('<9I', d[:36])])
