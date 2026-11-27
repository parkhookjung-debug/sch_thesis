"""v101 new independent set (G81~): fetch new CC videos (one per new channel) with the v75 downloader (plain public download, no cookies,
CC re-checked at download time, 720p cap). Stops at the first HTTP 429 / bot check. Never deletes.
Candidates come from heel_youtube_collect_v75/candidates_v75.csv (license already shown as Creative Commons there);
chosen by title/channel only (live adult BJJ/grappling, new channels), no model output.
Output: data/derived/two_athlete/holdout_v101/sources/<id>/source.mp4 + receipt.json"""
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import heel_youtube_collect_v75 as C

ROOT = HERE.parent.parent
OUT = ROOT/'data/derived/two_athlete/holdout_v101'
IDS = ['dCiuMqVsdh8', 'XRE0bBAnE48', 'nThenpQVpL4', 'ypMzDNxuQuM', 'pZyRNhXOyJU', '-deOEBh3c2I', '-_23Ux-Nnmc',
       'E98Esroe3yk', 'vTGjsUWqvHI', 'htsmOr0DA7M', 'Busf6MdCk08', '0vZNRa5OxX4', 'xGvLNTYPKvM', 'uDwJVKRNTL8']
LIMIT = 400 * 1024 * 1024


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    rows = {r['id']: r for r in csv.DictReader(open(ROOT/'data/derived/two_athlete/heel_youtube_collect_v75/candidates_v75.csv', encoding='utf-8-sig'))}
    (OUT/'sources').mkdir(parents=True, exist_ok=True); log = []
    for ident in IDS:
        meta = rows[ident]
        if not meta['license'].startswith('Creative'): log.append(dict(id=ident, status='skip_not_cc')); continue
        try:
            rec = C.fetch(ident, OUT/'sources'/ident, meta, LIMIT)
            log.append(dict(id=ident, status='ok' if rec else 'error_recorded', channel=meta['channel'], title=meta['title']))
            err = OUT/'sources'/ident/'error.json'
            if err.exists() and any(k in err.read_text(encoding='utf-8', errors='ignore').lower() for k in ('429', 'confirm you', 'sign in', 'bot')):
                log.append(dict(id=ident, status='stopped_rate_limit')); break
        except Exception as e:
            msg = str(e); log.append(dict(id=ident, status='exception', error=msg[:300]))
            if any(k in msg.lower() for k in ('429', 'confirm you', 'sign in', 'bot')): break
        print(log[-1], flush=True)
    (OUT/'fetch_log_batch2.json').write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
