"""v75 broad leg-entanglement YouTube collection: link candidates for all, files only for CC-signaled videos; no labels."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import unicodedata
from urllib.parse import urlencode

from heel_setup_geometry_probe_v1 import read, sha, write
import heel_source_search_v49 as old

ROOT = Path('D:/Assign/JIUJITSU')
FIELDS = old.FIELDS + ('chapters', 'tags', 'categories', 'age_limit')
LIMIT = 50
CC_LIMIT = 60
METADATA_LIMIT = 3000
FILE_LIMIT = 250*1024*1024
TOTAL_LIMIT = 4*1024*1024*1024          # 4 GiB for new CC files + v73 retries together
MAX_DURATION = 1800
CHANNEL_CAP = 4
FORMAT = 'bestvideo[vcodec^=avc1][height<=720][width<=1280]/bestvideo[ext=mp4][height<=720][width<=1280]/best[ext=mp4][height<=720][width<=1280]'
V73_GATED = ROOT/'data/derived/two_athlete/heel_youtube_bulk_v73/gated'
RETRY_IDS = ('2T5l9p_zysU', '5po0qfYQ7zY', 'CRMN6ohW8qo', 'CaGuEzhiauc', 'F-2Cy-dvTIY',
             'Gyg2TGQNY0g', 'QjSnZoAgpsE', 'U4vzlb_Ts7g', 'psKOQvm8_hg')

QUERIES = [
 # heel hook (subcondition)
 ('heel_hook', 'inside heel hook full match no gi'), ('heel_hook', 'heel hook submission no gi match'),
 ('heel_hook', 'heel hook finish competition footage'), ('heel_hook', 'heel hook sparring footage'),
 ('heel_hook', 'heel hook tap jiu jitsu tournament'), ('heel_hook', 'heel hook submission IBJJF no gi brown black'),
 ('heel_hook', 'heel hook submission NAGA'), ('heel_hook', 'heel hook submission grappling industries'),
 ('heel_hook', 'heel hook submission Polaris'), ('heel_hook', 'heel hook submission WNO'),
 ('heel_hook', 'heel hook submission ADCC 2024'), ('heel_hook', 'heel hook submission CJI'),
 ('heel_hook', 'heel hook submission EBI overtime'), ('heel_hook', 'heel hook submission UFC fight pass invitational'),
 ('heel_hook', 'heel hook defense partner demonstration'), ('heel_hook', 'heel hook escape technique partner'),
 ('outside_heel', 'outside heel hook technique partner'), ('outside_heel', 'outside heel hook submission match'),
 ('outside_heel', 'outside heel hook from outside ashi'), ('outside_heel', 'reverse heel hook technique'),
 # ashi garami family
 ('ashi_garami', 'ashi garami entry technique'), ('ashi_garami', 'ashi garami straight ankle lock partner'),
 ('ashi_garami', 'outside ashi garami positional sparring'), ('ashi_garami', 'single leg x to ashi garami'),
 ('ashi_garami', 'cross ashi garami entry'), ('ashi_garami', 'irimi ashi garami'),
 ('ashi_garami', 'ashi garami escape BJJ'), ('ashi_garami', 'leg entanglement BJJ fundamentals'),
 # saddle / inside sankaku / honey hole
 ('saddle', 'saddle position heel hook'), ('saddle', 'inside sankaku leg lock'),
 ('saddle', 'honey hole leg lock entry'), ('saddle', '411 position leg lock'),
 ('saddle', 'saddle escape BJJ'), ('saddle', 'saddle entry from guard no gi'),
 ('saddle', 'inside sankaku entry from k guard'), ('saddle', 'saddle positional sparring'),
 # 50/50
 ('fifty_fifty', '50/50 guard heel hook'), ('fifty_fifty', '50 50 guard sweep no gi'),
 ('fifty_fifty', 'backside 50/50 heel hook'), ('fifty_fifty', '50/50 leg lock battle match'),
 ('fifty_fifty', '50/50 escape technique'), ('fifty_fifty', '50 50 guard gi match'),
 # entries / escapes / other leg locks
 ('entry_escape', 'leg lock entries from butterfly guard'), ('entry_escape', 'leg lock entry from standing'),
 ('entry_escape', 'imanari roll leg lock'), ('entry_escape', 'leg lock escapes BJJ'),
 ('entry_escape', 'boot escape heel hook'), ('entry_escape', 'leg lock counter attack'),
 ('entry_escape', 'x guard to leg lock'), ('entry_escape', 'k guard leg entanglement'),
 ('entry_escape', 'leg lock from de la riva'), ('entry_escape', 'leg lock from half guard'),
 ('other_leglock', 'kneebar submission match'), ('other_leglock', 'toe hold submission match'),
 ('other_leglock', 'estima lock technique'), ('other_leglock', 'calf slicer technique partner'),
 ('other_leglock', 'straight ankle lock submission match'), ('other_leglock', 'aoki lock technique'),
 # sparring / rolling in entanglement
 ('sparring', 'leg lock rolling footage no gi'), ('sparring', 'no gi rolling leg locks commentary'),
 ('sparring', 'leg lock sparring open mat'), ('sparring', 'leg lock only rounds'),
 ('sparring', 'heel hook rolling round'), ('sparring', 'no gi sparring leg entanglements'),
 ('sparring', 'roll breakdown leg locks'), ('sparring', 'BJJ rolling footage full round no gi'),
 ('sparring', 'nogi roll heel hook tap'), ('sparring', 'flow roll leg locks'),
 ('sparring', 'sparring rounds leg lock game white belt'), ('sparring', 'women no gi rolling leg lock'),
 # competition / event
 ('competition', 'no gi BJJ full match leg lock'), ('competition', 'submission only match leg lock'),
 ('competition', 'ADCC trials full match leg lock'), ('competition', 'grappling tournament full match no gi'),
 ('competition', 'leg lock finish grappling tournament'), ('competition', 'no gi worlds leg lock match'),
 ('competition', 'local BJJ tournament no gi match heel hook'), ('competition', 'masters no gi BJJ match footlock'),
 # multilingual
 ('heel_hook', 'chave de calcanhar luta'), ('saddle', 'jiu jitsu saddle ashi garami treino'),
 ('sparring', 'treino leg lock rola sem kimono'), ('heel_hook', 'heel hook kampf'),
 ('heel_hook', '주짓수 힐훅 시합'), ('sparring', '주짓수 노기 스파링 레그락'),
 ('heel_hook', 'ヒールフック 柔術'), ('ashi_garami', 'llave de tobillo jiu jitsu sparring'),
 # comparison (no leg lock)
 ('comparison', 'no gi guard passing sparring'), ('comparison', 'BJJ gi match full points'),
 ('comparison', 'BJJ positional sparring guard retention'), ('comparison', 'BJJ back take match'),
 ('comparison', 'BJJ armbar finish match'), ('comparison', 'BJJ triangle choke match'),
 ('comparison', 'wrestling scramble no gi bjj'), ('comparison', 'BJJ half guard sparring round'),
]
CC_QUERIES = [
 ('heel_hook', 'heel hook'), ('heel_hook', 'heel hook bjj'), ('outside_heel', 'outside heel hook'),
 ('ashi_garami', 'ashi garami'), ('saddle', 'saddle leg lock'), ('saddle', 'inside sankaku'),
 ('fifty_fifty', '50/50 guard'), ('entry_escape', 'leg lock'), ('entry_escape', 'leglock escape'),
 ('other_leglock', 'kneebar'), ('other_leglock', 'toe hold bjj'), ('other_leglock', 'ankle lock bjj'),
 ('sparring', 'bjj rolling'), ('sparring', 'no gi sparring'), ('sparring', 'jiu jitsu sparring'),
 ('competition', 'bjj tournament match'), ('competition', 'grappling match'), ('competition', 'submission grappling'),
 ('competition', 'naga grappling'), ('competition', 'no gi jiu jitsu match'),
 ('comparison', 'bjj guard pass'), ('comparison', 'jiu jitsu match'),
]

EXCLUDE = ('podcast', 'interview', 'gameplay', 'ufc ', 'mma', 'solo drill', 'robot', 'rollbot', 'self defense',
           'self-defence', 'street fight', 'reaction', 'karate', 'kickbox', 'boxing', 'muay thai', 'sambo vs mma',
           'at home', 'dummy', 'grappling dummy', 'review of', 'unboxing', 'fortnite', 'minecraft', 'animation')
LEG = ('heel hook', 'heelhook', 'heel-hook', 'leg lock', 'leglock', 'leg-lock', 'ankle lock', 'anklelock', 'foot lock',
       'footlock', 'kneebar', 'knee bar', 'toe hold', 'toehold', 'ashi', 'sankaku', 'saddle', 'honey hole', '411', '4/11',
       '50/50', '50 50', '50-50', 'fifty fifty', 'leg entangle', 'entanglement', 'x guard', 'single leg x', 'slx',
       'calf slicer', 'estima', 'aoki', 'imanari', 'leg knot', 'inside heel', 'outside heel', 'calcanhar', 'chave de pe',
       'chave de pé', 'gancho de talon', 'llave de tobillo', '힐훅', '하체', '레그락', '발목', 'ヒールフック', 'アキレス')
DOMAIN = ('bjj', 'jiu jitsu', 'jiu-jitsu', 'jiujitsu', 'grappl', 'adcc', 'ibjjf', 'naga', 'nogi', 'no gi', 'no-gi',
          'submission', '주짓수', '柔術', 'luta', 'wrestl', 'polaris', 'ebi', 'wno', 'cji')
ACTION = (' vs ', ' vs. ', ' x ', 'sparring', 'rolling', 'roll', 'round', 'guard', 'tournament', 'submission', 'final',
          'match', 'fight', 'pass', 'sweep', 'adcc', '스파링', 'treino', 'luta', 'choke', 'armbar', 'triangle', 'back take')
COMPETITION = (' vs ', ' vs. ', ' x ', 'match', 'tournament', 'championship', 'open', 'final', 'semi', 'quarter', 'adcc',
               'ibjjf', 'naga', 'grappling industries', 'polaris', 'wno', 'ebi', 'cji', 'worlds', 'pans', 'trials', 'superfight',
               'division', 'bracket', 'cup', 'luta', 'campeonato', 'invitational', 'fight')
GYM = ('sparring', 'rolling', 'roll ', 'rolls', 'open mat', 'positional', 'rounds', 'class', 'gym', 'academy', 'treino',
       'flow roll', '스파링')
EDITED = ('compilation', 'highlight', 'all submissions', 'montage', 'top 10', 'top 5', 'best of', 'every ', 'mix',
          'breakdown', 'analysis', 'reaction', 'recap', 'slow motion', 'edit', 'part 1', 'shorts', '#shorts')
INSTRUCTIONAL = ('technique', 'how to', 'tutorial', 'drill', 'details', 'instructional', 'lesson', 'tips', 'concept',
                 'defense', 'escape', 'entry', 'entries', 'setup', 'set up', 'system', 'mechanics', 'tecnica', '기술')


def norm(value):
    text = ''.join(c for c in unicodedata.normalize('NFKD', str(value or '').casefold()) if not unicodedata.combining(c))
    return ' '+re.sub(r'\s+', ' ', unicodedata.normalize('NFC', text))+' '


def relevance(row, strata):
    title = norm(row.get('title')); duration = row.get('duration')
    if not isinstance(duration, (int, float)) or not 10 <= duration <= MAX_DURATION: return None, 'duration outside 10-1800s'
    if row.get('live_status') in ('is_live', 'is_upcoming'): return None, 'live'
    if any(w in title for w in EXCLUDE): return None, 'excluded title term'
    context = title+norm(row.get('description'))+norm(row.get('channel'))
    domain = any(w in context for w in DOMAIN)
    if any(w in title for w in LEG): return 'leg_entanglement', 'leg-entanglement title term'
    action = any(w in title for w in ACTION)
    if domain and action: return 'comparison', 'BJJ interaction title without leg-lock term'
    return None, 'no relevant title/context evidence'


def flags(row):
    text = norm(row.get('title'))+norm(row.get('description'))[:600]
    title = norm(row.get('title'))
    result = []
    if any(w in title for w in COMPETITION): result.append('referee_likely')
    if any(w in text for w in GYM) or 'referee_likely' in result: result.append('background_people_possible')
    if any(w in title for w in EDITED): result.append('edited_or_compilation')
    if any(w in title for w in INSTRUCTIONAL): result.append('instructional_demo')
    if isinstance(row.get('duration'), (int, float)) and row['duration'] < 60: result.append('very_short')
    return result


TS = re.compile(r'(?<!\d)((?:\d{1,2}:)?\d{1,2}:\d{2})(?!\d)')


def timestamps(row):
    out = []
    for ch in row.get('chapters') or []:
        t = norm(ch.get('title'))
        if any(w in t for w in LEG): out.append(f"{int(ch.get('start_time') or 0)}s {str(ch.get('title'))[:40]}")
    for line in str(row.get('description') or '').splitlines():
        if TS.search(line) and any(w in norm(line) for w in LEG):
            out.append(line.strip()[:60])
    return list(dict.fromkeys(out))[:6]


def dup_key(title):
    t = norm(title)
    m = re.search(r'([a-z][a-z .\'-]{2,40}?)\s+(?:vs\.?|x)\s+([a-z][a-z .\'-]{2,40}?)(?:\s*[-|:(,]|\s+at\s|\s+in\s|\s+-|$| \d)', t)
    if m:
        pair = sorted((re.sub(r'[^a-z ]', '', s).split() or [''])[-1] for s in m.groups() if s.strip())
        if len(pair) == 2 and not any(w in GENERIC or len(w) < 3 for w in pair): return 'vs:'+'/'.join(pair)
    key = re.sub(r'[^0-9a-z가-힣]+', '', t)
    return 'title:'+key[:60] if len(key) >= 12 else None


GENERIC = {'belt', 'white', 'blue', 'purple', 'brown', 'black', 'guard', 'from', 'leg', 'legs', 'bjj', 'girl', 'girls', 'guy', 'man',
           'woman', 'gi', 'nogi', 'jitsu', 'jiujitsu', 'match', 'lock', 'locks', 'hook', 'heel', 'pass', 'mount', 'side', 'back', 'the',
           'ashi', 'sankaku', 'saddle', 'kids', 'teen', 'adult', 'masters', 'wrestler', 'grappler', 'judoka', 'sambo', 'judo', 'wrestling'}


def known_ids():
    known = set(); sources = Counter()
    names = {'metadata.json', 'sources.json', 'inventory.json', 'source_manifest.json', 'discovery.json', 'local_sources_D.json'}
    for base in (ROOT/'data', ROOT/'tools/two_athlete/output'):
        if not base.exists(): continue
        for p in base.rglob('*.json'):
            if 'heel_youtube_collect_v75' in p.parts: continue
            if p.name not in names and p.parent.name != 'metadata': continue
            try: info = read(p)
            except (ValueError, OSError): continue
            ids = old.ids_in(info)
            if p.parent.name == 'metadata' and isinstance(info, dict) and old.VIDEO_ID.fullmatch(str(info.get('id', ''))): ids.add(info['id'])
            if ids: known |= ids; sources['json'] += 1
    url = re.compile(r'(?:youtube\.com/watch\?v=|youtu\.be/|youtube\.com/shorts/)([A-Za-z0-9_-]{11})')
    for p in (ROOT/'docs').glob('*.md'):
        if p.name.endswith('_v75.md'): continue
        found = set(url.findall(p.read_text(encoding='utf-8', errors='replace')))
        if found: known |= found; sources['md'] += 1
    return known, sources


def prepare(out):
    if (out/'plan.json').exists(): print('plan exists'); return
    for n in ('search', 'metadata', 'sources', 'retry_v73_gated'): (out/n).mkdir(parents=True, exist_ok=True)
    known, sources = known_ids()
    write(out/'plan.json', dict(schema='heel-youtube-collect-v75',
        research_topic='off-the-shelf RTMO->RTMW knee/ankle position vs athlete-ownership errors by occlusion in single-camera BJJ leg entanglements',
        queries=QUERIES, cc_queries=CC_QUERIES, results_per_query=LIMIT, cc_results_per_query=CC_LIMIT,
        metadata_limit=METADATA_LIMIT, max_file_bytes=FILE_LIMIT, max_total_bytes=TOTAL_LIMIT, max_duration_s=MAX_DURATION,
        channel_download_cap=CHANNEL_CAP, format=FORMAT, known_ids=sorted(known), known_id_sources=dict(sources),
        retry_ids=RETRY_IDS, code_sha256=sha(Path(__file__)), created_utc=datetime.now(timezone.utc).isoformat(),
        download_rule='CC license in metadata only; others link+metadata', no_login=True, no_access_bypass=True,
        titles_are_not_labels=True))
    print(dict(prepared=True, queries=len(QUERIES)+len(CC_QUERIES), known_ids=len(known), sources=dict(sources)), flush=True)


def search(out):
    plan = read(out/'plan.json'); known = set(plan['known_ids'])
    tasks = [(c, q, False) for c, q in QUERIES]+[(c, q, True) for c, q in CC_QUERIES]
    def one(i):
        c, q, cc = tasks[i]; p = out/'search'/f'{i:03d}.json'; e = p.with_name(f'{i:03d}_error.json')
        if p.exists() or e.exists(): return
        try:
            target = ('https://www.youtube.com/results?'+urlencode(dict(search_query=q, sp='EgIwAQ=='))) if cc else f'ytsearch{LIMIT}:{q}'
            raw = old.command(ROOT, '--flat-playlist', '--playlist-end', str(CC_LIMIT if cc else LIMIT), '--dump-single-json', target, timeout=240)
            entries = [{k: x.get(k) for k in old.FIELDS} for x in raw.get('entries', []) if isinstance(x, dict)]
            write(p, dict(category=c, query=q, cc_filter=cc, entries=entries, observed_utc=datetime.now(timezone.utc).isoformat()))
        except (ValueError, subprocess.TimeoutExpired) as ex:
            write(e, dict(query=q, error=str(ex)[-600:], no_access_bypass=True))
        print(dict(query=i+1, total=len(tasks), ok=p.exists()), flush=True)
    with ThreadPoolExecutor(4) as pool: list(pool.map(one, range(len(tasks))))
    rows = {}; hits = 0
    for i, (c, q, cc) in enumerate(tasks):
        p = out/'search'/f'{i:03d}.json'
        if not p.exists(): continue
        for x in read(p)['entries']:
            ident = x.get('id')
            if not old.VIDEO_ID.fullmatch(str(ident or '')): continue
            hits += 1
            r = rows.setdefault(ident, dict(x, id=ident, webpage_url='https://www.youtube.com/watch?v='+ident, query_strata=[],
                queries=[], cc_filter_hit=False, previously_known=ident in known))
            if c not in r['query_strata']: r['query_strata'].append(c)
            if q not in r['queries']: r['queries'].append(q)
            r['cc_filter_hit'] |= cc
    new = [r for r in rows.values() if not r['previously_known']]
    for r in new:
        r['relevance_group'], r['relevance_reason'] = relevance(r, r['query_strata'])
    write(out/'discovery.json', dict(candidates=list(rows.values()), query_total=len(tasks),
        query_successes=sum((out/'search'/f'{i:03d}.json').exists() for i in range(len(tasks))), raw_hits=hits,
        unique_ids=len(rows), new_ids=len(new), relevant_new_title_screen=sum(bool(r['relevance_group']) for r in new)))
    print(dict(unique=len(rows), new=len(new), relevant=sum(bool(r['relevance_group']) for r in new), hits=hits), flush=True)


def metadata(out):
    d = read(out/'discovery.json')
    chosen = [r for r in d['candidates'] if not r['previously_known'] and r.get('relevance_group')]
    # CC-filter hits first (only they can become files), then leg-entanglement before comparison
    chosen.sort(key=lambda r: (not r['cc_filter_hit'], r['relevance_group'] != 'leg_entanglement', -len(r['query_strata'])))
    chosen = chosen[:METADATA_LIMIT]
    # after an HTTP 429 / bot check: single worker, pause between requests, stop on repeated throttling (no cookies, no workaround)
    import time
    done = 0; throttled = 0
    for r in chosen:
        ident = r['id']; p = out/'metadata'/(ident+'.json'); e = out/'metadata'/(ident+'_error.json')
        if p.exists() or e.exists(): continue
        try:
            raw = old.command(ROOT, '--skip-download', '--dump-single-json', 'https://www.youtube.com/watch?v='+ident, timeout=120)
            if raw.get('id') != ident: raise ValueError('Response ID mismatch')
            write(p, dict({k: raw.get(k) for k in FIELDS}, observed_utc=datetime.now(timezone.utc).isoformat(),
                cc_signal='creative commons' in str(raw.get('license') or '').lower()))
            throttled = 0
        except (ValueError, subprocess.TimeoutExpired) as ex:
            text = str(ex)
            if '429' in text or 'not a bot' in text:
                throttled += 1
                print(dict(throttled=ident, consecutive=throttled), flush=True)
                if throttled >= 3: print(dict(stopped_rate_limited=True, done=done)); break
                time.sleep(60); continue
            write(e, dict(video_id=ident, error=text[-600:], downloaded=False, no_access_bypass=True))
        done += 1
        if done % 50 == 0: print(dict(metadata=done, total=len(chosen)), flush=True)
        time.sleep(4)
    print(dict(metadata_requested=len(chosen), ok=len([p for p in (out/'metadata').glob('*.json') if not p.name.endswith('_error.json')])), flush=True)


def fetch(ident, folder, meta, limit_bytes):
    """One plain public download attempt (no cookies, no login); writes receipt or error, never deletes."""
    folder.mkdir(parents=True, exist_ok=True)
    source = folder/'source.mp4'; receipt = folder/'receipt.json'; error = folder/'error.json'
    if receipt.exists(): return read(receipt)
    if error.exists(): return None
    try:
        raw = old.command(ROOT, '--no-progress', '--no-overwrites', '--max-filesize', str(limit_bytes), '--fragment-retries', '3',
            '-f', FORMAT, '-o', source, '--print-json', 'https://www.youtube.com/watch?v='+ident, timeout=900)
        if raw['id'] != ident or raw.get('channel_id') != meta.get('channel_id') or 'creative commons' not in str(raw.get('license') or '').lower():
            raise ValueError('Publisher/license changed or not CC at download time')
        if not source.is_file() or not 0 < source.stat().st_size <= limit_bytes: raise ValueError('Absent or oversized download')
        pr = subprocess.run([str(ROOT/'tools/ffmpeg/bin/ffprobe.exe'), '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(source)],
                            capture_output=True, text=True, timeout=60)
        if pr.returncode: raise ValueError('File probe failed')
        probe = json.loads(pr.stdout); videos = [s for s in probe['streams'] if s['codec_type'] == 'video']
        if len(videos) != 1 or not 1 <= float(probe['format']['duration']) <= MAX_DURATION+5: raise ValueError('Invalid stream/duration')
        write(folder/'probe.json', probe); write(folder/'metadata.json', {k: raw.get(k) for k in FIELDS})
        r = dict(video_id=ident, source_sha256=sha(source), bytes=source.stat().st_size, duration_s=float(probe['format']['duration']),
            width=videos[0]['width'], height=videos[0]['height'], source_url='https://www.youtube.com/watch?v='+ident,
            license_signal=raw.get('license'), channel=raw.get('channel'), channel_id=raw.get('channel_id'),
            audio_available=any(s['codec_type'] == 'audio' for s in probe['streams']), single_camera_verified=False,
            two_athletes_verified=False, leg_entanglement_verified=False, human_truth=False, used_for_training=False,
            public_redistribution_cleared=False, no_access_bypass=True, observed_utc=datetime.now(timezone.utc).isoformat())
        write(receipt, r); return r
    except (ValueError, KeyError, subprocess.TimeoutExpired) as ex:
        if '429' in str(ex) or 'not a bot' in str(ex):
            write(folder/'throttled.json', dict(video_id=ident, error=str(ex)[-600:], no_access_bypass=True))
            raise SystemExit('rate limited by YouTube; stopping without workaround')
        write(error, dict(video_id=ident, error=str(ex)[-600:], partial_file_exists=source.with_suffix('.mp4.part').exists() or source.exists(),
                          no_access_bypass=True, used_for_training=False))
        return None


def used_bytes(out):
    return sum(read(p)['bytes'] for p in list((out/'sources').glob('*/receipt.json'))+list((out/'retry_v73_gated').glob('*/receipt.json')))


def retry(out):
    """Fresh 720p download of v73 incomplete CC videos into the v75 folder; v73 files are left untouched."""
    for ident in RETRY_IDS:
        meta = read(V73_GATED/'metadata'/(ident+'.json'))
        if not meta.get('cc_signal'): print(dict(skip_not_cc=ident)); continue
        if used_bytes(out)+400*1024*1024 > TOTAL_LIMIT: print('total cap reached'); break
        r = fetch(ident, out/'retry_v73_gated'/ident, meta, 400*1024*1024)
        print(dict(retry=ident, ok=bool(r), bytes=r and r['bytes']), flush=True)


def acquire(out):
    d = read(out/'discovery.json'); rows = []
    for r in d['candidates']:
        p = out/'metadata'/(r['id']+'.json')
        if r['previously_known'] or not p.exists(): continue
        m = read(p)
        if not m.get('cc_signal') or m.get('age_limit') or m.get('availability') not in (None, 'public', 'unlisted'): continue
        group, _ = relevance(m, r['query_strata'])
        if not group: continue
        rows.append((group, m))
    # leg-entanglement first; comparison capped to roughly a fifth of files; round-robin across channels
    leg = [m for g, m in rows if g == 'leg_entanglement']; comp = [m for g, m in rows if g == 'comparison']
    order = []; per = Counter()
    for pool, cap in ((leg, CHANNEL_CAP), (comp, 2)):
        for level in range(1, cap+1):
            for m in pool:
                ch = m.get('channel_id') or m['id']
                if m['id'] in {x['id'] for x in order} or per[ch] >= level: continue
                order.append(m); per[ch] += 1
    comp_budget = max(8, len([m for m in order if m in leg])//4); comp_used = 0
    for m in order:
        is_comp = m in comp
        if is_comp and comp_used >= comp_budget: continue
        total = used_bytes(out)
        if total+FILE_LIMIT > TOTAL_LIMIT: print(dict(total_cap_reached=total)); break
        r = fetch(m['id'], out/'sources'/m['id'], m, FILE_LIMIT)
        comp_used += is_comp
        import time; time.sleep(5)
        print(dict(download=m['id'], ok=bool(r), total_bytes=used_bytes(out)), flush=True)


def clean(v):
    return str(v or '').replace('|', '/').replace('[', '(').replace(']', ')').replace('\n', ' ').replace('<', '(').replace('>', ')')


def finalize(out, doc):
    plan = read(out/'plan.json'); d = read(out/'discovery.json'); rows = []
    for r in d['candidates']:
        if r['previously_known']: continue
        r = dict(r); p = out/'metadata'/(r['id']+'.json')
        r['metadata_verified'] = p.exists(); r['metadata_failed'] = (out/'metadata'/(r['id']+'_error.json')).exists()
        if p.exists():
            m = read(p); r.update({k: m.get(k) for k in FIELDS}); r['cc_signal'] = m['cc_signal']
            r['relevance_group'], r['relevance_reason'] = relevance(r, r['query_strata'])
        else: r['cc_signal'] = False
        rec = out/'sources'/r['id']/'receipt.json'
        r['local_source'] = str(rec.parent/'source.mp4') if rec.exists() else None
        r['download_failed'] = (out/'sources'/r['id']/'error.json').exists() and not rec.exists()
        r['flags'] = flags(r); r['candidate_timestamps'] = timestamps(r); r['dup_key'] = dup_key(r.get('title'))
        rows.append(r)
    rel = [r for r in rows if r.get('relevance_group')]
    groups = defaultdict(list)
    for r in rel:
        if r['dup_key']: groups[r['dup_key']].append(r)
    dup_groups = {k: v for k, v in groups.items() if len(v) > 1 and len({x.get('channel_id') for x in v}) >= 1 and len(v) <= 12}
    for k, v in dup_groups.items():
        for r in v: r['possible_duplicate_group'] = k
    channels = Counter(r.get('channel') or '?' for r in rel)
    files = [r for r in rel if r['local_source']]
    receipts = {r['id']: read(out/'sources'/r['id']/'receipt.json') for r in files}
    retries = {i: (read(out/'retry_v73_gated'/i/'receipt.json') if (out/'retry_v73_gated'/i/'receipt.json').exists() else
                   read(out/'retry_v73_gated'/i/'error.json') if (out/'retry_v73_gated'/i/'error.json').exists() else None) for i in RETRY_IDS}
    retry_ok = {i: v for i, v in retries.items() if v and 'source_sha256' in v}
    s = dict(search_queries=d['query_total'], search_successes=d['query_successes'], raw_search_hits=d['raw_hits'],
        unique_video_ids=d['unique_ids'], previously_known_excluded=d['unique_ids']-d['new_ids'], new_video_ids=d['new_ids'],
        relevance_screened_new=len(rel), leg_entanglement_candidates=sum(r['relevance_group'] == 'leg_entanglement' for r in rel),
        comparison_candidates=sum(r['relevance_group'] == 'comparison' for r in rel),
        relevant_total_duration_s=int(sum(r.get('duration') or 0 for r in rel)),
        metadata_verified=sum(r['metadata_verified'] for r in rel), metadata_failures=sum(r['metadata_failed'] for r in rel),
        cc_signaled=sum(r['cc_signal'] for r in rel), cc_files_downloaded=len(files),
        cc_files_leg=sum(r['relevance_group'] == 'leg_entanglement' for r in files),
        cc_files_comparison=sum(r['relevance_group'] == 'comparison' for r in files),
        cc_files_bytes=sum(x['bytes'] for x in receipts.values()), cc_files_duration_s=round(sum(x['duration_s'] for x in receipts.values()), 1),
        download_failures=sum(r['download_failed'] for r in rel),
        v73_retry_attempted=sum(v is not None for v in retries.values()), v73_retry_success=len(retry_ok),
        v73_retry_bytes=sum(v['bytes'] for v in retry_ok.values()), v73_retry_duration_s=round(sum(v['duration_s'] for v in retry_ok.values()), 1),
        total_cap_bytes=TOTAL_LIMIT, per_file_cap_bytes=FILE_LIMIT, relevant_channels=len(channels),
        possible_duplicate_groups=len(dup_groups), flag_referee_likely=sum('referee_likely' in r['flags'] for r in rel),
        flag_background_people_possible=sum('background_people_possible' in r['flags'] for r in rel),
        flag_edited_or_compilation=sum('edited_or_compilation' in r['flags'] for r in rel),
        flag_instructional_demo=sum('instructional_demo' in r['flags'] for r in rel), scene_verified=0, human_labels=0)
    write(out/'inventory.json', dict(schema='heel-youtube-collect-v75-inventory', summary=s, candidates=rows,
        duplicate_groups={k: [r['id'] for r in v] for k, v in dup_groups.items()}, retries=retries, titles_are_not_labels=True))
    cols = ('id', 'webpage_url', 'title', 'channel', 'channel_id', 'duration', 'upload_date', 'license', 'cc_signal', 'relevance_group',
            'query_strata', 'flags', 'possible_duplicate_group', 'candidate_timestamps', 'local_source', 'metadata_verified')
    with open(out/'candidates_v75.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(cols)
        for r in sorted(rel, key=lambda r: (r['relevance_group'], not r['local_source'], not r['cc_signal'], r.get('channel') or '')):
            w.writerow([('; '.join(r.get(c) or []) if isinstance(r.get(c), list) else r.get(c)) for c in cols])
    strata = Counter(c for r in rel for c in r['query_strata'])
    L = ['# v75: 다리 얽힘(leg entanglement) 유튜브 영상 수집 결과', '',
        f"작성: {datetime.now().strftime('%Y-%m-%d')} · 코드 `tools/two_athlete/heel_youtube_collect_v75.py` · 출력 `data/derived/two_athlete/heel_youtube_collect_v75/`", '',
        '연구 주제: 단일 카메라 주짓수 다리 얽힘 장면에서 기성 포즈 추정(RTMO→RTMW)의 무릎·발목 위치 오차와 선수 소유권(어느 선수의 관절인가) 오류를 가림 수준별로 평가. 힐훅은 하위 조건, 비관절기 그래플링은 비교군.', '',
        '## 실제 수집 수치', '',
        '| 항목 | 값 |', '| --- | ---: |']
    names = dict(search_queries='검색 질의 수', search_successes='성공한 검색', raw_search_hits='검색 결과 총 건수(중복 포함)',
        unique_video_ids='고유 영상 ID', previously_known_excluded='기존(v49/v73 등) 목록과 겹쳐 제외', new_video_ids='새 영상 ID',
        relevance_screened_new='제목·설명 기준 관련 후보(새 ID)', leg_entanglement_candidates='└ 다리 얽힘/하체 관절기 후보',
        comparison_candidates='└ 비교군(비관절기 그래플링) 후보', relevant_total_duration_s='관련 후보 총 길이(초)',
        metadata_verified='상세 메타데이터 확인', metadata_failures='메타데이터 조회 실패', cc_signaled='CC 라이선스 표시',
        cc_files_downloaded='CC 파일 다운로드 성공', cc_files_leg='└ 다리 얽힘', cc_files_comparison='└ 비교군',
        cc_files_bytes='다운로드 용량(바이트)', cc_files_duration_s='다운로드 총 길이(초)', download_failures='다운로드 실패',
        v73_retry_attempted='v73 미완료 재시도', v73_retry_success='└ 성공', v73_retry_bytes='└ 용량(바이트)', v73_retry_duration_s='└ 길이(초)',
        total_cap_bytes='총 용량 상한(바이트, 4 GiB)', per_file_cap_bytes='파일당 상한(바이트, 250 MiB)', relevant_channels='관련 후보 채널 수',
        possible_duplicate_groups='중복/재업로드 의심 그룹', flag_referee_likely='표시: 심판 있을 가능성(대회)',
        flag_background_people_possible='표시: 배경 인물 가능성', flag_edited_or_compilation='표시: 편집/모음 영상',
        flag_instructional_demo='표시: 교습(시범) 영상', scene_verified='장면 직접 확인', human_labels='사람 정답')
    L += [f'| {names.get(k, k)} | {v:,} |' if isinstance(v, int) else f'| {names.get(k, k)} | {v} |' for k, v in s.items()]
    L += ['', '검색 범주별 관련 후보 수(한 영상이 여러 범주에 들어갈 수 있음): '+', '.join(f'{k} {v}' for k, v in strata.most_common()), '',
        '## 규칙과 해석 주의', '',
        '- 파일은 다운로드 시점 메타데이터가 Creative Commons인 영상만 받았다(720p 이하, 파일당 250 MiB, 총 4 GiB 상한). 그 외는 링크+메타데이터 후보로만 기록했다.',
        '- 로그인·쿠키·연령/접근 제한 우회는 하지 않았다. 연령 제한·비공개 영상은 받지 않았다. 실패는 error.json으로 남겼다.',
        '- 기존 결과(v49/v73 등)는 수정·삭제하지 않았다. v73 미완료 영상은 v73 폴더를 건드리지 않고 v75 폴더에 새로 받았다.',
        '- 관련성·표시(심판/배경 인물/편집)는 제목·설명 키워드 기반 추정이다. 실제 두 선수·단일 카메라·다리 얽힘 여부는 아직 화면으로 확인하지 않았다.',
        '- 중복 의심 그룹은 "A vs B" 이름 쌍이나 정규화한 제목이 같은 경우다. 다른 채널끼리 묶이면 재업로드 가능성이 높다. 같은 채널 그룹은 같은 이벤트/시리즈일 수 있다.',
        f"- 상세 메타데이터(라이선스 포함)는 {s['metadata_verified']:,}개만 확인했다. CC 필터 검색 결과(416개)를 먼저 조회했고, 나머지 일반 검색 후보 조회 중 YouTube가 HTTP 429/봇 확인을 반환해 즉시 중단했다(쿠키·우회 미사용; 해당 실패 기록 821개는 `_ratelimited_attempt1_20261008/`에 보존). 나머지 {s['relevance_screened_new']-s['metadata_verified']-s['metadata_failures']:,}개는 검색 결과의 제목·채널·길이만 있는 링크 후보(라이선스 미확인)다.",
        f"- CC 표시 {s['cc_signaled']}개 중 다운로드 시도는 {s['cc_files_downloaded']+s['download_failures']}개다. 채널 쏠림(JiuJitsuCampSJC 45, DanTheWolfman 36, Bjj Freaks 28개 등)을 막으려고 채널당 4개(비교군은 2개, 전체의 약 1/5)로 제한했기 때문이다. 4 GiB 상한에는 도달하지 않았다(재시도 포함 {(s['cc_files_bytes']+s['v73_retry_bytes'])/1e9:.2f} GB 사용). 실패 {s['download_failures']}개는 모두 HTTP 403이며 재시도하지 않았다.",
        f"- 기존 ID 제외 목록: {len(plan['known_ids']):,}개 (data/ 아래 inventory·discovery·metadata JSON {plan['known_id_sources'].get('json', 0)}개 + docs/*.md {plan['known_id_sources'].get('md', 0)}개에서 추출).", '',
        '## v73 gated 미완료 다운로드 재시도', '',
        '| ID | v73 상태 | v75 결과 |', '| --- | --- | --- |']
    for i in RETRY_IDS:
        v73 = read(V73_GATED/'sources'/i/'error.json')['error'].strip().splitlines()[-1][:70]
        v = retries[i]
        res = f"성공 {v['bytes']/1e6:.0f} MB, {v['duration_s']:.0f}초, {v['height']}p" if v and 'source_sha256' in v else ('실패: '+v['error'].strip().splitlines()[-1][:80] if v else '미시도')
        L.append(f'| [{i}](https://www.youtube.com/watch?v={i}) | {clean(v73)} (.part만 존재) | {clean(res)} |')
    L += ['', 'v73 원본 폴더의 .part 파일은 그대로 두었다. 재시도 파일은 `retry_v73_gated/<ID>/source.mp4`.', '',
        '## 다운로드된 CC 파일', '', '| 영상 | 채널 | 초 | 그룹 | 표시 |', '| --- | --- | ---: | --- | --- |']
    for r in sorted(files, key=lambda r: (r['relevance_group'], r.get('channel') or '')):
        L.append(f"| [{clean(r.get('title'))[:70]}]({r['webpage_url']}) | {clean(r.get('channel'))} | {r.get('duration')} | {r['relevance_group']} | {', '.join(r['flags'])} |")
    L += ['', '## 중복/재업로드 의심 그룹', '']
    for k, v in sorted(dup_groups.items(), key=lambda kv: -len(kv[1]))[:60]:
        chs = {x.get('channel') for x in v}
        L.append(f"- `{clean(k)}` ({len(v)}개, 채널 {len(chs)}개{' — 다른 채널 간: 재업로드 의심' if len(chs) > 1 else ''}): "+', '.join(f"[{x['id']}]({x['webpage_url']})" for x in v))
    L += ['', '## 관련 후보가 많은 채널(이벤트/시리즈 묶음 확인용)', '']
    L += [f'- {clean(c)}: {n}' for c, n in channels.most_common(30)]
    leg = sorted([r for r in rel if r['relevance_group'] == 'leg_entanglement'], key=lambda r: (not r['local_source'], not r['cc_signal'], not r['metadata_verified'], r.get('channel') or ''))
    L += ['', f'## 다리 얽힘 후보 (전체 {len(leg)}개 중 상위 250개; 전체는 `candidates_v75.csv`)', '',
          '| # | 영상 | 채널 | 초 | 라이선스 | 파일 | 표시 | 후보 시점 |', '| ---: | --- | --- | ---: | --- | --- | --- | --- |']
    for i, r in enumerate(leg[:250], 1):
        lic = 'CC' if r['cc_signal'] else ('표준' if r['metadata_verified'] else '미확인')
        L.append(f"| {i} | [{clean(r.get('title'))[:70]}]({r['webpage_url']}) | {clean(r.get('channel'))[:30]} | {r.get('duration')} | {lic} | {'있음' if r['local_source'] else '링크'} | {', '.join(r['flags'])} | {clean('; '.join(r['candidate_timestamps']))[:80]} |")
    L += ['', '## 다음 단계', '',
        '1. 다운로드된 CC 파일부터 두 선수·단일 카메라·다리 얽힘 구간을 화면으로 확인하고, 심판/배경 인물/편집 구간을 분리한다.',
        '2. 중복 의심 그룹과 같은 채널·이벤트를 하나의 독립 그룹으로 묶어 평가 분할 시 누수를 막는다.',
        '3. 가림 수준(무릎/발목 보임·부분 가림·완전 가림)과 관절 소유권 정답을 만든 뒤 RTMO→RTMW 기성 출력의 위치/소유권 오류를 측정한다.',
        '4. 표준 라이선스 후보는 링크로만 쓰고, 논문 그림·공개 데이터에 쓰려면 권리자 허락을 따로 받는다.', '',
        '[YouTube 라이선스 안내](https://support.google.com/youtube/answer/2797468?hl=en)', '']
    raw = '\n'.join(L).encode('utf-8')
    if doc.exists(): raise ValueError(f'{doc} already exists; not overwriting')
    doc.write_bytes(raw); (out/'report.md').write_bytes(raw)
    print(s, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=ROOT/'data/derived/two_athlete/heel_youtube_collect_v75')
    p.add_argument('--doc', type=Path, default=ROOT/'docs/heel_youtube_collection_v75.md')
    p.add_argument('--action', required=True, choices=('prepare', 'search', 'metadata', 'retry', 'acquire', 'finalize'))
    a = p.parse_args()
    {'prepare': lambda: prepare(a.output), 'search': lambda: search(a.output), 'metadata': lambda: metadata(a.output),
     'retry': lambda: retry(a.output), 'acquire': lambda: acquire(a.output), 'finalize': lambda: finalize(a.output, a.doc)}[a.action]()
