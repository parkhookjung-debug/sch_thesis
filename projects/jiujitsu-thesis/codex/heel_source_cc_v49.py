"""Additional public CC-filter search; filters are not substitutes for licenses."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
from urllib.parse import urlencode

from heel_source_search_v49 import (command, FIELDS, VIDEO_ID, choose_metadata, verify,
    metadata, acquire)
from heel_setup_geometry_probe_v1 import read, sha, write
from small_expert_review_install_v1 import copy_checked

QUERIES = [('heel', 'heel hook bjj'), ('heel', 'inside heel hook jiu jitsu'),
    ('entanglement', 'ashi garami bjj'), ('entanglement', '50 50 jiu jitsu'),
    ('other_foot', 'straight ankle lock bjj'), ('other_foot', 'toe hold bjj'),
    ('other_foot', 'kneebar bjj'), ('sparring', 'bjj leg lock sparring'),
    ('sparring', 'no gi jiu jitsu rolling'), ('competition', 'heel hook bjj match'),
    ('heel', '주짓수 힐훅'), ('other_foot', 'jiu jitsu chave de pe')]


def search(root, parent, out):
    old = verify(parent); out.mkdir(parents=True, exist_ok=True)
    for name in ('search', 'metadata', 'sources'): (out/name).mkdir(exist_ok=True)
    plan = dict(old, queries=QUERIES, metadata_budget=60, download_budget=24,
        cc_filter_is_only_discovery_signal=True, cc_code_sha256=sha(Path(__file__)),
        original_search_plan_sha256=sha(parent/'plan.json'))
    write(out/'plan.json', plan); rows = {}
    for index, (category, query) in enumerate(QUERIES):
        p = out/'search'/f'{index:02d}.json'; error = out/'search'/f'{index:02d}_error.json'
        url = 'https://www.youtube.com/results?'+urlencode(dict(search_query=query, sp='EgIwAQ=='))
        if not p.exists() and not error.exists():
            try:
                raw = command(root, '--flat-playlist', '--playlist-end', '20', '--dump-single-json', url)
                entries = [{k: e.get(k) for k in FIELDS} for e in raw.get('entries', []) if isinstance(e, dict) and VIDEO_ID.fullmatch(str(e.get('id', '')))]
                write(p, dict(query=query, stratum=category, query_url=url, entries=entries,
                    observed_utc=datetime.now(timezone.utc).isoformat(), cc_license_not_yet_verified=True))
            except (ValueError, subprocess.TimeoutExpired) as e:
                write(error, dict(query=query, error=str(e), no_bypass=True))
        if p.exists():
            for e in read(p)['entries']:
                ident = e['id']
                if ident not in rows:
                    rows[ident] = dict(e, webpage_url='https://www.youtube.com/watch?v='+ident,
                        query_strata=[], queries=[], previously_discovered=ident in old['known_ids'],
                        prior_local_file=ident in old['local_ids'], scene_verified=False,
                        two_athletes_verified=False, single_camera_verified=False, human_truth=False,
                        source_group_status='pending_original_session_audit', used_for_training=False)
                if category not in rows[ident]['query_strata']: rows[ident]['query_strata'].append(category)
                rows[ident]['queries'].append(query)
        print(dict(CC_query=index+1, total=len(QUERIES), unique_candidates=len(rows)), flush=True)
    candidates = list(rows.values()); selection = choose_metadata(candidates, 60)
    for ident in selection:
        p = parent/'metadata'/(ident+'.json')
        if p.exists(): copy_checked(p, out/'metadata'/(ident+'.json'))
    write(out/'discovery.json', dict(candidates=candidates, metadata_selection=selection,
        unique_videos=len(candidates), new_ids=sum(not r['previously_discovered'] for r in candidates),
        query_successes=sum((out/'search'/f'{i:02d}.json').exists() for i in range(len(QUERIES))),
        duplicate_search_hits=sum(len(r['queries'])-1 for r in candidates), independent_sources_verified=0,
        search_filter_is_not_license=True, actual_downloads=0))
    verify(parent); verify(out)
    print(dict(CC_search_complete=True, unique_candidates=len(candidates), metadata_selected=len(selection)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--action', choices=['search', 'metadata', 'acquire'], required=True)
    p.add_argument('--root', type=Path, default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--parent', type=Path, default=Path('output/heel_source_search_v49/finalized'))
    p.add_argument('--output', type=Path, default=Path('output/heel_source_search_v49/cc_filtered'))
    a = p.parse_args()
    if a.action == 'search': search(a.root, a.parent, a.output)
    else:
        plan = verify(a.output)
        if plan['cc_code_sha256'] != sha(Path(__file__)): raise ValueError('Sealed CC code changed')
        if a.action == 'metadata': metadata(a.root, a.output)
        else: acquire(a.root, a.output)
