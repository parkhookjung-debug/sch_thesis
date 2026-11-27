"""Explicit pre-download relevance screening, separate from frozen broad search."""
import argparse
from pathlib import Path
import unicodedata
from heel_setup_geometry_probe_v1 import read,sha,write
from small_expert_review_install_v1 import copy_checked
import heel_youtube_bulk_v73 as bulk


def normalized(value):
    text=''.join(c for c in unicodedata.normalize('NFKD',str(value or '').casefold()) if not unicodedata.combining(c))
    return unicodedata.normalize('NFC',text)


def relevance(row):
    if not bulk.topic_eligible(row): return False,'duration or basic title exclusion'
    title=normalized(row.get('title'))
    if any(w in title for w in ('karate','kudo','boxing','boxkunedo','headlock','neck lock','shoulder neck','foot sweep','underhook spar','keylock','clinch','head lock','genius','black card','bouldering','rock climbing')):
        return False,'non-lower BJJ / other discipline / interview title'
    lower=('heel hook','heelhook','leg lock','leglock','ankle lock','foot lock','footlock','kneebar','knee bar',
           'toe hold','toehold','ashi','sankaku','saddle','50/50','50 50','50-50','calcanhar','chave de pe',
           '힐훅','하체','발목','gancho de talon')
    if any(w in title for w in lower): return True,'lower-limb title candidate; motion not verified'
    context=' '.join(normalized(row.get(n)) for n in ('title','description','channel'))
    domain=any(w in context for w in ('bjj','jiu jitsu','jiu-jitsu','jiujitsu','grappl','adcc','주짓수','nogi','no gi','no-gi'))
    action=any(w in title for w in (' vs ',' vs. ',' x ','sparring','rolling','roll ','flow roll','round','guard','tournament','submission','final','adcc','스파링','treino','luta'))
    return (True,'BJJ interaction/context candidate; lower action not verified') if domain and action else (False,'no clear relevant title/context evidence')


def prepare(source,out):
    original=bulk.check(source)
    if (out/'plan.json').exists(): return check(source,out)
    out.mkdir(parents=True,exist_ok=True)
    for n in ('search','metadata','sources'): (out/n).mkdir(exist_ok=True)
    discovered=read(source/'discovery.json'); kept=[]; excluded=[]
    used=set(discovered['metadata_selection'])
    for entry in discovered['candidates']:
        if entry['previously_discovered']: continue
        row=dict(entry); path=source/'metadata'/(row['id']+'.json')
        if path.exists(): row.update({k:v for k,v in read(path).items() if k not in ('cc_signal','observed_utc')})
        keep,reason=relevance(row)
        if not keep:
            excluded.append(dict(id=row['id'],title=row.get('title'),reason=reason)); continue
        row['relevance_reason']=reason; kept.append(row)
        if path.exists(): copy_checked(path,out/'metadata'/path.name)
    kept.sort(key=lambda r:('lower-limb' not in r['relevance_reason'],not r['cc_filter_hit'],r['id']))
    extra=bulk.metadata_choices([r for r in kept if r['id'] not in used])[:48]
    write(out/'plan.json',dict(original,schema='heel-youtube-relevance-v73',queries=[],cc_queries=[],
        metadata_budget=112,gate_code_sha256=sha(Path(__file__)),
        parent_plan_sha256=sha(source/'plan.json'),parent_discovery_sha256=sha(source/'discovery.json'),
        related_title_is_not_scene_truth=True,extra_metadata_limit=48))
    write(out/'discovery.json',dict(candidates=kept,metadata_selection=extra,excluded=excluded,
        query_successes=discovered['query_successes'],query_total=discovered['query_total'],raw_hits=discovered['raw_hits'],
        raw_new_ids=sum(not r['previously_discovered'] for r in discovered['candidates']),
        relevance_new_ids=len(kept),scene_verified=0,title_is_truth=False))
    print(dict(related_new_candidates=len(kept),excluded_new_candidates=len(excluded),extra_metadata=len(extra)),flush=True)


def check(source,out):
    bulk.check(source); p=bulk.check(out)
    if p['gate_code_sha256']!=sha(Path(__file__)) or p['parent_plan_sha256']!=sha(source/'plan.json') or p['parent_discovery_sha256']!=sha(source/'discovery.json'):
        raise ValueError('Gate provenance changed')
    return p


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--action',required=True,choices=('prepare','metadata','acquire','finalize'));a=p.parse_args()
    if a.action=='prepare':prepare(a.source,a.output)
    else:
        check(a.source,a.output)
        if a.action=='metadata':bulk.old.metadata(Path('D:/Assign/JIUJITSU'),a.output)
        elif a.action=='acquire':bulk.acquire(Path('D:/Assign/JIUJITSU'),a.output)
        else:bulk.finalize(a.output)
        check(a.source,a.output)
