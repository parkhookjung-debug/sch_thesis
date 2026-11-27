"""Pre-training provenance and positive-reference visibility audit; no relabeling."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from heel_setup_geometry_probe_v1 import read,sha,write


def run():
    root=Path('D:/Assign/JIUJITSU');base=root/'data/derived/two_athlete'
    result=base/'heel_source_result_v51';revision=read(result/'deployment_receipt.json')['revision']
    reference=read(result/revision/'reference.json');prepared=base/'heel_source_review_v50/review'
    plan=read(prepared/'data_plan.json');sources=read(prepared/'sources.json');frames=plan['frames']
    out=Path('output/heel_source_ablation_v52/audit');out.mkdir(parents=True,exist_ok=True)
    positives=[]
    for clip in reference['rows']:
        rows=[r for r in frames if r['clip']==clip['id']]
        offset=next(s['source_range'][0] for s in sources if s['id']==clip['id'])
        for seg in clip['segments']:
            if seg['label']!='heel_control_visible':continue
            samples=[]
            for fraction in (.2,.5,.8):
                target=offset+seg['start_s']+(seg['end_s']-seg['start_s'])*fraction
                f=min(rows,key=lambda r:abs(r['source_local_s']-target))
                if sha(Path(f['image']))!=f['image_sha256']:raise ValueError('RGB differs')
                samples.append(dict(f,clip_time_s=f['source_local_s']-offset))
            positives.append(dict(clip=clip['id'],segment_id=seg['id'],start_s=seg['start_s'],end_s=seg['end_s'],
                human_label=seg['label'],samples=samples,AI_audit_is_not_independent_review=True))
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',16)
    for offset in range(0,len(positives),2):
        group=positives[offset:offset+2];sheet=Image.new('RGB',(960,45+240*len(group)),'white');draw=ImageDraw.Draw(sheet)
        draw.text((8,8),'Submitted positive visibility audit | NOT revised truth',font=font,fill='black')
        for row,item in enumerate(group):
            y=50+240*row;draw.text((8,y),f"{item['clip']} | {item['start_s']:.3f}-{item['end_s']:.3f}s",font=font,fill='black')
            for col,f in enumerate(item['samples']):
                with Image.open(f['image']) as im:sheet.paste(im.convert('RGB').resize((320,180)),(col*320,y+46))
                draw.text((col*320+8,y+24),f"clip {f['clip_time_s']:.3f}s",font=font,fill='black')
        p=out/f'positive_{offset//2+1:02d}.png'
        if not p.exists():sheet.save(p)
    by_video={s['video_id']:s for s in sources};old_ids=set();old_hashes=set();old_channels=set()
    for p in (base/'heel_source_search_v49').glob('*/plan.json'):
        info=read(p);old_ids.update(info.get('local_ids',[]))
    # Exact hashes/IDs can rule out exact copies, not actor/session or reupload overlap.
    for p in (root/'data').rglob('metadata.json'):
        if 'heel_source_search_v49' in p.parts:continue
        try:m=read(p)
        except (OSError,ValueError):continue
        if m.get('id'):old_ids.add(m['id'])
        if m.get('channel_id'):old_channels.add(m['channel_id'])
        receipt=p.with_name('receipt.json')
        if receipt.exists():
            r=read(receipt)
            if r.get('source_sha256'):old_hashes.add(r['source_sha256'])
    audit=[]
    for vid,s in by_video.items():
        meta=read(base/'heel_source_search_v49/gated_acquisition/sources'/vid/'metadata.json')
        audit.append(dict(video_id=vid,source_sha256=s['source_sha256'],channel_id=meta['channel_id'],
            exact_prior_video_id_match=vid in old_ids,exact_prior_source_hash_match=s['source_sha256'] in old_hashes,
            prior_publisher_match=meta['channel_id'] in old_channels,
            original_player_gym_session_independence_verified=False,domain_verified=False,
            license_signal=meta['license'],copyright_chain_certified=False))
    write(out/'receipt.json',dict(revision=revision,positive_segments=positives,source_audit=audit,
        positive_label_changes=0,annotation_writes=0,optimizer_steps=0,independent_review=False,
        code_sha256=sha(Path(__file__)),sheets={p.name:sha(p) for p in out.glob('positive_*.png')}))
    print(dict(positive_segments=len(positives),sources=len(audit),exact_prior_matches=sum(a['exact_prior_video_id_match'] or a['exact_prior_source_hash_match'] for a in audit),annotation_writes=0),flush=True)


if __name__=='__main__':run()
