import json
from collections import Counter
O = 'D:/Assign/JIUJITSU/data/derived/two_athlete/segment_selection_v76/'
P = json.load(open(O+'proposals.json', encoding='utf-8'))
rows = {r['video_id']: r for r in P['rows']}
seg = {s['segment_id']: (r, s) for r in P['rows'] for s in r['segments']}
manual = {c['segment_id']: c for f in ('choices_round2.json', 'choices_round3.json') for c in json.load(open(O+f))}


def W(sid):
    if sid in manual:
        c = manual[sid]; return c['video_id'], c['start_s'], c['end_s'], c['round']
    r, s = seg[sid]; return r['video_id'], s['start_s'], s['end_s'], 1


def I(g, sid, cond, occ, flags, note, hh=False): return (g, sid, 'include', cond, occ, flags, note, hh)
def X(g, sid, reason): return (g, sid, 'exclude', None, None, [], reason, False)
def R(g, sid, cond, occ, flags, note): return (g, sid, 'reserve', cond, occ, flags, note, False)


D = [
 I('G01', 'AVj485qhWj4_s00', 'leg_entanglement', True, ['background_objects'], 'leg-lock demo, standing/kneeling partner, legs crossed over opponent'),
 X('G02', '7XHWpsjO-wc_s05', 'MMA standing, referee, replay overlay and cuts'),
 I('G03', '9BMtEhaHxTA_s00', 'leg_entanglement', True, [], 'seated leg-lock demo, heavy leg crossing'),
 I('G04', 'EwEwgkduZrw_s02', 'comparison', True, [], 'gi closed guard demo (no leg lock)'),
 I('G05', 'yHrFgv922Qc_s01', 'leg_entanglement', True, ['background_people', 'logo_overlay'], 'footlock from De La Riva, overhead camera; round-1 segment CQN742askkE_s02 rejected (camera change)'),
 R('G06', 'HLSa9ggMD-8_s02', 'comparison', True, ['referee', 'background_people', 'handheld_blur'], 'low-quality handheld competition; reserve'),
 X('G07', 'j_e-4SRIXMg_s03', 'minors in alternate segment and cuts in both segments'),
 I('G08', 'QjSnZoAgpsE_s00', 'comparison', True, ['referee', 'background_people', 'competition'], 'NAGA women no-gi match, top control/back'),
 I('G09', 'M4vogUgH224_s04', 'comparison', True, ['caption_overlay'], 'no-gi guard pass demo'),
 I('G10', 'mO98kERR_EA_s01', 'leg_entanglement', True, [], 'ankle-lock setups, standing-to-ground, single fixed camera'),
 I('G11', 'TyMzzFlP3kg_s00', 'leg_entanglement', True, [], 'straight foot lock setup from half guard (gi)'),
 X('G12', 'u9ZWy-dGOuU_s00', 'wrestling class, crowd of youths, standing'),
 I('G13', 'D2-4gsuLkfQ_s00_trim2', 'leg_entanglement', True, ['subtitle_overlay'], 'leg lock from half guard (gi); still-photo video ulBgtQbW15M and talking-head part excluded'),
 I('G15', '0fg7T1xRK2I_s00', 'leg_entanglement', True, ['background_people', 'handheld_camera'], 'rolling kneebar (gi), other pairs training in background'),
 R('G16', '14_2k4kYCzI_s03', 'comparison', True, ['small_subjects'], 'mount escape demo, distant camera; reserve (comparison quota)'),
 I('G17', '1utc45rMi4I_s01', 'comparison', True, [], 'gi top position/armbar demo; round-1 segment had a cut'),
 X('G18', '3Br3gMtd8A4_s00', 'video game footage'),
 I('G19', '3mQFNEL-qRY_s00', 'leg_entanglement', True, ['background_people', 'handheld_camera'], 'X-guard options, seated audience'),
 I('G20', '8CwXKe92Ul4_s03_trim', 'leg_entanglement', True, ['logo_overlay', 'close_up'], 'kneebar, close camera; trimmed before cut'),
 I('G21', '9QPNrdeia6s_s09', 'comparison', True, ['background_people', 'handheld_camera'], 'gi seminar rolling, top pressure'),
 X('G23', 'AtSTMTNaC7Q_s00', 'rock climbing (heel-hook climbing term)'),
 I('G24', 'XZFi8Vw5m2U_s00', 'leg_entanglement', True, ['background_people', 'handheld_camera'], 'X-guard passing (gi)'),
 X('G25', 'B8ztiM1F3rU_s07', 'match-breakdown re-upload with freeze frames'),
 I('G26', 'cF9QmB-hvPM_s00_trim', 'leg_entanglement', True, ['text_overlay_borders', 'vertical_video'], 'K guard to backside 50/50; heel-hook exposure possible, not confirmed; trimmed after cuts'),
 I('G27', 'cfThpFjnhBw_s03', 'leg_entanglement', True, ['background_people', 'small_subjects'], 'ashi-garami specific sparring, fixed wide camera'),
 X('G28', 'dpXyf2zTrX0_s00', 'wrestling class, coach and crowd'),
 X('G29', 'DZavNLu615U_s00', 'video interview'),
 I('G30', 'FaLDZ7MdOU4_s00', 'comparison', True, [], 'gi guard retention drill'),
 X('G31', 'rANgsGLppc4_s00', 'bouldering (climbing heel hook)'),
 I('G32', 'g7IFW3OOsRY_s02', 'comparison', True, ['referee', 'background_people', 'competition', 'zoom_change'], 'gi competition final, top/back'),
 I('G33', 'HBhyDBN4D9Y_s03', 'leg_entanglement', True, ['letterbox', 'old_video'], 'leg-lock demo, legs heavily entangled'),
 I('G36', 'Gyg2TGQNY0g_s04', 'comparison', True, ['referee', 'background_people', 'competition', 'score_overlay'], 'regional competition, top/guard'),
 I('G37', 'jIJbFpELJeg_s00_trim2', 'leg_entanglement', True, ['background_objects'], 'leg entanglement to back take (no-gi); trimmed to one shot'),
 X('G38', 'krjc-ric8mc_s01', 'talking-head interview with brief demo'),
 X('G39', 'LTW5Z1JdBBo_s00', 'weightlifting gym'),
 X('G41', 'oaijurEszfQ_s11', 'screen-recorded match analysis (re-upload, overlays)'),
 X('G43', 'qhEUnnEV4hI_s00', 'rock climbing POV'),
 I('G44', 'Qwix5S7SDmg_s04_trim', 'leg_entanglement', True, ['bystander', 'handheld_zoom', 'outdoor'], 'Imanari-roll leg entanglement on grass; edit effects/winner card trimmed'),
 I('G45', 'qY-Wm6OrbKU_s08', 'leg_entanglement', True, [], 'seated leg entanglement (50/50-like), clean; lock type not confirmed'),
 X('G46', 'RDcUcFmwL8c_s00', 'rock climbing'),
 X('G49', 'WjEGw0uTeNY_s00', 'football kicking drill'),
 X('G51', 'zbA_YoYlz4o_s02', 'instructional with many cuts/close-ups in both segments'),
 R('G53', '2T5l9p_zysU_s00', 'comparison', True, ['referee', 'background_people', 'competition', 'small_subjects'], 'gi tournament handheld; reserve (comparison quota)'),
 X('G54', 'CaGuEzhiauc_s00', 'only standing grip-fighting segment'),
 I('G55', 'F-2Cy-dvTIY_s00', 'leg_entanglement', None, ['referee', 'foreground_spectators', 'small_subjects', 'competition'], 'leg-lock specialist no-gi match, distant camera; entanglement visibility uncertain'),
]
out = []
for g, sid, dec, cond, occ, flags, note, hh in D:
    v, st, en, rd = W(sid); r = rows[v]
    s = seg[sid][1] if sid in seg else {}
    out.append(dict(source_group=g, segment_id=sid, video_id=v, start_s=st, end_s=en, screen_round=rd, decision=dec, condition=cond,
        opponent_occlusion_seen_in_sheet=occ, heel_hook_seen=hh, flags=flags, note=note, channel=r['channel'], title=r['title'],
        url='https://www.youtube.com/watch?v='+v, license=r['license'],
        proxy={k: s.get(k) for k in ('overlap_frac', 'hidden_lower_in_overlap_frac', 'background_frac', 'referee_like_frac')}))
groups_all = sorted({r['source_group'] for r in P['rows']})
no_seg = [g for g in groups_all if g not in {d['source_group'] for d in out}]
json.dump(dict(screened_by='AI assistant (Claude) from 10-frame contact sheets; not human ground truth', groups=out,
               groups_without_automatic_segment=no_seg),
          open(O+'visual_screen_v76.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(Counter((d['decision'], d['condition']) for d in out), len(no_seg), no_seg)
