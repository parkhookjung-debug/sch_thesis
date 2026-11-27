p = 'D:/Assign/JIUJITSU/tools/two_athlete/review_app_v81/app.js'
s = open(p, encoding='utf-8').read()


def rep(a, b):
    global s
    assert a in s, a[:70]
    s = s.replace(a, b, 1)


rep("/* v79 (v77 + hips):", "/* v81 (all groups in one server; v79 schema):")
rep("let doc, manifest, revision, csrf, slot='1', frameIndex=0, athlete='A', joint='left_hip';",
    "let doc, manifest, revision, csrf, slot='1', frameIndex=0, athlete='A', joint='left_hip', group=null, groupsInfo=[], secondGroups=[];\n"
    "const SEQ=['A','B'].flatMap(a=>JOINTS.map(j=>[a,j[0]]));\n"
    "const posKey=()=>`bjj-v81-pos:${slot}:${group}`;")
rep("const draftKey = () => `bjj-eval-v79:${manifest.source_sha256}:${slot}`;",
    "const draftKey = () => `bjj-eval-v81:${group}:${manifest.source_sha256}:${slot}`;")
rep("body:JSON.stringify({reviewer:slot,review:snapshot,expected_revision:revision})",
    "body:JSON.stringify({group,reviewer:slot,review:snapshot,expected_revision:revision})")
rep("      if(generation===version){dirty=false;localStorage.removeItem(draftKey());notice();}else persistDraft();",
    "      if(generation===version){dirty=false;localStorage.removeItem(draftKey());}else persistDraft();\n      refreshGroups();")
rep("""async function load(nextSlot,{discard=false}={}){
  if(!discard){await save();if(dirty)throw new Error('미저장 작업이 남아 있습니다.');}
  const data=await request(`/api/session?reviewer=${nextSlot}`);
  notice();
  doc=data.review; manifest=data.manifest; revision=data.revision; csrf=data.csrf; slot=nextSlot;
  undoStack=[];redoStack=[];dirty=false;conflict=false;generation=0;frameIndex=0;athlete='A';joint='left_hip';""",
"""async function refreshGroups(){
  try{const d=await request('/api/groups');groupsInfo=d.groups;secondGroups=d.second_annotator_groups;buildGroupSelect();}catch{}
}
function visibleGroups(){return groupsInfo.filter(g=>slot==='1'||g.second_annotator);}
function buildGroupSelect(){
  const sel=$('group');sel.replaceChildren();
  for(const g of visibleGroups()){
    const o=document.createElement('option');o.value=g.group;const done=g[`complete_${slot}`];
    o.textContent=`${g.group} · ${done}/${g.frames}${done===g.frames?' ✓':''}${g.second_annotator?' (2차)':''}`;sel.append(o);}
  if(group)sel.value=group;
  const all=visibleGroups();const tot=all.reduce((a,g)=>a+g.frames,0),dn=all.reduce((a,g)=>a+g[`complete_${slot}`],0);
  $('overall').textContent=`전체 ${dn}/${tot}장 완료`;
}
async function load(nextSlot,{discard=false,nextGroup=null}={}){
  if(!discard&&doc){await save();if(dirty)throw new Error('미저장 작업이 남아 있습니다.');}
  if(!groupsInfo.length)await refreshGroups();
  let g=nextGroup||(nextSlot===slot?group:null)||localStorage.getItem(`bjj-v81-last:${nextSlot}`)||groupsInfo[0].group;
  if(nextSlot==='2'&&!secondGroups.includes(g))g=secondGroups[0];
  const data=await request(`/api/session?group=${g}&reviewer=${nextSlot}`);
  notice();
  doc=data.review; manifest=data.manifest; revision=data.revision; csrf=data.csrf; slot=nextSlot; group=g;
  try{localStorage.setItem(`bjj-v81-last:${slot}`,group);}catch{}
  undoStack=[];redoStack=[];dirty=false;conflict=false;generation=0;
  const savedPos=Number(localStorage.getItem(posKey()));const firstOpen=doc.frames.findIndex(f=>f.review_status!=='complete');
  frameIndex=localStorage.getItem(posKey())!==null&&Number.isInteger(savedPos)&&savedPos>=0&&savedPos<doc.frames.length?savedPos:Math.max(0,firstOpen);
  $('video').src=`/video?group=${group}`;""")
rep("  if(slot==='2'&&!data.second_annotator_subset&&!draft)notice('이 그룹은 2차 주석 대상(G10, G11, G15, G21)이 아닙니다. 주석자 2 작업은 대상 그룹에서만 합니다.');\n", "")
rep("  $('reviewer').value=slot;$('reviewerId').value=doc.reviewer_id||'';buildFilmstrip();render();await loadImage();",
    "  $('reviewer').value=slot;$('reviewerId').value=doc.reviewer_id||'';buildGroupSelect();resetJoint();buildFilmstrip();render();await loadImage();")
rep("im.src=`/images/${String(f.source_frame_index).padStart(5,'0')}.png`",
    "im.src=`/images/${group}/${String(f.source_frame_index).padStart(5,'0')}.png`")
rep("image.src=`/images/${String(frame().source_frame_index).padStart(5,'0')}.png`",
    "image.src=`/images/${group}/${String(frame().source_frame_index).padStart(5,'0')}.png`")
rep("function go(index){if(!doc)return;frameIndex=Math.max(0,Math.min(doc.frames.length-1,index));render();loadImage();}",
"""function resetJoint(){const f=frame();const next=SEQ.find(([a,j])=>{const p=f.athletes.find(x=>x.athlete_id===a);return p.identity_visibility!=='uncertain'&&p.identity_visibility!=='not_visible'&&p.keypoints[j].occlusion==='unreviewed';});[athlete,joint]=next||['A','left_hip'];}
function advance(){const i=SEQ.findIndex(([a,j])=>a===athlete&&j===joint);const f=frame();
  for(let k=i+1;k<SEQ.length;k++){const [a,j]=SEQ[k];const p=f.athletes.find(x=>x.athlete_id===a);if(p.identity_visibility==='uncertain'||p.identity_visibility==='not_visible')continue;athlete=a;joint=j;render();return;}
  render();notice('관절 입력 끝. 장면 전환·자세를 고르고 Enter(완료 후 다음)를 누르세요.');}
function stepJoint(d){const i=SEQ.findIndex(([a,j])=>a===athlete&&j===joint);const k=Math.max(0,Math.min(SEQ.length-1,i+d));[athlete,joint]=SEQ[k];boxMode=false;render();}
function go(index){if(!doc)return;frameIndex=Math.max(0,Math.min(doc.frames.length-1,index));try{localStorage.setItem(posKey(),String(frameIndex));}catch{}resetJoint();boxMode=false;render();loadImage();}
function checkComplete(f){return !doc.reviewer_id||f.shot_or_replay_transition===null||!f.position_name||f.athletes.some(a=>a.identity_visibility==='unreviewed'||(a.identity_visibility==='identifiable'&&!a.body_box)||Object.values(a.keypoints).some(p=>p.occlusion==='unreviewed'||(p.occlusion==='L0'&&!p.xy)));}
const MISSING_MSG='완료하려면 주석자 ID, 장면 전환, 자세, 두 선수 식별, 식별 가능한 선수의 몸 영역 박스, 12개 관절의 가림 수준(L0은 좌표)이 필요합니다.';
async function completeAndNext(){const f=frame();if(checkComplete(f)){notice(MISSING_MSG);return;}
  edit(()=>f.review_status='complete',{reopen:false});
  if(frameIndex<doc.frames.length-1){go(frameIndex+1);return;}
  await save().catch(()=>{});const idx=visibleGroups().map(g=>g.group);const nx=idx[idx.indexOf(group)+1];
  if(nx&&confirm(`${group} 마지막 프레임입니다. 다음 그룹 ${nx}로 이동할까요?`))load(slot,{nextGroup:nx}).catch(e=>notice(e.message));else notice(`${group} 완료 처리했습니다.`);}""")
rep("""  if(person().identity_visibility!=='identifiable'){notice('선수 식별이 "식별 가능"이 아니면 박스·좌표를 넣을 수 없습니다.');return;}""",
    """  const ident=person().identity_visibility;
  if(ident==='uncertain'||ident==='not_visible'){notice('선수 식별이 "불확실/보이지 않음"이면 박스·좌표를 넣을 수 없습니다.');return;}""")
rep("""  notice();edit(()=>{point().xy=[Math.floor(x*10)/10,Math.floor(y*10)/10];if(!['L0','L1','L2'].includes(point().occlusion))point().occlusion='L0';});""",
    """  notice();edit(()=>{if(person().identity_visibility==='unreviewed')person().identity_visibility='identifiable';point().xy=[Math.floor(x*10)/10,Math.floor(y*10)/10];if(!['L0','L1','L2'].includes(point().occlusion))point().occlusion='L0';});
  advance();""")
rep("if(b[2]-b[0]>=4&&b[3]-b[1]>=4)edit(()=>person().body_box=b);else draw();",
    "if(b[2]-b[0]>=4&&b[3]-b[1]>=4){edit(()=>{if(person().identity_visibility==='unreviewed')person().identity_visibility='identifiable';person().body_box=b;});boxMode=false;render();}else draw();")
rep("""document.querySelectorAll('[data-occ]').forEach(b=>b.onclick=()=>{const value=b.dataset.occ;edit(()=>{point().occlusion=value;if(value==='L3')point().xy=null;});if(value==='L0'&&!point().xy)notice('L0은 좌표가 필요합니다. 화면에서 위치를 클릭하세요.');});""",
    """function setOcc(value){edit(()=>{point().occlusion=value;if(value==='L3')point().xy=null;});if(value==='L3'){advance();return;}if(!point().xy)notice(value==='L0'?'L0: 화면에서 위치를 클릭하세요.':'짚을 수 있으면 클릭, 짚을 수 없으면 3(L3).');}
document.querySelectorAll('[data-occ]').forEach(b=>b.onclick=()=>setOcc(b.dataset.occ));""")
rep("""  if(value==='complete'){
    const missing=!doc.reviewer_id||f.shot_or_replay_transition===null||!f.position_name||f.athletes.some(a=>a.identity_visibility==='unreviewed'||(a.identity_visibility==='identifiable'&&!a.body_box)||Object.values(a.keypoints).some(p=>p.occlusion==='unreviewed'||(p.occlusion==='L0'&&!p.xy)));
    if(missing){notice('완료하려면 주석자 ID, 장면 전환, 자세, 두 선수 식별, 식별 가능한 선수의 몸 영역 박스, 12개 관절(고관절·무릎·발목)의 가림 수준(L0은 좌표)이 필요합니다.');render();return;}
  }""", """  if(value==='complete'&&checkComplete(f)){notice(MISSING_MSG);render();return;}""")
rep("$('prev').onclick=()=>go(frameIndex-1);$('next').onclick=()=>go(frameIndex+1);",
    "$('prev').onclick=()=>go(frameIndex-1);$('next').onclick=()=>go(frameIndex+1);\n"
    "$('group').onchange=e=>{const g=e.target.value;load(slot,{nextGroup:g}).catch(err=>{notice(err.message);buildGroupSelect();});};\n"
    "$('nextGroup').onclick=()=>{const idx=visibleGroups().map(g=>g.group);const nx=idx[idx.indexOf(group)+1];if(nx)load(slot,{nextGroup:nx}).catch(e=>notice(e.message));};\n"
    "$('completeNext').onclick=()=>completeAndNext();")
rep("load(slot,{discard:true}).catch(e=>notice(e.message));};", "load(slot,{discard:true,nextGroup:group}).catch(e=>notice(e.message));};")
rep("a.download=`reviewer_${slot}_v79.json`", "a.download=`${group}_reviewer_${slot}_v79.json`")
rep("""  const map={'0':'L0','1':'L1','2':'L2','3':'L3'};if(map[e.key]&&doc){const v=map[e.key];edit(()=>{point().occlusion=v;if(v==='L3')point().xy=null;});}
  if(e.key==='b'||e.key==='B'){boxMode=!boxMode;render();}});""",
"""  if(!doc)return;const k=e.key.toLowerCase();
  const map={'0':'L0','1':'L1','2':'L2','3':'L3'};if(map[e.key]){setOcc(map[e.key]);return;}
  if(k==='x'||k==='b'){boxMode=!boxMode;render();}
  else if(k==='n'){go(frameIndex+1);}else if(k==='p'){go(frameIndex-1);}
  else if(k==='j'){stepJoint(-1);}else if(k==='k'){stepJoint(1);}
  else if(k==='a'){athlete='A';render();}else if(k==='s'){athlete='B';render();}
  else if(e.key==='Enter'){e.preventDefault();completeAndNext();}
  else if(k==='z'&&(e.ctrlKey||e.metaKey)){$('undo').click();}});""")
rep("$('reviewer').onchange=async e=>{const next=e.target.value;e.target.disabled=true;try{await load(next);}",
    "$('reviewer').onchange=async e=>{const next=e.target.value;e.target.disabled=true;try{try{localStorage.setItem('bjj-v81-slot',next);}catch{}await load(next);}")
rep("lucide.createIcons();load('1').catch(e=>notice(e.message));",
    "lucide.createIcons();refreshGroups().then(()=>load(localStorage.getItem('bjj-v81-slot')||'1')).catch(e=>notice(e.message));")
open(p, 'w', encoding='utf-8').write(s)
print('patched app.js')

h = 'D:/Assign/JIUJITSU/tools/two_athlete/review_app_v81/index.html'
t = open(h, encoding='utf-8').read()
t = t.replace('다리 얽힘 평가 주석 v79', '다리 얽힘 정답 표시 v81')
a = '<div class="session"><label>작업 파일 <select id="reviewer"><option value="1">주석자 1</option><option value="2">주석자 2</option></select></label>'
assert a in t
t = t.replace(a, '<div class="session"><label>주석자 <select id="reviewer"><option value="1">주석자 1</option><option value="2">주석자 2 (G10·G11·G15·G21)</option></select></label>'
              '<label>그룹 <select id="group"></select></label><button id="nextGroup">다음 그룹 ›</button><span id="overall" class="tag"></span>')
a = '<label class="notes">메모 <input id="notes" maxlength="4000"></label></div>'
assert a in t
t = t.replace(a, '<label class="notes">메모 <input id="notes" maxlength="4000"></label><button id="completeNext" class="primary">완료 후 다음 (Enter)</button></div>'
              '<p class="hint">단축키: 클릭=점 찍고 다음 관절로 · 0/1/2/3=L0/L1/L2/L3(3은 바로 다음 관절) · X=몸 박스 · J/K=이전/다음 관절 · A/S=선수 A/B · N/P=다음/이전 프레임 · Enter=완료 후 다음 · Ctrl+Z=취소</p>')
open(h, 'w', encoding='utf-8').write(t)
print('patched index.html')
