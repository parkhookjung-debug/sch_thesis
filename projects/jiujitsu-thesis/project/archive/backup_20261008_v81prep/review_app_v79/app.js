/* v79 (v77 + hips): original pixels and human-entered annotations only (no model overlay). Based on review_app/app.js. */
const $ = id => document.getElementById(id);
const JOINTS = [['left_hip','왼 고관절'],['right_hip','오른 고관절'],['left_knee','왼 무릎'],['right_knee','오른 무릎'],['left_ankle','왼 발목'],['right_ankle','오른 발목']];
const OCC = {unreviewed:'미검토',L0:'L0 보임',L1:'L1 자기 가림',L2:'L2 상대 가림',L3:'L3 판단 불가'};
let doc, manifest, revision, csrf, slot='1', frameIndex=0, athlete='A', joint='left_hip';
let undoStack=[], redoStack=[], dirty=false, generation=0, saveTimer, saving=null, conflict=false;
let bitmap=null, zoom=1, offset={x:0,y:0}, pan=false, drag=null, loadSerial=0, boxMode=false, boxDrag=null;
const canvas=$('canvas'), ctx=canvas.getContext('2d');
const clone = value => structuredClone(value);
const frame = () => doc.frames[frameIndex];
const person = () => frame().athletes.find(a=>a.athlete_id===athlete);
const point = () => person().keypoints[joint];
const draftKey = () => `bjj-eval-v79:${manifest.source_sha256}:${slot}`;
function notice(message=''){ $('notice').textContent=message; $('notice').hidden=!message; }
function persistDraft(){ try { localStorage.setItem(draftKey(),JSON.stringify({review:doc,base_revision:revision})); } catch { notice('로컬 초안 저장 공간이 부족합니다. 서버 저장 상태를 확인하세요.'); } }
function changed(){ generation++; dirty=true; persistDraft(); updateSaveState(); clearTimeout(saveTimer); if(!conflict) saveTimer=setTimeout(()=>save().catch(()=>{}),900); }
function edit(action,{reopen=true}={}){
  if(!doc)return;
  undoStack.push(clone(doc)); if(undoStack.length>100)undoStack.shift(); redoStack=[];
  action(); if(reopen && frame().review_status==='complete')frame().review_status='pending';
  changed(); render();
}
async function request(url, options={}){
  const response=await fetch(url,{cache:'no-store',...options});
  const data=await response.json();
  if(!response.ok){const error=new Error(data.error||'요청 실패');error.status=response.status;throw error;}
  return data;
}
async function save(){
  clearTimeout(saveTimer);
  if(saving){await saving; if(dirty&&!conflict)return save();return;}
  if(!doc||!dirty||conflict)return;
  const version=generation, snapshot=clone(doc);
  $('saveState').textContent='저장 중';
  saving=(async()=>{
    try{
      const data=await request('/api/save',{method:'POST',headers:{'Content-Type':'application/json','X-Review-CSRF':csrf},body:JSON.stringify({reviewer:slot,review:snapshot,expected_revision:revision})});
      revision=data.revision;
      if(generation===version){dirty=false;localStorage.removeItem(draftKey());notice();}else persistDraft();
    }catch(error){if(error.status===409)conflict=true;notice(error.message);throw error;}
    finally{saving=null;updateSaveState();}
  })();
  return saving;
}
async function load(nextSlot,{discard=false}={}){
  if(!discard){await save();if(dirty)throw new Error('미저장 작업이 남아 있습니다.');}
  const data=await request(`/api/session?reviewer=${nextSlot}`);
  notice();
  doc=data.review; manifest=data.manifest; revision=data.revision; csrf=data.csrf; slot=nextSlot;
  undoStack=[];redoStack=[];dirty=false;conflict=false;generation=0;frameIndex=0;athlete='A';joint='left_hip';
  if(discard)localStorage.removeItem(draftKey());
  const draft=localStorage.getItem(draftKey());
  if(draft){try{const saved=JSON.parse(draft);doc=saved.review;dirty=true;conflict=saved.base_revision!==revision;revision=saved.base_revision;notice(conflict?'로컬 초안과 서버 저장본이 다릅니다. 초안을 내보낸 뒤 다시 불러오세요.':'미저장 로컬 초안이 복원되었습니다.');}catch{notice('로컬 초안을 읽지 못했습니다. 서버 저장본을 표시합니다.');}}
  if(slot==='2'&&!data.second_annotator_subset&&!draft)notice('이 그룹은 2차 주석 대상(G10, G11, G15, G21)이 아닙니다. 주석자 2 작업은 대상 그룹에서만 합니다.');
  $('reviewer').value=slot;$('reviewerId').value=doc.reviewer_id||'';buildFilmstrip();render();await loadImage();
}
function buildFilmstrip(){
  $('filmstrip').replaceChildren();
  doc.frames.forEach((f,i)=>{const b=document.createElement('button');b.className='thumb';b.title=`프레임 ${f.source_frame_index}`;b.dataset.index=i;
    const im=document.createElement('img');im.src=`/images/${String(f.source_frame_index).padStart(5,'0')}.png`;im.alt=`원본 프레임 ${f.source_frame_index}`;
    const text=document.createElement('span');text.textContent=`${f.decoded_pts_s.toFixed(2)}s · ${f.source_frame_index}`;b.append(im,text);b.onclick=()=>go(i);$('filmstrip').append(b);});
}
async function loadImage(){
  const serial=++loadSerial;bitmap=null;zoom=1;offset={x:0,y:0};draw();
  const image=new Image();image.src=`/images/${String(frame().source_frame_index).padStart(5,'0')}.png`;
  try{await image.decode();if(serial===loadSerial){bitmap=image;draw();}}catch{notice('원본 프레임을 불러오지 못했습니다.');}
}
function go(index){if(!doc)return;frameIndex=Math.max(0,Math.min(doc.frames.length-1,index));render();loadImage();}
function render(){
  if(!doc)return;
  const f=frame(),p=person();
  $('frameLabel').textContent=`프레임 ${f.source_frame_index} · ${f.decoded_pts_s.toFixed(3)}초`;
  $('progress').textContent=`${frameIndex+1} / ${doc.frames.length}`;
  $('transition').value=f.shot_or_replay_transition===null?'':String(f.shot_or_replay_transition);
  $('position').value=f.position_name||'';
  $('frameStatus').value=f.review_status;$('notes').value=f.notes;
  $('identity').value=p.identity_visibility;$('lrUncertain').checked=p.lr_uncertain;
  $('boxState').textContent=p.body_box?`박스 ${p.body_box.map(v=>Math.round(v)).join(', ')}`:'박스 없음';
  $('boxMode').setAttribute('aria-pressed',String(boxMode));
  document.querySelectorAll('[data-athlete]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.athlete===athlete)));
  document.querySelectorAll('.thumb').forEach((b,i)=>{b.setAttribute('aria-current',String(i===frameIndex));b.classList.toggle('done',doc.frames[i].review_status==='complete');});
  $('landmarks').replaceChildren();
  for(const [id,label] of JOINTS){
    const b=document.createElement('button');b.className='landmark';b.setAttribute('role','option');b.setAttribute('aria-selected',String(id===joint));
    const text=document.createElement('span');text.textContent=label;
    const kp=p.keypoints[id];const state=document.createElement('span');state.className=`state ${kp.occlusion}`;state.textContent=OCC[kp.occlusion]+(kp.xy?' ●':'');
    b.append(text,state);b.onclick=()=>{joint=id;boxMode=false;render();};$('landmarks').append(b);
  }
  $('pointLabel').textContent=`${athlete} · ${JOINTS.find(j=>j[0]===joint)[1]}`;
  document.querySelectorAll('[data-occ]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.occ===point().occlusion)));
  for(const [id,axis] of [['coordX',0],['coordY',1]]){const input=$(id);input.value=point().xy?.[axis]??'';input.disabled=!point().xy;input.max=manifest.images[frameIndex][axis===0?'width':'height']-0.1;}
  $('prev').disabled=frameIndex===0;$('next').disabled=frameIndex===doc.frames.length-1;
  $('undo').disabled=!undoStack.length;$('redo').disabled=!redoStack.length;
  const points=f.athletes.flatMap(a=>Object.values(a.keypoints));$('reviewCount').textContent=`${points.filter(q=>q.occlusion!=='unreviewed').length}/12 관절`;
  updateSaveState();draw();
}
function updateSaveState(){ $('saveState').textContent=conflict?'저장 충돌':saving?'저장 중':dirty?'미저장 변경':'저장됨';$('save').disabled=!dirty||!!saving||conflict; }
function transform(){const w=canvas.clientWidth,h=canvas.clientHeight;const image=manifest.images[frameIndex];const scale=Math.min(w/image.width,h/image.height)*zoom;return {scale,x:(w-image.width*scale)/2+offset.x,y:(h-image.height*scale)/2+offset.y};}
function toImage(e){const rect=canvas.getBoundingClientRect(),t=transform();return [(e.clientX-rect.left-t.x)/t.scale,(e.clientY-rect.top-t.y)/t.scale];}
function draw(){
  const dpr=window.devicePixelRatio||1,w=canvas.clientWidth,h=canvas.clientHeight;
  if(!w||!h)return;canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='#24282d';ctx.fillRect(0,0,w,h);
  $('zoomValue').textContent=`${Math.round(zoom*100)}%`;
  if(!bitmap||!doc)return;
  const t=transform();ctx.drawImage(bitmap,t.x,t.y,bitmap.width*t.scale,bitmap.height*t.scale);
  for(const a of frame().athletes){
    const color=a.athlete_id==='A'?'#e32983':'#00ad9d';
    const box=a.body_box||(boxDrag&&a.athlete_id===athlete?boxDrag.box:null);
    if(box){ctx.setLineDash([6,4]);ctx.strokeStyle=color;ctx.lineWidth=2;ctx.strokeRect(t.x+box[0]*t.scale,t.y+box[1]*t.scale,(box[2]-box[0])*t.scale,(box[3]-box[1])*t.scale);ctx.setLineDash([]);}
    for(const [name,p] of Object.entries(a.keypoints)){
      if(!p.xy)continue;const x=t.x+p.xy[0]*t.scale,y=t.y+p.xy[1]*t.scale;
      const selected=a.athlete_id===athlete&&name===joint;ctx.beginPath();ctx.arc(x,y,selected?7:4,0,Math.PI*2);
      ctx.fillStyle=p.occlusion==='L0'?color:'rgba(0,0,0,0)';ctx.fill();ctx.strokeStyle=p.occlusion==='L0'?'white':color;ctx.lineWidth=selected?3:2;ctx.stroke();
      if(selected){ctx.fillStyle='#fff';ctx.font='12px sans-serif';ctx.strokeStyle='#222';ctx.lineWidth=3;const label=`${a.athlete_id} ${JOINTS.find(j=>j[0]===name)[1]} ${p.occlusion}`;ctx.strokeText(label,x+10,y-10);ctx.fillText(label,x+10,y-10);}
    }
  }
}
function zoomTo(value){zoom=Math.max(1,Math.min(4,value));if(zoom===1)offset={x:0,y:0};draw();}
function clampBox(b){const im=manifest.images[frameIndex];const x1=Math.max(0,Math.min(b[0],b[2])),y1=Math.max(0,Math.min(b[1],b[3])),x2=Math.min(im.width,Math.max(b[0],b[2])),y2=Math.min(im.height,Math.max(b[1],b[3]));return [x1,y1,x2,y2].map(v=>Math.round(v*10)/10);}
canvas.addEventListener('pointerdown',e=>{
  if(!bitmap||!doc)return;
  canvas.focus();if(pan){drag={x:e.clientX,y:e.clientY,start:{...offset}};canvas.setPointerCapture(e.pointerId);return;}
  if(person().identity_visibility!=='identifiable'){notice('선수 식별이 "식별 가능"이 아니면 박스·좌표를 넣을 수 없습니다.');return;}
  const [x,y]=toImage(e);
  if(x<0||y<0||x>=bitmap.width||y>=bitmap.height)return;
  if(boxMode){boxDrag={start:[x,y],box:[x,y,x,y]};canvas.setPointerCapture(e.pointerId);return;}
  const occ=point().occlusion;
  if(occ==='L3'){notice('L3(판단 불가)에는 좌표를 넣지 않습니다. 먼저 L0/L1/L2를 고르세요.');return;}
  notice();edit(()=>{point().xy=[Math.floor(x*10)/10,Math.floor(y*10)/10];if(!['L0','L1','L2'].includes(point().occlusion))point().occlusion='L0';});
});
canvas.addEventListener('pointermove',e=>{
  if(drag){offset={x:drag.start.x+e.clientX-drag.x,y:drag.start.y+e.clientY-drag.y};draw();return;}
  if(boxDrag){const [x,y]=toImage(e);boxDrag.box=[boxDrag.start[0],boxDrag.start[1],x,y];draw();}
});
canvas.addEventListener('pointerup',()=>{drag=null;if(boxDrag){const b=clampBox(boxDrag.box);boxDrag=null;if(b[2]-b[0]>=4&&b[3]-b[1]>=4)edit(()=>person().body_box=b);else draw();}});
canvas.addEventListener('pointercancel',()=>{drag=null;boxDrag=null;draw();});
new ResizeObserver(draw).observe($('viewport'));
document.querySelectorAll('[data-athlete]').forEach(b=>b.onclick=()=>{athlete=b.dataset.athlete;render();});
document.querySelectorAll('[data-occ]').forEach(b=>b.onclick=()=>{const value=b.dataset.occ;edit(()=>{point().occlusion=value;if(value==='L3')point().xy=null;});if(value==='L0'&&!point().xy)notice('L0은 좌표가 필요합니다. 화면에서 위치를 클릭하세요.');});
$('identity').onchange=e=>{const value=e.target.value;const p=person();const has=p.body_box||Object.values(p.keypoints).some(q=>q.xy);if(value!=='identifiable'&&has&&!confirm('이 선수의 박스와 좌표를 지우고 관절을 L3로 바꿀까요?')){render();return;}edit(()=>{p.identity_visibility=value;if(value!=='identifiable'){p.body_box=null;for(const q of Object.values(p.keypoints))if(q.xy||q.occlusion!=='unreviewed'){q.xy=null;q.occlusion='L3';}}});};
$('lrUncertain').onchange=e=>{const value=e.target.checked;edit(()=>person().lr_uncertain=value);};
$('boxMode').onclick=()=>{boxMode=!boxMode;render();};
$('clearBox').onclick=()=>edit(()=>person().body_box=null);
for(const [id,axis] of [['coordX',0],['coordY',1]])$(id).onchange=e=>{const value=Number(e.target.value),limit=manifest.images[frameIndex][axis===0?'width':'height'];if(e.target.value===''||!Number.isFinite(value)||value<0||value>=limit){notice('원본 좌표 범위를 벗어났습니다.');render();return;}edit(()=>point().xy[axis]=value);};
$('clear').onclick=()=>edit(()=>{point().occlusion='unreviewed';point().xy=null;});
$('transition').onchange=e=>{const value=e.target.value;edit(()=>frame().shot_or_replay_transition=value===''?null:value==='true');};
$('position').onchange=e=>{const value=e.target.value;edit(()=>frame().position_name=value||null);};
$('notes').oninput=e=>{const value=e.target.value;edit(()=>frame().notes=value);};
$('reviewerId').oninput=e=>{const value=e.target.value.trim();edit(()=>doc.reviewer_id=value||null,{reopen:false});};
$('frameStatus').onchange=e=>{
  const value=e.target.value,f=frame();
  if(value==='complete'){
    const missing=!doc.reviewer_id||f.shot_or_replay_transition===null||!f.position_name||f.athletes.some(a=>a.identity_visibility==='unreviewed'||(a.identity_visibility==='identifiable'&&!a.body_box)||Object.values(a.keypoints).some(p=>p.occlusion==='unreviewed'||(p.occlusion==='L0'&&!p.xy)));
    if(missing){notice('완료하려면 주석자 ID, 장면 전환, 자세, 두 선수 식별, 식별 가능한 선수의 몸 영역 박스, 12개 관절(고관절·무릎·발목)의 가림 수준(L0은 좌표)이 필요합니다.');render();return;}
  }
  edit(()=>f.review_status=value,{reopen:false});
};
$('undo').onclick=()=>{if(!undoStack.length)return;redoStack.push(clone(doc));doc=undoStack.pop();$('reviewerId').value=doc.reviewer_id||'';changed();render();};
$('redo').onclick=()=>{if(!redoStack.length)return;undoStack.push(clone(doc));doc=redoStack.pop();$('reviewerId').value=doc.reviewer_id||'';changed();render();};
$('zoomIn').onclick=()=>zoomTo(zoom+.5);$('zoomOut').onclick=()=>zoomTo(zoom-.5);$('fit').onclick=()=>zoomTo(1);
$('pan').onclick=()=>{pan=!pan;$('pan').setAttribute('aria-pressed',String(pan));canvas.style.cursor=pan?'grab':'crosshair';};
$('prev').onclick=()=>go(frameIndex-1);$('next').onclick=()=>go(frameIndex+1);
$('save').onclick=()=>save().catch(()=>{});
$('reload').onclick=async()=>{if(dirty&&!confirm('미저장 변경을 버리고 서버 저장본을 불러올까요?'))return;clearTimeout(saveTimer);if(saving)await saving.catch(()=>{});notice();load(slot,{discard:true}).catch(e=>notice(e.message));};
$('reviewer').onchange=async e=>{const next=e.target.value;e.target.disabled=true;try{await load(next);}catch(error){e.target.value=slot;notice(error.message);}finally{e.target.disabled=false;}};
$('export').onclick=()=>{const blob=new Blob([JSON.stringify(doc,null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=`reviewer_${slot}_v79.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
$('context').onclick=()=>{const v=$('video');$('videoDialog').showModal();if(v.readyState>=1)v.currentTime=frame().decoded_pts_s;else v.addEventListener('loadedmetadata',()=>v.currentTime=frame().decoded_pts_s,{once:true});};
$('closeVideo').onclick=()=>{$('video').pause();$('videoDialog').close();};$('videoDialog').addEventListener('close',()=>$('video').pause());
window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue='';}});
window.addEventListener('keydown',e=>{if(['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)||$('videoDialog').open)return;
  if(e.key==='ArrowRight'){e.preventDefault();go(frameIndex+1);}if(e.key==='ArrowLeft'){e.preventDefault();go(frameIndex-1);}
  const map={'0':'L0','1':'L1','2':'L2','3':'L3'};if(map[e.key]&&doc){const v=map[e.key];edit(()=>{point().occlusion=v;if(v==='L3')point().xy=null;});}
  if(e.key==='b'||e.key==='B'){boxMode=!boxMode;render();}});
lucide.createIcons();load('1').catch(e=>notice(e.message));
