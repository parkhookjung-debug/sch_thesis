/* Original pixels and human-entered annotations only. */
const $ = id => document.getElementById(id);
const names = {hip:'고관절',knee:'무릎',ankle:'발목',heel:'뒤꿈치',big_toe:'엄지발가락',small_toe:'작은발가락'};
const statuses = {unreviewed:'미검토',visible:'보임',occluded:'가림',out_of_frame:'화면 밖',uncertain:'불확실'};
let doc, manifest, revision, csrf, slot='1', frameIndex=0, athlete='A', side='left', joint='hip';
let undoStack=[], redoStack=[], dirty=false, generation=0, saveTimer, saving=null, conflict=false;
let bitmap=null, zoom=1, offset={x:0,y:0}, pan=false, drag=null, loadSerial=0;
const canvas=$('canvas'), ctx=canvas.getContext('2d');
const clone = value => structuredClone(value);
const frame = () => doc.frames[frameIndex];
const person = () => frame().athletes.find(a=>a.athlete_id===athlete);
const key = () => `${side}_${joint}`;
const point = () => person().keypoints[key()];
const draftKey = () => `bjj-review:${manifest.source_sha256}:${slot}`;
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
  undoStack=[];redoStack=[];dirty=false;conflict=false;generation=0;frameIndex=0;athlete='A';side='left';joint='hip';
  if(discard)localStorage.removeItem(draftKey());
  const draft=localStorage.getItem(draftKey());
  if(draft){try{const saved=JSON.parse(draft);doc=saved.review;dirty=true;conflict=saved.base_revision!==revision;revision=saved.base_revision;notice(conflict?'로컬 초안과 서버 저장본이 다릅니다. 초안을 내보낸 뒤 다시 불러오세요.':'미저장 로컬 초안이 복원되었습니다.');}catch{notice('로컬 초안을 읽지 못했습니다. 서버 저장본을 표시합니다.');}}
  $('reviewer').value=slot;$('reviewerId').value=doc.reviewer_id||'';buildFilmstrip();render();await loadImage();
}
function buildFilmstrip(){
  $('filmstrip').replaceChildren();
  doc.frames.forEach((f,i)=>{const b=document.createElement('button');b.className='thumb';b.title=`프레임 ${f.source_frame_index}`;b.dataset.index=i;
    const im=document.createElement('img');im.src=`/images/${String(f.source_frame_index).padStart(5,'0')}.png`;im.alt=`원본 프레임 ${f.source_frame_index}`;
    const text=document.createElement('span');text.textContent=`${f.decoded_pts_s.toFixed(3)}s · ${f.source_frame_index}`;b.append(im,text);b.onclick=()=>go(i);$('filmstrip').append(b);});
}
async function loadImage(){
  const serial=++loadSerial;bitmap=null;zoom=1;offset={x:0,y:0};draw();
  const image=new Image();image.src=`/images/${String(frame().source_frame_index).padStart(5,'0')}.png`;
  try{await image.decode();if(serial===loadSerial){bitmap=image;draw();}}catch{notice('원본 프레임을 불러오지 못했습니다.');}
}
function go(index){if(!doc)return;frameIndex=Math.max(0,Math.min(doc.frames.length-1,index));render();loadImage();}
function render(){
  if(!doc)return;
  $('frameLabel').textContent=`프레임 ${frame().source_frame_index} · ${frame().decoded_pts_s.toFixed(3)}초`;
  $('progress').textContent=`${frameIndex+1} / ${doc.frames.length}`;
  $('transition').value=frame().shot_or_replay_transition===null?'':String(frame().shot_or_replay_transition);
  $('frameStatus').value=frame().review_status;$('notes').value=frame().notes;
  $('identity').value=person().identity_visibility;
  document.querySelectorAll('[data-athlete]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.athlete===athlete)));
  document.querySelectorAll('[data-side]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.side===side)));
  document.querySelectorAll('.thumb').forEach((b,i)=>{b.setAttribute('aria-current',String(i===frameIndex));b.classList.toggle('done',doc.frames[i].review_status==='complete');});
  $('landmarks').replaceChildren();
  for(const [id,label] of Object.entries(names)){
    const b=document.createElement('button');b.className='landmark';b.setAttribute('role','option');b.setAttribute('aria-selected',String(id===joint));b.dataset.joint=id;
    const text=document.createElement('span');text.textContent=label;
    const state=document.createElement('span');const status=person().keypoints[`${side}_${id}`].visibility;state.className=`state ${status}`;state.textContent=statuses[status];
    b.append(text,state);b.onclick=()=>{joint=id;render();};$('landmarks').append(b);
  }
  $('pointLabel').textContent=`${athlete} · ${side==='left'?'왼쪽':'오른쪽'} ${names[joint]}`;
  $('visibility').value=point().visibility;
  $('visibility').querySelector('[value=visible]').disabled=!point().xy;
  for(const [id,axis] of [['coordX',0],['coordY',1]]){const input=$(id);input.value=point().xy?.[axis]??'';input.disabled=point().visibility!=='visible';input.max=manifest.images[frameIndex][axis===0?'width':'height']-0.1;}
  $('prev').disabled=frameIndex===0;$('next').disabled=frameIndex===doc.frames.length-1;
  $('undo').disabled=!undoStack.length;$('redo').disabled=!redoStack.length;
  const points=frame().athletes.flatMap(a=>Object.values(a.keypoints));$('reviewCount').textContent=`${points.filter(p=>p.visibility!=='unreviewed').length}/24 검토`;
  updateSaveState();draw();
}
function updateSaveState(){ $('saveState').textContent=conflict?'저장 충돌':saving?'저장 중':dirty?'미저장 변경':'저장됨';$('save').disabled=!dirty||!!saving||conflict; }
function transform(){const w=canvas.clientWidth,h=canvas.clientHeight;const image=manifest.images[frameIndex];const scale=Math.min(w/image.width,h/image.height)*zoom;return {scale,x:(w-image.width*scale)/2+offset.x,y:(h-image.height*scale)/2+offset.y};}
function draw(){
  const dpr=window.devicePixelRatio||1,w=canvas.clientWidth,h=canvas.clientHeight;
  if(!w||!h)return;canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='#24282d';ctx.fillRect(0,0,w,h);
  $('zoomValue').textContent=`${Math.round(zoom*100)}%`;
  if(!bitmap||!doc)return;
  const t=transform();ctx.drawImage(bitmap,t.x,t.y,bitmap.width*t.scale,bitmap.height*t.scale);
  for(const a of frame().athletes){for(const [name,p] of Object.entries(a.keypoints)){
    if(p.visibility!=='visible'||!p.xy)continue;const x=t.x+p.xy[0]*t.scale,y=t.y+p.xy[1]*t.scale;
    const selected=a.athlete_id===athlete&&name===key();ctx.beginPath();ctx.arc(x,y,selected?7:4,0,Math.PI*2);ctx.fillStyle=a.athlete_id==='A'?'#e32983':'#00ad9d';ctx.fill();ctx.strokeStyle='white';ctx.lineWidth=selected?2:1;ctx.stroke();
    if(selected){ctx.fillStyle='#fff';ctx.font='12px sans-serif';ctx.strokeStyle='#222';ctx.lineWidth=3;const label=`${a.athlete_id} ${side==='left'?'L':'R'} ${names[joint]}`;ctx.strokeText(label,x+10,y-10);ctx.fillText(label,x+10,y-10);}
  }}
}
function zoomTo(value){zoom=Math.max(1,Math.min(4,value));if(zoom===1)offset={x:0,y:0};draw();}
canvas.addEventListener('pointerdown',e=>{
  if(!bitmap||!doc)return;
  canvas.focus();if(pan){drag={x:e.clientX,y:e.clientY,start:{...offset}};canvas.setPointerCapture(e.pointerId);return;}
  if(person().identity_visibility!=='identifiable'){notice('선수 소유권이 식별 가능 상태가 아닙니다.');return;}
  const rect=canvas.getBoundingClientRect(),t=transform();const x=(e.clientX-rect.left-t.x)/t.scale,y=(e.clientY-rect.top-t.y)/t.scale;
  if(x<0||y<0||x>=bitmap.width||y>=bitmap.height)return;
  notice();edit(()=>{point().xy=[Math.floor(x*10)/10,Math.floor(y*10)/10];point().visibility='visible';});
});
canvas.addEventListener('pointermove',e=>{if(drag){offset={x:drag.start.x+e.clientX-drag.x,y:drag.start.y+e.clientY-drag.y};draw();}});
canvas.addEventListener('pointerup',()=>drag=null);canvas.addEventListener('pointercancel',()=>drag=null);
new ResizeObserver(draw).observe($('viewport'));
document.querySelectorAll('[data-athlete]').forEach(b=>b.onclick=()=>{athlete=b.dataset.athlete;render();});
document.querySelectorAll('[data-side]').forEach(b=>b.onclick=()=>{side=b.dataset.side;render();});
$('identity').onchange=e=>{const value=e.target.value;const hasPoints=Object.values(person().keypoints).some(p=>p.visibility==='visible');if(value!=='identifiable'&&hasPoints&&!confirm('이 선수의 보이는 점을 불확실·좌표 없음으로 바꿀까요?')){render();return;}edit(()=>{person().identity_visibility=value;if(value!=='identifiable')for(const p of Object.values(person().keypoints))if(p.visibility==='visible'){p.visibility='uncertain';p.xy=null;}});};
$('visibility').onchange=e=>{const value=e.target.value;edit(()=>{point().visibility=value;if(value!=='visible')point().xy=null;});};
for(const [id,axis] of [['coordX',0],['coordY',1]])$(id).onchange=e=>{const value=Number(e.target.value),limit=manifest.images[frameIndex][axis===0?'width':'height'];if(e.target.value===''||!Number.isFinite(value)||value<0||value>=limit){notice('원본 좌표 범위를 벗어났습니다.');render();return;}edit(()=>point().xy[axis]=value);};
$('clear').onclick=()=>edit(()=>{point().visibility='unreviewed';point().xy=null;});
$('transition').onchange=e=>{const value=e.target.value;edit(()=>frame().shot_or_replay_transition=value===''?null:value==='true');};
$('notes').oninput=e=>{const value=e.target.value;edit(()=>frame().notes=value);};
$('reviewerId').oninput=e=>{const value=e.target.value.trim();edit(()=>doc.reviewer_id=value||null,{reopen:false});};
$('frameStatus').onchange=e=>{
  const value=e.target.value;
  if(value==='complete'&&(!doc.reviewer_id||frame().shot_or_replay_transition===null||frame().athletes.some(a=>a.identity_visibility==='unreviewed'||Object.values(a.keypoints).some(p=>p.visibility==='unreviewed')))){
    notice('검토자 ID, 장면 전환, 두 선수의 소유권과 24개 점의 검토가 필요합니다.');render();return;
  }
  edit(()=>frame().review_status=value,{reopen:false});
};
$('undo').onclick=()=>{if(!undoStack.length)return;redoStack.push(clone(doc));doc=undoStack.pop();$('reviewerId').value=doc.reviewer_id||'';changed();render();};
$('redo').onclick=()=>{if(!redoStack.length)return;undoStack.push(clone(doc));doc=redoStack.pop();$('reviewerId').value=doc.reviewer_id||'';changed();render();};
$('zoomIn').onclick=()=>zoomTo(zoom+.5);$('zoomOut').onclick=()=>zoomTo(zoom-.5);$('fit').onclick=()=>zoomTo(1);
$('pan').onclick=()=>{pan=!pan;$('pan').setAttribute('aria-pressed',String(pan));canvas.style.cursor=pan?'grab':'crosshair';};
$('prev').onclick=()=>go(frameIndex-1);$('next').onclick=()=>go(frameIndex+1);
$('save').onclick=()=>save().catch(()=>{});
$('reload').onclick=async()=>{if(dirty&&!confirm('미저장 변경을 버리고 서버 저장본을 불러올까요?'))return;clearTimeout(saveTimer);if(saving)await saving.catch(()=>{});notice();load(slot,{discard:true}).catch(e=>notice(e.message));};
$('reviewer').onchange=async e=>{const next=e.target.value;e.target.disabled=true;try{await load(next);}catch(error){e.target.value=slot;notice(error.message);}finally{e.target.disabled=false;}};
$('export').onclick=()=>{const blob=new Blob([JSON.stringify(doc,null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=`reviewer_${slot}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
$('context').onclick=()=>{const v=$('video');$('videoDialog').showModal();if(v.readyState>=1)v.currentTime=frame().decoded_pts_s;else v.addEventListener('loadedmetadata',()=>v.currentTime=frame().decoded_pts_s,{once:true});};
$('closeVideo').onclick=()=>{$('video').pause();$('videoDialog').close();};$('videoDialog').addEventListener('close',()=>$('video').pause());
window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue='';}});
window.addEventListener('keydown',e=>{if(['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)||$('videoDialog').open)return;if(e.key==='ArrowRight'){e.preventDefault();go(frameIndex+1);}if(e.key==='ArrowLeft'){e.preventDefault();go(frameIndex-1);}});
lucide.createIcons();load('1').catch(e=>notice(e.message));
