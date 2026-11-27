'use strict';
const $ = id => document.getElementById(id);
const clone = value => structuredClone(value);
const jointNames = Object.fromEntries([...$('joint').options].map(o => [o.value, o.textContent]));
const shortNames = {nose:'코',neck:'목',right_shoulder:'우어깨',left_shoulder:'좌어깨',right_hip:'우골반',left_hip:'좌골반',right_knee:'우무릎',left_knee:'좌무릎',right_ankle:'우발목',left_ankle:'좌발목'};
const edges = [['neck','right_shoulder'],['neck','left_shoulder'],['right_shoulder','right_hip'],['left_shoulder','left_hip'],['right_hip','right_knee'],['right_knee','right_ankle'],['left_hip','left_knee'],['left_knee','left_ankle']];
const statusNames = {seed:'초기 보조 포즈',unverified_candidate:'미검증 선수 후보',abstain:'이번 프레임 연결 보류',lost:'선수 연결 소실'};
let packet, feedback, revision, csrf, draftKey, index=0, method='upper_motion', athlete='A', joint='nose';
let image=null, imageIndex=-1, imageTicket=0, view=null, mode='edit', drag=null, previewPoint=null;
let dirty=false, generation=0, saving=false, blocked=false, saveTimer=null, playing=false, playTimer=null;
const cache=new Map(), undo=[], redo=[];

function notice(message='') { $('notice').textContent=message; $('notice').hidden=!message; }
function saveLabel(text) { $('saveState').textContent=text; $('saveState').dataset.dirty=String(dirty); }
function row() { return feedback.reviews[String(index)][method]; }
function chosen() { return row().athletes[athlete]; }
function point() { return chosen().points[joint]; }
function frame() { return packet.frames[index]; }
function tracks() { return frame().models[method]; }
function track() { return tracks().find(t=>t.target===athlete); }
function persistDraft() {
  try { localStorage.setItem(draftKey,JSON.stringify({revision,feedback})); }
  catch { notice('브라우저 임시 저장에 실패했습니다. 저장 버튼 또는 내보내기를 사용하세요.'); }
}
function changed() {
  generation++; dirty=true; saveLabel('저장 대기'); persistDraft();
  clearTimeout(saveTimer); saveTimer=setTimeout(save,650); update();
}
function edit(change) {
  const before=clone(row()); change(row());
  if(JSON.stringify(before)===JSON.stringify(row())) return;
  undo.push({index,method,before,after:clone(row())}); if(undo.length>40) undo.shift(); redo.length=0; changed();
}
async function save() {
  clearTimeout(saveTimer);
  if(!dirty||saving||blocked) return;
  saving=true; saveLabel('저장 중');
  const sentGeneration=generation, sent=clone(feedback);
  try {
    const response=await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json','X-Review-CSRF':csrf},body:JSON.stringify({expected_revision:revision,feedback:sent})});
    const result=await response.json();
    if(!response.ok) { if(response.status===409) blocked=true; throw new Error(result.error||'저장 실패'); }
    revision=result.revision;
    if(generation===sentGeneration) { dirty=false; localStorage.removeItem(draftKey); saveLabel('저장됨'); notice(); }
    else { persistDraft(); saveLabel('저장 대기'); }
  } catch(error) { saveLabel(blocked?'저장 충돌':'저장 실패 · 임시 보관'); notice(error.message); }
  finally { saving=false; if(dirty&&!blocked&&generation!==sentGeneration) saveTimer=setTimeout(save,100); }
}
function resetView(full=false) {
  const f=frame(), crop=full?[0,0,f.width,f.height]:f.crop;
  view={cx:(crop[0]+crop[2])/2,cy:(crop[1]+crop[3])/2,w:crop[2]-crop[0],h:crop[3]-crop[1],zoom:1}; $('zoom').value='1';
}
function transform(canvas) {
  const rect=canvas.getBoundingClientRect();
  const scale=Math.min(rect.width/view.w,rect.height/view.h)*view.zoom;
  return {scale,tx:rect.width/2-view.cx*scale,ty:rect.height/2-view.cy*scale,width:rect.width,height:rect.height};
}
function corrected(a,j) {
  if(previewPoint&&a===athlete&&j===joint) return {visibility:'visible',xy:previewPoint};
  return row().athletes[a].points[j];
}
function visiblePoints(t) {
  const out={};
  for(const j of packet.joints) {
    const p=corrected(t.target,j);
    if(p.visibility==='visible') out[j]={xy:p.xy,manual:true};
    else if(p.visibility==='unreviewed'&&$('showAI').checked&&t.xy[j]&&(t.support[j]!=='withheld'||$('showLower').checked))
      out[j]={xy:t.xy[j],manual:false,withheld:t.support[j]==='withheld'};
  }
  return out;
}
function draw() {
  if(!packet||!view) return;
  for(const id of ['raw','overlay']) {
    const canvas=$(id), t=transform(canvas), ratio=window.devicePixelRatio||1;
    const width=Math.round(t.width*ratio),height=Math.round(t.height*ratio);
    if(canvas.width!==width||canvas.height!==height) {canvas.width=width;canvas.height=height;}
    const c=canvas.getContext('2d');c.setTransform(ratio,0,0,ratio,0,0);c.fillStyle='#e1e7e3';c.fillRect(0,0,t.width,t.height);
    if(!image||imageIndex!==index) {c.fillStyle='#5b6d61';c.font='13px Arial';c.fillText('프레임 불러오는 중',15,30);continue;}
    c.drawImage(image,t.tx,t.ty,image.naturalWidth*t.scale,image.naturalHeight*t.scale);
    if(id==='raw') continue;
    const occupied=[];
    for(const target of tracks()) {
      const points=visiblePoints(target),color=target.target==='A'?'#00c1dc':'#ff544d';
      for(const [a,b] of edges) if(points[a]&&points[b]) {
        const p=points[a],q=points[b],withheld=p.withheld||q.withheld;
        c.setLineDash(withheld?[4,5]:[]);c.strokeStyle=withheld?'#d0d0d0':color;c.lineWidth=2;
        c.beginPath();c.moveTo(t.tx+p.xy[0]*t.scale,t.ty+p.xy[1]*t.scale);c.lineTo(t.tx+q.xy[0]*t.scale,t.ty+q.xy[1]*t.scale);c.stroke();
      }
      c.setLineDash([]);
      for(const [j,p] of Object.entries(points)) {
        const x=t.tx+p.xy[0]*t.scale,y=t.ty+p.xy[1]*t.scale;
        if(x<0||y<0||x>t.width||y>t.height) continue;
        const selected=athlete===target.target&&joint===j;
        c.beginPath();c.arc(x,y,selected?6:4.5,0,Math.PI*2);c.fillStyle=p.manual?'white':p.withheld?'#bebebe':color;c.fill();c.lineWidth=2;c.strokeStyle=p.manual?color:'#202723';c.stroke();
        if(selected) {c.beginPath();c.arc(x,y,10,0,Math.PI*2);c.strokeStyle='white';c.lineWidth=1;c.stroke();}
        c.font='11px Arial';
        const label=target.target+' '+shortNames[j],width=c.measureText(label).width;
        let location=null;
        for(const dy of [-12,20,-32,40,-52,60,-72,80,-92,100]) {
          for(const dx of [12,-width-12]) {
            const lx=Math.max(4,Math.min(t.width-width-4,x+dx)),ly=Math.max(14,Math.min(t.height-4,y+dy));
            const rect={x:lx-2,y:ly-12,w:width+4,h:16};
            if(!occupied.some(r=>rect.x<r.x+r.w&&rect.x+rect.w>r.x&&rect.y<r.y+r.h&&rect.y+rect.h>r.y)) {
              location={lx,ly,rect};break;
            }
          }
          if(location)break;
        }
        if(location){
          occupied.push(location.rect);c.lineWidth=.7;c.strokeStyle=color;
          c.beginPath();c.moveTo(x,y);c.lineTo(location.lx,location.ly-4);c.stroke();
          c.lineWidth=3;c.strokeStyle='#202723';c.fillStyle='white';
          c.strokeText(label,location.lx,location.ly);c.fillText(label,location.lx,location.ly);
        }
      }
    }
  }
}
function update() {
  if(!packet) return;
  const f=frame(), clip=packet.clips[f.clip], a=chosen(), p=point(), predicted=track().xy[joint];
  $('clip').value=String(f.clip);$('method').value=method;$('joint').value=joint;
  $('frameLabel').textContent=`${clip.video} · 원본 ${f.frame}프레임 · ${f.pts_s.toFixed(3)}초`;
  $('frameRange').value=String(index%21);$('frameCount').textContent=`${index%21+1} / 21`;
  $('labelA').textContent='A · '+clip.labels.A;$('labelB').textContent='B · '+clip.labels.B;
  for(const b of document.querySelectorAll('[data-athlete]')) b.setAttribute('aria-pressed',String(b.dataset.athlete===athlete));
  $('trackStatus').textContent=statusNames[track().decision]||track().decision;
  $('identity').value=a.identity;$('ownerField').hidden=a.identity!=='wrong_athlete';$('owner').value=a.prediction_owner||'';
  $('visibility').value=p.visibility;$('x').value=p.xy?p.xy[0]:'';$('y').value=p.xy?p.xy[1]:'';
  $('x').max=f.width-.1;$('y').max=f.height-.1;
  $('prediction').textContent=predicted?`AI ${predicted[0].toFixed(1)}, ${predicted[1].toFixed(1)}${track().support[joint]==='withheld'?' · 하체 연결 보류':''}`:'이 관절의 현재 AI 후보 없음';
  $('keepPoint').disabled=!predicted;
  const present=tracks().every(t=>['seed','unverified_candidate'].includes(t.decision));
  $('bothCorrect').disabled=!present;$('swap').disabled=!present;
  if($('notes').value!==row().notes)$('notes').value=row().notes;$('pointCount').textContent=Object.values(a.points).filter(v=>v.visibility!=='unreviewed').length+'개 수정';
  const touched=Object.values(feedback.reviews).filter(methods=>Object.values(methods).some(r=>r.notes||Object.values(r.athletes).some(v=>v.identity!=='unreviewed'||Object.values(v.points).some(p=>p.visibility!=='unreviewed')))).length;
  $('progress').textContent=`피드백 ${touched} / 42 프레임`;$('undo').disabled=!undo.length;$('redo').disabled=!redo.length;
  $('prev').disabled=index%21===0;$('next').disabled=index%21===20;
  draw();
}
async function navigate(next, keepPlaying=false) {
  if(!keepPlaying) stop();
  if(!packet||next<0||next>=42) return;
  const clipChanged=frame().clip!==packet.frames[next].clip;
  index=next;previewPoint=null;drag=null;
  if(!view||clipChanged) resetView();
  update(); const ticket=++imageTicket;
  if(!cache.has(index)) cache.set(index,new Promise((resolve,reject)=>{const pic=new Image();pic.onload=()=>resolve(pic);pic.onerror=()=>reject(new Error('원본 프레임을 읽을 수 없습니다.'));pic.src='/images/'+index;}));
  try {const loaded=await cache.get(index);if(ticket===imageTicket){image=loaded;imageIndex=index;draw();}}
  catch(error) {notice(error.message);stop();}
}
function stop() {playing=false;clearTimeout(playTimer);$('play').innerHTML='<i data-lucide="play"></i>';$('play').setAttribute('aria-label','관측 프레임 재생');lucide.createIcons();}
async function tick() {
  if(!playing) return;
  if(index%21===20) {stop();return;}
  const delay=(packet.frames[index+1].pts_s-frame().pts_s)*1000*($('slow').checked?3:1);
  playTimer=setTimeout(async()=>{if(!playing)return;await navigate(index+1,true);tick();},delay);
}
function history(from,to,key) {
  const entry=from.pop();if(!entry)return;to.push(entry);
  feedback.reviews[String(entry.index)][entry.method]=clone(entry[key]);method=entry.method;
  navigate(entry.index);changed();
}
function position(event) {
  const canvas=$('overlay'),rect=canvas.getBoundingClientRect(),t=transform(canvas);
  return [(event.clientX-rect.left-t.tx)/t.scale,(event.clientY-rect.top-t.ty)/t.scale];
}
function validPosition(xy) {return xy.every(Number.isFinite)&&xy[0]>=0&&xy[1]>=0&&xy[0]<frame().width&&xy[1]<frame().height;}
function setPoint(xy) {if(!validPosition(xy)){notice('원본 이미지 안의 좌표를 지정하세요.');return;}edit(r=>{r.athletes[athlete].points[joint]={visibility:'visible',xy:xy.map((v,i)=>Math.min((i?frame().height:frame().width)-.1,Math.round(v*10)/10))};});}
$('overlay').addEventListener('pointerdown',event=>{
  if(imageIndex!==index||event.button!==0)return;stop();
  const p=position(event), t=transform($('overlay'));
  if(mode==='pan') drag={kind:'pan',x:event.clientX,y:event.clientY,cx:view.cx,cy:view.cy};
  else {
    if(!validPosition(p))return;
    let best=null;
    for(const target of tracks()) for(const [j,v] of Object.entries(visiblePoints(target))) {
      const distance=Math.hypot(v.xy[0]-p[0],v.xy[1]-p[1])*t.scale;
      if(distance<=13&&(!best||distance<best.distance))best={athlete:target.target,joint:j,distance};
    }
    if(best){athlete=best.athlete;joint=best.joint;update();}
    drag={kind:'point'};previewPoint=p;draw();
  }
  $('overlay').setPointerCapture(event.pointerId);
});
$('overlay').addEventListener('pointermove',event=>{
  if(!drag)return;
  if(drag.kind==='pan'){const t=transform($('overlay'));view.cx=drag.cx-(event.clientX-drag.x)/t.scale;view.cy=drag.cy-(event.clientY-drag.y)/t.scale;draw();}
  else {const p=position(event);if(validPosition(p)){previewPoint=p;draw();}}
});
$('overlay').addEventListener('pointerup',event=>{if(!drag)return;const p=previewPoint,kind=drag.kind;drag=null;previewPoint=null;if(kind==='point'&&p)setPoint(p);draw();if($('overlay').hasPointerCapture(event.pointerId))$('overlay').releasePointerCapture(event.pointerId);});
$('overlay').addEventListener('pointercancel',()=>{drag=null;previewPoint=null;draw();});
$('clip').onchange=()=>navigate(Number($('clip').value)*21);
$('method').onchange=()=>{stop();method=$('method').value;update();};
$('joint').onchange=()=>{joint=$('joint').value;update();};
for(const button of document.querySelectorAll('[data-athlete]')) button.onclick=()=>{athlete=button.dataset.athlete;update();};
$('identity').onchange=()=>edit(r=>{r.athletes[athlete].identity=$('identity').value;r.athletes[athlete].prediction_owner=null;});
$('owner').onchange=()=>edit(r=>{r.athletes[athlete].prediction_owner=$('owner').value||null;});
$('bothCorrect').onclick=()=>edit(r=>{for(const a of 'AB'){r.athletes[a].identity='correct';r.athletes[a].prediction_owner=null;}});
$('swap').onclick=()=>edit(r=>{for(const a of 'AB'){r.athletes[a].identity='wrong_athlete';r.athletes[a].prediction_owner=a==='A'?'B':'A';}});
$('visibility').onchange=()=>{
  const state=$('visibility').value,xy=point().xy||track().xy[joint];
  if(state==='visible'&&!xy){notice('오른쪽 이미지에서 관절 위치를 지정하세요.');update();return;}
  edit(r=>{r.athletes[athlete].points[joint]={visibility:state,xy:state==='visible'?clone(xy):null};});
};
for(const id of ['x','y']) $(id).onchange=()=>{if($('x').value!==''&&$('y').value!=='')setPoint([Number($('x').value),Number($('y').value)]);};
$('keepPoint').onclick=()=>setPoint(clone(track().xy[joint]));
$('clearPoint').onclick=()=>edit(r=>{r.athletes[athlete].points[joint]={visibility:'unreviewed',xy:null};});
$('notes').onchange=()=>edit(r=>{r.notes=$('notes').value;});
$('notes').oninput=()=>{const value=$('notes').value;edit(r=>{r.notes=value;});$('notes').focus();};
$('prev').onclick=()=>navigate(index-1);$('next').onclick=()=>navigate(index+1);
$('frameRange').oninput=()=>navigate(Math.floor(index/21)*21+Number($('frameRange').value));
$('play').onclick=async()=>{if(playing){stop();return;}if(index%21===20)await navigate(index-20);playing=true;$('play').innerHTML='<i data-lucide="pause"></i>';$('play').setAttribute('aria-label','관측 프레임 일시정지');lucide.createIcons();tick();};
$('zoom').oninput=()=>{view.zoom=Number($('zoom').value);draw();};
$('fit').onclick=()=>{resetView();draw();};$('full').onclick=()=>{resetView(true);draw();};
for(const tool of ['edit','pan']) $(tool).onclick=()=>{mode=tool;$('overlay').classList.toggle('pan',tool==='pan');$('edit').setAttribute('aria-pressed',String(tool==='edit'));$('pan').setAttribute('aria-pressed',String(tool==='pan'));};
for(const id of ['showAI','showLower']) $(id).onchange=draw;
$('undo').onclick=()=>history(undo,redo,'before');$('redo').onclick=()=>history(redo,undo,'after');
$('save').onclick=save;
$('export').onclick=()=>{const url=URL.createObjectURL(new Blob([JSON.stringify({packet_id:packet.packet_id,base_revision:revision,feedback},null,2)],{type:'application/json'}));const link=document.createElement('a');link.href=url;link.download='bjj-tracking-feedback.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
$('reload').onclick=async()=>{stop();if(saving){notice('저장이 끝난 뒤 다시 불러오세요.');return;}if(dirty&&!confirm('미저장 변경을 버리고 서버 저장본으로 돌아갈까요?'))return;clearTimeout(saveTimer);localStorage.removeItem(draftKey);await load(false);};
$('videoOpen').onclick=()=>{stop();const video=$('video'),source='/video/'+frame().clip,time=frame().pts_s;if(video.getAttribute('src')!==source){video.src=source;video.onloadedmetadata=()=>{video.currentTime=time;};}else video.currentTime=time;$('videoDialog').showModal();};
function closeVideo(){ $('video').pause();$('videoDialog').close(); }
$('videoClose').onclick=closeVideo;$('videoDialog').addEventListener('cancel',()=>$('video').pause());
window.addEventListener('beforeunload',event=>{if(dirty){event.preventDefault();event.returnValue='';}});
new ResizeObserver(draw).observe(document.querySelector('.views'));
async function load(recover=true) {
  const response=await fetch('/api/session');if(!response.ok)throw new Error('검토 자료를 불러오지 못했습니다.');
  const data=await response.json();packet=data.packet;feedback=data.feedback;revision=data.revision;csrf=data.csrf;
  draftKey='bjj-identity-feedback:'+packet.packet_id;dirty=false;blocked=false;undo.length=0;redo.length=0;notice();
  if(recover){let draft;try{draft=JSON.parse(localStorage.getItem(draftKey));}catch{}if(draft&&draft.feedback.packet_id===packet.packet_id&&JSON.stringify(draft.feedback)!==JSON.stringify(feedback)){
    if(confirm('저장되지 않은 임시 수정 내용을 복원할까요?')){feedback=draft.feedback;dirty=true;if(draft.revision!==revision){revision=draft.revision;blocked=true;notice('임시 수정과 서버 저장본이 다릅니다. 내보내기 후 저장본을 다시 불러오세요.');}}
    else localStorage.removeItem(draftKey);
  }}
  saveLabel(dirty?(blocked?'저장 충돌':'임시 수정 복원'):'저장됨');resetView();update();await navigate(index);lucide.createIcons();
}
load().catch(error=>{notice(error.message);saveLabel('불러오기 실패');});
