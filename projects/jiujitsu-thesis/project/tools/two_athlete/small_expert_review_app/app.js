'use strict';
const $=id=>document.getElementById(id), clone=v=>structuredClone(v);
const jointNames={nose:'코',left_knee:'왼 무릎',right_knee:'오른 무릎',left_ankle:'왼 발목',right_ankle:'오른 발목'};
const stateNames={unreviewed:'미검토',visible:'보임',occluded:'가려짐',out_of_frame:'화면 밖',side_uncertain:'좌우 불확실',owner_uncertain:'소유권 불확실'};
const slot=new URLSearchParams(location.search).get('reviewer'),token=new URLSearchParams(location.hash.slice(1)).get('access');
let packet,review,revision,csrf,storeId,draftKey,frameIndex=0,athlete='A',joint='nose',images={},undo=[],redo=[],dirty=false,busy=false,blocked=false,timer,version=0;
let zoom=1,panX=0,panY=0,panMode=false,pointer=null,draftCandidate=null;
const headers=()=>({'X-Review-Slot':slot||'','X-Review-Access':token||'','X-Review-CSRF':csrf||'','Content-Type':'application/json'});
function message(s){$('message').textContent=s;}
function icons(){if(window.lucide)lucide.createIcons();}
function current(){return review.frames[packet.frames[frameIndex].key];}
function person(){return current().athletes[athlete];}
function persistDraft(){try{localStorage.setItem(draftKey,JSON.stringify({base:revision,review,at:new Date().toISOString()}));}catch(e){message('브라우저 임시 저장 실패. 작업을 내보내세요.');}}
function changed(){review.submitted=false;dirty=true;version++;persistDraft();$('saveState').textContent='미저장';clearTimeout(timer);if(!blocked)timer=setTimeout(save,650);render();}
function edit(fn){undo.push(clone(review));if(undo.length>60)undo.shift();redo=[];fn();changed();}
async function save(){
  clearTimeout(timer);if(!dirty||busy||blocked||!review)return;
  busy=true;const sent=clone(review),v=version;$('saveState').textContent='저장 중';
  try{
    const r=await fetch('/api/save',{method:'POST',headers:headers(),body:JSON.stringify({expected_revision:revision,review:sent})});
    const d=await r.json();if(!r.ok){if(r.status===409)blocked=true;throw Error(d.error||'저장 실패');}
    revision=d.revision;dirty=v!==version;
    if(!dirty){localStorage.removeItem(draftKey);$('saveState').textContent='저장됨';}else persistDraft();
    message('');
  }catch(e){$('saveState').textContent=blocked?'저장 충돌':'저장 실패 · 작업 보존';message(e.message);}
  finally{busy=false;if(dirty&&!blocked&&v!==version)timer=setTimeout(save,100);render();}
}
function selectionText(){return `${athlete} · ${jointNames[joint]}`;}
function render(){
  if(!review)return;
  $('reviewerTag').textContent=`검토자 ${slot}`;
  $('identity').value=person().identity;$('notes').value=current().notes;
  $('reviewerName').value=review.reviewer_name;$('expert').checked=review.expert_confirmed;$('exposure').value=review.prediction_exposure;
  for(const a of ['A','B'])$('athlete'+a).setAttribute('aria-pressed',a===athlete);
  const count=Object.values(review.frames).flatMap(f=>Object.values(f.athletes)).flatMap(a=>Object.values(a.points)).filter(p=>p.state!=='unreviewed').length;
  $('count').textContent=`${count} / 30`;$('selection').textContent=selectionText();
  const f=packet.frames[frameIndex];$('frameMeta').textContent=`${frameIndex+1} / 3 · ${f.pts_s.toFixed(3)}초 · 원본 프레임 ${f.frame}`;
  $('submittedState').textContent=review.submitted?'제출됨':'미제출';
  $('undo').disabled=!undo.length;$('redo').disabled=!redo.length;
  $('submit').disabled=busy||blocked||count!==30||!review.reviewer_name.trim()||!review.expert_confirmed||review.prediction_exposure==='unreviewed'||Object.values(review.frames).some(f=>Object.values(f.athletes).some(a=>a.identity==='unreviewed'));
  document.querySelectorAll('#frames button').forEach((b,i)=>b.setAttribute('aria-pressed',i===frameIndex));
  document.querySelectorAll('.jointRow').forEach(row=>{
    const j=row.dataset.joint,p=person().points[j];row.classList.toggle('active',joint===j);row.classList.toggle('done',p.state!=='unreviewed');
    row.querySelector('select').value=p.state;row.querySelector('.erase').disabled=p.state==='unreviewed';
  });
  draw();
}
function nextPoint(){
  if(!$('autoNext').checked)return;
  const options=['A','B'].flatMap(a=>Object.keys(jointNames).map(j=>[a,j]));let start=options.findIndex(([a,j])=>a===athlete&&j===joint);
  for(let step=1;step<=10;step++){const [a,j]=options[(start+step)%10];if(current().athletes[a].points[j].state==='unreviewed'){athlete=a;joint=j;break;}}
  render();
}
function setHidden(j,state){
  if(state==='visible'){joint=j;message('선수 구분을 확인한 뒤 원본의 해당 점을 표시하세요.');render();return;}
  edit(()=>{person().points[j]={state,xy:null};});joint=j;nextPoint();
}
function transform(){const c=$('canvas'),w=c.clientWidth,h=c.clientHeight,s=Math.min(w/640,h/360)*zoom;return {s,x:(w-640*s)/2+panX,y:(h-360*s)/2+panY};}
function canvasPoint(e){const b=$('canvas').getBoundingClientRect(),t=transform();return [(e.clientX-b.left-t.x)/t.s,(e.clientY-b.top-t.y)/t.s];}
function draw(){
  if(!packet)return;const c=$('canvas'),ctx=c.getContext('2d'),ratio=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;
  c.width=Math.round(w*ratio);c.height=Math.round(h*ratio);ctx.setTransform(ratio,0,0,ratio,0,0);ctx.fillStyle='#e1e5e4';ctx.fillRect(0,0,w,h);
  const t=transform(),img=images[packet.frames[frameIndex].key];if(img)ctx.drawImage(img,t.x,t.y,640*t.s,360*t.s);
  if(!review)return;
  for(const a of ['A','B'])for(const [j,p] of Object.entries(current().athletes[a].points)){
    if(p.state!=='visible'||!p.xy)continue;
    const x=t.x+p.xy[0]*t.s,y=t.y+p.xy[1]*t.s,active=a===athlete&&j===joint;
    ctx.beginPath();ctx.arc(x,y,active?6:4,0,Math.PI*2);ctx.fillStyle=a==='A'?'#e5bf19':'#36daed';ctx.fill();ctx.strokeStyle='#111';ctx.lineWidth=1.5;ctx.stroke();
    const label=`${a} ${jointNames[j]}`;ctx.font='12px "Malgun Gothic",sans-serif';const width=ctx.measureText(label).width;
    const lx=Math.max(2,Math.min(w-width-7,x+9)),ly=Math.max(15,Math.min(h-4,y-8));
    ctx.fillStyle='#ffffffee';ctx.fillRect(lx-3,ly-12,width+6,16);ctx.fillStyle='#13251e';ctx.fillText(label,lx,ly);
  }
  $('zoomLabel').textContent=`${Math.round(zoom*100)}%`;
}
function mark(xy){
  if(person().identity!=='identifiable'){message('먼저 이 선수의 구분 가능 여부를 선택하세요.');return false;}
  if(xy.some((x,i)=>!Number.isFinite(x)||x<0||x>=(i===0?640:360))){message('원본 이미지 안의 점을 선택하세요.');return false;}
  edit(()=>{person().points[joint]={state:'visible',xy:xy.map(x=>Math.round(x*100)/100)};});return true;
}
function setupCanvas(){
  const c=$('canvas');new ResizeObserver(draw).observe($('canvasWrap'));
  c.addEventListener('pointerdown',e=>{
    c.setPointerCapture(e.pointerId);const b=c.getBoundingClientRect();pointer={id:e.pointerId,x:e.clientX,y:e.clientY,oldX:panX,oldY:panY,pan:panMode,drag:null};
    if(panMode)return;
    const t=transform();let near=null,best=11;
    for(const a of ['A','B'])for(const [j,p] of Object.entries(current().athletes[a].points)){
      if(!p.xy)continue;const d=Math.hypot(e.clientX-b.left-t.x-p.xy[0]*t.s,e.clientY-b.top-t.y-p.xy[1]*t.s);
      if(d<best){best=d;near=[a,j];}
    }
    if(near){[athlete,joint]=near;pointer.drag=near;pointer.before=clone(review);render();}
  });
  c.addEventListener('pointermove',e=>{
    if(!pointer||pointer.id!==e.pointerId)return;
    if(pointer.pan){panX=pointer.oldX+e.clientX-pointer.x;panY=pointer.oldY+e.clientY-pointer.y;draw();}
    else if(pointer.drag){const xy=canvasPoint(e);if(xy[0]>=0&&xy[0]<640&&xy[1]>=0&&xy[1]<360){person().points[joint].xy=xy.map(x=>Math.round(x*100)/100);draw();}}
  });
  c.addEventListener('pointerup',e=>{
    if(!pointer)return;const p=pointer;pointer=null;
    if(p.pan)return;
    if(p.drag){if(JSON.stringify(p.before)!==JSON.stringify(review)){undo.push(p.before);redo=[];changed();}}
    else if(Math.hypot(e.clientX-p.x,e.clientY-p.y)<8&&mark(canvasPoint(e)))nextPoint();
  });
  c.addEventListener('pointercancel',()=>{if(pointer?.before)review=pointer.before;pointer=null;render();});
}
async function load(){
  const r=await fetch('/api/session',{headers:headers()});const d=await r.json();if(!r.ok)throw Error(d.error);
  packet=d.packet;review=d.review;revision=d.revision;csrf=d.csrf;storeId=d.store_id;
  draftKey=`small-review:${storeId}:${packet.packet_id}:${slot}`;
  await Promise.all(packet.frames.map(f=>new Promise((resolve,reject)=>{const i=new Image();i.onload=()=>{images[f.key]=i;resolve();};i.onerror=reject;i.src=`/images/${f.key}.png`;})));
  $('frames').replaceChildren(...packet.frames.map((f,i)=>{const b=document.createElement('button');b.type='button';b.setAttribute('aria-label',`프레임 ${i+1}`);const img=document.createElement('img');img.src=`/images/${f.key}.png`;img.alt='';const s=document.createElement('span');s.textContent=`${i+1} · ${f.pts_s.toFixed(2)}초`;b.append(img,s);b.onclick=()=>{frameIndex=i;zoom=1;panX=panY=0;render();};return b;}));
  $('jointRows').replaceChildren(...Object.entries(jointNames).map(([j,name])=>{
    const row=document.createElement('div');row.className='jointRow';row.dataset.joint=j;
    const b=document.createElement('button');b.textContent=name;b.onclick=()=>{joint=j;render();};
    const s=document.createElement('select');s.setAttribute('aria-label',name+' 상태');for(const [value,label] of Object.entries(stateNames)){const o=document.createElement('option');o.value=value;o.textContent=label;s.append(o);}s.onchange=()=>setHidden(j,s.value);
    const erase=document.createElement('button');erase.className='erase';erase.title=name+' 지우기';erase.setAttribute('aria-label',erase.title);erase.innerHTML='<i data-lucide="eraser"></i>';erase.onclick=()=>edit(()=>{person().points[j]={state:'unreviewed',xy:null};});row.append(b,s,erase);return row;
  }));
  icons();$('saveState').textContent='저장됨';render();
  try{const local=JSON.parse(localStorage.getItem(draftKey)||'null');if(local&&JSON.stringify(local.review)!==JSON.stringify(review)){
    draftCandidate=local;$('draftStatus').textContent=local.base===revision?'이 창의 미저장 작업이 있습니다.':'서버 저장본도 변경되었습니다. 복구 시 저장 충돌을 확인해야 합니다.';$('draftDialog').showModal();
  }}catch(e){message('임시 저장본 확인 실패. 내보내기 후 다시 확인하세요.');}
  await updateEvaluation();
}
async function updateEvaluation(){
  try{const r=await fetch('/api/evaluation',{headers:headers()}),d=await r.json();if(!r.ok)throw Error(d.error);
    $('evaluation').textContent=d.metrics_ready?'두 검토자 합의 · 잠정 개발 평가 산출 가능':d.status==='prior_prediction_exposure_not_independent'?'AI 예측 사전 노출 · 독립 평가 제외':d.status==='distinct_reviewers_required'?'서로 다른 검토자 필요':d.status==='no_eligible_reference'?'평가 가능 합의점 없음 · 정확도 미산출':'전문가 검토 대기 · 정확도 미산출';
  }catch(e){$('evaluation').textContent='평가 상태 확인 실패';}
}
function bind(){
  for(const a of ['A','B'])$('athlete'+a).onclick=()=>{athlete=a;render();};
  $('identity').onchange=()=>{const value=$('identity').value;if(value!=='identifiable'&&Object.values(person().points).some(p=>p.xy)){
    if(!confirm('이 선수의 표시 좌표를 모두 지우고 소유권 불확실로 바꿀까요?'))return render();
    edit(()=>{person().identity=value;for(const j of Object.keys(jointNames))person().points[j]={state:'owner_uncertain',xy:null};});
  }else edit(()=>{person().identity=value;});};
  $('unknownAll').onclick=()=>{if(!confirm('이 프레임의 해당 선수 5점을 소유권 불확실로 바꿀까요?'))return;
    edit(()=>{person().identity='uncertain';for(const j of Object.keys(jointNames))person().points[j]={state:'owner_uncertain',xy:null};});nextPoint();};
  $('notes').onchange=()=>edit(()=>{current().notes=$('notes').value;});
  $('reviewerName').onchange=()=>edit(()=>{review.reviewer_name=$('reviewerName').value;});
  $('expert').onchange=()=>edit(()=>{review.expert_confirmed=$('expert').checked;});
  $('exposure').onchange=()=>edit(()=>{review.prediction_exposure=$('exposure').value;});
  $('undo').onclick=()=>{if(undo.length){redo.push(clone(review));review=undo.pop();changed();}};
  $('redo').onclick=()=>{if(redo.length){undo.push(clone(review));review=redo.pop();changed();}};
  $('zoomIn').onclick=()=>{zoom=Math.min(4,zoom*1.25);draw();};$('zoomOut').onclick=()=>{zoom=Math.max(1,zoom/1.25);draw();};$('fit').onclick=()=>{zoom=1;panX=panY=0;draw();};
  $('pan').onclick=()=>{panMode=!panMode;$('pan').setAttribute('aria-pressed',panMode);$('canvas').style.cursor=panMode?'grab':'crosshair';};
  $('save').onclick=save;
  $('export').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({packet_id:packet.packet_id,base_revision:revision,review},null,2)],{type:'application/json'}));a.download=`reviewer_${slot}_working.json`;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);};
  $('reload').onclick=async()=>{if((dirty||busy)&&!confirm('미저장 작업을 버리고 서버 저장본을 불러올까요? 먼저 내보내기를 권장합니다.'))return;if(busy)return;
    clearTimeout(timer);localStorage.removeItem(draftKey);dirty=blocked=false;undo=[];redo=[];try{await load();message('');}catch(e){message(e.message);}};
  $('submit').onclick=async()=>{if(busy||blocked)return;if(!confirm('모든 표시와 검토자 정보를 확인하고 제출할까요?'))return;
    review.submitted=true;dirty=true;version++;persistDraft();await save();await updateEvaluation();render();};
  $('context').onclick=()=>{$('videoDialog').showModal();};$('closeVideo').onclick=()=>{$('video').pause();$('videoDialog').close();};$('videoDialog').addEventListener('close',()=>$('video').pause());
  $('restoreDraft').onclick=()=>{if(draftCandidate.base!==revision)blocked=true;review=draftCandidate.review;dirty=true;version++;$('draftDialog').close();render();$('saveState').textContent=blocked?'저장 충돌 · 내보내기 필요':'미저장';if(!blocked)save();else message('서버의 새 저장본과 충돌합니다. 내보내기 후 새 저장본을 확인하세요.');};
  $('discardDraft').onclick=()=>{localStorage.removeItem(draftKey);$('draftDialog').close();};
  window.addEventListener('beforeunload',e=>{if(dirty||busy){e.preventDefault();e.returnValue='';}});
  document.addEventListener('keydown',e=>{if(/INPUT|TEXTAREA|SELECT/.test(e.target.tagName))return;if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='z'){e.preventDefault();$(e.shiftKey?'redo':'undo').click();}});
}
bind();setupCanvas();icons();load().catch(e=>{message(e.message||'연결 실패');$('saveState').textContent='연결 실패';});
