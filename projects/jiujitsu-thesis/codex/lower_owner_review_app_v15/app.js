'use strict';
const $=id=>document.getElementById(id),clone=v=>structuredClone(v);
const names={torso:'몸통 기준점',knee_1:'무릎 1',knee_2:'무릎 2',ankle_1:'발목 1',ankle_2:'발목 2'};
const states={unreviewed:'미검토',visible:'보임',occluded:'가려짐',out_of_frame:'화면 밖',owner_uncertain:'소유권 불확실'};
const slot=new URLSearchParams(location.search).get('reviewer'),token=new URLSearchParams(location.hash.slice(1)).get('access');
let packet,review,revision,csrf,storeId,draftKey,index=0,athlete='A',joint='torso',images={},videos={},history=[],future=[],dirty=false,busy=false,blocked=false,timer,version=0;
let zoom=1,panX=0,panY=0,panMode=false,pointer=null,draftCandidate=null,practice=[];
const headers=()=>({'X-Review-Slot':slot||'','X-Review-Access':token||'','X-Review-CSRF':csrf||'','Content-Type':'application/json'});
const frame=()=>packet.frames[index],current=()=>review.frames[frame().key],person=()=>current().athletes[athlete];
const message=s=>$('message').textContent=s;
function draft(){try{localStorage.setItem(draftKey,JSON.stringify({base:revision,review}));}catch(e){message('임시 저장 실패. 내보내기로 작업을 보관하세요.');}}
function changed(){review.submitted=false;dirty=true;version++;draft();clearTimeout(timer);timer=setTimeout(save,600);render();}
function edit(fn){history.push(clone(review));if(history.length>80)history.shift();future=[];fn();changed();}
async function save(){
  clearTimeout(timer);if(!dirty||busy||blocked)return;busy=true;const sent=clone(review),v=version;render();
  try{const res=await fetch('/api/save',{method:'POST',headers:headers(),body:JSON.stringify({review:sent,expected_revision:revision})});const data=await res.json();
    if(!res.ok){if(res.status===409)blocked=true;throw Error(data.error||'저장 실패');}
    revision=data.revision;dirty=v!==version;if(!dirty)localStorage.removeItem(draftKey);else draft();message('');
  }catch(e){message(e.message);blocked=true;draft();}
  finally{busy=false;render();if(dirty&&!blocked)timer=setTimeout(save,100);}
}
function complete(f){return Object.values(f.athletes).every(p=>p.identity!=='unreviewed'&&Object.values(p.points).every(q=>q.state!=='unreviewed'));}
function ready(){return Object.values(review.frames).every(complete)&&Object.values(review.cases).every(c=>c.A.trim()&&c.B.trim())&&review.reviewer_name.trim()&&review.prediction_exposure!=='unreviewed';}
function render(){
  if(!review)return;$('reviewerTag').textContent=`검토자 ${slot}${review.annotation_source==='qa'?' · QA':''}`;
  $('saveState').textContent=blocked?'저장 실패 · 작업 보존':busy?'저장 중':dirty?'미저장':'저장됨';
  $('identity').value=person().identity;const c=review.cases[frame().case];$('descriptorA').value=c.A;$('descriptorB').value=c.B;
  $('reviewerName').value=review.reviewer_name;$('expert').checked=review.expert_confirmed;$('exposure').value=review.prediction_exposure;$('notes').value=current().notes;
  const count=Object.values(review.frames).flatMap(f=>Object.values(f.athletes)).flatMap(p=>Object.values(p.points)).filter(p=>p.state!=='unreviewed').length;
  $('count').textContent=`${count} / ${packet.frames.length*10}`;$('frameCount').textContent=`${Object.values(review.frames).filter(complete).length} / ${packet.frames.length}장 완료`;
  $('frameMeta').textContent=`${index+1} / ${packet.frames.length} · ${frame().case} · 원본 ${frame().source_time_s.toFixed(2)}초`;
  $('selection').textContent=`${athlete} · ${names[joint]}`;$('submit').disabled=!ready()||busy||blocked;
  $('submittedState').textContent=review.submitted?'제출 완료 · 비교 평가 대기':'미제출';
  $('undo').disabled=!history.length;$('redo').disabled=!future.length;$('previous').disabled=index===0;$('next').disabled=index===packet.frames.length-1;
  for(const a of ['A','B'])$('athlete'+a).setAttribute('aria-pressed',a===athlete);
  for(const row of document.querySelectorAll('.jointRow')){const j=row.dataset.joint;row.classList.toggle('active',j===joint);row.classList.toggle('done',person().points[j].state!=='unreviewed');row.querySelector('select').value=person().points[j].state;}
  document.querySelectorAll('#frames button').forEach((b,i)=>{b.setAttribute('aria-pressed',i===index);b.classList.toggle('done',complete(review.frames[packet.frames[i].key]));});draw();
}
function advance(){if(!$('autoNext').checked)return;const options=['A','B'].flatMap(a=>Object.keys(names).map(j=>[a,j]));const start=options.findIndex(([a,j])=>a===athlete&&j===joint);
  for(let n=1;n<=10;n++){const [a,j]=options[(start+n)%10];if(current().athletes[a].points[j].state==='unreviewed'){athlete=a;joint=j;break;}}render();}
function hide(state){edit(()=>person().points[joint]={state,xy:null});advance();}
function transform(){const c=$('canvas'),w=c.clientWidth,h=c.clientHeight,s=Math.min(w/640,h/360)*zoom;return{s,x:(w-640*s)/2+panX,y:(h-360*s)/2+panY};}
function point(e){const b=$('canvas').getBoundingClientRect(),t=transform();return[(e.clientX-b.left-t.x)/t.s,(e.clientY-b.top-t.y)/t.s];}
function draw(){if(!packet)return;const c=$('canvas'),ctx=c.getContext('2d'),d=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;c.width=Math.round(w*d);c.height=Math.round(h*d);ctx.setTransform(d,0,0,d,0,0);ctx.fillStyle='#dfe6e2';ctx.fillRect(0,0,w,h);const t=transform();if(images[frame().key])ctx.drawImage(images[frame().key],t.x,t.y,640*t.s,360*t.s);
  if(review)for(const a of ['A','B'])for(const [j,p] of Object.entries(current().athletes[a].points)){if(!p.xy)continue;const x=t.x+p.xy[0]*t.s,y=t.y+p.xy[1]*t.s;ctx.beginPath();ctx.arc(x,y,athlete===a&&joint===j?6:4,0,Math.PI*2);ctx.fillStyle=a==='A'?'#ffcc35':'#33cee2';ctx.fill();ctx.strokeStyle='#111';ctx.stroke();ctx.font='12px "Malgun Gothic",sans-serif';const label=a+' '+names[j],width=ctx.measureText(label).width;const lx=Math.max(3,Math.min(w-width-6,x+9)),ly=Math.max(16,Math.min(h-4,y-7));ctx.fillStyle='#fffffff0';ctx.fillRect(lx-3,ly-13,width+6,17);ctx.fillStyle='#192821';ctx.fillText(label,lx,ly);}
  $('zoomLabel').textContent=Math.round(zoom*100)+'%';
}
function mark(xy){if(person().identity!=='identifiable'){message('먼저 현재 선수 구분을 ‘구분 가능’으로 선택하세요.');return false;}if(xy.some((v,i)=>!Number.isFinite(v)||v<0||v>=(i===0?640:360)))return false;edit(()=>person().points[joint]={state:'visible',xy:xy.map(v=>Math.round(v*100)/100)});return true;}
function setupCanvas(){const c=$('canvas');new ResizeObserver(draw).observe($('canvasWrap'));
  c.onpointerdown=e=>{c.setPointerCapture(e.pointerId);pointer={id:e.pointerId,x:e.clientX,y:e.clientY,pan:panMode,oldX:panX,oldY:panY,drag:false};if(panMode)return;const xy=point(e),t=transform();let nearest=null,best=12/t.s;for(const a of ['A','B'])for(const [j,p] of Object.entries(current().athletes[a].points)){if(!p.xy)continue;const dist=Math.hypot(xy[0]-p.xy[0],xy[1]-p.xy[1]);if(dist<best){best=dist;nearest=[a,j];}}if(nearest){[athlete,joint]=nearest;pointer.drag=true;pointer.before=clone(review);render();}};
  c.onpointermove=e=>{if(!pointer||pointer.id!==e.pointerId)return;if(pointer.pan){panX=pointer.oldX+e.clientX-pointer.x;panY=pointer.oldY+e.clientY-pointer.y;draw();}else if(pointer.drag){const xy=point(e);if(xy[0]>=0&&xy[0]<640&&xy[1]>=0&&xy[1]<360){person().points[joint].xy=xy.map(v=>Math.round(v*100)/100);draw();}}};
  c.onpointerup=e=>{if(!pointer)return;const p=pointer;pointer=null;if(p.pan)return;if(p.drag){if(JSON.stringify(p.before)!==JSON.stringify(review)){history.push(p.before);future=[];changed();}}else if(Math.hypot(e.clientX-p.x,e.clientY-p.y)<7&&mark(point(e)))advance();};
  c.onpointercancel=()=>{if(pointer?.before){review=pointer.before;render();}pointer=null;};
}
function chooseFrame(i){index=i;athlete='A';joint='torso';zoom=1;panX=panY=0;message('');render();}
function example(){const c=$('example'),x=c.getContext('2d');x.clearRect(0,0,780,260);x.fillStyle='#f4f8f7';x.fillRect(0,0,780,260);x.font='15px "Malgun Gothic",sans-serif';
  for(let p=0;p<3;p++){const o=25+p*255;x.fillStyle='#24362d';x.fillText(['보이는 관절 중심','가려지면 좌표 없음','겹친 관절의 주인 확인'][p],o,26);x.strokeStyle=p===2?'#3cc5d5':'#e9b52b';x.lineWidth=17;x.lineCap='round';x.beginPath();x.moveTo(o+50,65);x.lineTo(o+68,128);x.lineTo(o+135,153);x.lineTo(o+170,218);x.stroke();x.fillStyle='#596b61';x.beginPath();x.arc(o+45,50,18,0,Math.PI*2);x.fill();
    if(p===0){for(const [a,b,label] of [[135,153,'무릎'],[170,218,'발목']]){x.strokeStyle='#c2343a';x.lineWidth=2;x.beginPath();x.arc(o+a,b,8,0,Math.PI*2);x.stroke();x.fillStyle='#24362d';x.fillText(label,o+a+13,b+5);}}
    if(p===1){x.fillStyle='#899992';x.fillRect(o+103,124,83,75);x.fillStyle='#24362d';x.fillText('가려짐 → 좌표 없음',o+28,242);}
    if(p===2){x.strokeStyle='#e9b52b';x.beginPath();x.moveTo(o+190,55);x.lineTo(o+157,133);x.lineTo(o+105,162);x.lineTo(o+80,218);x.stroke();x.fillStyle='#24362d';x.fillText('주인을 모르면 소유권 불확실',o+5,242);}
  }for(const [a,b] of practice){x.strokeStyle='#c2343a';x.lineWidth=2;x.beginPath();x.arc(a,b,8,0,Math.PI*2);x.stroke();}
}
function download(){const blob=new Blob([JSON.stringify(review,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=`lower_owner_v15_reviewer${slot}${review.submitted?'_submitted':'_draft'}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
async function contextVideo(){try{const f=frame();if(!videos[f.case]){const r=await fetch('/video/'+f.case,{headers:headers()});if(!r.ok)throw Error('영상 불러오기 실패');videos[f.case]=URL.createObjectURL(await r.blob());}const v=$('video');v.src=videos[f.case];v.onloadedmetadata=()=>{v.currentTime=Math.min(Math.max(0,f.context_time_s-.6),v.duration);};$('videoDialog').showModal();}catch(e){message(e.message);}}
function setup(){
  for(const [j,name] of Object.entries(names)){const row=document.createElement('div');row.className='jointRow';row.dataset.joint=j;const b=document.createElement('button');b.textContent=name;b.onclick=()=>{joint=j;render();};const s=document.createElement('select');s.setAttribute('aria-label',name+' 상태');for(const [value,label] of Object.entries(states)){const o=document.createElement('option');o.value=value;o.textContent=label;s.append(o);}s.onchange=()=>{joint=j;if(s.value==='visible'){message('원본에서 해당 관절을 클릭하세요.');render();}else hide(s.value);};row.append(b,s);$('jointRows').append(row);}
  packet.frames.forEach((f,i)=>{const b=document.createElement('button');b.textContent=i+1;b.title=f.case+' · '+f.source_time_s.toFixed(2)+'초';b.onclick=()=>chooseFrame(i);$('frames').append(b);});
  for(const a of ['A','B']){$('athlete'+a).onclick=()=>{athlete=a;joint='torso';render();};$('descriptor'+a).oninput=e=>edit(()=>review.cases[frame().case][a]=e.target.value);}
  $('identity').onchange=e=>{const value=e.target.value;if(value!=='identifiable'&&Object.values(person().points).some(p=>p.xy)){if(!confirm('이미 표시한 이 선수의 점을 모두 소유권 불확실로 바꿀까요?'))return render();edit(()=>{person().identity=value;for(const j of Object.keys(names))person().points[j]={state:'owner_uncertain',xy:null};});}else edit(()=>person().identity=value);};
  $('unknownAll').onclick=()=>{if(Object.values(person().points).some(p=>p.xy)&&!confirm('이미 표시한 점도 소유권 불확실로 바꿀까요?'))return;edit(()=>{person().identity='uncertain';for(const j of Object.keys(names))person().points[j]={state:'owner_uncertain',xy:null};});advance();};
  $('occluded').onclick=()=>hide('occluded');$('outside').onclick=()=>hide('out_of_frame');$('uncertain').onclick=()=>hide('owner_uncertain');
  $('reviewerName').oninput=e=>edit(()=>review.reviewer_name=e.target.value);$('expert').onchange=e=>edit(()=>review.expert_confirmed=e.target.checked);$('exposure').onchange=e=>edit(()=>review.prediction_exposure=e.target.value);$('notes').oninput=e=>edit(()=>current().notes=e.target.value);
  $('undo').onclick=()=>{if(!history.length)return;future.push(clone(review));review=history.pop();changed();};$('redo').onclick=()=>{if(!future.length)return;history.push(clone(review));review=future.pop();changed();};
  $('zoomIn').onclick=()=>{zoom=Math.min(4,zoom*1.25);draw();};$('zoomOut').onclick=()=>{zoom=Math.max(1,zoom/1.25);draw();};$('fit').onclick=()=>{zoom=1;panX=panY=0;draw();};$('pan').onclick=()=>{panMode=!panMode;$('pan').setAttribute('aria-pressed',panMode);};
  $('previous').onclick=()=>chooseFrame(Math.max(0,index-1));$('next').onclick=()=>chooseFrame(Math.min(packet.frames.length-1,index+1));
  $('guide').onclick=()=>{example();$('guideDialog').showModal();};for(const id of ['closeGuide','startReview'])$(id).onclick=()=>{localStorage.setItem('lower-owner-guide:'+packet.packet_id,'seen');$('guideDialog').close();};$('practiceReset').onclick=()=>{practice=[];example();};
  $('example').onclick=e=>{const b=$('example').getBoundingClientRect();practice.push([(e.clientX-b.left)*780/b.width,(e.clientY-b.top)*260/b.height]);example();};
  $('context').onclick=contextVideo;$('closeVideo').onclick=()=>{$('video').pause();$('videoDialog').close();};
  $('export').onclick=download;$('submit').onclick=async()=>{if(!ready())return;edit(()=>{});review.submitted=true;await save();if(!dirty&&!blocked)download();};
  $('restoreDraft').onclick=()=>{if(draftCandidate.base!==revision){message('서버 저장본과 충돌한 임시 작업입니다. 서버 답안을 덮어쓰지 않습니다.');return;}history.push(clone(review));review=draftCandidate.review;$('draftDialog').close();changed();};
  $('discardDraft').onclick=()=>{localStorage.removeItem(draftKey);$('draftDialog').close();};
  window.addEventListener('beforeunload',e=>{if(dirty||busy){draft();e.preventDefault();e.returnValue='';}});
  setupCanvas();if(window.lucide)lucide.createIcons();render();
}
(async()=>{try{const r=await fetch('/api/session',{headers:headers()}),d=await r.json();if(!r.ok)throw Error(d.error);({packet,review,revision,csrf}=d);storeId=d.store_id;draftKey=`lower-owner:${storeId}:${packet.packet_id}:${slot}`;
  for(const f of packet.frames){const r=await fetch('/images/'+f.key+'.png',{headers:headers()});if(!r.ok)throw Error('원본 사진 불러오기 실패');const url=URL.createObjectURL(await r.blob()),img=new Image();img.src=url;await img.decode();images[f.key]=img;}
  const raw=localStorage.getItem(draftKey);if(raw){try{draftCandidate=JSON.parse(raw);}catch(e){message('임시 작업 복구 불가');}}
  setup();if(draftCandidate)$('draftDialog').showModal();else if(!localStorage.getItem('lower-owner-guide:'+packet.packet_id)){example();$('guideDialog').showModal();}
}catch(e){message('연결 실패: '+e.message);$('saveState').textContent='연결 실패';}})();
