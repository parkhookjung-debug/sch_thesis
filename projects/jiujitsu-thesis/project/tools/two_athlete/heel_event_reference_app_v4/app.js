'use strict';
const $=id=>document.getElementById(id),packet=globalThis.REVIEW_PACKET;
const params=new URLSearchParams(location.hash.slice(1));
const qa=params.get('qa')==='1';
let slot=params.get('reviewer')||'1', review, position=0, revision=0, key, conflict=false;
const video=$('video');
const blank=()=>({schema:4,packet_id:packet.packet_id,reviewer_slot:slot,reviewer_name:'',expert_confirmed:false,independent_review_confirmed:false,prediction_exposure:'unreviewed',annotation_source:'human_self_reported',qa_fixture:qa,submitted:false,clips:Object.fromEntries(packet.clips.map(c=>[c.id,{grip_label:null,heel_evidence:false,leg_evidence:false,grip_interval:null,tap_label:null,tap_times:[],notes:''}]))});
const order=()=>packet.orders[slot],clip=()=>packet.clips.find(c=>c.id===order()[position]),row=()=>review.clips[clip().id];
function message(text){$('error').textContent=text;}
function complete(r){return r.grip_label!==null&&r.tap_label!==null&&(r.grip_label!=='heel_grip_visible'||r.heel_evidence&&r.leg_evidence);}
function persist(){
 try{const old=JSON.parse(localStorage.getItem(key)||'null');if(old&&old.revision!==revision){conflict=true;throw Error('같은 검토자의 다른 창에서 저장본이 변경됐습니다. 내보내기로 현재 답안을 보관하세요.');}
 const nextRevision=revision+1;localStorage.setItem(key,JSON.stringify({revision:nextRevision,review}));revision=nextRevision;$('status').textContent=review.submitted?'완료 저장됨':'로컬 저장됨';}
 catch(e){$('status').textContent='로컬 저장 실패';message(e.message);}
}
function update(fn){if(conflict)return message('저장 충돌: 현재 답안을 내보낸 뒤 새로 열어주세요.');fn();review.submitted=false;message('');persist();renderAnswers();}
function load(){
 if(!['1','2'].includes(slot))slot='1';
 key=`heel-event-v4:${qa?'QA':'human'}:${packet.packet_id}:${slot}`;revision=0;review=blank();conflict=false;
 try{const saved=JSON.parse(localStorage.getItem(key)||'null');if(saved){if(saved.review.packet_id!==packet.packet_id||saved.review.reviewer_slot!==slot||saved.review.qa_fixture!==qa)throw Error('저장본 대상 불일치');review=saved.review;revision=saved.revision;}}
 catch(e){message(e.message);}
 $('reviewer').value=slot;position=0;$('status').textContent=qa?'QA 임시 저장':'로컬 저장';renderCase();
}
function renderAnswers(){
 const r=row();for(const field of ['grip','tap'])document.querySelectorAll(`input[name="${field}"]`).forEach(e=>e.checked=e.value===r[field+'_label']);
 $('gripEvidence').hidden=r.grip_label!=='heel_grip_visible';$('heelEvidence').checked=r.heel_evidence;$('legEvidence').checked=r.leg_evidence;
 $('start').value=r.grip_interval?.start_s??'';$('end').value=r.grip_interval?.end_s??'';$('onset').checked=r.grip_interval?.onset_censored??false;$('offset').checked=r.grip_interval?.offset_censored??false;
 $('tapTimes').hidden=r.tap_label!=='visual_tap';$('tapValues').textContent=r.tap_times.map(t=>t.toFixed(3)+' s').join(', ');$('notes').value=r.notes;
 $('name').value=review.reviewer_name;$('expert').checked=review.expert_confirmed;$('independent').checked=review.independent_review_confirmed;$('exposure').value=review.prediction_exposure;
 const done=Object.values(review.clips).filter(complete).length;$('progress').textContent=`${done} / ${packet.clips.length} 완료`;
 $('caseList').replaceChildren();order().forEach((id,i)=>{const b=document.createElement('button');b.textContent='사례 '+id.slice(-2);b.className=(i===position?'active ':'')+(complete(review.clips[id])?'done':'');b.onclick=()=>navigate(i);$('caseList').append(b);});
 $('previous').disabled=position===0;$('next').disabled=position===order().length-1;
 $('submit').textContent=review.submitted?'완료본 다시 내보내기':'검토 완료·내보내기';
}
function renderCase(){const c=clip();$('caseTitle').textContent='사례 '+c.id.slice(-2);video.pause();video.src=c.video;video.poster=c.poster;video.load();$('seek').max=c.duration_s;$('seek').value=0;$('time').textContent='0.000 s';$('start').max=c.duration_s;$('end').max=c.duration_s;renderAnswers();}
function navigate(index){if(index<0||index>=order().length)return;position=index;message('');renderCase();}
function download(){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(review,null,2)],{type:'application/json'}));a.download=`${qa?'QA-':''}heel-event-reviewer-${slot}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);}
function interval(){const a=$('start').value,b=$('end').value;if(a===''&&b==='')return update(()=>row().grip_interval=null);if(a===''||b==='')return message('선택 시각은 시작과 끝을 모두 표시하세요.');const boundary=v=>Math.abs(Number(v)-clip().duration_s)<.001?clip().duration_s:Number(v);const start=boundary(a),end=boundary(b);if(!Number.isFinite(start)||!Number.isFinite(end)||start<0||end>clip().duration_s||start>=end)return message('그립 구간의 시작·끝을 확인하세요.');update(()=>row().grip_interval={start_s:start,end_s:end,onset_censored:$('onset').checked,offset_censored:$('offset').checked});}
function mark(id){$(id).value=Math.min(clip().duration_s,video.currentTime).toFixed(6);if($('start').value!==''&&$('end').value!=='')interval();}
document.querySelectorAll('input[name="grip"]').forEach(e=>e.onchange=()=>update(()=>{row().grip_label=e.value;if(e.value!=='heel_grip_visible'){row().heel_evidence=false;row().leg_evidence=false;row().grip_interval=null;}}));
document.querySelectorAll('input[name="tap"]').forEach(e=>e.onchange=()=>update(()=>{row().tap_label=e.value;if(e.value!=='visual_tap')row().tap_times=[];}));
for(const [id,field] of [['heelEvidence','heel_evidence'],['legEvidence','leg_evidence']])$(id).onchange=()=>update(()=>row()[field]=$(id).checked);
for(const [id,field,type] of [['name','reviewer_name','text'],['expert','expert_confirmed','check'],['independent','independent_review_confirmed','check'],['exposure','prediction_exposure','text']])$(id).onchange=()=>update(()=>review[field]=type==='check'?$(id).checked:$(id).value);
$('notes').onchange=()=>update(()=>row().notes=$('notes').value);
for(const id of ['start','end','onset','offset'])$(id).onchange=interval;
$('markStart').onclick=()=>mark('start');$('markEnd').onclick=()=>mark('end');$('clearInterval').onclick=()=>update(()=>row().grip_interval=null);
$('markTap').onclick=()=>{if(row().tap_times.length>=10)return message('탭 시각은 최대 10개입니다.');update(()=>row().tap_times.push(Math.min(clip().duration_s,Number(video.currentTime.toFixed(6)))));};$('clearTap').onclick=()=>update(()=>row().tap_times=[]);
$('previous').onclick=()=>navigate(position-1);$('next').onclick=()=>navigate(position+1);
$('reviewer').onchange=()=>{slot=$('reviewer').value;location.hash=`reviewer=${slot}${qa?'&qa=1':''}`;load();};
video.ontimeupdate=()=>{$('seek').value=video.currentTime;$('time').textContent=video.currentTime.toFixed(3)+' s';};$('seek').oninput=()=>{video.currentTime=Number($('seek').value);};$('speed').onchange=()=>video.playbackRate=Number($('speed').value);
$('back').onclick=()=>{video.pause();video.currentTime=Math.max(0,video.currentTime-1/clip().average_fps);};$('forward').onclick=()=>{video.pause();video.currentTime=Math.min(clip().duration_s,video.currentTime+1/clip().average_fps);};
video.onerror=()=>message('로컬 영상 파일을 열지 못했습니다. media 폴더가 함께 있는지 확인하세요.');
$('export').onclick=download;$('submit').onclick=()=>{if(!Object.values(review.clips).every(complete))return message('각 사례의 그립·탭 상태와 그립 확인 근거를 선택하세요.');if(!review.reviewer_name.trim()||!review.expert_confirmed||!review.independent_review_confirmed||review.prediction_exposure==='unreviewed')return message('검토자 확인 항목을 완성하세요.');review.submitted=true;persist();renderAnswers();download();};
lucide.createIcons();load();
