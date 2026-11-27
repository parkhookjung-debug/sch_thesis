'use strict';
const $=id=>document.getElementById(id),clone=x=>JSON.parse(JSON.stringify(x));
const slot=new URLSearchParams(location.search).get('reviewer')||'1';
const access=new URLSearchParams(location.hash.slice(1)).get('access')||'';
const names={unreviewed:'미검토',entanglement:'하체 얽힘',heel_control_visible:'힐훅 형태 파지',other_foot_control:'다른 발 제어',other_or_none:'기타 동작',unassessable:'판단 불가'};
let session,review,ci=0,si=0,blob,serial=0,saving=false,timer,dirty=false,conflict=false,loading=false;
let history=[],future=[];const video=$('video');
function headers(){return {'X-Review-Slot':slot,'X-Review-Access':access};}
function clip(){return session.packet.clips[ci];}function current(){return review.clips[clip().id];}
function segment(){return current().segments[si];}
function suggested(s){const d=clip().draft_segments.find(x=>x.start_s<=s.start_s&&s.end_s<=x.end_s);return d?.suggested_label||'unreviewed';}
function shown(s){return s.reviewed?s.label:suggested(s);}
function icons(){globalThis.lucide?.createIcons();}
function fail(message){$('error').textContent=message;}
function stamp(){review.submitted=false;dirty=true;$('saveState').textContent='미저장';clearTimeout(timer);timer=setTimeout(()=>save().catch(()=>{}),400);render();}
function edit(fn){if(conflict)return fail('다른 창의 저장이 있습니다. 내보내기 후 새로고침하세요.');history.push(clone(review));if(history.length>80)history.shift();future=[];fn();stamp();}
async function save(){
 clearTimeout(timer);if(conflict)throw Error('저장 충돌');if(saving){while(saving)await new Promise(r=>setTimeout(r,40));return save();}if(!dirty)return;
 saving=true;const snapshot=clone(review);dirty=false;$('saveState').textContent='저장 중';
 try{const response=await fetch('/api/save',{method:'POST',headers:{...headers(),'Content-Type':'application/json','X-Review-CSRF':session.csrf},body:JSON.stringify({review:snapshot,expected_revision:session.revision})});
 if(!response.ok){if(response.status===409)conflict=true;throw Error(response.status===409?'다른 창에서 저장했습니다. 내보내기 후 새로고침하세요.':'저장 실패: 구간과 확인 항목을 점검하세요.');}
 const next=await response.json();session.revision=next.revision;session.validation=next.validation;$('saveState').textContent=dirty?'미저장':snapshot.submitted?'제출 완료':'저장됨';
 }catch(e){dirty=true;$('saveState').textContent='저장 실패';fail(e.message);throw e;}finally{saving=false;}
 if(dirty&&!conflict){clearTimeout(timer);timer=setTimeout(()=>save().catch(()=>{}),400);}
}
function render(){
 if(si>=current().segments.length)si=current().segments.length-1;
 $('progress').textContent=Object.values(review.clips).filter(c=>c.scene!=='unreviewed'&&c.segments.every(s=>s.reviewed)).length+' / '+session.packet.clips.length+' 영상';
 $('clips').replaceChildren(...session.packet.clips.map((c,i)=>{const b=document.createElement('button');b.className=i===ci?'active':'';const r=review.clips[c.id];const done=r.segments.every(s=>s.reviewed);b.textContent=(c.display_name||'영상 '+(i+1))+(done?(r.scene==='unreviewed'?' · 장면 미확인':' ✓'):'');b.onclick=()=>loadClip(i);return b;}));
 $('pendingList').replaceChildren(...session.packet.clips.flatMap((c,i)=>{const r=review.clips[c.id],pending=r.segments.filter(s=>!s.reviewed).length;if(r.scene!=='unreviewed'&&!pending)return [];const b=document.createElement('button');b.textContent=(c.display_name||'영상 '+(i+1))+' · '+(r.scene==='unreviewed'?'장면 미확인':pending+'구간 미확인');b.onclick=async()=>{await loadClip(i);if(current().scene==='unreviewed')$('scene').focus();else select(current().segments.findIndex(s=>!s.reviewed));};return [b];}));
 $('timeline').replaceChildren(...current().segments.map((s,i)=>{const b=document.createElement('button');b.className=(i===si?'selected ':'')+(s.reviewed?(s.label==='unassessable'?'unknown':'checked'):'draft');b.style.flexGrow=String(s.end_s-s.start_s);b.style.flexBasis='0';b.title=s.start_s.toFixed(2)+'–'+s.end_s.toFixed(2)+' '+names[shown(s)];b.setAttribute('aria-label','구간 '+(i+1));b.onclick=()=>select(i);return b;}));
 $('segments').replaceChildren(...current().segments.map((s,i)=>{const b=document.createElement('button');b.className=i===si?'active':'';const a=document.createElement('span'),v=document.createElement('span');a.textContent=s.start_s.toFixed(2)+'–'+s.end_s.toFixed(2)+'초';v.textContent=names[shown(s)]+(s.reviewed?' · 확인':' · '+(shown(s)==='unreviewed'?'미검토':'후보 미확인'));b.append(a,v);b.onclick=()=>select(i);return b;}));
 const s=segment();$('selectedTitle').textContent='구간 '+(si+1);const draft=clip().draft_segments.find(d=>d.start_s<=s.start_s&&s.end_s<=d.end_s);$('origin').textContent=s.reviewed?'재확인 완료':draft?.provenance?.startsWith('previous_submitted_v50')?'기존 제출 표시 / 재확인 필요':'미확인 초안';$('label').value=shown(s);
 const proof=s.reviewed?s.evidence:(draft?.suggested_evidence||[]);$('heelEvidence').checked=proof.includes('heel_control');$('legEvidence').checked=proof.includes('leg_control');$('evidence').hidden=shown(s)!=='heel_control_visible';
 $('boundary').value=s.end_s.toFixed(3);$('boundary').disabled=si===current().segments.length-1;$('setBoundary').disabled=$('boundary').disabled;$('merge').disabled=si===0;
 $('scene').value=current().scene;$('eventStatus').value=current().events_status;$('name').value=review.reviewer_name;
 $('eventList').replaceChildren(...current().events.map(e=>{const box=document.createElement('div');box.className='event';const span=document.createElement('span');span.textContent=e.time_s.toFixed(2)+'초 '+(e.type==='tap_visible'?'탭':'해제');const b=document.createElement('button');b.title='사건 삭제';b.setAttribute('aria-label','사건 삭제');b.innerHTML='<i data-lucide="trash-2"></i>';b.onclick=()=>edit(()=>{current().events=current().events.filter(x=>x.id!==e.id);current().events_status=current().events.length?'marked':'not_reviewed';});box.append(span,b);return box;}));
 $('undo').disabled=!history.length;$('redo').disabled=!future.length;
 for(const id of ['confirm','split','tap','release','play','back','forward'])$(id).disabled=loading;
 icons();
}
function select(i){si=i;video.currentTime=current().segments[i].start_s;render();}
async function loadClip(i){try{await save();video.pause();video.removeAttribute('src');video.load();loading=true;ci=i;si=0;render();const id=clip().id;
 const response=await fetch('/video/'+id,{headers:headers()});if(!response.ok)throw Error('영상 로드 실패');const data=await response.blob();
 if(clip().id!==id)return;if(blob)URL.revokeObjectURL(blob);blob=URL.createObjectURL(data);video.src=blob;video.playbackRate=Number($('speed').value);loading=false;render();
 }catch(e){fail(e.message);}}
function confirm(){const label=$('label').value;if(label==='unreviewed')return fail('이 구간의 상태를 선택하세요.');const evidence=[];if($('heelEvidence').checked)evidence.push('heel_control');if($('legEvidence').checked)evidence.push('leg_control');
 if(label==='heel_control_visible'&&evidence.length!==2)return fail('뒤꿈치를 감싼 팔 파지와 다리 제어가 모두 보이는지 확인하세요.');
 if(current().scene==='unassessable_scene'&&label!=='unassessable')return fail('장면 판단 불가에서는 구간도 판단 불가로 표시하세요.');
 edit(()=>{Object.assign(segment(),{label,reviewed:true,evidence:label==='heel_control_visible'?evidence:[]});});fail('');
 if(si+1<current().segments.length){si++;video.currentTime=segment().start_s;render();}}
function split(){const t=Math.round(video.currentTime*1000)/1000;const index=current().segments.findIndex(s=>s.start_s+.02<t&&t<s.end_s-.02);if(index<0)return fail('구간 안쪽 시각을 선택하세요.');
 edit(()=>{const s=current().segments[index];const next={...clone(s),id:'split_'+Date.now()+'_'+serial++,start_s:t};s.end_s=t;current().segments.splice(index+1,0,next);si=index+1;});}
function event(type){const t=Math.round(video.currentTime*1000)/1000;if(t>=clip().duration_s)return fail('영상 끝은 사건 시각으로 표시할 수 없습니다.');if(current().scene==='unassessable_scene')return fail('판단 불가 장면입니다.');edit(()=>{current().events.push({id:'event_'+Date.now()+'_'+serial++,type,time_s:t,verified:true});current().events_status='marked';});}
function download(){const data={schema:'heel-semantic-download-v34',packet_id:session.packet.packet_id,revision:session.revision,review:clone(review),saved:!dirty&&!saving};const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));a.download='heel-semantic-reviewer-'+slot+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);}
async function complete(){const missing=session.packet.clips.map((c,i)=>({i,c,r:review.clips[c.id]})).filter(x=>x.r.scene==='unreviewed'||x.r.segments.some(s=>!s.reviewed));if(missing.length){const m=missing[0];await loadClip(m.i);const scene=current().scene==='unreviewed';if(scene)$('scene').focus();else select(current().segments.findIndex(s=>!s.reviewed));return fail((m.c.display_name||'영상 '+(m.i+1))+' · '+(scene?'장면 미확인':'구간 미확인'));}
 try{await save();if(!review.reviewer_name.trim())review.reviewer_name='검토자'+slot;review.submitted=true;dirty=true;await save();render();fail('');}catch(e){review.submitted=false;fail(e.message);}}
$('label').onchange=()=>{$('evidence').hidden=$('label').value!=='heel_control_visible';};$('confirm').onclick=confirm;$('split').onclick=split;
$('setBoundary').onclick=()=>{const t=Number($('boundary').value);const next=current().segments[si+1];if(!next||!Number.isFinite(t)||t<=segment().start_s||t>=next.end_s)return fail('인접한 두 구간 안의 경계를 입력하세요.');edit(()=>{segment().end_s=t;next.start_s=t;segment().reviewed=false;segment().label='unreviewed';segment().evidence=[];next.reviewed=false;next.label='unreviewed';next.evidence=[];});};
$('merge').onclick=()=>{if(!si)return;edit(()=>{const rows=current().segments;rows[si-1].end_s=rows[si].end_s;Object.assign(rows[si-1],{label:'unreviewed',reviewed:false,evidence:[]});rows.splice(si,1);si--;});};
$('scene').onchange=()=>{const value=$('scene').value;edit(()=>{current().scene=value;if(value==='unassessable_scene'){current().segments.forEach(s=>Object.assign(s,{label:'unassessable',reviewed:true,evidence:[]}));current().events=[];current().events_status='unassessable';}});};
$('eventStatus').onchange=()=>{const value=$('eventStatus').value;if(value==='marked'&&!current().events.length)return render();if(value!=='marked'&&current().events.length)return render();edit(()=>{current().events_status=value;});};
$('name').onchange=()=>{const v=$('name').value;edit(()=>{review.reviewer_name=v;});};$('tap').onclick=()=>event('tap_visible');$('release').onclick=()=>event('release_visible');
$('undo').onclick=()=>{if(!history.length)return;future.push(clone(review));review=history.pop();stamp();};$('redo').onclick=()=>{if(!future.length)return;history.push(clone(review));review=future.pop();stamp();};
function step(direction){video.pause();const times=clip().frame_times_s,t=video.currentTime;const target=direction>0?times.find(x=>x>t+.002):times.findLast(x=>x<t-.002);video.currentTime=target??(direction>0?times[times.length-1]:0);}
$('play').onclick=()=>{if(video.paused)video.play().catch(e=>fail(e.message));else video.pause();};$('back').onclick=()=>step(-1);$('forward').onclick=()=>step(1);$('speed').onchange=()=>{video.playbackRate=Number($('speed').value);};
video.ontimeupdate=()=>{$('clock').textContent=video.currentTime.toFixed(3)+'초';};$('export').onclick=download;$('complete').onclick=complete;
window.addEventListener('beforeunload',e=>{if(dirty||saving){e.preventDefault();e.returnValue='';}});
async function init(){try{const response=await fetch('/api/session',{headers:headers()});if(!response.ok)throw Error('접근 링크를 확인하세요.');session=await response.json();review=clone(session.review);$('saveState').textContent=review.submitted?'제출 완료':'저장됨';const preferred=new URLSearchParams(location.search).get('clip');const index=session.packet.clips.findIndex(c=>c.id===preferred);await loadClip(index>=0?index:0);}catch(e){fail(e.message);$('saveState').textContent='연결 실패';}}
init();
