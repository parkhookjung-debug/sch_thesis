/* v86 judgement UI: shows RTMW hips/knees/ankles; the human judges each joint (no point placement). */
const $=id=>document.getElementById(id);
const JOINTS=[['left_hip','왼 고관절'],['right_hip','오른 고관절'],['left_knee','왼 무릎'],['right_knee','오른 무릎'],['left_ankle','왼 발목'],['right_ankle','오른 발목']];
const SEQ=['A','B'].flatMap(a=>JOINTS.map(j=>[a,j[0]]));
const VL={unreviewed:'-',correct:'맞음',opponent:'상대 관절',wrong_position:'위치 틀림',missing:'못 찾음',undecidable:'판단 불가'};
const SCORE_MIN=0.3;
let groups=[],group=null,doc=null,rev=null,csrf=null,inst={},man=null,fi=0,ath='A',joint='left_hip',img=null,dirty=false,timer=null,saving=null,conflict=false;
const cv=$('cv'),ctx=cv.getContext('2d');
const frame=()=>doc.frames[fi];
const J=(a=ath,j=joint)=>frame().athletes[a][j];
const insts=()=>inst[String(frame().source_frame_index)]||[];
const modelJoint=(a,j)=>{const k=frame().athlete_instance[a];return k==null?null:insts()[k].joints[j];};
const lowOrNone=(a,j)=>{const m=modelJoint(a,j);return !m||m.score<SCORE_MIN;};
function notice(t=''){$('notice').textContent=t;}
async function req(url,opt={}){const r=await fetch(url,{cache:'no-store',...opt});const d=await r.json();if(!r.ok){const e=new Error(d.error||'요청 실패');e.status=r.status;throw e;}return d;}
function changed(){dirty=true;$('save').textContent='미저장';clearTimeout(timer);if(!conflict)timer=setTimeout(()=>save().catch(()=>{}),700);}
async function save(){clearTimeout(timer);if(saving){await saving;if(dirty)return save();return;}if(!dirty||conflict)return;const snap=structuredClone(doc);
  $('save').textContent='저장 중';saving=(async()=>{try{const d=await req('/api/save',{method:'POST',headers:{'Content-Type':'application/json','X-CSRF':csrf},body:JSON.stringify({group,review:snap,expected_revision:rev})});
    rev=d.revision;if(JSON.stringify(snap)===JSON.stringify(doc))dirty=false;$('save').textContent=dirty?'미저장':'저장됨';refreshGroups();}
  catch(e){if(e.status===409)conflict=true;notice(e.message);$('save').textContent='저장 실패';}finally{saving=null;}})();return saving;}
async function refreshGroups(){const d=await req('/api/groups');groups=d.groups;const s=$('group');s.replaceChildren();
  for(const g of groups){const o=document.createElement('option');o.value=g.group;o.textContent=`${g.group} · ${g.complete}/${g.frames}${g.complete===g.frames?' ✓':''}`;s.append(o);}
  if(group)s.value=group;const t=groups.reduce((a,g)=>a+g.frames,0),c=groups.reduce((a,g)=>a+g.complete,0);$('overall').textContent=`전체 ${c}/${t}장`;}
async function load(g){if(doc){await save();}const d=await req(`/api/session?group=${g}`);group=g;doc=d.review;rev=d.revision;csrf=d.csrf;inst=d.instances;man=d.manifest;conflict=false;dirty=false;
  try{localStorage.setItem('judge-v86-last',g);}catch{}
  const saved=Number(localStorage.getItem(`judge-v86-pos:${g}`));const firstOpen=doc.frames.findIndex(f=>f.review_status!=='complete');
  fi=localStorage.getItem(`judge-v86-pos:${g}`)!==null&&saved>=0&&saved<doc.frames.length?saved:Math.max(0,firstOpen);
  $('reviewer').value=doc.reviewer_id||'';$('group').value=g;resetJoint();buildFilm();await loadImg();render();}
function resetJoint(){const n=SEQ.find(([a,j])=>frame().athletes[a][j].verdict==='unreviewed');[ath,joint]=n||['A','left_hip'];}
function go(i){fi=Math.max(0,Math.min(doc.frames.length-1,i));try{localStorage.setItem(`judge-v86-pos:${group}`,String(fi));}catch{}resetJoint();loadImg().then(render);}
async function loadImg(){const im=new Image();im.src=`/images/${group}/${String(frame().source_frame_index).padStart(5,'0')}.png`;
  await new Promise((res,rej)=>{im.onload=res;im.onerror=rej;}).catch(()=>notice('이미지를 불러오지 못했습니다.'));img=im;}
function buildFilm(){$('film').replaceChildren();doc.frames.forEach((f,i)=>{const b=document.createElement('button');b.textContent=i+1;b.onclick=()=>go(i);$('film').append(b);});}
function advance(){const i=SEQ.findIndex(([a,j])=>a===ath&&j===joint);if(i<SEQ.length-1){[ath,joint]=SEQ[i+1];render();}else{render();notice('이 프레임 판정 끝. 장면 전환·자세 확인 후 Enter.');}}
function edit(fn,reopen=true){fn();if(reopen&&frame().review_status==='complete')frame().review_status='pending';changed();render();}
function setOcc(o){edit(()=>{J().occlusion=o;if(o==='L3')J().verdict='undecidable';else if(lowOrNone(ath,joint))J().verdict='missing';});
  if(J().verdict!=='unreviewed'&&(o==='L3'||lowOrNone(ath,joint)))advance();}
function setV(v){if(J().occlusion==='unreviewed'){notice('먼저 가림 수준(Q/W/E/R)을 고르세요.');return;}
  if(J().occlusion==='L3'&&v!=='undecidable'){notice('L3는 판단 불가입니다.');return;}
  if(frame().athlete_instance[ath]==null&&['correct','opponent','wrong_position'].includes(v)){notice('모델 인스턴스가 없으면 못 찾음/판단 불가만 가능합니다.');return;}
  notice();edit(()=>J().verdict=v);advance();}
function complete(){const f=frame();const miss=!doc.reviewer_id||f.shot_or_replay_transition===null||!f.position_name||SEQ.some(([a,j])=>f.athletes[a][j].occlusion==='unreviewed'||f.athletes[a][j].verdict==='unreviewed');
  if(miss){notice('완료하려면 판정자 ID, 장면 전환, 자세, 12개 관절의 가림·판정이 필요합니다.');return;}
  edit(()=>f.review_status='complete',false);if(fi<doc.frames.length-1)go(fi+1);else{save();const ix=groups.map(g=>g.group);const nx=ix[ix.indexOf(group)+1];if(nx&&confirm(`${group} 끝. 다음 그룹 ${nx}로 갈까요?`))load(nx);}}
function setInst(a,v){edit(()=>{const k=v===''?null:Number(v);const other=a==='A'?'B':'A';if(k!=null&&frame().athlete_instance[other]===k)frame().athlete_instance[other]=frame().athlete_instance[a];frame().athlete_instance[a]=k;
  for(const [aa,j] of SEQ){const x=frame().athletes[aa][j];if(x.verdict!=='unreviewed'&&x.verdict!=='undecidable'&&x.occlusion!=='L3')x.verdict=lowOrNone(aa,j)?'missing':'unreviewed';}});}
function render(){if(!doc)return;const f=frame();
  $('flabel').textContent=`${group} · 프레임 ${fi+1}/${doc.frames.length}`;$('fprog').textContent=f.review_status==='complete'?'완료':'';
  $('trans').value=f.shot_or_replay_transition===null?'':String(f.shot_or_replay_transition);$('pos').value=f.position_name||'';$('notes').value=f.notes;
  for(const a of ['A','B']){const s=$('inst'+a);s.replaceChildren();const o0=document.createElement('option');o0.value='';o0.textContent='없음(못 잡음)';s.append(o0);
    insts().forEach((p,k)=>{const o=document.createElement('option');o.value=k;o.textContent=`#${k} (점수 ${p.score.toFixed(2)})`;s.append(o);});s.value=f.athlete_instance[a]==null?'':String(f.athlete_instance[a]);}
  $('joints').replaceChildren();for(const [a,j] of SEQ){const x=f.athletes[a][j];const d=document.createElement('div');d.className='j'+(a===ath&&j===joint?' cur':'');
    d.innerHTML=`<span class="${a}">${a} ${JOINTS.find(z=>z[0]===j)[1]}${lowOrNone(a,j)?' (낮음)':''}</span><span class="v">${x.occlusion==='unreviewed'?'-':x.occlusion} · ${VL[x.verdict]}</span>`;d.onclick=()=>{ath=a;joint=j;render();};$('joints').append(d);}
  document.querySelectorAll('[data-occ]').forEach(b=>b.setAttribute('aria-pressed',String(J().occlusion===b.dataset.occ)));
  document.querySelectorAll('[data-v]').forEach(b=>b.setAttribute('aria-pressed',String(J().verdict===b.dataset.v)));
  [...$('film').children].forEach((b,i)=>{b.classList.toggle('done',doc.frames[i].review_status==='complete');b.classList.toggle('cur',i===fi);});draw();}
function draw(){const w=cv.clientWidth,h=cv.clientHeight,dpr=devicePixelRatio||1;if(!w||!h)return;cv.width=w*dpr;cv.height=h*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='#222';ctx.fillRect(0,0,w,h);
  if(!img||!img.naturalWidth)return;const sc=Math.min(w/img.naturalWidth,h/img.naturalHeight),ox=(w-img.naturalWidth*sc)/2,oy=(h-img.naturalHeight*sc)/2;ctx.drawImage(img,ox,oy,img.naturalWidth*sc,img.naturalHeight*sc);
  const P=xy=>[ox+xy[0]*sc,oy+xy[1]*sc];const f=frame();
  insts().forEach((p,k)=>{const isA=f.athlete_instance.A===k,isB=f.athlete_instance.B===k;ctx.strokeStyle=isA?'#e32983':isB?'#00ad9d':'rgba(200,200,200,.6)';ctx.lineWidth=isA||isB?2:1;ctx.setLineDash(isA||isB?[]:[4,4]);
    const [x1,y1]=P(p.box),[x2,y2]=P([p.box[2],p.box[3]]);ctx.strokeRect(x1,y1,x2-x1,y2-y1);ctx.setLineDash([]);ctx.fillStyle=ctx.strokeStyle;ctx.font='12px sans-serif';ctx.fillText(`#${k}${isA?' A':isB?' B':''}`,x1+3,y1+13);});
  for(const a of ['A','B']){const k=f.athlete_instance[a];if(k==null)continue;const J6=insts()[k].joints;const col=a==='A'?'#e32983':'#00ad9d';
    for(const side of ['left','right']){const ch=['hip','knee','ankle'].map(t=>J6[`${side}_${t}`]);ctx.strokeStyle=col;ctx.lineWidth=2;ctx.setLineDash(side==='left'?[]:[6,3]);ctx.beginPath();ch.forEach((q,i)=>{const [x,y]=P(q.xy);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();ctx.setLineDash([]);}
    for(const [j] of JOINTS){const q=J6[j];const [x,y]=P(q.xy);const cur=a===ath&&j===joint;
      if(q.score<SCORE_MIN){ctx.strokeStyle='rgba(220,220,220,.8)';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(x-5,y-5);ctx.lineTo(x+5,y+5);ctx.moveTo(x+5,y-5);ctx.lineTo(x-5,y+5);ctx.stroke();}
      else{ctx.fillStyle=col;ctx.beginPath();ctx.arc(x,y,cur?7:4.5,0,7);ctx.fill();ctx.strokeStyle='#fff';ctx.lineWidth=cur?3:1;ctx.stroke();}
      if(cur){ctx.strokeStyle='#ffb300';ctx.lineWidth=3;ctx.beginPath();ctx.arc(x,y,16,0,7);ctx.stroke();ctx.fillStyle='#fff';ctx.font='bold 13px sans-serif';ctx.fillText(`${a} ${JOINTS.find(z=>z[0]===j)[1]}${q.score<SCORE_MIN?' (낮음)':''}`,x+18,y-10);}}}}
new ResizeObserver(draw).observe($('vp'));
document.querySelectorAll('[data-occ]').forEach(b=>b.onclick=()=>setOcc(b.dataset.occ));
document.querySelectorAll('[data-v]').forEach(b=>b.onclick=()=>setV(b.dataset.v));
$('instA').onchange=e=>setInst('A',e.target.value);$('instB').onchange=e=>setInst('B',e.target.value);
$('swap').onclick=()=>edit(()=>{const ai=frame().athlete_instance;[ai.A,ai.B]=[ai.B,ai.A];});
$('trans').onchange=e=>edit(()=>frame().shot_or_replay_transition=e.target.value===''?null:e.target.value==='true');
$('pos').onchange=e=>edit(()=>frame().position_name=e.target.value||null);
$('notes').oninput=e=>edit(()=>frame().notes=e.target.value,false);
$('reviewer').oninput=e=>{doc.reviewer_id=e.target.value.trim()||null;changed();};
$('prev').onclick=()=>go(fi-1);$('next').onclick=()=>go(fi+1);$('done').onclick=complete;
$('group').onchange=e=>load(e.target.value);$('nextGroup').onclick=()=>{const ix=groups.map(g=>g.group);const nx=ix[ix.indexOf(group)+1];if(nx)load(nx);};
addEventListener('keydown',e=>{if(['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)||!doc)return;const k=e.key.toLowerCase();
  const occ={q:'L0',w:'L1',e:'L2',r:'L3'}[k];if(occ){setOcc(occ);return;}
  const v={'1':'correct','2':'opponent','3':'wrong_position','4':'missing','5':'undecidable'}[e.key];if(v){setV(v);return;}
  if(k==='j'){const i=SEQ.findIndex(([a,j])=>a===ath&&j===joint);[ath,joint]=SEQ[Math.max(0,i-1)];render();}
  else if(k==='k'){const i=SEQ.findIndex(([a,j])=>a===ath&&j===joint);[ath,joint]=SEQ[Math.min(SEQ.length-1,i+1)];render();}
  else if(k==='s'){$('swap').click();}else if(k==='n'){go(fi+1);}else if(k==='p'){go(fi-1);}else if(e.key==='Enter'){e.preventDefault();complete();}});
addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue='';}});
refreshGroups().then(()=>load(localStorage.getItem('judge-v86-last')||groups[0].group)).catch(e=>notice(e.message));
