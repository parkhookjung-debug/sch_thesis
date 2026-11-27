/* v88 box repair UI: saved points shown read-only; user redraws whole-body boxes for A/B. */
const $=id=>document.getElementById(id);
const CL={ok:'정상',box_misses_legs:'다리를 안 덮음',box_point_mismatch:'관절과 불일치',box_swapped:'A·B 뒤바뀜',no_box:'박스 없음',no_points:'점 없음',not_identifiable:'식별 불가'};
let items=[],qi=0,cache={},cur=null,img=null,mode=null,drag=null,boxes=null;
const cv=$('cv'),ctx=cv.getContext('2d');
function notice(t=''){$('notice').textContent=t;}
async function req(u,o={}){const r=await fetch(u,{cache:'no-store',...o});const d=await r.json();if(!r.ok){const e=new Error(d.error||'요청 실패');e.status=r.status;throw e;}return d;}
async function group(g){if(!cache[g])cache[g]=await req(`/api/group?group=${g}`);return cache[g];}
function item(){return items[qi];}
async function loadQueue(){const d=await req('/api/queue');items=d.items;const pend=d.unfinished_point_frames;
  const extra=[];if(d.v02_complete<5)extra.push(`V02는 점 찍기 완료가 ${d.v02_complete}장입니다(5장 목표). 정답표시_시작.bat 도구에서 2장 더 찍어 주세요.`);
  if(pend.length)extra.push(`점 찍기 도중인 프레임: ${pend.map(p=>p[0]+' '+p[1]).join(', ')} — 정답표시_시작.bat 도구에서 마무리해 주세요.`);
  $('side').innerHTML=extra.map(t=>`<p class="tag">⚠ ${t}</p>`).join('');renderList();}
function renderList(){const L=$('list');L.replaceChildren();items.forEach((it,i)=>{const d=document.createElement('div');d.className=(i===qi?'cur ':'')+(it.status?'done':it.problem?'':'ok');
  d.textContent=`${it.group} ${it.frame} · A ${CL[it.classes.A]} · B ${CL[it.classes.B]}${it.status?' ✓':''}`;d.onclick=()=>go(i);L.append(d);});
  const prob=items.filter(i=>i.problem),done=prob.filter(i=>i.status).length;$('prog').textContent=`문제 프레임 ${done}/${prob.length} 처리 · 전체 ${items.length}장(정상 ${items.length-prob.length}장은 목록 아래)`;}
async function go(i){qi=Math.max(0,Math.min(items.length-1,i));try{localStorage.setItem('boxfix-v88-pos',String(qi));}catch{}const it=item();cur=await group(it.group);
  const f=cur.points.frames.find(x=>x.source_frame_index===it.frame);const fx=cur.fix.frames[String(it.frame)];
  const orig={A:f.athletes.find(a=>a.athlete_id==='A').body_box,B:f.athletes.find(a=>a.athlete_id==='B').body_box};
  boxes={A:fx&&fx.A!==undefined?fx.A:orig.A,B:fx&&fx.B!==undefined?fx.B:orig.B,orig,frame:f};
  img=new Image();img.src=`/images/${it.group}/${String(it.frame).padStart(5,'0')}.png`;await new Promise(r=>{img.onload=r;img.onerror=r;});
  $('flabel').textContent=`${it.group} · 프레임 ${it.frame}`;$('cls').innerHTML=`A: ${CL[it.classes.A]} · B: ${CL[it.classes.B]}${it.status?' · 저장됨':''}`;mode=null;setMode(null);renderList();draw();}
function setMode(m){mode=m;$('drawA').setAttribute('aria-pressed',String(m==='A'));$('drawB').setAttribute('aria-pressed',String(m==='B'));}
function T(){const w=cv.clientWidth,h=cv.clientHeight,s=Math.min(w/img.naturalWidth,h/img.naturalHeight);return {s,ox:(w-img.naturalWidth*s)/2,oy:(h-img.naturalHeight*s)/2};}
function pts(a){return Object.values(boxes.frame.athletes.find(x=>x.athlete_id===a).keypoints).filter(k=>k.xy).map(k=>k.xy);}
function draw(){const w=cv.clientWidth,h=cv.clientHeight,dpr=devicePixelRatio||1;if(!w||!h||!img)return;cv.width=w*dpr;cv.height=h*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='#222';ctx.fillRect(0,0,w,h);
  const t=T();ctx.drawImage(img,t.ox,t.oy,img.naturalWidth*t.s,img.naturalHeight*t.s);const P=([x,y])=>[t.ox+x*t.s,t.oy+y*t.s];
  for(const a of ['A','B']){const col=a==='A'?'#e32983':'#00ad9d';const o=boxes.orig[a];
    if(o){ctx.setLineDash([5,4]);ctx.strokeStyle=col;ctx.globalAlpha=.55;ctx.lineWidth=1.5;const [x1,y1]=P(o),[x2,y2]=P([o[2],o[3]]);ctx.strokeRect(x1,y1,x2-x1,y2-y1);ctx.globalAlpha=1;ctx.setLineDash([]);}
    const b=drag&&drag.a===a?drag.b:boxes[a];if(b&&b!==o){ctx.strokeStyle=col;ctx.lineWidth=3;const [x1,y1]=P(b),[x2,y2]=P([b[2],b[3]]);ctx.strokeRect(x1,y1,x2-x1,y2-y1);ctx.fillStyle=col;ctx.font='bold 14px sans-serif';ctx.fillText(a,x1+4,y1+16);}
    for(const p of pts(a)){const [x,y]=P(p);const out=boxes[a]&&!(boxes[a][0]-3<=p[0]&&p[0]<=boxes[a][2]+3&&boxes[a][1]-3<=p[1]&&p[1]<=boxes[a][3]+3);
      ctx.beginPath();ctx.arc(x,y,5,0,7);ctx.fillStyle=col;ctx.fill();ctx.strokeStyle=out?'#ffeb3b':'#fff';ctx.lineWidth=out?3:1;ctx.stroke();}}}
function toImg(e){const r=cv.getBoundingClientRect(),t=T();return [(e.clientX-r.left-t.ox)/t.s,(e.clientY-r.top-t.oy)/t.s];}
function clamp(b){const W=img.naturalWidth,H=img.naturalHeight;const x1=Math.max(0,Math.min(b[0],b[2])),y1=Math.max(0,Math.min(b[1],b[3])),x2=Math.min(W,Math.max(b[0],b[2])),y2=Math.min(H,Math.max(b[1],b[3]));return [x1,y1,x2,y2].map(v=>Math.round(v*10)/10);}
cv.addEventListener('pointerdown',e=>{if(!mode){notice('먼저 1(A) 또는 2(B)를 누르세요.');return;}const p=toImg(e);drag={a:mode,s:p,b:[...p,...p]};cv.setPointerCapture(e.pointerId);});
cv.addEventListener('pointermove',e=>{if(!drag)return;const p=toImg(e);drag.b=[drag.s[0],drag.s[1],p[0],p[1]];draw();});
cv.addEventListener('pointerup',()=>{if(!drag)return;const b=clamp(drag.b);const a=drag.a;drag=null;if(b[2]-b[0]>=6&&b[3]-b[1]>=6){boxes[a]=b;notice();if(a==='A')setMode('B');else setMode(null);}draw();});
new ResizeObserver(draw).observe($('vp'));
async function persist(status){const it=item();const g=cur;const doc=structuredClone(g.fix);doc.frames[String(it.frame)]={A:boxes.A,B:boxes.B,status};
  $('save').textContent='저장 중';const d=await req('/api/save',{method:'POST',headers:{'Content-Type':'application/json','X-CSRF':g.csrf},body:JSON.stringify({group:it.group,doc,expected_revision:g.revision})});
  g.fix=doc;g.revision=d.revision;it.status=status;$('save').textContent='저장됨';}
async function saveNext(status='fixed'){const out=['A','B'].flatMap(a=>boxes[a]?pts(a).filter(p=>!(boxes[a][0]-3<=p[0]&&p[0]<=boxes[a][2]+3&&boxes[a][1]-3<=p[1]&&p[1]<=boxes[a][3]+3)).map(()=>a):[]);
  if(out.length&&!confirm(`박스 밖에 찍은 점이 ${out.length}개 있습니다(노란 테두리). 그래도 저장할까요?`))return;
  try{await persist(status);go(qi+1);}catch(e){notice(e.message);}}
$('drawA').onclick=()=>setMode('A');$('drawB').onclick=()=>setMode('B');
$('swap').onclick=()=>{[boxes.A,boxes.B]=[boxes.B,boxes.A];draw();};
$('keep').onclick=()=>{boxes.A=boxes.orig.A;boxes.B=boxes.orig.B;saveNext('kept');};
$('next').onclick=()=>saveNext('fixed');$('prev').onclick=()=>go(qi-1);
addEventListener('keydown',e=>{const k=e.key.toLowerCase();if(k==='1')setMode('A');else if(k==='2')setMode('B');else if(k==='s')$('swap').click();else if(k==='k')$('keep').click();
  else if(e.key==='Enter'){e.preventDefault();saveNext('fixed');}else if(e.key==='ArrowLeft')go(qi-1);else if(e.key==='ArrowRight')go(qi+1);});
loadQueue().then(()=>{const s=Number(localStorage.getItem('boxfix-v88-pos'));const first=items.findIndex(i=>i.problem&&!i.status);go(Number.isInteger(s)&&s>0&&s<items.length?s:Math.max(0,first));}).catch(e=>notice(e.message));
