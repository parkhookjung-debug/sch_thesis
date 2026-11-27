// Browser inputs are procedural QA, isolated from human annotations.
const {chromium}=require('C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const fs=require('fs'),path=require('path'),assert=require('assert');
const output=process.env.OWNER_QA_DIR||path.join(process.cwd(),'output/lower_owner_qa_v15');
const state=JSON.parse(fs.readFileSync(path.join(output,'server_state.json'),'utf8'));
assert.equal(state.qa,true);
const base=new URL(state.urls['1']).origin;
const token=s=>new URL(state.urls[s]).hash.slice('#access='.length);
const headers=s=>({'X-Review-Slot':s,'X-Review-Access':token(s)});
async function session(s){const r=await fetch(base+'/api/session',{headers:headers(s)});assert.equal(r.status,200);return r.json();}
const pause=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
 const browser=await chromium.launch({headless:true,channel:'msedge'}),context=await browser.newContext({viewport:{width:1440,height:1000},acceptDownloads:true});
 const page=await context.newPage(),errors=[],external=[],checks=[];
 const check=(name,condition)=>{assert(condition,name);checks.push(name);};
 page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(!r.url().startsWith(base)&&!r.url().startsWith('blob:')&&!r.url().startsWith('data:'))external.push(r.url());});
 try{
  const second=await session('2');await page.goto(state.urls['1']);await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');
  await page.locator('#guideDialog').waitFor({state:'visible'});check('initial_blank_120',await page.locator('#count').textContent()==='0 / 120');
  await page.screenshot({path:path.join(output,'desktop_guide.png'),fullPage:true});
  const before=await session('1'),ex=await page.locator('#example').boundingBox();await page.mouse.click(ex.x+60,ex.y+60);await pause(700);
  check('practice_separate_from_labels',(await session('1')).revision===before.revision);
  await page.locator('#startReview').click();await page.screenshot({path:path.join(output,'desktop_raw.png'),fullPage:true});
  const canvasState=await page.locator('#canvas').evaluate(c=>{const d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;let lo=255,hi=0;for(let i=0;i<d.length;i+=4){lo=Math.min(lo,d[i]);hi=Math.max(hi,d[i]);}return hi-lo;});check('canvas_nonblank',canvasState>100);
  check('all_frames_include_detector_failures',await page.locator('#frames button').count()===12);
  await page.locator('#autoNext').uncheck();await page.locator('#identity').selectOption('identifiable');
  const c=await page.locator('#canvas').boundingBox();await page.mouse.click(c.x+c.width*.33,c.y+c.height*.32);
  await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');let saved=await session('1');const key=saved.packet.frames[0].key;
  const original=saved.review.frames[key].athletes.A.points.torso.xy;check('pixel_coordinate_mapping',Math.abs(original[0]-211.2)<1&&Math.abs(original[1]-115.2)<1);
  await page.locator('#zoomIn').click();const x=c.x+(c.width-c.width*1.25)/2+original[0]*(c.width/640)*1.25,y=c.y+(c.height-c.height*1.25)/2+original[1]*(c.width/640)*1.25;
  await page.mouse.move(x,y);await page.mouse.down();await page.mouse.move(x+15,y+10,{steps:5});await page.mouse.up();await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');
  saved=await session('1');check('zoom_drag_update',saved.review.frames[key].athletes.A.points.torso.xy[0]>original[0]);
  await page.locator('#undo').click();await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');check('undo_exact',JSON.stringify((await session('1')).review.frames[key].athletes.A.points.torso.xy)===JSON.stringify(original));
  await page.locator('#redo').click();await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');
  await page.locator('#occluded').click();await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');check('invisible_null',(await session('1')).review.frames[key].athletes.A.points.torso.xy===null);
  await page.reload();await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');check('reload_persistence',await page.locator('[data-joint="torso"] select').inputValue()==='occluded');check('guide_not_repeated',!await page.locator('#guideDialog').isVisible());
  await page.locator('#context').click();await page.waitForFunction(()=>document.getElementById('video').readyState>=2);const video=await page.locator('#video').evaluate(v=>({w:v.videoWidth,h:v.videoHeight,time:v.currentTime,duration:v.duration}));check('context_video_auth_and_seek',video.w===640&&video.h===360&&video.duration>1&&video.time>=0);await page.locator('#closeVideo').click();
  const unauthorized=await fetch(base+'/api/session');check('unauthorized_rejected',unauthorized.status===403);
  const s1=await session('1');const csrf=await fetch(base+'/api/save',{method:'POST',headers:{...headers('1'),'Content-Type':'application/json'},body:JSON.stringify({review:s1.review,expected_revision:s1.revision})});check('csrf_rejected',csrf.status===403);
  await page.locator('#reviewerName').fill('QA_NOT_HUMAN');await page.locator('#exposure').selectOption('yes');
  for(let i=0;i<12;i++){
   await page.locator('#frames button').nth(i).click();await page.locator('#descriptorA').fill('QA synthetic A');await page.locator('#descriptorB').fill('QA synthetic B');
   for(const a of ['A','B']){await page.locator('#athlete'+a).click();await page.locator('#unknownAll').click();}
  }
  await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');check('unknown_completion_120',await page.locator('#count').textContent()==='120 / 120');
  check('nonexpert_submission_allowed',await page.locator('#submit').isEnabled());
  const downloading=page.waitForEvent('download');await page.locator('#submit').click();const file=await downloading;await file.saveAs(path.join(output,'QA_export.json'));
  saved=await session('1');check('qa_provenance_and_submission',saved.review.submitted&&saved.review.annotation_source==='qa'&&!saved.review.expert_confirmed);
  check('reviewer2_isolation',(await session('2')).revision===second.revision);
  const bad=structuredClone(saved.review);const p=bad.frames[key].athletes.A;p.identity='identifiable';for(const j of ['knee_1','knee_2'])p.points[j]={state:'visible',xy:[30,30]};
  const badRes=await fetch(base+'/api/save',{method:'POST',headers:{...headers('1'),'X-Review-CSRF':saved.csrf,Origin:base,'Content-Type':'application/json'},body:JSON.stringify({review:bad,expected_revision:saved.revision})});check('duplicate_submission_rejected',badRes.status===400);
  const changed=structuredClone(saved.review);changed.frames[key].notes='QA concurrency';changed.submitted=false;
  const goodRes=await fetch(base+'/api/save',{method:'POST',headers:{...headers('1'),'X-Review-CSRF':saved.csrf,Origin:base,'Content-Type':'application/json'},body:JSON.stringify({review:changed,expected_revision:saved.revision})});check('append_only_save',goodRes.status===200);
  const conflict=await fetch(base+'/api/save',{method:'POST',headers:{...headers('1'),'X-Review-CSRF':saved.csrf,Origin:base,'Content-Type':'application/json'},body:JSON.stringify({review:saved.review,expected_revision:saved.revision})});check('stale_revision_rejected',conflict.status===409);
  await page.reload();await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');await page.setViewportSize({width:390,height:844});await page.screenshot({path:path.join(output,'mobile_raw.png'),fullPage:true});check('mobile_no_horizontal_overflow',await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await page.locator('#guide').click();await page.screenshot({path:path.join(output,'mobile_guide.png'),fullPage:true});check('mobile_guide_no_horizontal_overflow',await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  check('no_external_network',external.length===0);check('no_browser_errors',errors.length===0);
  fs.writeFileSync(path.join(output,'verification.json'),JSON.stringify({checks,count:checks.length,errors,external,qa_only:true,not_ground_truth:true},null,2));console.log(JSON.stringify({checks:checks.length,errors,qa_only:true}));
 }catch(e){await page.screenshot({path:path.join(output,'failure.png'),fullPage:true});console.log(await page.locator('#video').evaluate(v=>({state:v.readyState,error:v.error?.message,network:v.networkState,source:v.currentSrc,duration:v.duration})));fs.writeFileSync(path.join(output,'failure.json'),JSON.stringify({message:e.message,checks,errors,qa_only:true},null,2));throw e;}finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
