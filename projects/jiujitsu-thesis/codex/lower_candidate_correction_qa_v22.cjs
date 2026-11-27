// Browser actions are synthetic QA only, never reviewer1 human answers.
const {chromium}=require('C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const fs=require('fs'),path=require('path'),assert=require('assert');
const output=path.resolve(process.env.CORRECTION_QA_DIR||'output/lower_candidate_correction_qa_v22');
const state=JSON.parse(fs.readFileSync(path.join(output,'server_state.json'),'utf8'));assert(state.qa);
const base=new URL(state.urls['1']).origin,token=s=>new URL(state.urls[s]).hash.slice(8),headers=s=>({'X-Review-Slot':s,'X-Review-Access':token(s)});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function session(s='1'){const r=await fetch(base+'/api/session',{headers:headers(s)});assert.equal(r.status,200);return r.json();}
(async()=>{
 const browser=await chromium.launch({headless:true,channel:'msedge'}),page=await browser.newPage({viewport:{width:1440,height:1040}}),checks=[],errors=[],external=[];
 const check=(n,v)=>{assert(v,n);checks.push(n);};page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(!r.url().startsWith(base)&&!r.url().startsWith('blob:')&&!r.url().startsWith('data:'))external.push(r.url());});
 const saved=async()=>{await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');await sleep(80);};
 try{
  const initial=await session(),second=await session('2');await page.goto(state.urls['1']);await saved();
  check('AI_draft_visible_without_human_labels',(await page.locator('#selected').textContent()).includes('AI 초안')&&(await session()).validation.checked===0);
  check('view_does_not_autosave',(await session()).revision===initial.revision);
  check('six_frames_52_primary_points',initial.packet.frames.length===6&&initial.validation.total===52);
  check('owner_class_prefilled',await page.locator('[data-kind=knee]').getAttribute('aria-pressed')==='true'&&await page.locator('[data-owner=B]').getAttribute('aria-pressed')==='true');
  check('descriptor_preview_not_human_label',await page.locator('#descriptorA').inputValue()==='첫 화면 왼쪽 상체의 선수'&&initial.review.descriptors[initial.packet.frames[0].case].A==='');
  await page.screenshot({path:path.join(output,'desktop_ai_draft.png'),fullPage:true});
  const pixels=await page.locator('#canvas').evaluate(c=>{const d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;let lo=255,hi=0;for(let i=0;i<d.length;i+=4){lo=Math.min(lo,d[i]);hi=Math.max(hi,d[i]);}return hi-lo;});check('canvas_nonblank',pixels>100);
  await page.locator('#autoNext').uncheck();const key=initial.packet.frames[0].key,id=initial.packet.frames[0].proposals[0].id,xy=initial.packet.frames[0].proposals[0].xy,b=await page.locator('#canvas').boundingBox();
  await page.mouse.move(b.x+b.width*xy[0]/640,b.y+b.height*xy[1]/360);await page.mouse.down();await page.mouse.move(b.x+b.width*xy[0]/640+18,b.y+b.height*xy[1]/360+10,{steps:4});await page.mouse.up();await saved();
  let s=await session(),p=s.review.frames[key].labels[id];check('drag_alone_corrects_AI_point',p.kind==='knee'&&p.owner==='B'&&p.xy[0]>xy[0]);check('other_points_remain_AI_drafts',s.validation.checked===1);
  await page.locator('#undo').click();await saved();check('undo_returns_to_unconfirmed_AI',(await session()).review.frames[key].labels[id].kind==='unreviewed');await page.locator('#redo').click();await saved();
  await page.locator('[data-kind=ankle]').click();await saved();check('kind_change_without_reentering_owner',(await session()).review.frames[key].labels[id].kind==='ankle'&&(await session()).review.frames[key].labels[id].owner==='B');
  await page.locator('[data-owner=A]').click();await saved();check('owner_correction_without_reentering_kind',(await session()).review.frames[key].labels[id].owner==='A');
  await page.locator('#candidates button').nth(1).click();await page.locator('#uncertain').click();await saved();const excluded=initial.packet.frames[0].proposals[1].id;
  await page.locator('#swapFrame').click();await saved();check('frame_swap_preserves_exclusion',(await session()).review.frames[key].labels[excluded].kind==='uncertain');await page.locator('#undo').click();await saved();
  await page.locator('#confirmFrame').click();await saved();await page.waitForFunction(()=>document.getElementById('frameMeta').textContent.includes('137.500'));s=await session();
  check('frame_confirm_accepts_remaining_AI_once',Object.values(s.review.frames[key].labels).every(p=>p.kind!=='unreviewed'));
  check('frame_confirm_preserves_manual_correction',s.review.frames[key].labels[id].kind==='ankle'&&s.review.frames[key].labels[id].owner==='A');
  check('frame_confirm_does_not_label_next_frame',Object.values(s.review.frames[s.packet.frames[1].key].labels).every(p=>p.kind==='unreviewed'));
  await page.reload();await saved();check('confirmed_state_persists_after_reload',(await session()).review.frames[key].labels[id].kind==='ankle');
  await page.locator('#frames button').nth(1).click();await sleep(150);await page.locator('#context').click();await page.waitForFunction(()=>document.getElementById('video').readyState>=2);check('context_video_ready',await page.locator('#video').evaluate(v=>v.videoWidth===640&&v.duration>=7));await page.locator('#closeVideo').click();
  for(let i=1;i<6;i++){await page.locator('#frames button').nth(i).click();await page.waitForFunction(()=>!document.getElementById('confirmFrame').disabled);await page.locator('#confirmFrame').click();await saved();}
  check('six_clicks_can_confirm_six_screens',await page.locator('#submit').isEnabled()&&(await session()).validation.ready);
  const download=page.waitForEvent('download');await page.locator('#submit').click();await (await download).saveAs(path.join(output,'QA_export.json'));await saved();s=await session();check('submission_QA_not_human',s.review.submitted&&s.review.annotation_source==='qa');
  check('reviewer2_not_changed',(await session('2')).revision===second.revision);check('unauthorized_rejected',(await fetch(base+'/api/session')).status===403);
  await page.setViewportSize({width:390,height:844});await page.locator('#frames button').first().click();await sleep(150);await page.screenshot({path:path.join(output,'mobile.png'),fullPage:true});check('mobile_no_overflow',await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await page.locator('#guide').click();await page.screenshot({path:path.join(output,'mobile_guide.png'),fullPage:true});check('guide_fits_mobile',await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  check('no_console_errors',errors.length===0);check('no_external_requests',external.length===0);
  fs.writeFileSync(path.join(output,'verification.json'),JSON.stringify({checks,count:checks.length,errors,external,qa_only:true,new_human_labels:0},null,2));console.log(JSON.stringify({checks:checks.length,errors,qa_only:true}));
 }catch(e){await page.screenshot({path:path.join(output,'failure.png'),fullPage:true});fs.writeFileSync(path.join(output,'failure.json'),JSON.stringify({message:e.message,checks,errors},null,2));throw e;}
 finally{const s=await session();await fetch(base+'/api/shutdown',{method:'POST',headers:{...headers('1'),'X-Review-CSRF':s.csrf,Origin:base}});await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
