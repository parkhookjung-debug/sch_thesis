// Isolated QA store only. Scripted clicks must never be interpreted as expert labels.
const {chromium}=require('C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const fs=require('fs'),path=require('path'),assert=require('assert');
const root=process.cwd(),out=path.join(root,'output','small_expert_review_qa_v1');
const state=JSON.parse(fs.readFileSync(path.join(out,'server_state.json'),'utf8'));
const token=slot=>new URL(state.urls[slot]).hash.slice('#access='.length);
const base=new URL(state.urls['1']).origin;
const headers=slot=>({'X-Review-Slot':slot,'X-Review-Access':token(slot)});
async function session(slot){const r=await fetch(base+'/api/session',{headers:headers(slot)});assert.equal(r.status,200);return r.json();}
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{
  const secondBefore=await session('2');const browser=await chromium.launch({headless:true,channel:'msedge'});
  const context=await browser.newContext({viewport:{width:1440,height:1000}});const page=await context.newPage();const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  try{
    await page.goto(state.urls['1']);await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');
    await page.screenshot({path:path.join(out,'desktop_raw.png'),fullPage:true});
    const raw=await page.evaluate(()=>{
      const c=document.getElementById('canvas'),ctx=c.getContext('2d'),p=ctx.getImageData(0,0,c.width,c.height).data;
      let min=255,max=0;for(let i=0;i<p.length;i+=4){min=Math.min(min,p[i]);max=Math.max(max,p[i]);}
      return {spread:max-min,overflow:document.documentElement.scrollWidth>innerWidth,count:document.getElementById('count').textContent};
    });assert(raw.spread>100);assert(!raw.overflow);assert.equal(raw.count,'0 / 30');
    assert.equal(await page.locator('#jointRows .jointRow').count(),5);
    assert((await page.locator('#evaluation').textContent()).includes('미산출'));
    await page.locator('#autoNext').uncheck();await page.locator('#identity').selectOption('identifiable');
    const c=await page.locator('#canvas').boundingBox();
    await page.mouse.click(c.x+c.width*0.33,c.y+c.height*0.32);
    await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');
    let saved=await session('1');let nose=saved.review.frames.new_002.athletes.A.points.nose;
    assert.equal(nose.state,'visible');assert(Math.abs(nose.xy[0]-211.2)<1);assert(Math.abs(nose.xy[1]-115.2)<1);
    await page.locator('#zoomIn').click();
    const before=nose.xy;
    const x=c.x+(c.width-c.width*1.25)/2+before[0]*(c.width/640)*1.25;
    const y=c.y+(c.height-c.height*1.25)/2+before[1]*(c.width/640)*1.25;
    await page.mouse.move(x,y);await page.mouse.down();await page.mouse.move(x+12,y+10,{steps:5});await page.mouse.up();
    await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');
    saved=await session('1');assert(saved.review.frames.new_002.athletes.A.points.nose.xy[0]>before[0]);
    await page.locator('#undo').click();await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');
    saved=await session('1');assert.deepEqual(saved.review.frames.new_002.athletes.A.points.nose.xy,before);
    await page.locator('#redo').click();await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');
    await page.locator('[data-joint="nose"] select').selectOption('occluded');
    await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');
    saved=await session('1');assert.equal(saved.review.frames.new_002.athletes.A.points.nose.xy,null);
    assert.equal((await session('2')).revision,secondBefore.revision);
    await page.reload();await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');
    assert.equal(await page.locator('[data-joint="nose"] select').inputValue(),'occluded');
    await page.locator('#frames button').nth(1).click();assert((await page.locator('#frameMeta').textContent()).includes('2 / 3'));
    await page.locator('#context').click();await page.waitForFunction(()=>document.getElementById('video').readyState>=2);
    const v=await page.locator('#video').evaluate(v=>({width:v.videoWidth,height:v.videoHeight,duration:v.duration}));
    assert.equal(v.width,640);assert.equal(v.height,360);assert(v.duration>3);await page.locator('#closeVideo').click();
    await page.evaluate(()=>{
      const item=Object.keys(localStorage).find(k=>k.startsWith('small-review:'));
      if(item)localStorage.removeItem(item);
    });
    saved=await session('1');const draft=structuredClone(saved.review);draft.frames.new_010.notes='SYNTHETIC_QA_LOCAL_DRAFT';
    const key=`small-review:${saved.store_id}:${saved.packet.packet_id}:1`;
    await page.evaluate(({key,base,review})=>localStorage.setItem(key,JSON.stringify({base,review})),{key,base:saved.revision,review:draft});
    await page.reload();await page.locator('#draftDialog').waitFor({state:'visible'});await page.locator('#restoreDraft').click();
    await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');
    assert.equal((await session('1')).review.frames.new_010.notes,'SYNTHETIC_QA_LOCAL_DRAFT');
    // Submit an explicitly QA-marked, prediction-exposed review with all points uncertain.
    page.on('dialog',d=>d.accept());
    for(let i=0;i<3;i++){
      await page.locator('#frames button').nth(i).click();
      for(const a of ['A','B']){await page.locator('#athlete'+a).click();await page.locator('#unknownAll').click();}
    }
    await page.locator('#reviewerName').fill('SYNTHETIC_BROWSER_QA_NOT_AN_EXPERT');await page.locator('#reviewerName').blur();
    await page.locator('#expert').check();await page.locator('#exposure').selectOption('yes');
    await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');
    assert.equal(await page.locator('#count').textContent(),'30 / 30');await page.locator('#submit').click();
    await page.waitForFunction(()=>document.getElementById('submittedState').textContent==='제출됨');
    const result=await fetch(base+'/api/evaluation',{headers:headers('1')}).then(r=>r.json());assert.equal(result.metrics,null);
    await page.locator('#notes').fill('SYNTHETIC_QA_EDIT_AFTER_SUBMISSION');await page.locator('#notes').blur();
    await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');assert.equal((await session('1')).review.submitted,false);
    const page2=await context.newPage();await page2.goto(state.urls['2']);await page2.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');
    assert.equal(await page2.locator('#count').textContent(),'0 / 30');assert.equal(await page2.locator('#reviewerName').inputValue(),'');
    await page2.setViewportSize({width:390,height:844});await page2.screenshot({path:path.join(out,'mobile_raw.png'),fullPage:true});
    assert(await page2.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    for(const selector of ['header','#canvasWrap','#jointRows','aside']){
      const b=await page2.locator(selector).boundingBox();assert(b.x>=-1&&b.x+b.width<=391);
    }
    await page2.close();assert.deepEqual(errors,[]);
    const receipt={qa_only:true,research_labels:0,desktop:[1440,1000],mobile:[390,844],canvas_nonblank:true,
      auth_store_isolation:true,click_drag_zoom_undo_redo:true,hidden_coordinates_null:true,autosave_reload_draft:true,
      video_h264_decoded:v,submission_edit_invalidates:true,pending_metrics_null:true,page_errors:errors};
    fs.writeFileSync(path.join(out,'browser_qa.json'),JSON.stringify(receipt,null,2));console.log(JSON.stringify(receipt));
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
