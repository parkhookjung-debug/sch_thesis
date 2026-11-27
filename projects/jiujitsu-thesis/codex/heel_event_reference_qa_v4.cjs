// Isolated file-origin QA session. Exported scripted fixtures are never expert answers.
const {chromium}=require('C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const fs=require('fs'),path=require('path'),assert=require('assert');
const {pathToFileURL}=require('url');
const phase=path.resolve(process.argv[2]),out=path.resolve(process.argv[3]);
fs.mkdirSync(out,{recursive:true});
const url=pathToFileURL(path.join(phase,'review_v2/index.html')).href+'#reviewer=1&qa=1';
(async()=>{
 const browser=await chromium.launch({headless:true,channel:'msedge'});
 const context=await browser.newContext({viewport:{width:1440,height:1000},acceptDownloads:true});
 const page=await context.newPage(),errors=[],remote=[];
 page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(/^https?:/.test(r.url()))remote.push(r.url());});
 try{
  await page.goto(url);await page.waitForFunction(()=>document.getElementById('video').readyState>=2);
  assert.equal(await page.locator('#caseTitle').textContent(),'사례 03');
  assert.equal(await page.locator('input[name=grip]:checked').count(),0);
  assert.equal(await page.locator('input[name=tap]:checked').count(),0);
  const body=await page.locator('body').innerText();for(const text of ['BattleBeetle','Tonon','weak_grip_score','0.532'])assert(!body.includes(text));
  const decoded=[];
  for(const id of ['01','02','03','04','05','06']){
   await page.locator('#caseList button').filter({hasText:'사례 '+id}).click();
   await page.waitForFunction(()=>document.getElementById('video').readyState>=2);
   decoded.push(await page.locator('#video').evaluate(v=>({width:v.videoWidth,height:v.videoHeight,duration:v.duration,error:v.error?.code??null})));
  }
  assert(decoded.every(v=>v.width===640&&v.height===360&&v.duration>2&&!v.error));
  await page.locator('#caseList button').filter({hasText:'사례 03'}).click();
  await page.waitForFunction(()=>document.getElementById('video').readyState>=2);
  await page.screenshot({path:path.join(out,'desktop.png'),fullPage:true});
  await page.locator('#video').screenshot({path:path.join(out,'native_video.png')});
  await page.locator('input[name=grip][value=heel_grip_visible]').check();
  await page.locator('#heelEvidence').check();await page.locator('#legEvidence').check();
  await page.locator('input[name=tap][value=visual_tap]').check();
  await page.locator('#video').evaluate(v=>v.currentTime=.8);await page.waitForFunction(()=>Math.abs(document.getElementById('video').currentTime-.8)<.03);
  await page.locator('#markTap').click();assert((await page.locator('#tapValues').textContent()).includes('0.800'));
  await page.locator('input[name=tap][value=no_visual_tap]').check();assert.equal(await page.locator('#tapValues').textContent(),'');
  await page.locator('#reviewer').selectOption('2');assert.equal(await page.locator('input[name=grip]:checked').count(),0);
  await page.locator('#reviewer').selectOption('1');assert.equal(await page.locator('input[name=grip]:checked').getAttribute('value'),'heel_grip_visible');
  await page.reload();assert.equal(await page.locator('input[name=grip]:checked').getAttribute('value'),'heel_grip_visible');
  await page.locator('#submit').click();assert((await page.locator('#error').textContent()).length>0);
  for(const id of ['01','02','03','04','05','06']){
   await page.locator('#caseList button').filter({hasText:'사례 '+id}).click();
   await page.locator('input[name=grip][value=unassessable]').check();await page.locator('input[name=tap][value=unassessable]').check();
  }
  await page.locator('#name').fill('QA scripted fixture only');await page.locator('#name').blur();
  await page.locator('#expert').check();await page.locator('#independent').check();await page.locator('#exposure').selectOption('no');
  const downloadPromise=page.waitForEvent('download');await page.locator('#submit').click();
  const download=await downloadPromise;await download.saveAs(path.join(out,'QA-reviewer-1.json'));
  const result=JSON.parse(fs.readFileSync(path.join(out,'QA-reviewer-1.json'),'utf8'));assert(result.qa_fixture&&result.submitted);
  const stale=await context.newPage();await stale.goto(url);await stale.waitForFunction(()=>document.getElementById('video').readyState>=2);
  await page.locator('#notes').fill('QA change after second tab loaded');await page.locator('#notes').blur();
  await stale.locator('#name').fill('QA stale tab');await stale.locator('#name').blur();
  assert((await stale.locator('#error').textContent()).includes('다른 창'));await stale.close();
  await page.setViewportSize({width:390,height:844});await page.screenshot({path:path.join(out,'mobile.png'),fullPage:true});
  assert(!(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth)));
  assert.equal(errors.length,0);assert.equal(remote.length,0);
  fs.writeFileSync(path.join(out,'qa_receipt.json'),JSON.stringify({status:'offline_UI_QA_passed',all_six_videos_decoded:decoded,remote_requests:remote,console_errors:errors,
    reviewer_isolation_checked:true,reload_persistence_checked:true,conflicting_tab_refused:true,mobile_no_horizontal_overflow:true,
    qa_export_is_not_expert_reference:true,real_human_answers_written:0,independent_accuracy:null},null,2));
  console.log('Offline UI QA passed: six decoded videos, separate reviewer slots, reload/conflict/export/mobile, no remote requests');
 }finally{await context.close();await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
