const fs=require('fs'),path=require('path'),assert=require('assert'),crypto=require('crypto');
const {chromium}=require('C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const root=path.resolve(process.argv[2]),state=JSON.parse(fs.readFileSync(path.join(root,'server_state.json'),'utf8'));
assert.strictEqual(state.qa,true);const url=state.urls['1'],base=url.split('/?')[0],auth={'X-Review-Slot':'1','X-Review-Access':url.split('#access=')[1]};
let browser,checks=0;const check=x=>{assert.ok(x);checks++;};
(async()=>{
 browser=await chromium.launch({headless:true,channel:'msedge'});const page=await browser.newPage({viewport:{width:1440,height:1000}}),errors=[];
 page.on('pageerror',e=>errors.push(e.message));const get=async()=>{const r=await page.request.get(base+'/api/session',{headers:auth});check(r.ok());return r.json();};
 await page.goto(url);await page.waitForFunction(()=>document.querySelector('#video').readyState>=2&&!document.querySelector('#confirm').disabled);
 const first=await get();check(first.review.qa_fixture===true);check(first.packet.clips.length===5);
 check(first.packet.clips.every(c=>first.review.clips[c.id].segments.every(s=>!s.reviewed&&s.label==='unreviewed')));
 check(await page.locator('#pendingList button').count()===5);
 await page.click('#complete');await page.waitForFunction(()=>document.querySelector('#error').textContent.includes('장면 미확인')&&document.activeElement.id==='scene');check((await page.locator('#error').textContent()).includes('장면 미확인'));
 check(await page.evaluate(()=>document.activeElement.id==='scene'));
 await page.selectOption('#scene','two_target_athletes');await page.selectOption('#label','other_foot_control');await page.click('#confirm');
 await page.waitForFunction(()=>document.querySelector('#saveState').textContent==='저장됨');
 check((await get()).review.clips.contrast01.segments[0].label==='other_foot_control');
 for(let i=0;i<4;i++){
  await page.locator('#clips button').nth(i).click();await page.waitForFunction(i=>document.querySelectorAll('#clips button')[i].classList.contains('active')&&document.querySelector('#video').readyState>=2&&!document.querySelector('#confirm').disabled,i);
  await page.selectOption('#scene','unassessable_scene');
 }
 await page.locator('#clips button').nth(4).click();await page.waitForFunction(()=>document.querySelectorAll('#clips button')[4].classList.contains('active')&&document.querySelector('#video').readyState>=2&&!document.querySelector('#confirm').disabled);
 const count=await page.locator('#segments button').count();
 for(let j=0;j<count;j++){await page.locator('#segments button').nth(j).click();await page.selectOption('#label','other_or_none');await page.click('#confirm');}
 check((await page.locator('#clips button').nth(4).textContent()).includes('장면 미확인'));
 await page.click('#complete');await page.waitForFunction(()=>document.activeElement.id==='scene');check((await page.locator('#error').textContent()).includes('장면 미확인'));
 check(await page.evaluate(()=>document.activeElement.id==='scene'));
 await page.selectOption('#scene','unassessable_scene');await page.click('#complete');
 await page.waitForFunction(()=>document.querySelector('#saveState').textContent==='제출 완료');
 const final=await get();check(final.review.submitted===true);check(final.review.reviewer_name==='검토자1');
 check(await page.locator('#pendingList button').count()===0);
 await page.reload();await page.waitForFunction(()=>document.querySelector('#saveState').textContent==='제출 완료');
 check((await get()).review.submitted===true);await page.screenshot({path:path.join(root,'desktop.png'),fullPage:true});
 await page.setViewportSize({width:390,height:844});check(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));await page.screenshot({path:path.join(root,'mobile.png'),fullPage:true});
 check((await page.request.get(base+'/api/session')).status()===403);
 check((await page.request.get(base+'/video/contrast01')).status()===403);
 check((await page.request.post(base+'/api/save',{headers:auth,data:{}})).status()===403);check(errors.length===0);
 const assets=path.join(__dirname,'heel_contrast_review_app_v41');const hashes=Object.fromEntries(['index.html','app.js','style.css','lucide.js','server.py'].map(n=>[n,crypto.createHash('sha256').update(fs.readFileSync(path.join(assets,n))).digest('hex')]));
 fs.writeFileSync(path.join(root,'qa_receipt.json'),JSON.stringify({qa_fixture:true,checks,errors,not_human_truth:true,asset_sha256:hashes},null,2));
 await page.request.post(base+'/api/shutdown',{headers:{...auth,Origin:base,'X-Review-CSRF':final.csrf},data:{}});await browser.close();console.log(JSON.stringify({checks,errors}));
})().catch(async e=>{fs.writeFileSync(path.join(root,'qa_failure.json'),JSON.stringify({error:e.stack,checks,qa_fixture:true}));console.error(e);await browser?.close();try{const s=await(await fetch(base+'/api/session',{headers:auth})).json();await fetch(base+'/api/shutdown',{method:'POST',headers:{...auth,Origin:base,'X-Review-CSRF':s.csrf,'Content-Type':'application/json'},body:'{}'});}catch{}process.exitCode=1;});
