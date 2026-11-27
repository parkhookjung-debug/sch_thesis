const fs=require('fs'),path=require('path'),assert=require('assert');
const {chromium}=require('C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const root=path.resolve(process.argv[2]||'output/heel_semantic_qa_v34');
const state=JSON.parse(fs.readFileSync(path.join(root,'server_state.json'),'utf8'));
assert.strictEqual(state.qa,true);const url=state.urls['1'],base=url.split('/?')[0];
const token=url.split('#access=')[1];const auth={'X-Review-Slot':'1','X-Review-Access':token};
let checks=0,browser;function check(value){assert.ok(value);checks++;}
(async()=>{
 browser=await chromium.launch({headless:true,channel:'msedge'});const context=await browser.newContext({viewport:{width:1440,height:1000},acceptDownloads:true});const page=await context.newPage();const errors=[],external=[];
 page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(/^https?:/.test(r.url())&&!r.url().startsWith(base))external.push(r.url());});
 const get=async()=>{const r=await page.request.get(base+'/api/session',{headers:auth});check(r.ok());return r.json();};
 await page.goto(url);await page.waitForFunction(()=>document.querySelector('#video').readyState>=2);const first=await get();check(first.review.qa_fixture===true);
 check(Object.values(first.review.clips).every(c=>c.segments.every(s=>s.label==='unreviewed'&&!s.reviewed)));
 check(await page.locator('#clips button').count()===5);
 await page.click('#complete');check((await page.locator('#error').textContent()).includes('남은 영상'));
 await page.click('#play');await page.waitForFunction(()=>document.querySelector('#video').currentTime>.15);await page.click('#play');
 const pixels=await page.evaluate(()=>{const v=document.querySelector('#video'),c=document.createElement('canvas');c.width=80;c.height=45;const x=c.getContext('2d');x.drawImage(v,0,0,80,45);const p=x.getImageData(0,0,80,45).data;let min=255,max=0;for(let i=0;i<p.length;i+=4){min=Math.min(min,p[i]);max=Math.max(max,p[i]);}return max-min;});check(pixels>60);
 await page.selectOption('#scene','two_target_athletes');await page.selectOption('#label','other_foot_control');await page.click('#confirm');await page.waitForFunction(()=>document.querySelector('#saveState').textContent==='저장됨');
 check((await get()).review.clips.case01.segments[0].label==='other_foot_control');
 await page.screenshot({path:path.join(root,'desktop_semantic.png'),fullPage:true});
 await page.setViewportSize({width:390,height:844});check(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));await page.screenshot({path:path.join(root,'mobile_semantic.png'),fullPage:true});await page.setViewportSize({width:1440,height:1000});
 await page.evaluate(()=>{document.querySelector('#video').currentTime=.8;});await page.click('#split');check(await page.locator('#segments button').count()===2);
 await page.click('#undo');check(await page.locator('#segments button').count()===1);await page.click('#redo');check(await page.locator('#segments button').count()===2);
 await page.locator('#segments button').first().click();await page.fill('#boundary','0.5');await page.click('#setBoundary');
 await page.waitForFunction(()=>document.querySelector('#saveState').textContent==='저장됨');const moved=await get();check(moved.review.clips.case01.segments[0].end_s===.5&&moved.review.clips.case01.segments[1].start_s===.5);check(moved.review.clips.case01.segments.every(s=>!s.reviewed));
 await page.locator('#segments button').nth(1).click();await page.click('#merge');check(await page.locator('#segments button').count()===1);
 await page.evaluate(()=>{document.querySelector('#video').currentTime=.8;});await page.click('#tap');check(await page.locator('#eventList .event').count()===1);await page.getByRole('button',{name:'사건 삭제',exact:true}).click();check(await page.locator('#eventList .event').count()===0);
 await page.locator('#clips button').nth(2).click();await page.waitForFunction(()=>document.querySelectorAll('#clips button')[2].classList.contains('active')&&document.querySelector('#video').readyState>=2&&!document.querySelector('#confirm').disabled);
 const ai=page.locator('#segments button').filter({hasText:'힐훅 형태 파지'}).filter({hasText:'후보 미확인'});check(await ai.count()>0);await ai.first().click();await page.click('#confirm');check((await page.locator('#error').textContent()).includes('뒤꿈치를 감싼'));
 await page.selectOption('#scene','two_target_athletes');await page.check('#heelEvidence');await page.check('#legEvidence');await page.click('#confirm');
 await page.waitForFunction(()=>document.querySelector('#saveState').textContent==='저장됨');check((await get()).review.clips.case04.segments.some(s=>s.label==='heel_control_visible'&&s.reviewed));
 // The remaining UI submission is an explicitly separate QA fixture, never expert data.
 for(let i=0;i<5;i++){await page.locator('#clips button').nth(i).click();await page.waitForFunction(i=>document.querySelectorAll('#clips button')[i].classList.contains('active')&&document.querySelector('#video').readyState>=2&&!document.querySelector('#confirm').disabled,i);await page.selectOption('#scene','unassessable_scene');}
 await page.fill('#name','QA_SYNTHETIC_ONLY');await page.locator('#name').blur();await page.click('#complete');await page.waitForFunction(()=>document.querySelector('#saveState').textContent==='제출 완료');
 check((await get()).review.submitted===true);
 await page.reload();await page.waitForFunction(()=>document.querySelector('#saveState').textContent==='제출 완료');check(await page.inputValue('#name')==='QA_SYNTHETIC_ONLY');
 const download=page.waitForEvent('download');await page.click('#export');const file=await download;const dpath=path.join(root,'qa_export.json');await file.saveAs(dpath);check(JSON.parse(fs.readFileSync(dpath,'utf8')).review.qa_fixture===true);
 await page.screenshot({path:path.join(root,'desktop.png'),fullPage:true});
 await page.setViewportSize({width:390,height:844});check(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));await page.screenshot({path:path.join(root,'mobile.png'),fullPage:true});
 const bad=await page.request.get(base+'/api/session');check(bad.status()===403);const videoBad=await page.request.get(base+'/video/case01');check(videoBad.status()===403);
 const csrfBad=await page.request.post(base+'/api/save',{headers:auth,data:{}});check(csrfBad.status()===403);
 check(errors.length===0);check(external.length===0);
 const last=await get();
 const crypto=require('crypto'),assets=path.join(__dirname,'heel_semantic_review_app_v34');
 const assetHashes=Object.fromEntries(['index.html','app.js','style.css','lucide.js','server.py'].map(n=>[n,crypto.createHash('sha256').update(fs.readFileSync(path.join(assets,n))).digest('hex')]));
 fs.writeFileSync(path.join(root,'qa_receipt.json'),JSON.stringify({checks,errors,external,canvas_pixel_range:pixels,qa_fixture:true,not_human_ground_truth:true,asset_sha256:assetHashes},null,2));
 await page.request.post(base+'/api/shutdown',{headers:{...auth,Origin:base,'X-Review-CSRF':last.csrf},data:{}});
 await browser.close();console.log(JSON.stringify({checks,errors,external}));
})().catch(async e=>{fs.writeFileSync(path.join(root,'qa_failure.json'),JSON.stringify({error:e.stack,checks,qa_fixture:true},null,2));console.error(e);await browser?.close();try{const session=await (await fetch(base+'/api/session',{headers:auth})).json();await fetch(base+'/api/shutdown',{method:'POST',headers:{...auth,Origin:base,'X-Review-CSRF':session.csrf,'Content-Type':'application/json'},body:'{}'});}catch{}process.exitCode=1;});
