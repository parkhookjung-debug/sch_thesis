const fs=require('fs'),path=require('path'),assert=require('assert'),crypto=require('crypto');
const {chromium}=require('C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const root=path.resolve(process.argv[2]),out=path.resolve(process.argv[3]);fs.mkdirSync(out,{recursive:true});
const state=JSON.parse(fs.readFileSync(path.join(root,'server_state.json'),'utf8'));assert.strictEqual(state.qa,false);
const url=state.urls['1'],base=url.split('/?')[0],auth={'X-Review-Slot':'1','X-Review-Access':url.split('#access=')[1]};
const head=path.join(root,'reviewer_1/head.json'),digest=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const before=digest(head);let browser,saves=0;
(async()=>{
 browser=await chromium.launch({headless:true,channel:'msedge'});const page=await browser.newPage({viewport:{width:1440,height:1000}}),errors=[];
 page.on('request',r=>{if(r.url().endsWith('/api/save'))saves++;});page.on('pageerror',e=>errors.push(e.message));
 await page.goto(url);await page.waitForFunction(()=>document.querySelector('#video').readyState>=2&&!document.querySelector('#confirm').disabled);
 const session=await(await page.request.get(base+'/api/session',{headers:auth})).json();
 assert.strictEqual(session.review.qa_fixture,false);assert.strictEqual(session.packet.clips.length,5);
 assert.strictEqual(session.review.submitted,false);assert.ok(Object.values(session.review.clips).every(c=>c.segments.every(s=>!s.reviewed)));
 const frames=[];
 for(let i=0;i<5;i++){
  await page.locator('#clips button').nth(i).click();await page.waitForFunction(i=>document.querySelectorAll('#clips button')[i].classList.contains('active')&&document.querySelector('#video').readyState>=2&&!document.querySelector('#confirm').disabled,i);
  await page.click('#play');await page.waitForFunction(()=>document.querySelector('#video').currentTime>.25);await page.click('#play');
  const pixels=await page.evaluate(()=>{const v=document.querySelector('#video'),c=document.createElement('canvas');c.width=160;c.height=90;const ctx=c.getContext('2d');ctx.drawImage(v,0,0,160,90);const a=ctx.getImageData(0,0,160,90).data;let lo=255,hi=0;for(let j=0;j<a.length;j+=4){lo=Math.min(lo,a[j],a[j+1],a[j+2]);hi=Math.max(hi,a[j],a[j+1],a[j+2]);}return {range:hi-lo,time_s:v.currentTime};});
  assert.ok(pixels.range>25);frames.push({id:session.packet.clips[i].id,...pixels});
 }
 await page.locator('#clips button').first().click();await page.waitForFunction(()=>document.querySelectorAll('#clips button')[0].classList.contains('active')&&document.querySelector('#video').readyState>=2&&!document.querySelector('#confirm').disabled);
 await page.click('#play');await page.waitForFunction(()=>document.querySelector('#video').currentTime>.25);await page.click('#play');
 await page.screenshot({path:path.join(out,'desktop.png'),fullPage:true});await page.setViewportSize({width:390,height:844});
 assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));await page.screenshot({path:path.join(out,'mobile.png'),fullPage:true});
 assert.strictEqual(saves,0);assert.strictEqual(digest(head),before);assert.strictEqual(errors.length,0);
 fs.writeFileSync(path.join(out,'receipt.json'),JSON.stringify({qa_fixture:false,playable_clips:5,frames,save_requests:saves,
  human_head_unchanged:true,human_confirmed_segments:0,errors,packet_id:session.packet.packet_id},null,2));
 await browser.close();console.log(JSON.stringify({playable_clips:5,save_requests:saves,errors}));
})().catch(async e=>{console.error(e);await browser?.close();process.exitCode=1;});
