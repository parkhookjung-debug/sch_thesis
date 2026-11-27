const fs=require('fs'),path=require('path'),assert=require('assert'),crypto=require('crypto');
const {chromium}=require('C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const root=path.resolve(process.argv[2]),out=path.resolve(process.argv[3]),qa=process.argv.includes('--qa');
fs.mkdirSync(out,{recursive:true});const state=JSON.parse(fs.readFileSync(path.join(root,'server_state.json'),'utf8'));
assert.strictEqual(state.qa,qa);const url=state.urls['1'],base=url.split('/?')[0],auth={'X-Review-Slot':'1','X-Review-Access':url.split('#access=')[1]};
const hash=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const heads=['1','2'].map(s=>path.join(root,'reviewer_'+s,'head.json')),before=heads.map(hash);
let browser,saves=0,checks=0;const check=x=>{assert.ok(x);checks++;};
(async()=>{
 browser=await chromium.launch({headless:true,channel:'msedge'});const page=await browser.newPage({viewport:{width:1440,height:1000}}),errors=[];
 page.on('request',r=>{if(r.url().endsWith('/api/save'))saves++;});page.on('pageerror',e=>errors.push(e.message));
 const get=async()=>{const r=await page.request.get(base+'/api/session',{headers:auth});check(r.ok());return r.json();};
 await page.goto(url);await page.waitForFunction(()=>document.querySelector('#video').readyState>=2&&!document.querySelector('#confirm').disabled);
 const first=await get();check(first.packet.clips.length===3);check(first.review.qa_fixture===qa);check(!first.review.submitted);
 check(first.validation.pending_segments===9);check(Object.values(first.review.clips).every(c=>c.scene==='unreviewed'&&c.segments.every(s=>s.label==='unreviewed'&&!s.reviewed)));
 const frames=[];
 for(let i=0;i<3;i++){
  await page.locator('#clips button').nth(i).click();await page.waitForFunction(i=>document.querySelectorAll('#clips button')[i].classList.contains('active')&&document.querySelector('#video').readyState>=2&&!document.querySelector('#confirm').disabled,i);
  await page.click('#play');await page.waitForFunction(()=>document.querySelector('#video').currentTime>.25);await page.click('#play');
  const result=await page.evaluate(()=>{const v=document.querySelector('#video'),c=document.createElement('canvas');c.width=160;c.height=90;const x=c.getContext('2d');x.drawImage(v,0,0,160,90);const a=x.getImageData(0,0,160,90).data;let lo=255,hi=0;for(let j=0;j<a.length;j+=4){lo=Math.min(lo,a[j],a[j+1],a[j+2]);hi=Math.max(hi,a[j],a[j+1],a[j+2]);}return {range:hi-lo,time_s:v.currentTime};});
  check(result.range>25);frames.push({id:first.packet.clips[i].id,...result});
 }
 await page.locator('#clips button').first().click();await page.waitForFunction(()=>document.querySelector('#video').readyState>=2&&!document.querySelector('#confirm').disabled);
 await page.locator('#segments button').nth(2).click();check((await page.locator('#origin').textContent()).includes('기존 제출 표시'));
 check(await page.locator('#heelEvidence').isChecked());check(await page.locator('#legEvidence').isChecked());check(await page.locator('#label').inputValue()==='heel_control_visible');
 await page.screenshot({path:path.join(out,'desktop.png'),fullPage:true});await page.setViewportSize({width:390,height:844});
 check(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));await page.screenshot({path:path.join(out,'mobile.png'),fullPage:true});
 check((await page.request.get(base+'/api/session')).status()===403);check((await page.request.get(base+'/video/new02b')).status()===403);
 check(errors.length===0);check(saves===0);check(heads.every((p,i)=>hash(p)===before[i]));
 if(qa){
  await page.click('#complete');await page.waitForFunction(()=>document.activeElement.id==='scene');check((await page.locator('#error').textContent()).includes('장면 미확인'));
  for(let i=0;i<3;i++){
   await page.locator('#clips button').nth(i).click();await page.waitForFunction(i=>document.querySelectorAll('#clips button')[i].classList.contains('active')&&document.querySelector('#video').readyState>=2&&!document.querySelector('#confirm').disabled,i);
   await page.selectOption('#scene','unassessable_scene');
  }
  await page.click('#complete');await page.waitForFunction(()=>document.querySelector('#saveState').textContent==='제출 완료');
  const last=await get();check(last.review.submitted);check(last.review.qa_fixture);check(last.validation.pending_segments===0);
  await page.reload();await page.waitForFunction(()=>document.querySelector('#saveState').textContent==='제출 완료');check((await get()).review.submitted);
  await page.request.post(base+'/api/shutdown',{headers:{...auth,Origin:base,'X-Review-CSRF':last.csrf},data:{}});
 }else{
  const last=await get();check(!last.review.submitted);check(last.validation.pending_segments===9);check(heads.every((p,i)=>hash(p)===before[i]));check(saves===0);
 }
 fs.writeFileSync(path.join(out,'receipt.json'),JSON.stringify({qa_fixture:qa,checks,errors,frames,playable_clips:3,
  save_requests:saves,old_annotations_written:false,real_store_save_requests:qa?null:saves,packet_id:first.packet.packet_id},null,2));
 await browser.close();console.log(JSON.stringify({qa_fixture:qa,checks,playable_clips:3,save_requests:saves,errors}));
})().catch(async e=>{console.error(e);await browser?.close();if(qa){try{const s=await(await fetch(base+'/api/session',{headers:auth})).json();await fetch(base+'/api/shutdown',{method:'POST',headers:{...auth,Origin:base,'X-Review-CSRF':s.csrf,'Content-Type':'application/json'},body:'{}'});}catch{}}process.exitCode=1;});
