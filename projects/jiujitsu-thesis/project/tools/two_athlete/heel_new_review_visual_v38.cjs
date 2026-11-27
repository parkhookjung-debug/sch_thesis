const fs=require('fs'),path=require('path'),assert=require('assert'),crypto=require('crypto');
const {chromium}=require('C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const store=path.resolve(process.argv[2]),out=path.resolve(process.argv[3]);
const state=JSON.parse(fs.readFileSync(path.join(store,'server_state.json'),'utf8'));assert.strictEqual(state.qa,false);
const head=path.join(store,'reviewer_1/head.json'),before=fs.readFileSync(head),url=state.urls['1'].replace('?reviewer=1','?reviewer=1&clip=bjj1');
let browser;
(async()=>{
 fs.mkdirSync(out,{recursive:true});browser=await chromium.launch({headless:true,channel:'msedge'});const page=await browser.newPage({viewport:{width:1440,height:1000}});
 const errors=[];let saves=0;page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(r.url().endsWith('/api/save'))saves++;});
 await page.goto(url);await page.waitForFunction(()=>document.querySelector('#video').readyState>=2&&!document.querySelector('#confirm').disabled);
 assert.strictEqual(await page.locator('#clips button').count(),4);const pixelRanges=[];
 for(let i=0;i<4;i++){
  await page.locator('#clips button').nth(i).click();await page.waitForFunction(i=>document.querySelectorAll('#clips button')[i].classList.contains('active')&&document.querySelector('#video').readyState>=2&&!document.querySelector('#confirm').disabled,i);
  await page.evaluate(()=>document.querySelector('#video').play());await page.waitForFunction(()=>document.querySelector('#video').currentTime>.12);await page.evaluate(()=>document.querySelector('#video').pause());
  const range=await page.evaluate(()=>{const v=document.querySelector('#video'),c=document.createElement('canvas');c.width=80;c.height=45;const x=c.getContext('2d');x.drawImage(v,0,0,80,45);const a=x.getImageData(0,0,80,45).data;let lo=255,hi=0;for(let j=0;j<a.length;j+=4){lo=Math.min(lo,a[j]);hi=Math.max(hi,a[j]);}return hi-lo;});assert.ok(range>40);pixelRanges.push(range);
 }
 await page.locator('#clips button').first().click();await page.waitForFunction(()=>document.querySelector('#video').readyState>=2&&!document.querySelector('#confirm').disabled);
 await page.locator('#segments button').nth(1).click();await page.evaluate(()=>document.querySelector('#video').play());await page.waitForFunction(()=>document.querySelector('#video').currentTime>1.1);await page.evaluate(()=>document.querySelector('#video').pause());await page.screenshot({path:path.join(out,'desktop.png'),fullPage:true});await page.setViewportSize({width:390,height:844});assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));await page.screenshot({path:path.join(out,'mobile.png'),fullPage:true});
 assert.strictEqual(saves,0);assert.deepStrictEqual(fs.readFileSync(head),before);assert.deepStrictEqual(errors,[]);
 const revision=JSON.parse(before.toString()).revision,r=JSON.parse(fs.readFileSync(path.join(store,'reviewer_1/revisions',revision+'.json'),'utf8')).review;
 assert.strictEqual(r.submitted,false);assert.ok(Object.values(r.clips).every(c=>c.segments.every(s=>!s.reviewed)));
 const result={live:true,url,port:state.port,qa:false,save_requests:saves,confirmed_segments:0,submitted:false,
  playable_clips:4,pixel_ranges:pixelRanges,head_unchanged:true,errors,checker_sha256:crypto.createHash('sha256').update(fs.readFileSync(__filename)).digest('hex')};
 fs.writeFileSync(path.join(out,'receipt.json'),JSON.stringify(result,null,2));await browser.close();console.log(JSON.stringify(result));
})().catch(async e=>{console.error(e);await browser?.close();process.exitCode=1;});
