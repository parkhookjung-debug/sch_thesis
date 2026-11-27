const fs=require('fs'),path=require('path'),assert=require('assert'),crypto=require('crypto');
const {chromium}=require('C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const store=path.resolve(process.argv[2]),out=path.resolve(process.argv[3]);
const state=JSON.parse(fs.readFileSync(path.join(store,'server_state.json'),'utf8'));assert.strictEqual(state.qa,false);
const head=path.join(store,'reviewer_1/head.json');const before=fs.readFileSync(head);const url=state.urls['1'].replace('?reviewer=1','?reviewer=1&clip=case04');
let browser;
(async()=>{
 fs.mkdirSync(out,{recursive:true});browser=await chromium.launch({headless:true,channel:'msedge'});const page=await browser.newPage({viewport:{width:1440,height:1000}});
 const errors=[];page.on('pageerror',e=>errors.push(e.message));let saveRequests=0;page.on('request',r=>{if(r.url().endsWith('/api/save'))saveRequests++;});
 await page.goto(url);await page.waitForFunction(()=>document.querySelector('#video').readyState>=2&&!document.querySelector('#confirm').disabled);
 assert.ok(await page.locator('#segments button').filter({hasText:'후보 미확인'}).count()>0);
 await page.screenshot({path:path.join(out,'production.png'),fullPage:true});
 await page.setViewportSize({width:390,height:844});assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));await page.screenshot({path:path.join(out,'production_mobile.png'),fullPage:true});
 const count=await page.locator('#clips button').count();assert.strictEqual(count,5);let playable=0;for(let i=0;i<count;i++){await page.locator('#clips button').nth(i).click();await page.waitForFunction(i=>document.querySelectorAll('#clips button')[i].classList.contains('active')&&document.querySelector('#video').readyState>=2&&!document.querySelector('#confirm').disabled,i);await page.evaluate(()=>document.querySelector('#video').play());await page.waitForFunction(()=>document.querySelector('#video').currentTime>.12);await page.evaluate(()=>document.querySelector('#video').pause());const pixels=await page.evaluate(()=>{const v=document.querySelector('#video'),c=document.createElement('canvas');c.width=80;c.height=45;const x=c.getContext('2d');x.drawImage(v,0,0,80,45);const p=x.getImageData(0,0,80,45).data;let a=255,b=0;for(let j=0;j<p.length;j+=4){a=Math.min(a,p[j]);b=Math.max(b,p[j]);}return b-a;});assert.ok(pixels>40,'Blank presented frame in clip '+i+' (range '+pixels+')');playable++;}assert.strictEqual(saveRequests,0);assert.deepStrictEqual(fs.readFileSync(head),before);assert.deepStrictEqual(errors,[]);
 const rev=JSON.parse(before.toString()).revision,review=JSON.parse(fs.readFileSync(path.join(store,'reviewer_1/revisions',rev+'.json'),'utf8')).review;
 const confirmed=Object.values(review.clips).reduce((n,c)=>n+c.segments.filter(s=>s.reviewed).length,0);
 const result={live:true,port:state.port,qa:false,url,save_requests:saveRequests,playable_clips:playable,human_head_unchanged:true,confirmed_segments:confirmed,submitted:review.submitted,errors,
  checker_sha256:crypto.createHash('sha256').update(fs.readFileSync(__filename)).digest('hex')};
 fs.writeFileSync(path.join(out,'receipt.json'),JSON.stringify(result,null,2));await browser.close();console.log(JSON.stringify(result));
})().catch(async e=>{console.error(e);await browser?.close();process.exitCode=1;});
