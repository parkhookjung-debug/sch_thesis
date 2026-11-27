// READ-ONLY production checks: no clicks on annotations, no POST requests.
const {chromium}=require('C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const fs=require('fs'),path=require('path'),crypto=require('crypto'),assert=require('assert');
const project='D:/Assign/JIUJITSU',store=project+'/data/annotations/small_expert_review_v1';
const state=JSON.parse(fs.readFileSync(store+'/server_state.json','utf8'));
const out=path.join(process.cwd(),'output','small_expert_review_deployment_qa_v1');fs.mkdirSync(out,{recursive:true});
const heads=()=>Object.fromEntries(['1','2'].map(s=>[s,crypto.createHash('sha256').update(fs.readFileSync(`${store}/reviewer_${s}/head.json`)).digest('hex')]));
(async()=>{
  const before=heads(),browser=await chromium.launch({headless:true,channel:'msedge'});const errors=[],posts=[];
  try{
    for(const [s,viewport] of [['1',{width:1440,height:1000}],['2',{width:390,height:844}]]){
      const context=await browser.newContext({viewport});const page=await context.newPage();page.on('pageerror',e=>errors.push(e.message));
      page.on('request',r=>{if(r.method()==='POST')posts.push(r.url());});
      await page.goto(state.urls[s]);await page.waitForFunction(()=>document.getElementById('saveState').textContent==='저장됨');
      assert.equal(await page.locator('#count').textContent(),'0 / 30');assert.equal(await page.locator('#reviewerName').inputValue(),'');
      assert.equal(await page.locator('#exposure').inputValue(),'unreviewed');assert(await page.locator('#submit').isDisabled());
      assert((await page.locator('#evaluation').textContent()).includes('미산출'));
      const pixel=await page.evaluate(()=>{
        const c=document.getElementById('canvas'),p=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
        let min=255,max=0;for(let i=0;i<p.length;i+=4){min=Math.min(min,p[i]);max=Math.max(max,p[i]);}
        return {spread:max-min,overflow:document.documentElement.scrollWidth>innerWidth};
      });assert(pixel.spread>100);assert(!pixel.overflow);
      await page.screenshot({path:path.join(out,s==='1'?'desktop_live.png':'mobile_live.png'),fullPage:true});
      await page.locator('#context').click();await page.waitForFunction(()=>document.getElementById('video').readyState>=2);
      await page.locator('#closeVideo').click();await context.close();
    }
    const u=new URL(state.urls['1']);const h={'X-Review-Slot':'1','X-Review-Access':u.hash.split('=')[1]};
    const response=await fetch(u.origin+'/api/evaluation',{headers:h});const ev=await response.json();
    assert.equal(ev.metrics,null);assert.equal(ev.metrics_ready,false);assert.equal(ev.clinical_warning,null);
    assert.deepEqual(before,heads());assert.deepEqual(posts,[]);assert.deepEqual(errors,[]);
    const receipt={read_only:true,actual_heads_unchanged:before,actual_reviewed_points:0,post_requests:0,page_errors:errors,
      desktop:[1440,1000],mobile:[390,844],canvas_nonblank:true,no_horizontal_overflow:true,video_decoded:true,
      evaluation_status:ev,port:state.port};fs.writeFileSync(path.join(out,'deployment_qa.json'),JSON.stringify(receipt,null,2));console.log(JSON.stringify(receipt));
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
