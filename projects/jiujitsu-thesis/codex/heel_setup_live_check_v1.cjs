// Read-only production check: never add a synthetic interval to a real review.
const fs=require('fs'),path=require('path'),crypto=require('crypto'),assert=require('assert');
const {chromium}=require('C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
const root='D:/Assign/JIUJITSU',store=process.argv[3]||root+'/data/annotations/heel_setup_intervals_v1';
const hash=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
async function main(){const audit=JSON.parse(fs.readFileSync(process.argv[4]||root+'/data/derived/two_athlete/heel_setup_video_audit_v1/install_receipt.json','utf8'));
 const protectedBefore={};for(const [p,h] of Object.entries(audit.protected_unchanged||audit.prior_heads_and_weights_unchanged)){assert.equal(hash(root+'/'+p),h);protectedBefore[p]=h;}
 const state=JSON.parse(fs.readFileSync(store+'/server_state.json','utf8')),out=process.argv[2];fs.mkdirSync(out,{recursive:true});
 const before={};for(const s of ['1','2'])before[s]=hash(store+'/reviewer_'+s+'/head.json');const browser=await chromium.launch({headless:true,channel:'msedge'});const checks=[];
 try{for(const s of ['1','2']){const context=await browser.newContext({viewport:{width:1440,height:1000}});const page=await context.newPage();const errors=[];page.on('pageerror',e=>errors.push(e.message));await page.goto(state.urls[s]);await page.waitForFunction(()=>document.getElementById('status').textContent==='저장됨');await page.waitForFunction(()=>document.getElementById('video').readyState>=2);assert.equal(await page.locator('.interval').count(),0);assert.equal(await page.locator('#name').inputValue(),'');assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));assert.deepEqual(errors,[]);
 if(s==='1'){await page.screenshot({path:path.join(out,'production_desktop.png'),fullPage:true});await page.setViewportSize({width:390,height:844});await page.screenshot({path:path.join(out,'production_mobile.png'),fullPage:true});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));}
 checks.push({slot:s,interval_count:0,raw_video_decoded:true,no_page_errors:true});await context.close();}}
 finally{await browser.close();}
 for(const s of ['1','2'])assert.equal(hash(store+'/reviewer_'+s+'/head.json'),before[s]);for(const [p,h] of Object.entries(protectedBefore))assert.equal(hash(root+'/'+p),h);
 fs.writeFileSync(path.join(out,'live_receipt.json'),JSON.stringify({readonly:true,checks,production_heads_unchanged:before,prior_protected_unchanged:protectedBefore,port:state.port,clinical_warning:null},null,2));console.log('production raw UI verified; no labels written');}
main().catch(e=>{console.error(e);process.exitCode=1;});
