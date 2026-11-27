import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createRequire } from 'node:module';
import { spawnSync } from 'node:child_process';
const root=path.dirname(fileURLToPath(import.meta.url));
const deps='C:/Users/parkh/.cache/codex-runtimes/codex-primary-runtime/dependencies';
const require=createRequire(path.join(deps,'node/node_modules/package.json'));
const {marked}=await import(pathToFileURL(path.join(deps,'node/node_modules/marked/lib/marked.esm.js')).href);
const {chromium}=require('playwright');
const out=path.join(root,'output/paper_submission_v2');
const mdPath=path.join(out,'paper_submission_v2.md');
const md=fs.readFileSync(mdPath,'utf8');
const hs=[...md.matchAll(/^(##|###) (.+)$/gm)].map(m=>({level:m[1].length,title:m[2].trim()}));
const py=path.join(deps,'python/python.exe');
const helper=path.join(root,'pdf_toc_submission_v2.py');
const tmp=path.join(out,'render_tmp.pdf');
const CSS=`
@page{size:A4;margin:18mm 16mm 18mm 16mm}
body{font-family:'Malgun Gothic',sans-serif;font-size:10pt;line-height:1.6;color:#111}
h2{font-size:13pt;margin:18px 0 6px;border-bottom:1px solid #999;padding-bottom:2px;break-after:avoid}
h3{font-size:11pt;margin:12px 0 4px;break-after:avoid}
table{border-collapse:collapse;margin:6px 0 10px;font-size:8.3pt;break-inside:avoid;max-width:100%}
th,td{border:1px solid #aaa;padding:2px 5px;vertical-align:top}th{background:#eef2f7}
td{word-break:normal;overflow-wrap:break-word}
img{max-width:100%;display:block;margin:6px auto 2px;break-inside:avoid}
code{font-size:8.5pt;background:#f4f4f4;padding:0 2px;word-break:break-all}
.brk{break-before:page}.tb{break-inside:avoid}
.figure{break-inside:avoid}
.big table{break-inside:auto;font-size:7.4pt;width:100%}.big td,.big th{word-break:keep-all;padding:1px 3px}
.big thead{display:table-header-group}.big tr{break-inside:avoid}
.cover{height:245mm;display:flex;flex-direction:column;align-items:center;text-align:center;break-after:page}
.c-kind{font-size:15pt;margin-top:35mm;letter-spacing:6px}.c-title{font-size:19pt;font-weight:bold;line-height:1.5;margin-top:22mm;padding:0 6mm;word-break:keep-all}
.c-who{font-size:13pt;margin-top:auto;line-height:1.8}.c-adv{font-size:12pt;margin-top:5mm}.c-date{font-size:12pt;margin:12mm 0 18mm}
.toc div{display:flex;font-size:9.6pt;line-height:1.5}.toc .l2{font-weight:bold;margin-top:2px}.toc .l3{padding-left:14px;font-size:9pt}
.toc .dots{flex:1;border-bottom:1px dotted #888;margin:0 4px 5px}
`;
const esc=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
function htmlFor(pages){
 let toc='<h2 class="brk">목차</h2><div class="toc">';
 for(const h of hs){if(['초록','Abstract'].includes(h.title))continue;toc+=`<div class="l${h.level}"><span>${esc(h.title)}</span><span class="dots"></span><span>${pages[h.title]??''}</span></div>`;}
 toc+='</div>';
 let source=md.replace('<!--TOC-->',toc).replace(/!\[([^\]]*)\]\(([^)]+)\)/g,(_,alt,rel)=>`![${alt}](data:image/png;base64,${fs.readFileSync(path.join(out,rel)).toString('base64')})`);
 let body=marked.parse(source,{gfm:true,breaks:false});
 for(const t of ['초록','Abstract','1. 서론','참고문헌','부록 A.']){
  const escaped=t.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
  body=body.replace(new RegExp(`<h2>(${escaped}[^<]*)</h2>`,'g'),'<h2 class="brk">$1</h2>');
 }
 body=body.replace(/<p>표 [0-9A-Z]+[a-z]?\.[^<]*<\/p>\s*<table>[\s\S]*?<\/table>/g,s=>`<div class="${(s.match(/<tr>/g)||[]).length>28?'big':'tb'}">${s}</div>`);
 body=body.replace(/<p><img\b[^>]*><\/p>\s*<p>그림 [\s\S]*?<\/p>/g,s=>`<div class="figure">${s}</div>`);
 return `<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>졸업논문 수정본</title><style>${CSS}</style></head><body>${body}</body></html>`;
}
function run(args){const r=spawnSync(py,[helper,...args],{encoding:'utf8',windowsHide:true,maxBuffer:10*1024*1024});if(r.status!==0)throw Error(r.stderr||r.stdout);return JSON.parse(r.stdout.trim());}
const browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless:true});
let result,pages={},previous='';
try{
 const page=await browser.newPage();
 await page.route(/^https?:\/\//,r=>r.abort());
 for(let pass=0;pass<4;pass++){
  const html=htmlFor(pages);fs.writeFileSync(path.join(out,'paper_submission_v2.html'),html,'utf8');
  await page.setContent(html,{waitUntil:'load'});await page.evaluate(()=>document.fonts.ready);
  await page.pdf({path:tmp,format:'A4',printBackground:true,preferCSSPageSize:true,displayHeaderFooter:false});
  result=run(['pages',tmp,mdPath]);
  if(result.missing.length)throw Error(`Missing PDF headings: ${result.missing.join(', ')}`);
  const state=JSON.stringify(result.pages);if(state===previous)break;
  previous=state;pages=result.pages;
  if(pass===3)throw Error('TOC pagination did not converge');
 }
}finally{await browser.close();}
const stamped=run(['stamp',tmp,path.join(out,'paper_submission_v2.pdf')]);
fs.writeFileSync(path.join(out,'pdf_page_inventory.json'),JSON.stringify(result,null,2),'utf8');
fs.unlinkSync(tmp);console.log(JSON.stringify(stamped));
