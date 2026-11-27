// v114 start-fix tool: per athlete a box + up to 5 clicks (first click forced positive), mask recomputed after every click.
let S = null, G = null, fi = 0, mode = 'boxA', who = 'A', img = new Image(), sc = 1, t0 = 0, busy = false, st = null;
const MAXC = 5;
const cv = document.getElementById('cv'), cx = cv.getContext('2d');
const $ = id => document.getElementById(id);
const blank = () => ({box: null, clicks: [], undone: [], failed: false, mask: null, history: []});
const fresh = f => ({frame: f, changed: false, A: blank(), B: blank()});

async function api(path, body) {
  const r = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Token': S.token}, body: JSON.stringify(body)});
  return r.json();
}
async function load() {
  S = await (await fetch('/api/state')).json();
  const box = $('groups'); box.innerHTML = '';
  Object.keys(S.groups).forEach(g => {
    const b = document.createElement('button'); b.textContent = g + (S.saved.includes(g) ? ' ✔' : '');
    if (S.saved.includes(g)) b.className = 'done'; if (g === G) b.classList.add('cur');
    b.onclick = () => openGroup(g); box.appendChild(b);
  });
  if (!G) openGroup(Object.keys(S.groups)[0]);
}
function openGroup(g) {
  G = g; const info = S.groups[g]; fi = info.frames.indexOf(info.suggest); st = fresh(info.suggest); t0 = Date.now(); mode = 'boxA'; who = 'A';
  $('ref').src = `/img?g=${g}&f=${info.pick_frame}`; $('gname').textContent = g; showFrame(); load();
}
function showFrame() {
  const f = S.groups[G].frames[fi]; $('fname').textContent = f + (f === S.groups[G].suggest ? ' (제안)' : '');
  img = new Image(); img.onload = () => { sc = Math.min(1100 / img.width, 1); cv.width = img.width * sc; cv.height = img.height * sc; draw(); }; img.src = `/img?g=${G}&f=${f}`;
}
function changeFrame(d) {
  const fr = S.groups[G].frames; fi = Math.max(0, Math.min(fr.length - 1, fi + d)); st = fresh(fr[fi]); st.changed = fr[fi] !== S.groups[G].suggest; mode = 'boxA'; showFrame();
}
$('prevf').onclick = () => changeFrame(-5); $('nextf').onclick = () => changeFrame(5);
$('sugg').onclick = () => { fi = S.groups[G].frames.indexOf(S.groups[G].suggest); st = fresh(S.groups[G].suggest); showFrame(); };
document.querySelectorAll('[data-m]').forEach(b => b.onclick = () => { mode = b.dataset.m; if (mode === 'boxA') who = 'A'; if (mode === 'boxB') who = 'B'; ui(); });
document.querySelectorAll('[data-w]').forEach(b => b.onclick = () => { who = b.dataset.w; if (mode.startsWith('box')) mode = 'pos'; ui(); });
function ui() {
  document.querySelectorAll('[data-m]').forEach(b => b.classList.toggle('on', b.dataset.m === mode));
  document.querySelectorAll('[data-w]').forEach(b => b.classList.toggle('on', b.dataset.w === who));
  if (!st) return;
  $('count').textContent = `A 클릭 ${st.A.clicks.length}/${MAXC}${st.A.failed ? ' (실패)' : ''} · B 클릭 ${st.B.clicks.length}/${MAXC}${st.B.failed ? ' (실패)' : ''}`;
  $('timer').textContent = `작업 시간 ${Math.round((Date.now() - t0) / 1000)}초`;
}
setInterval(ui, 1000);
function draw() {
  cx.drawImage(img, 0, 0, cv.width, cv.height);
  ['A', 'B'].forEach(w => {
    const a = st[w]; const col = w === 'A' ? '#ff7828' : '#288cff';
    if (a.mask) cx.drawImage(a.mask, 0, 0, cv.width, cv.height);
    if (a.box) { cx.strokeStyle = col; cx.lineWidth = 2; cx.strokeRect(a.box[0] * sc, a.box[1] * sc, (a.box[2] - a.box[0]) * sc, (a.box[3] - a.box[1]) * sc); cx.fillStyle = col; cx.font = 'bold 16px sans-serif'; cx.fillText(w, a.box[0] * sc + 4, a.box[1] * sc + 16); }
    a.clicks.forEach((c, i) => dot(c.xy, c.kind === 'pos' ? '#1a1' : '#d11', (c.kind === 'pos' ? '+' : '−') + (i + 1), col));
  });
  ui();
}
function dot(p, c, t, ring) { cx.fillStyle = c; cx.strokeStyle = ring; cx.lineWidth = 2; cx.beginPath(); cx.arc(p[0] * sc, p[1] * sc, 8, 0, 7); cx.fill(); cx.stroke(); cx.fillStyle = '#fff'; cx.font = '11px sans-serif'; cx.fillText(t, p[0] * sc - 6, p[1] * sc + 4); }
let drag = null;
// canvas may be shrunk by CSS (max-width:100%): convert CSS pixels -> canvas pixels -> image pixels
const pt = e => { const r = cv.getBoundingClientRect(); return [e.offsetX * cv.width / r.width / sc, e.offsetY * cv.height / r.height / sc]; };
cv.onmousedown = e => { const p = pt(e); if (mode.startsWith('box')) drag = p; else addClick(p); };
cv.onmousemove = e => { if (!drag) return; draw(); cx.strokeStyle = '#000'; cx.lineWidth = 1; const q = pt(e); cx.strokeRect(drag[0] * sc, drag[1] * sc, (q[0] - drag[0]) * sc, (q[1] - drag[1]) * sc); };
cv.onmouseup = async e => {
  if (!drag) return; const p = pt(e); const b = [Math.min(drag[0], p[0]), Math.min(drag[1], p[1]), Math.max(drag[0], p[0]), Math.max(drag[1], p[1])]; drag = null;
  if (b[2] - b[0] < 10 || b[3] - b[1] < 10) return draw();
  const w = mode === 'boxA' ? 'A' : 'B'; st[w] = blank(); st[w].box = b; who = w; mode = 'pos'; await compute(w);
  $('msg').textContent = `${w} 박스 완료. 이제 ${w} 몸 안쪽을 한 번 클릭하세요(첫 클릭은 자동으로 '포함').`;
};
async function addClick(p) {
  if (busy) { $('msg').textContent = '마스크 계산 중입니다. 바뀐 걸 본 뒤 다음 클릭을 하세요.'; return; }
  const a = st[who]; if (!a.box) { $('msg').textContent = `먼저 ${who} 박스를 그리세요.`; return; }
  if (a.failed) { $('msg').textContent = `${who}는 실패로 표시됨. 다시 하려면 박스를 새로 그리세요.`; return; }
  if (a.clicks.length >= MAXC) { $('msg').textContent = `${who}는 이미 ${MAXC}번 클릭했습니다. 안 되면 '이 선수 실패'.`; return; }
  const kind = a.clicks.length === 0 ? 'pos' : (mode === 'neg' ? 'neg' : 'pos');
  a.clicks.push({xy: p, kind, t: Math.round((Date.now() - t0) / 1000)}); await compute(who);
}
$('undo').onclick = async () => { if (busy) return; const a = st[who]; if (!a.clicks.length) return; a.undone.push(a.clicks.pop()); await compute(who); };
$('fail').onclick = () => { const a = st[who]; if (!a.box) return; a.failed = !a.failed; ui(); $('msg').textContent = a.failed ? `${who}를 실패로 표시했습니다.` : `${who} 실패 표시를 지웠습니다.`; };
async function compute(w) {
  if (busy) return; busy = true; $('msg').textContent = '마스크 계산 중...';
  const a = st[w]; const pos = a.clicks.filter(c => c.kind === 'pos').map(c => c.xy), neg = a.clicks.filter(c => c.kind === 'neg').map(c => c.xy);
  const t1 = Date.now(); const r = await api('/api/mask', {g: G, f: st.frame, box: a.box, pos, neg, who: w});
  const m = new Image(); m.onload = () => { a.mask = m; draw(); }; m.src = 'data:image/png;base64,' + r.png;
  a.history.push({n_clicks: a.clicks.length, area: r.area}); $('msg').textContent = `${w} 마스크 갱신 (${((Date.now() - t1) / 1000).toFixed(1)}초)`; busy = false;
}
$('save').onclick = async () => {
  if (!st.A.box || !st.B.box) { $('msg').textContent = 'A와 B 박스가 모두 있어야 저장할 수 있습니다.'; return; }
  const strip = a => ({box: a.box, clicks: a.clicks, undone: a.undone, failed: a.failed, n_clicks: a.clicks.length, history: a.history});
  const r = await api('/api/save', {g: G, frame: st.frame, changed_frame: st.changed, A: strip(st.A), B: strip(st.B), seconds: Math.round((Date.now() - t0) / 1000)});
  if (r.error === 'locked') { $('msg').textContent = '이 기록은 이미 처리가 끝나 잠겨 있습니다. 저장하지 않았습니다.'; return; }
  $('msg').textContent = r.pipeline_started ? '모든 그룹 저장 완료! 자동 처리(추적·포즈·판정 문항)를 시작했습니다. 이 창은 닫아도 됩니다.' : `${G} 저장됨. 다음 그룹을 고르세요.`; await load();
};
load();
