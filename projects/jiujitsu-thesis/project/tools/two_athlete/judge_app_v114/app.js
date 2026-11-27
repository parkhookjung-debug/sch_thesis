// v101 ownership judging tool front end (no ground truth, no method names)
let S = null, cur = null, pickStep = null, history = [];
const cv = document.getElementById('cv'), cx = cv.getContext('2d');
const COL = { A: '#E45756', B: '#4C78A8' };

async function load() {
  S = await (await fetch('/api/state')).json();
  next();
}
function img(g, f) { return new Promise(r => { const i = new Image(); i.onload = () => r(i); i.src = `/img?g=${g}&f=${f}`; }); }
async function post(path, body) {
  const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Token': S.token }, body: JSON.stringify(body) });
  if (!r.ok) { alert('저장 실패: ' + r.status); return null; }
  const j = await r.json(); if (j.built === false) alert('판정 문항 만들기에 실패했습니다. 창을 닫고 연구자에게 알려 주세요.'); return j;
}

function next() {
  const todoPick = S.groups.filter(g => !S.picks[g]);
  if (todoPick.length) return startPick(todoPick[0], S.groups.length - todoPick.length, S.groups.length);
  const left = S.items.filter(it => !(it.id in S.done));
  progress(S.items.length - left.length, S.items.length);
  if (!S.items.length) { document.getElementById('phase').textContent = '선수 지정 완료'; document.getElementById('msg').textContent = '선수 지정은 끝났지만 판정 문항이 없습니다. 창을 닫고 연구자에게 알려 주세요.'; return; }
  if (!left.length) { document.getElementById('phase').textContent = '판정 완료'; document.getElementById('msg').textContent = '모든 판정이 끝났습니다. 감사합니다. 창을 닫아도 됩니다.'; cx.clearRect(0, 0, cv.width, cv.height); return; }
  showItem(left[0]);
}
function progress(d, n) {
  document.querySelector('#bar div').style.width = (n ? 100 * d / n : 0) + '%';
  document.getElementById('count').textContent = `${d} / ${n}`;
}

// ---------- phase 1: pick A and B ----------
async function startPick(g, d, n) {
  const c = S.pick_candidates[g]; const im = await img(g, c.frame);
  document.getElementById('phase').textContent = `1단계: 선수 지정 (${g}, ${d + 1}/${n})`;
  progress(d, n);
  pickStep = { g, c, im, A: null };
  document.getElementById('refs').innerHTML = '';
  document.getElementById('hint').innerHTML = '그룹의 첫 장입니다.<br><b>화면 위쪽(머리 기준)에 있는 선수를 A</b>로 먼저 클릭하고, 이어서 상대 선수(B)를 클릭하세요.<br>' +
    '숫자 상자 = 모델이 찾은 사람 후보. 선수에 맞는 상자가 없으면 <b>N</b> 키(그 선수 없음).<br>잘못 누르면 <b>Backspace</b>.';
  drawPick();
}
function drawPick() {
  const { im, c, A } = pickStep; cv.width = im.width; cv.height = im.height; cx.drawImage(im, 0, 0);
  c.boxes.forEach((b, i) => {
    const col = A === i ? COL.A : '#FFD400';
    cx.strokeStyle = col; cx.lineWidth = Math.max(2, im.width / 400); cx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
    cx.fillStyle = col; cx.font = `${Math.round(im.width / 40)}px sans-serif`; cx.fillText(A === i ? `A` : String(i + 1), b[0] + 4, b[1] + im.width / 40);
  });
  document.getElementById('msg').textContent = A === null ? 'A(위쪽 선수)를 클릭하세요' : 'B(상대 선수)를 클릭하세요';
}
cv.addEventListener('click', ev => {
  if (!pickStep) return;
  const r = cv.getBoundingClientRect(), x = (ev.clientX - r.left) * cv.width / r.width, y = (ev.clientY - r.top) * cv.height / r.height;
  const hits = pickStep.c.boxes.map((b, i) => [i, b]).filter(([i, b]) => x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]);
  if (!hits.length) return;
  hits.sort((p, q) => (p[1][2] - p[1][0]) * (p[1][3] - p[1][1]) - (q[1][2] - q[1][0]) * (q[1][3] - q[1][1]));   // smallest box under the click
  choosePick(hits[0][0]);
});
async function choosePick(i) {
  if (pickStep.A === null) { pickStep.A = (i === null ? -1 : i); return drawPick(); }
  if (i !== null && i === pickStep.A) return;
  const g = pickStep.g, A = pickStep.A === -1 ? null : pickStep.A;
  S.picks[g] = { A, B: i }; pickStep = null;
  if (S.groups.every(x => S.picks[x])) { document.getElementById('phase').textContent = '판정 문항 만드는 중… (1–3분, 창을 닫지 마세요)'; cx.clearRect(0, 0, cv.width, cv.height); document.getElementById('msg').textContent = ''; }
  await post('/api/pick', { group: g, A, B: i });
  if (S.groups.every(x => S.picks[x])) return load();
  next();
}

// ---------- phase 2: judge ----------
async function showItem(it) {
  cur = it; document.getElementById('phase').textContent = '2단계: 이 관절은 누구의 것인가?';
  const im = await img(it.g, it.f), ref = await img(it.g, it.pick_frame);
  const pad = it.crop; cv.width = pad[2] - pad[0]; cv.height = pad[3] - pad[1];
  cx.drawImage(im, pad[0], pad[1], cv.width, cv.height, 0, 0, cv.width, cv.height);
  const px = it.xy[0] - pad[0], py = it.xy[1] - pad[1], R = Math.max(10, cv.width / 30);
  cx.strokeStyle = '#00FF66'; cx.lineWidth = 3; cx.beginPath(); cx.arc(px, py, R, 0, 7); cx.stroke();
  cx.beginPath(); cx.moveTo(px - 2 * R, py); cx.lineTo(px - R, py); cx.moveTo(px + R, py); cx.lineTo(px + 2 * R, py); cx.moveTo(px, py - 2 * R); cx.lineTo(px, py - R); cx.moveTo(px, py + R); cx.lineTo(px, py + 2 * R); cx.stroke();
  const refs = document.getElementById('refs'); refs.innerHTML = '';
  for (const who of ['A', 'B']) {
    const b = it.ref_boxes[who]; const d = document.createElement('div'); d.className = 'ref';
    d.innerHTML = `<b style="color:${COL[who]}">선수 ${who} (첫 장)</b>`;
    if (b) { const c2 = document.createElement('canvas'); const w = b[2] - b[0], h = b[3] - b[1], s = 280 / Math.max(w, h); c2.width = w * s; c2.height = h * s;
      c2.getContext('2d').drawImage(ref, b[0], b[1], w, h, 0, 0, c2.width, c2.height); d.appendChild(c2); } else d.innerHTML += '<i>지정 없음</i>';
    refs.appendChild(d);
  }
  document.getElementById('hint').innerHTML = `표시된 점: <b>${it.joint_ko}</b><br>키: <b>1</b>=A의 관절, <b>2</b>=B의 관절, <b>3</b>=둘 다 아님(엉뚱한 곳), <b>4</b>=판단 불가, <b>Backspace</b>=되돌리기<br>점이 해당 관절 위치 근처에 있고 그 선수의 것이면 그 선수를 고르세요. 위치가 크게 틀리면 3.`;
  document.getElementById('msg').innerHTML = '<div class="btns"><button class="a" onclick="judge(\'A\')">1 · A</button><button class="b" onclick="judge(\'B\')">2 · B</button><button class="n" onclick="judge(\'neither\')">3 · 둘 다 아님</button><button class="u" onclick="judge(\'unsure\')">4 · 판단 불가</button></div>';
}
let busy = false;   // one key at a time: a judgment / undo is saved before the next key is accepted
async function judge(label) {
  if (!cur || busy) return; const it = cur; cur = null; busy = true;
  try { await post('/api/judge', { item: it.id, label }); S.done[it.id] = label; history.push(it.id); } finally { busy = false; }
  next();
}
async function undo() {
  if (busy || !history.length) return; busy = true; const id = history.pop();
  try { await post('/api/judge', { item: id, label: 'UNDO' }); delete S.done[id]; } finally { busy = false; }
  next();
}
document.addEventListener('keydown', e => {
  if (pickStep) { if (e.key === 'Backspace') { pickStep.A = null; drawPick(); } if (e.key === 'n' || e.key === 'N') choosePick(null); return; }
  if (e.key === '1') judge('A'); else if (e.key === '2') judge('B'); else if (e.key === '3') judge('neither'); else if (e.key === '4') judge('unsure'); else if (e.key === 'Backspace') undo();
});
load();
