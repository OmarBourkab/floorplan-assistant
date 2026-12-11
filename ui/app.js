import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const COLORS = { living:'#e69f00', bedroom:'#56b4e9', kitchen:'#009e73', bathroom:'#cc79a7', balcony:'#f0e442', storage:'#9467bd', circulation:'#b4b4b4', stair:'#64e664' };
const ROOM_TYPES = ['living', 'bedroom', 'kitchen', 'bathroom', 'storage', 'circulation', 'balcony', 'stair'];
const FLOOR_NAMES = ['Ground floor', 'First floor', 'Second floor'];
const $ = (id) => document.getElementById(id);
const api = async (path, opts) => { const r = await fetch(path, opts); if (!r.ok) throw new Error(await r.text()); return r.json(); };
const clone = (o) => JSON.parse(JSON.stringify(o));
const EPS = 0.02, SNAP = 0.05, MIN_ROOM = 0.8;

// ------------------------------------------------------------------ plan SVG
function bounds(plan) {
  const pts = [...plan.footprint, ...plan.rooms.flatMap(r => r.polygon)];
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  return [Math.min(...xs) - 0.8, Math.min(...ys) - 0.8, Math.max(...xs) + 0.8, Math.max(...ys) + 0.8];
}
const isH = (w) => Math.abs(w.a[1] - w.b[1]) < 1e-6;
function wallRect(w) {
  const [ax, ay] = w.a, [bx, by] = w.b, t = w.thickness / 2;
  if (isH(w)) return [Math.min(ax, bx) - t, ay - t, Math.abs(bx - ax) + 2 * t, 2 * t];
  return [ax - t, Math.min(ay, by) - t, 2 * t, Math.abs(by - ay) + 2 * t];
}
function stairSymbol(r) {
  const xs = r.polygon.map(p => p[0]), ys = r.polygon.map(p => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const along = (x1 - x0) >= (y1 - y0), n = 8; let s = '';
  for (let i = 1; i < n; i++) {
    const f = i / n;
    s += along ? `<line x1="${x0 + f * (x1 - x0)}" y1="${y0 + 0.1}" x2="${x0 + f * (x1 - x0)}" y2="${y1 - 0.1}" stroke="#2f6b2f" stroke-width="0.03"/>`
               : `<line x1="${x0 + 0.1}" y1="${y0 + f * (y1 - y0)}" x2="${x1 - 0.1}" y2="${y0 + f * (y1 - y0)}" stroke="#2f6b2f" stroke-width="0.03"/>`;
  }
  return s;
}
function svgPlan(plan, report, { labels = true, violations = true, edit = false, below = null, id = '' } = {}) {
  const [x0, y0, x1, y1] = bounds(plan);
  let s = `<svg ${id ? `id="${id}"` : ''} xmlns="http://www.w3.org/2000/svg" viewBox="${x0} ${y0} ${x1 - x0} ${y1 - y0}">`;
  if (below) for (const w of below.walls.filter(w => w.bearing && !w.exterior)) {  // bearing walls of the floor below
    s += `<line x1="${w.a[0]}" y1="${w.a[1]}" x2="${w.b[0]}" y2="${w.b[1]}" stroke="#c0392b" stroke-width="0.06" stroke-dasharray="0.25 0.15" opacity="0.55"/>`;
  }
  plan.rooms.forEach((r, i) => {
    s += `<polygon data-room="${i}" class="${edit ? 'room-edit' : ''}" points="${r.polygon.map(p => p.join(',')).join(' ')}" fill="${COLORS[r.type] || '#ccc'}" fill-opacity="${below ? 0.72 : 0.8}" stroke="none"/>`;
    if (r.type === 'stair') s += stairSymbol(r);
  });
  plan.walls.forEach((w, i) => {
    const [x, y, ww, hh] = wallRect(w);
    s += `<rect x="${x}" y="${y}" width="${ww}" height="${hh}" fill="${w.exterior ? '#111' : (w.bearing ? '#333' : '#7a7a7a')}"/>`;
  });
  for (const o of plan.openings) {
    const h = o.width / 2, [cx, cy] = o.center, hz = o.axis === 'h';
    const [ax, ay, bx, by] = hz ? [cx - h, cy, cx + h, cy] : [cx, cy - h, cx, cy + h];
    if (o.type === 'open') { s += `<line x1="${ax}" y1="${ay}" x2="${bx}" y2="${by}" stroke="#555" stroke-width="0.04" stroke-dasharray="0.15 0.1"/>`; continue; }
    const col = o.type === 'window' ? '#2563eb' : (o.type === 'front_door' ? '#7f1d1d' : '#ffffff');
    const t = 0.34;
    s += hz ? `<rect x="${ax}" y="${cy - t / 2}" width="${2 * h}" height="${t}" fill="${col}"/>` : `<rect x="${cx - t / 2}" y="${ay}" width="${t}" height="${2 * h}" fill="${col}"/>`;
    if (o.type !== 'window') s += `<line x1="${ax}" y1="${ay}" x2="${bx}" y2="${by}" stroke="${o.type === 'front_door' ? '#7f1d1d' : '#c0392b'}" stroke-width="0.06"/>`;
  }
  if (labels) for (const r of plan.rooms) {
    const c = centroid(r.polygon);
    const xs = r.polygon.map(p => p[0]), ys = r.polygon.map(p => p[1]);
    if (r.type === 'circulation' && Math.min(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) < 2.0) continue;  // corridors: no label
    s += `<text x="${c[0]}" y="${c[1]}" font-size="0.42" text-anchor="middle" fill="#1d2327" font-weight="600" pointer-events="none">${r.id.replace('_', ' ')}</text>`;
    s += `<text x="${c[0]}" y="${c[1] + 0.5}" font-size="0.36" text-anchor="middle" fill="#1d2327" pointer-events="none">${r.area.toFixed(1)} m²</text>`;
  }
  if (violations && report) report.violations.forEach((v, i) => {
    if (!v.location) return;
    s += `<g pointer-events="none"><circle cx="${v.location[0]}" cy="${v.location[1]}" r="0.42" fill="#c0392b" fill-opacity="0.9"/><text x="${v.location[0]}" y="${v.location[1] + 0.15}" font-size="0.42" text-anchor="middle" fill="#fff" font-weight="700">${v.n || i + 1}</text></g>`;
  });
  if (edit) plan.walls.forEach((w, i) => {  // wide invisible drag handles, on top of everything
    if (w.exterior) return;
    const [x, y, ww, hh] = wallRect(w), g = 0.18;
    s += `<rect data-wall="${i}" class="wall-handle ${isH(w) ? 'h' : 'v'}" x="${x - g}" y="${y - g}" width="${ww + 2 * g}" height="${hh + 2 * g}" fill="transparent"/>`;
  });
  s += `<text x="${x1 - 0.3}" y="${y0 + 0.6}" font-size="0.45" text-anchor="end" fill="#5f6b73">N ↑</text>`;
  return s + '</svg>';
}
function centroid(poly) { let a = 0, cx = 0, cy = 0; for (let i = 0; i < poly.length; i++) { const [x0, y0] = poly[i], [x1, y1] = poly[(i + 1) % poly.length]; const f = x0 * y1 - x1 * y0; a += f; cx += (x0 + x1) * f; cy += (y0 + y1) * f; } a *= 0.5; return a ? [cx / (6 * a), cy / (6 * a)] : poly[0]; }

$('legend').innerHTML = Object.entries(COLORS).map(([k, c]) => `<span><i style="background:${c}"></i>${k}</span>`).join('') +
  '<span><i style="background:#111"></i>exterior wall</span><span><i style="background:#333"></i>bearing</span><span><i style="background:#7a7a7a"></i>partition</span><span><i style="background:#c0392b;border-radius:50%"></i>violation</span>' +
  '<span><i class="dash"></i>bearing wall below (upper floors)</span>';

// ----------------------------------------------------------------- 3D view
const host = $('three');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
host.appendChild(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color('#eef1f3');
const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 500);
camera.position.set(14, 16, 18);
const controls = new OrbitControls(camera, renderer.domElement); controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x8899aa, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(10, 20, 8); scene.add(sun);
scene.add(new THREE.GridHelper(40, 40, 0xb8c0c6, 0xd5dade));
let model = null;
function resize() { const w = host.clientWidth, h = host.clientHeight; renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix(); }
window.addEventListener('resize', resize); resize();
(function loop() { requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();
function clear3D() { if (model) { scene.remove(model); model = null; } }
function load3D(pid) {
  clear3D();
  new GLTFLoader().load(`/plans/${pid}/export?format=glb&t=${Date.now()}`, (g) => {
    model = g.scene; scene.add(model);
    model.traverse((o) => { if (o.isMesh) { const ms = Array.isArray(o.material) ? o.material : [o.material]; ms.forEach((m) => { m.metalness = 0; m.roughness = 0.85; m.side = THREE.DoubleSide; }); } });
    const box = new THREE.Box3().setFromObject(model), c = box.getCenter(new THREE.Vector3()), sz = box.getSize(new THREE.Vector3()).length();
    controls.target.copy(c); camera.position.set(c.x + sz * 0.55, c.y + sz * 0.75, c.z + sz * 0.75); controls.update();
    applyCut();
  });
}
function applyCut() {  // show the floors up to the selected one (cutaway), or the whole building
  if (!model) return;
  const cut = $('cut').checked;
  model.traverse((o) => { const m = /^floor_(\d+)/.exec(o.name || ''); if (m) o.visible = !cut || parseInt(m[1]) <= cur.level; });
}
$('cut').onchange = applyCut;

// ------------------------------------------------------------------- state
const cur = { pid: null, jid: null, floors: [], reports: [], metrics: null, report: null, validated: false, level: 0,
              edit: false, dirty: false, saved: null };

function floorReport(k) { return cur.reports[k] || { violations: [] }; }
function renderTabs() {
  const n = cur.floors.length;
  $('tabs').innerHTML = n > 1 ? cur.floors.map((f, k) => {
    const ok = floorReport(k).valid;
    return `<button class="tab ${k === cur.level ? 'sel' : ''}" data-k="${k}">${FLOOR_NAMES[k] || 'Floor ' + k}<i class="${ok ? 'ok' : 'no'}"></i></button>`;
  }).join('') : '';
  $('cutwrap').style.display = n > 1 ? '' : 'none';
  document.querySelectorAll('#tabs .tab').forEach(b => b.onclick = () => { cur.level = parseInt(b.dataset.k); renderAll(); applyCut(); });
}
function renderPlanView() {
  const p = cur.floors[cur.level];
  const below = cur.level > 0 ? cur.floors[cur.level - 1] : null;
  // number the markers as in the report list (which covers every floor)
  const all = (cur.report ? cur.report.violations : []).map((v, i) => ({ ...v, n: i + 1 }));
  const multi = cur.floors.length > 1;
  const rep = { violations: multi ? all.filter(v => (v.floor ?? 0) === cur.level) : all };
  $('planhost').innerHTML = p ? svgPlan(p, rep, { edit: cur.edit, below, id: 'plan' }) : '<svg id="plan"></svg>';
}
function renderReport() {
  const r = cur.report;
  if (!r) { $('report').textContent = '—'; return; }
  const name = (v) => (v.floor !== null && v.floor !== undefined && cur.floors.length > 1) ? `<span class="fl">${FLOOR_NAMES[v.floor]}</span> ` : '';
  const checks = cur.floors.length > 1 ? 'span, room size, load path, egress and vertical (stair, footprint and bearing walls line up between floors)' : 'span, room size, load path and egress';
  let html = r.valid ? `<div class="okmsg">All rule checks passed: ${checks}.</div>` :
    r.violations.map((v, i) => `<div class="viol">${name(v)}<b>${i + 1}. ${v.rule}</b> — ${v.message}</div>`).join('');
  if (r.metrics && r.metrics.note) html += `<div class="note">${r.metrics.note}</div>`;
  $('report').innerHTML = html;
  // number the overlay per floor in the same order as the list
  const m = cur.metrics;
  if (!m) { $('metrics').textContent = '—'; return; }
  const pct = (x) => x === undefined ? '—' : (x * 100).toFixed(0) + '%';
  let t = `<table class="m"><tr><td>Room-count match</td><td>${pct(m.m_room)}</td></tr><tr><td>Adjacency match</td><td>${pct(m.m_adj)}</td></tr><tr><td>Total area</td><td>${m.area_m2} m² (deviation ${(m.area_dev * 100).toFixed(1)}%)</td></tr><tr><td>Score S(P,s)</td><td>${m.score}</td></tr>`;
  if (m.cycle !== undefined) t += `<tr><td>Found in cycle</td><td>${m.cycle}</td></tr>`;
  if (m.floors) t += m.floors.map((f, k) => `<tr><td>${FLOOR_NAMES[k]}</td><td>score ${f.score} · ${f.area_m2} m²</td></tr>`).join('');
  $('metrics').innerHTML = t + '</table>';
}
function renderBadge() {
  const tag = cur.dirty ? ' <span class="badge ed">edited, not saved</span>' : (cur.saved ? ' <span class="badge ed">edited</span>' : '');
  $('badge').innerHTML = (cur.validated ? '<span class="badge ok">validated</span>' : '<span class="badge no">NOT validated</span>') + tag;
  const can = cur.validated && !cur.dirty;
  $('exports').innerHTML = can ? ['dxf', 'obj', 'ifc'].map(f => `<a href="/plans/${cur.pid}/export?format=${f}">${f.toUpperCase()}</a>`).join('')
    : `<span class="small">${cur.dirty ? 'save the edit to export it' : 'exports are only produced for validated plans'}</span>`;
  $('editbar').style.display = cur.edit ? '' : 'none';
  $('editbtn').textContent = cur.edit ? 'Stop editing' : 'Edit plan';
  $('savebtn').disabled = !cur.dirty; $('discardbtn').disabled = !cur.dirty;
}
function renderAll() { renderTabs(); renderPlanView(); renderReport(); renderBadge(); }

// ------------------------------------------------------------------- flow
async function showPlan(p) {
  const d = await api(`/plans/${p.id}`);
  Object.assign(cur, { pid: p.id, floors: d.floors.map(f => f.plan), reports: d.floors.map(f => f.report), report: d.report,
                       metrics: d.metrics, validated: d.validated, dirty: false, saved: d.edited,
                       level: Math.min(cur.level, Math.max(0, d.floors.length - 1)) });
  document.querySelectorAll('.cand').forEach(el => el.classList.toggle('sel', el.dataset.id === p.id));
  $('ptitle').textContent = `Plan ${p.rank + 1}` + (d.storeys > 1 ? ` · ${d.storeys} storeys` : '');
  renderAll();
  if (d.validated) load3D(p.id); else clear3D();
}
async function listCandidates(j, select) {
  const cands = $('cands'); cands.innerHTML = '';
  for (const p of j.plans) {
    const d = await api(`/plans/${p.id}`);
    const el = document.createElement('div'); el.className = 'cand'; el.dataset.id = p.id;
    const first = d.floors[0] && d.floors[0].plan;
    const tag = (d.storeys > 1 ? `${d.storeys} fl · ` : '') + (d.edited ? 'edited · ' : '');
    el.innerHTML = (first ? svgPlan(first, null, { labels: false, violations: false }) : '<svg></svg>') +
      `<div>#${p.rank + 1} · ${tag}${p.validated ? '✓' : '✗'} ${p.metrics.score}</div>`;
    el.onclick = () => showPlan(p); cands.appendChild(el);
  }
  const pick = j.plans.find(p => p.id === select) || j.plans[0];
  if (pick) await showPlan(pick);
}
async function poll(jid) {
  cur.jid = jid;
  const j = await api(`/jobs/${jid}`);
  $('log').textContent = j.log.join('\n') || '—';
  if (j.brief && document.activeElement !== $('brief')) $('brief').value = j.brief;
  if (j.spec) {
    const multi = (j.spec.storeys || 1) > 1;
    $('spec').textContent = JSON.stringify({ storeys: j.spec.storeys || 1,
      rooms: j.spec.rooms.map(r => (multi ? `[${FLOOR_NAMES[r.floor || 0]}] ` : '') + `${r.id} ${r.target_area} m²`),
      adjacency: j.spec.adjacency, total_area: j.spec.total_area, entrance: j.spec.entrance }, null, 1);
  }
  $('status').textContent = { queued: 'Queued…', parsing: 'Parsing the brief…', generating: 'Generating and validating…', done: 'Done', not_validated: 'No plan passed all rules within 3 cycles', failed: 'Failed: ' + (j.error || '') }[j.status] || j.status;
  if (['done', 'not_validated', 'failed'].includes(j.status)) {
    $('go').disabled = false;
    cur.level = 0;
    await listCandidates(j);
    return;
  }
  setTimeout(() => poll(jid), 600);
}
$('go').onclick = async () => {
  $('go').disabled = true; $('status').textContent = 'Submitting…'; cur.edit = false;
  const w = parseFloat($('bw').value), d = parseFloat($('bd').value);
  const boundary = (w > 0 && d > 0) ? [[-w / 2, -d / 2], [w / 2, -d / 2], [w / 2, d / 2], [-w / 2, d / 2]] : null;
  try {
    const { job_id } = await api('/briefs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ brief: $('brief').value, boundary, seed: parseInt($('seed').value || '0') }) });
    poll(job_id);
  } catch (e) { $('status').textContent = 'Error: ' + e.message; $('go').disabled = false; }
};
document.querySelectorAll('.ex').forEach(a => a.onclick = (e) => { e.preventDefault(); $('brief').value = a.dataset.brief; });

// ------------------------------------------------------------------ editing
// Drag an interior wall to move it (the rooms on both sides follow), click a
// room to change its type. Every change is re-checked by the rule engine on
// the server (POST /plans/{id}/edit); "Save as new plan" stores the result as
// a new candidate with 3D model and exports when it passes.
$('editbtn').onclick = () => { cur.edit = !cur.edit; hidePicker(); renderPlanView(); renderBadge(); };
$('discardbtn').onclick = async () => { hidePicker(); await showPlan({ id: cur.pid, rank: parseInt(cur.pid.split('-').pop()) }); };
$('savebtn').onclick = async () => {
  $('savebtn').disabled = true; $('editmsg').textContent = 'Saving…';
  try {
    const r = await api(`/plans/${cur.pid}/edit`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ floors: cur.floors, save: true }) });
    $('editmsg').textContent = r.validated ? 'Saved as a new plan with 3D model and exports.' : 'Saved as a new plan (not validated: no exports).';
    const j = await api(`/jobs/${cur.jid}`);
    cur.edit = false;
    await listCandidates(j, r.id);
  } catch (e) { $('editmsg').textContent = 'Error: ' + e.message; $('savebtn').disabled = false; }
};
let checkSeq = 0;
async function recheck() {
  const seq = ++checkSeq;
  $('editmsg').textContent = 'Checking…';
  try {
    const r = await api(`/plans/${cur.pid}/edit`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ floors: cur.floors, save: false }) });
    if (seq !== checkSeq) return;  // a newer edit is on its way
    cur.floors = r.floors.map(f => f.plan); cur.reports = r.floors.map(f => f.report);
    cur.report = r.report; cur.metrics = r.metrics; cur.validated = r.validated;
    $('editmsg').textContent = r.validated ? 'Edited plan passes all rules.' : `${r.report.violations.length} rule violation(s) after the edit.`;
    renderAll();
  } catch (e) { $('editmsg').textContent = 'Error: ' + e.message; }
}
function svgPoint(evt) {
  const svg = $('plan'); const pt = svg.createSVGPoint(); pt.x = evt.clientX; pt.y = evt.clientY;
  return pt.matrixTransform(svg.getScreenCTM().inverse());
}
// all interior wall segments on the same line, connected to wall wi
function chainOf(plan, wi) {
  const w = plan.walls[wi], hz = isH(w), c = hz ? w.a[1] : w.a[0];
  const along = (q) => hz ? [Math.min(q.a[0], q.b[0]), Math.max(q.a[0], q.b[0])] : [Math.min(q.a[1], q.b[1]), Math.max(q.a[1], q.b[1])];
  const onLine = plan.walls.map((q, i) => (!q.exterior && isH(q) === hz && Math.abs((hz ? q.a[1] : q.a[0]) - c) < EPS) ? i : -1).filter(i => i >= 0);
  let [lo, hi] = along(w); const idx = new Set([wi]); let grow = true;
  while (grow) { grow = false; for (const i of onLine) { if (idx.has(i)) continue; const [a, b] = along(plan.walls[i]); if (a <= hi + 1.35 && b >= lo - 1.35) { idx.add(i); lo = Math.min(lo, a); hi = Math.max(hi, b); grow = true; } } }
  return { hz, c, lo, hi, idx: [...idx] };
}
function limits(plan, ch) {  // keep every room on either side at least MIN_ROOM wide
  let min = -Infinity, max = Infinity; const k = ch.hz ? 1 : 0, j = 1 - k;
  for (const r of plan.rooms) {
    const moved = r.polygon.filter(p => Math.abs(p[k] - ch.c) < EPS && p[j] >= ch.lo - EPS && p[j] <= ch.hi + EPS);
    if (!moved.length) continue;
    const others = r.polygon.filter(p => !(Math.abs(p[k] - ch.c) < EPS)).map(p => p[k]);
    if (!others.length) continue;
    if (others.every(v => v < ch.c)) min = Math.max(min, Math.max(...others) + MIN_ROOM);
    else if (others.every(v => v > ch.c)) max = Math.min(max, Math.min(...others) - MIN_ROOM);
  }
  return [min, max];
}
function moveChain(plan0, ch, c2) {
  const plan = clone(plan0), k = ch.hz ? 1 : 0, j = 1 - k;
  const inRange = (p) => Math.abs(p[k] - ch.c) < EPS && p[j] >= ch.lo - EPS && p[j] <= ch.hi + EPS;
  for (const i of ch.idx) { plan.walls[i].a[k] = c2; plan.walls[i].b[k] = c2; }
  plan.walls.forEach((w, i) => {  // walls that end on the moved line follow it
    if (ch.idx.includes(i) || isH(w) === ch.hz) return;
    for (const e of ['a', 'b']) if (inRange(w[e])) w[e][k] = c2;
  });
  for (const r of plan.rooms) for (const p of r.polygon) if (inRange(p)) p[k] = c2;
  for (const o of plan.openings) {
    if ((o.axis === 'h') === ch.hz && Math.abs(o.center[k] - ch.c) < 0.15 && o.center[j] >= ch.lo - EPS && o.center[j] <= ch.hi + EPS) o.center[k] = c2;
  }
  return plan;
}
let drag = null;
$('planbox').addEventListener('pointerdown', (e) => {
  if (!cur.edit) return;
  const t = e.target;
  if (t.dataset && t.dataset.wall !== undefined) {
    e.preventDefault(); hidePicker();
    const plan = cur.floors[cur.level], ch = chainOf(plan, parseInt(t.dataset.wall));
    const p = svgPoint(e);
    drag = { plan0: clone(plan), ch, start: ch.hz ? p.y : p.x, lim: limits(plan, ch), moved: false };
  } else if (t.dataset && t.dataset.room !== undefined) {
    showPicker(parseInt(t.dataset.room), e);
  }
});
window.addEventListener('pointermove', (e) => {
  if (!drag) return;
  const p = svgPoint(e), v = drag.ch.hz ? p.y : p.x;
  let c2 = Math.round((drag.ch.c + v - drag.start) / SNAP) * SNAP;
  c2 = Math.min(Math.max(c2, drag.lim[0]), drag.lim[1]);
  if (Math.abs(c2 - drag.ch.c) < 1e-6 && !drag.moved) return;
  drag.moved = true;
  cur.floors[cur.level] = moveChain(drag.plan0, drag.ch, c2);
  for (const r of cur.floors[cur.level].rooms) r.area = polyArea(r.polygon);  // live estimate; the server recomputes
  renderPlanView();
});
window.addEventListener('pointerup', () => {
  if (!drag) return;
  const moved = drag.moved; drag = null;
  if (moved) { cur.dirty = true; renderBadge(); recheck(); }
});
function polyArea(poly) { let a = 0; for (let i = 0; i < poly.length; i++) { const [x0, y0] = poly[i], [x1, y1] = poly[(i + 1) % poly.length]; a += x0 * y1 - x1 * y0; } return Math.abs(a) / 2; }
function showPicker(ri, e) {
  const plan = cur.floors[cur.level], r = plan.rooms[ri], box = $('planbox').getBoundingClientRect();
  const sel = $('picker');
  sel.innerHTML = ROOM_TYPES.map(t => `<option value="${t}" ${t === r.type ? 'selected' : ''}>${t}</option>`).join('');
  sel.style.left = (e.clientX - box.left) + 'px'; sel.style.top = (e.clientY - box.top) + 'px'; sel.style.display = '';
  sel.onchange = () => {
    const t = sel.value; if (t === r.type) return hidePicker();
    const used = new Set(plan.rooms.map(q => q.id)); let n = 1; while (used.has(`${t}_${n}`)) n++;
    const old = r.id, nid = `${t}_${n}`;
    r.type = t; r.id = nid;
    for (const o of plan.openings) o.rooms = o.rooms.map(q => q === old ? nid : q);
    if (plan.entrance_room === old) plan.entrance_room = nid;
    hidePicker(); cur.dirty = true; renderPlanView(); renderBadge(); recheck();
  };
  sel.focus();
}
function hidePicker() { $('picker').style.display = 'none'; }

// ?brief=...&auto=1 pre-fills the brief (and runs it): handy for demos and links
const qs = new URLSearchParams(location.search);
if (qs.get('brief')) $('brief').value = qs.get('brief');
if (qs.get('auto') === '1') $('go').click();
if (qs.get('job')) { $('go').disabled = true; poll(qs.get('job')); }  // open a finished or running job
