(() => {
const $ = id => document.getElementById(id);
const v = $('v'), c = $('c'), ctx = c.getContext('2d'), msg = $('msg');
const grab = document.createElement('canvas'), gctx = grab.getContext('2d');
let stream = null, ws = null, model = 'fast', paused = false, customInfo = null, tab = 'detect', infoT = 0, conf = 0.35, busy = false, running = false, dets = null, mirror = true, exact = true, rafId = 0;
const stab = localStorage.getItem('yc_stab') || 'medium';
const tracker = Tracker.create({ stability: stab, threshold: conf, exclude: [0] });
function stabOn() { return $('stab').value !== 'off'; }
function sendConf() { return stabOn() ? Math.max(0.05, conf * tracker.preset().lowFactor) : conf; }
function excl() { return TrainLib.excludeFor(model, noPerson); }   // COCO ids only: a custom model has its own class ids
function syncTracker() { tracker.configure({ stability: stabOn() ? $('stab').value : 'medium', threshold: conf, exclude: excl() }); }
let errN = 0, errT = 0, rec = null, lastReplyAt = 0, drawErrAt = 0, lastBlob = null;
let frames = [], lat = 0, reconnectT = null, noPerson = true, bright = parseFloat(localStorage.getItem('yc_bright') || '1.4');

function say(t, info) { msg.textContent = t || ''; msg.className = 'msg' + (info ? ' info' : ''); }
const colors = {};
function color(cls) { return colors[cls] ||= 'hsl(' + ((cls * 47) % 360) + ',85%,55%)'; }

function connect() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(proto + '://' + location.host + '/ws');
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => { say(running ? '' : 'Connected to detector.', true); sendCfg(); busy = false; if (running) pump(); };
  ws.onmessage = e => {
    busy = false;
    let delay = 0;
    try {
      let m; try { m = JSON.parse(e.data); } catch { m = null; }
      if (m && m.error === 'custom model unavailable') { customGone(); return; }
      if (!m || m.error || !Array.isArray(m.dets)) { errN++; delay = Math.min(1000, 150 * 2 ** (errN - 1)); return; }  // back off, keep last good frame
      errN = 0; dets = m;
      lat = dets.ms; const now = performance.now(); frames.push(now);
      frames = frames.filter(t => now - t < 2000);
      const fps = frames.length > 1 ? (frames.length - 1) * 1000 / (now - frames[0]) : 0;
      $('stats').textContent = 'FPS ' + fps.toFixed(1) + ' · latency ' + (+dets.ms || 0).toFixed(0) + ' ms · model ' + (dets.model === 'custom' && customInfo ? 'custom: ' + customInfo.name : dets.model);
      if (rec) recFrame(now, m);
      lastReplyAt = now;
      if (stabOn()) tracker.update(dets.dets, now);
    } catch (err) { console.error('frame error', err); }
    finally { if (delay) { clearTimeout(errT); errT = setTimeout(pump, delay); } else pump(); }
  };
  ws.onclose = () => {
    busy = false; resetTracks(); say('Detector connection lost – reconnecting…');
    clearTimeout(reconnectT); reconnectT = setTimeout(connect, 1500);
  };
  ws.onerror = () => ws.close();
}
function sendCfg() { if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'config', model, conf: sendConf(), exclude: excl() })); }

function pump() {
  if (paused || !running || busy || !ws || ws.readyState !== 1 || v.readyState < 2 || !v.videoWidth) return;
  const s = Math.min(1, 640 / Math.max(v.videoWidth, v.videoHeight));
  grab.width = Math.round(v.videoWidth * s); grab.height = Math.round(v.videoHeight * s);
  gctx.filter = 'brightness(' + bright + ')';
  gctx.drawImage(v, 0, 0, grab.width, grab.height);
  busy = true;
  grab.toBlob(b => { if (b && ws.readyState === 1) { lastBlob = DEBUG ? b : null; ws.send(b); } else busy = false; }, 'image/jpeg', 0.7);
}

function items() {
  const now = performance.now();
  // no reply for >1.5 s (detector stalled / only error replies): drop tracks instead of freezing them on screen
  if (stabOn() && lastReplyAt && now - lastReplyAt > 1500) { tracker.reset(); lastReplyAt = 0; }
  if (stabOn()) { tracker.step(now); return tracker.visible(now); }
  if (!dets || !dets.dets) return [];
  return dets.dets.map(d => ({ cls: d.cls, name: d.name, conf: d.conf, alpha: 1, box: [d.x1, d.y1, d.x2, d.y2], poly: d.poly }));
}
function draw() {
  const W = v.clientWidth, H = v.clientHeight, dpr = window.devicePixelRatio || 1;
  if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
  if (!dets || !dets.w) return;
  const sx = W / dets.w, sy = H / dets.h;
  ctx.font = '600 13px system-ui,sans-serif'; ctx.textBaseline = 'middle'; ctx.lineWidth = 2;
  const list = items(); dbgTick(list);
  for (const d of list) {
    if (excl().length && d.cls === 0) continue;
    let x = d.box[0] * sx, y = d.box[1] * sy, w = (d.box[2] - d.box[0]) * sx, h = (d.box[3] - d.box[1]) * sy;
    const col = color(d.cls), poly = exact && Array.isArray(d.poly) && d.poly.length >= 3 ? d.poly : null;
    ctx.globalAlpha = d.alpha;
    if (poly) {
      // exact outline: translucent fill + stroke following the object boundary
      let top = poly[0];
      ctx.beginPath();
      poly.forEach((p, i) => { const px = p[0] * sx, py = p[1] * sy; i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); if (p[1] < top[1]) top = p; });
      ctx.closePath();
      ctx.globalAlpha = 0.18 * d.alpha; ctx.fillStyle = col; ctx.fill(); ctx.globalAlpha = d.alpha;
      ctx.lineWidth = 2.5; ctx.lineJoin = 'round'; ctx.strokeStyle = col; ctx.stroke();
      x = top[0] * sx; y = top[1] * sy; w = 0; h = 0;  // anchor label above the topmost outline point
    } else { ctx.lineWidth = 2; ctx.strokeStyle = col; ctx.strokeRect(x, y, w, h); }
    const label = d.name + ' ' + Math.round(d.conf * 100) + '%';
    const tw = ctx.measureText(label).width + 8, th = 20;
    let ty = y - th; if (ty < 0) ty = y;  // flip inside box if off the top
    let tx = Math.min(Math.max(x, 0), Math.max(0, W - tw));
    // when mirrored, canvas is CSS-flipped; counter-flip the text so it stays readable
    ctx.fillStyle = col;
    if (mirror) { ctx.save(); ctx.translate(tx + tw / 2, 0); ctx.scale(-1, 1); ctx.translate(-(tx + tw / 2), 0); }
    ctx.fillRect(tx, ty, tw, th); ctx.fillStyle = '#000'; ctx.fillText(label, tx + 4, ty + th / 2 + 1);
    if (mirror) ctx.restore();
    ctx.globalAlpha = 1;
  }
}
function loop() {
  if (!running) { rafId = 0; return; }
  try { draw(); } catch (err) { const t = performance.now(); if (t - drawErrAt > 2000) { drawErrAt = t; console.error('draw error', err); } }
  rafId = requestAnimationFrame(loop);
}
function resetTracks() { tracker.reset(); }

// ?debug=1: live counters + "Record 20s" (downloads raw detector replies for offline replay: gateway/tests/eval/replay.js)
const DEBUG = new URLSearchParams(location.search).get('debug') === '1';
let dbgEl = null, recBtn = null, dbgIds = '', dbgChanges = [];
if (DEBUG) {
  dbgEl = document.createElement('div');
  dbgEl.id = 'dbg'; dbgEl.style.cssText = 'position:fixed;left:8px;bottom:8px;z-index:9;background:#000b;color:#9f9;font:12px/1.4 monospace;padding:6px 8px;border-radius:6px;white-space:pre';
  recBtn = document.createElement('button'); recBtn.id = 'recBtn'; recBtn.textContent = 'Record 20s'; recBtn.style.cssText = 'display:block;margin-top:4px;font:12px system-ui';
  recBtn.onclick = () => rec ? finishRec() : startRec();
  document.body.append(dbgEl); dbgEl.append(recBtn);
  dbgEl.insertBefore(document.createTextNode(''), recBtn);
}
function dbgTick(list) {
  if (!DEBUG) return;
  const now = performance.now(), ids = list.filter(d => !(excl().length && d.cls === 0)).map(d => d.id !== undefined ? d.id : d.name + Math.round(d.box[0] / 40) + Math.round(d.box[1] / 40)).sort().join(',');
  if (ids !== dbgIds) { if (dbgIds !== '' || ids !== '') dbgChanges.push(now); dbgIds = ids; }
  dbgChanges = dbgChanges.filter(t => now - t < 60000);
  const raw = dets && dets.dets ? dets.dets.filter(d => d.conf >= conf && !(excl().length && d.cls === 0)).length : 0;
  const per = dbgChanges.length * 60000 / Math.max(5000, Math.min(60000, now - dbgT0));
  dbgEl.firstChild.textContent = 'raw dets ' + raw + '  shown ' + list.length + '  transitions/min ' + per.toFixed(1) + (rec ? '  REC ' + ((now - rec.t0) / 1000).toFixed(0) + 's' : '');
}
const dbgT0 = performance.now();
function startRec() {
  rec = { t0: performance.now(), frames: [], meta: { model, slider: conf, sentConf: sendConf(), stability: stabOn() ? $('stab').value : 'off', exclude: excl(), mirror, brightness: bright, ua: navigator.userAgent, started: new Date().toISOString() } };
  recBtn.textContent = 'Stop & save'; rec.timer = setTimeout(finishRec, 20000);
}
// each frame also keeps the exact JPEG that was sent to the detector (base64) so real scenes can be re-run offline with other models/settings
function recFrame(now, m) { rec.frames.push({ t: +(now - rec.t0).toFixed(1), r: { w: m.w, h: m.h, ms: m.ms, model: m.model, dets: m.dets }, blob: lastBlob }); }
function blobB64(b) { return new Promise(res => { if (!b) return res(null); const fr = new FileReader(); fr.onload = () => res(String(fr.result).split(',')[1] || null); fr.onerror = () => res(null); fr.readAsDataURL(b); }); }
async function finishRec() {
  if (!rec) return;
  const r = rec; rec = null; clearTimeout(r.timer); recBtn.textContent = 'Saving…';
  const frames = [];
  for (const f of r.frames) { const { blob, ...rest } = f; rest.jpg = await blobB64(blob); frames.push(rest); }
  recBtn.textContent = 'Record 20s';
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify({ meta: r.meta, frames })], { type: 'application/json' }));
  a.download = 'yolo-cam-rec-' + Date.now() + '.json'; document.body.append(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 2000);
}
window.__yc = { get rec() { return rec; }, startRec: () => DEBUG && startRec(), finishRec };

function errMsg(e) {
  if (!window.isSecureContext) return 'Camera needs a secure context. Open this page via http://localhost:<port> (or HTTPS), not a LAN IP.';
  switch (e && e.name) {
    case 'NotAllowedError': case 'SecurityError': return 'Camera permission denied. Allow camera access in the browser address bar and press Start again.';
    case 'NotFoundError': case 'OverconstrainedError': return 'No camera found. Plug in a webcam or pick another one from the list.';
    case 'NotReadableError': return 'Camera is in use by another application. Close it and try again.';
    default: return 'Could not start camera: ' + ((e && e.message) || e);
  }
}

async function listCams() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  const cur = $('cam').value; const ds = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput');
  $('cam').innerHTML = ds.map((d, i) => '<option value="' + d.deviceId + '">' + (d.label || 'Camera ' + (i + 1)).replace(/</g, '&lt;') + '</option>').join('');
  if (cur) $('cam').value = cur;
}

async function start() {
  say('');
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { say(errMsg()); return; }
  try {
    stop(true);
    const id = $('cam').value;
    stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { deviceId: id ? { exact: id } : undefined, width: { ideal: 1280 }, height: { ideal: 720 } } });
    v.srcObject = stream; await v.play();
    await listCams();
    const t = stream.getVideoTracks()[0]; if (t && t.getSettings().deviceId) $('cam').value = t.getSettings().deviceId;
    running = true; resetTracks(); if (!rafId) rafId = requestAnimationFrame(loop); $('startBtn').textContent = 'Stop camera'; busy = false; pump();
  } catch (e) { say(errMsg(e)); stop(true); }
}
function stop(quiet) {
  running = false; if (stream) stream.getTracks().forEach(t => t.stop()); stream = null; v.srcObject = null;
  dets = null; clearTimeout(errT); errN = 0; resetTracks(); ctx.clearRect(0, 0, c.width, c.height); $('startBtn').textContent = 'Start camera';
  if (!quiet) $('stats').textContent = 'FPS – · latency – · model –';
}

$('startBtn').onclick = () => running ? stop() : start();
$('cam').onchange = () => running && start();
function setModel(m) {
  model = m; resetTracks(); syncTracker();
  $('mFast').classList.toggle('on', m === 'fast'); $('mAcc').classList.toggle('on', m === 'accurate'); $('mCustom').classList.toggle('on', m === 'custom');
  $('noPersonLbl').hidden = m === 'custom'; sendCfg();
}
$('mFast').onclick = () => setModel('fast'); $('mAcc').onclick = () => setModel('accurate'); $('mCustom').onclick = () => { if (customInfo) setModel('custom'); };
function toast(t, ms) { const el = $('toast'); el.textContent = t; el.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => { el.hidden = true; }, ms || 4500); }
// custom model availability (polled; the detector hot-reloads active.json by itself)
function applyInfo(info) {
  const prevId = customInfo && customInfo.id;
  const st = TrainLib.modelSelectorState(info, model);
  customInfo = info && info.custom || null;
  const b = $('mCustom'); b.disabled = !st.customEnabled; b.textContent = st.label; b.title = st.title;
  if (st.fellBack) { setModel(st.model); toast('The custom model is no longer active - back to the standard COCO model.'); }
  else if (model === 'custom' && customInfo && prevId && customInfo.id !== prevId) { resetTracks(); toast('Custom model updated: ' + customInfo.name); }
  document.dispatchEvent(new CustomEvent('yc:info', { detail: customInfo }));
}
function customGone() { if (model === 'custom') { customInfo = null; applyInfo({ custom: null }); } }
async function pollInfo() {
  try {
    const r = await fetch('/api/detector/info', { cache: 'no-store' });
    if (r.ok) applyInfo(await r.json());
  } catch (e) { /* detector restarting: keep the last known state */ }
}
function infoLoop() { clearTimeout(infoT); if (tab === 'detect' && !document.hidden) pollInfo(); infoT = setTimeout(infoLoop, 4000); }
function showTab(t) {
  tab = t; paused = t !== 'detect';
  msg.hidden = paused; $('viewDetect').hidden = paused; $('viewTrain').hidden = !paused; $('detectCtl').hidden = paused;
  $('tabDetect').classList.toggle('on', !paused); $('tabTrain').classList.toggle('on', paused);
  $('tabDetect').setAttribute('aria-selected', String(!paused)); $('tabTrain').setAttribute('aria-selected', String(paused));
  try { history.replaceState(null, '', paused ? '#train' : location.pathname + location.search); } catch (e) { /* ignore */ }
  if (!paused) { resetTracks(); say(''); pump(); pollInfo(); }
  document.dispatchEvent(new CustomEvent('yc:tab', { detail: t }));
}
$('tabDetect').onclick = () => showTab('detect'); $('tabTrain').onclick = () => showTab('train');
$('jobBadge').onclick = () => showTab('train');
$('conf').oninput = e => { conf = parseFloat(e.target.value); $('confV').textContent = conf.toFixed(2); syncTracker(); sendCfg(); };
$('noPerson').onchange = e => { noPerson = e.target.checked; syncTracker(); sendCfg(); draw(); };
function setBright(x) { bright = x; v.style.setProperty('--b', x); $('bright').value = x; $('brightV').textContent = x.toFixed(1); localStorage.setItem('yc_bright', x); }
$('bright').oninput = e => setBright(parseFloat(e.target.value));
setBright(bright);
$('stab').value = ['off', 'low', 'medium', 'high'].includes(stab) ? stab : 'medium';
$('stab').onchange = e => { localStorage.setItem('yc_stab', e.target.value); resetTracks(); syncTracker(); sendCfg(); };
syncTracker();
$('outline').onchange = e => { exact = e.target.value === 'exact'; draw(); };
$('mirror').onchange = e => { mirror = e.target.checked; v.classList.toggle('mirror', mirror); c.classList.toggle('mirror', mirror); draw(); };
v.classList.add('mirror'); c.classList.add('mirror');
window.addEventListener('resize', draw); v.addEventListener('resize', draw);
if (!window.isSecureContext) say(errMsg());
else if (!navigator.mediaDevices) say('This browser does not support camera access.');
else listCams();
connect();
infoLoop();
// bridge for the Train tab (same camera, model switch, toast)
window.YC = {
  showTab, toast, pollInfo, say,
  get video() { return v; }, get stream() { return stream; }, get running() { return running; }, get customInfo() { return customInfo; },
  async ensureCamera() { if (!running) await start(); return stream; }, stopCamera: () => running && stop(true),
  useCustom() { if (customInfo) setModel('custom'); }, useCoco() { if (model === 'custom') setModel('fast'); }
};
if (location.hash === '#train') showTab('train');
})();
