'use strict';
/* ManimGPT local UI. No framework and no network beyond this local server.
   Renders HTML strings and patches the DOM in place, so focus and video playback survive updates. */

// ---------------------------------------------------------------- session
const TOKEN = (() => {
  const h = location.hash.slice(1);
  if (h && !h.startsWith('/')) {
    try { sessionStorage.setItem('mgToken', h); } catch { /* private mode */ }
    history.replaceState(null, '', location.pathname + '#/chat');
    return h;
  }
  try { return sessionStorage.getItem('mgToken') || ''; } catch { return ''; }
})();

async function api(path, body) {
  const opts = { method: body === undefined ? 'GET' : 'POST', headers: { 'X-ManimGPT-Token': TOKEN } };
  if (body !== undefined) { opts.headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(body); }
  const res = await fetch(path, opts);
  let payload = null;
  try { payload = await res.json(); } catch { /* empty body */ }
  if (!res.ok) {
    if (res.status === 401) { S.auth = false; update(); }
    const err = new Error((payload && payload.error) || `${res.status} ${res.statusText}`);
    err.status = res.status;
    throw err;
  }
  return payload;
}

// ---------------------------------------------------------------- formatting
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = n => n == null || Number.isNaN(n) ? '—' : Math.round(n).toLocaleString('en-US');
const fx = (n, d) => n == null || Number.isNaN(n) ? '—' : Number(n).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const signed = (n, d = 3) => n == null ? '—' : (n > 0 ? '+' : n < 0 ? '−' : '±') + Math.abs(n).toFixed(d);
const pct = (n, d = 1) => n == null ? '—' : `${(n * 100).toFixed(d)}%`;
const mib = n => n == null ? '—' : `${fmt(n)} MiB`;
const bytes = n => n == null ? '—' : n < 1024 ? `${n} B` : n < 1048576 ? `${fx(n / 1024, 1)} KB` : n < 1073741824 ? `${fx(n / 1048576, 1)} MB` : `${fx(n / 1073741824, 2)} GB`;
const shortSha = s => s ? `${s.slice(0, 8)}…${s.slice(-4)}` : '—';
function dur(s) {
  if (s == null) return '—';
  if (s < 60) return `${s.toFixed(s < 10 ? 2 : 1)} s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${String(Math.round(s % 60)).padStart(2, '0')}s`;
  return `${Math.floor(s / 3600)}h ${String(Math.round((s % 3600) / 60)).padStart(2, '0')}m`;
}
function stamp(t) {
  if (!t) return '—';
  const d = new Date(t * 1000), p = n => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}
function ago(t) {
  const s = Date.now() / 1000 - t;
  if (s < 60) return 'now';
  if (s < 3600) return `${Math.floor(s / 60)}m`;
  if (s < 86400) return `${Math.floor(s / 3600)}h`;
  return `${Math.floor(s / 86400)}d`;
}
const IS_MAC = /Mac|iPhone|iPad/.test(navigator.platform || '');
const MOD = IS_MAC ? '⌘K' : 'Ctrl K';

// ---------------------------------------------------------------- python highlighting and diff
const KW = new Set('False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield self'.split(' '));
const TOK = /(#.*)|((?:[rRbBfFuU]{1,2})?(?:"""|'''))|((?:[rRbBfFuU]{1,2})?(?:"(?:[^"\\]|\\.)*"?|'(?:[^'\\]|\\.)*'?))|(\b\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?j?\b)|([A-Za-z_][A-Za-z0-9_]*)|(\s+|.)/g;
const sp = (t, c) => `<span class="k-${c}">${esc(t)}</span>`;
function hl(line, st) {
  let html = '', rest = line;
  if (st.q) {
    const end = line.indexOf(st.q);
    if (end < 0) return sp(line, 'str');
    html += sp(line.slice(0, end + 3), 'str');
    rest = line.slice(end + 3);
    st.q = null;
  }
  TOK.lastIndex = 0;
  let m;
  while ((m = TOK.exec(rest))) {
    if (m[1]) html += sp(m[1], 'com');
    else if (m[2]) {
      const q = m[2].slice(-3), after = rest.slice(TOK.lastIndex), end = after.indexOf(q);
      if (end < 0) { html += sp(m[2] + after, 'str'); st.q = q; break; }
      html += sp(m[2] + after.slice(0, end + 3), 'str');
      TOK.lastIndex += end + 3;
    } else if (m[3]) html += sp(m[3], 'str');
    else if (m[4]) html += sp(m[4], 'num');
    else if (m[5]) {
      const w = m[5], call = /^\s*\(/.test(rest.slice(TOK.lastIndex));
      if (KW.has(w)) html += sp(w, 'kw');
      else if (/^[A-Z][A-Z0-9_]+$/.test(w)) html += sp(w, 'const');
      else if (/^[A-Z]/.test(w)) html += sp(w, 'cls');
      else if (call) html += sp(w, 'fn');
      else html += esc(w);
    } else html += esc(m[6]);
  }
  return html;
}
function diffLines(a, b) {
  const n = a.length, m = b.length, dp = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
  const out = [];
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) { out.push({ s: ' ', t: b[j] }); i++; j++; }
    else if (dp[i + 1][j] >= dp[i][j + 1]) out.push({ s: '-', t: a[i++] });
    else out.push({ s: '+', t: b[j++] });
  }
  while (i < n) out.push({ s: '-', t: a[i++] });
  while (j < m) out.push({ s: '+', t: b[j++] });
  return out;
}
function codeLines(lines, cursor) {
  const st = {};
  let n = 0;
  return lines.map((l, idx) => {
    const sign = l.s || ' ';
    if (sign !== '-') n++;
    const bg = sign === '+' ? 'color-mix(in srgb,var(--pass) 10%,transparent)' : sign === '-' ? 'color-mix(in srgb,var(--fail) 10%,transparent)' : 'transparent';
    const signC = sign === '+' ? 'var(--pass)' : 'var(--fail)';
    const last = cursor && idx === lines.length - 1 ? '<span class="cursor"></span>' : '';
    return `<div class="ln" style="background:${bg}"><span>${sign === '-' ? '' : n}</span><span style="color:${signC}">${sign === ' ' ? '' : sign}</span><span>${hl(l.t, st)}${last}</span></div>`;
  }).join('');
}

// ---------------------------------------------------------------- DOM patching
function morph(root, html) {
  const tpl = document.createElement('template');
  tpl.innerHTML = html;
  patchChildren(root, tpl.content);
}
function patchChildren(parent, next) {
  const a = Array.from(parent.childNodes), b = Array.from(next.childNodes);
  for (let i = 0; i < b.length; i++) {
    const n = b[i], o = a[i];
    if (!o) { parent.appendChild(n); continue; }
    if (o.nodeType !== n.nodeType || o.nodeName !== n.nodeName || (o.nodeType === 1 && o.getAttribute('data-key') !== n.getAttribute('data-key'))) {
      parent.replaceChild(n, o);
      continue;
    }
    if (o.nodeType !== 1) { if (o.nodeValue !== n.nodeValue) o.nodeValue = n.nodeValue; continue; }
    patchEl(o, n);
  }
  for (let i = a.length - 1; i >= b.length; i--) parent.removeChild(a[i]);
}
function patchEl(o, n) {
  for (const at of Array.from(o.attributes)) {
    if (at.name === 'open' && o.tagName === 'DETAILS') continue;
    if (!n.hasAttribute(at.name)) o.removeAttribute(at.name);
  }
  for (const at of Array.from(n.attributes)) if (o.getAttribute(at.name) !== at.value) o.setAttribute(at.name, at.value);
  const focused = document.activeElement === o;
  if (o.tagName === 'TEXTAREA') { if (!focused && o.value !== n.value) o.value = n.value; return; }
  if (o.tagName === 'INPUT') { const v = n.getAttribute('value') ?? ''; if (!focused && o.value !== v) o.value = v; return; }
  patchChildren(o, n);
  if (o.tagName === 'SELECT') { const v = n.getAttribute('data-value'); if (v != null && o.value !== v) o.value = v; }
}

// ---------------------------------------------------------------- state
const S = {
  screen: 'chat', arg: null, auth: true, theme: 'dark',
  host: null, ram: null, lock: { held: false }, jobs: [], spark: [],
  history: [], histQ: '',
  chat: null, draft: '', variant: 'improved', model: null, modelMenu: false, fixMenu: false, fixtures: null,
  preview: null, routeOpen: false, outTab: 'source', approvals: {}, player: null, diffWith: null,
  recode: { open: false, source: '', instruction: '', start: '', end: '', pending: false, error: null },
  renderQuality: 'preview',
  budget: 'standard',
  pal: { open: false, q: '', idx: 0 }, ap: { open: false, ack: false, typed: '' }, cmp: { open: false }, toast: null,
  runs: null, runsAt: 0, runFilter: 'all', run: null, runErr: null, shas: {}, allArts: false,
  defaults: null,
  train: { tab: 'domain', d: {}, g: { precision: 'Auto', streamed: true, pipeline: false }, pre: null, checking: false, preKey: null, retryAt: null, liveJob: null, live: null, err: null },
  adapters: null, sel: [],
  evSource: 'real', evMetric: 'loss', evaluation: {}, allRoutes: false,
  data: null, errors: {},
};
try { S.theme = localStorage.getItem('mgTheme') || 'dark'; } catch { /* storage blocked */ }

let queued = false;
function update() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => { queued = false; render(); });
}
function toast(msg, c = 'var(--pass)', mark = '✓') {
  S.toast = { msg, c, mark, at: Date.now() };
  update();
  setTimeout(() => { if (S.toast && Date.now() - S.toast.at >= 2300) { S.toast = null; update(); } }, 2400);
}
async function copy(text, label = 'Copied') {
  try { await navigator.clipboard.writeText(text); }
  catch {
    const t = document.createElement('textarea');
    t.value = text; document.body.appendChild(t); t.select(); document.execCommand('copy'); t.remove();
  }
  toast(label);
}

// ---------------------------------------------------------------- memory helpers
function thresholds() { return S.host?.ram?.thresholds || { preferred: 1024, minimum: 512, emergency: 256 }; }
function zone(av) {
  const t = thresholds();
  if (av == null) return { c: 'var(--dim)', l: '—' };
  if (av >= t.preferred) return { c: 'var(--pass)', l: 'comfortable' };
  if (av >= t.minimum) return { c: 'var(--warn)', l: 'below preferred' };
  if (av >= t.emergency) return { c: 'var(--fail)', l: 'below minimum reserve' };
  return { c: 'var(--fail)', l: 'emergency' };
}
function gaugeMax(av) { return Math.max(2560, Math.ceil(((av || 0) * 1.05) / 512) * 512); }

const jobActive = j => j.state === 'queued' || j.state === 'running';
const busyJob = () => S.jobs.find(jobActive);
const jobById = id => S.jobs.find(j => j.id === id);

// ---------------------------------------------------------------- routing
const SCREENS = new Set(['chat', 'overview', 'runs', 'run', 'train', 'adapters', 'eval', 'data']);
function parseHash() {
  const parts = location.hash.replace(/^#\/?/, '').split('/');
  const screen = SCREENS.has(parts[0]) ? parts[0] : 'chat';
  const arg = parts.slice(1).join('/');
  return { screen, arg: arg ? decodeURIComponent(arg) : null };
}
function go(screen, arg) {
  const h = '#/' + screen + (arg ? '/' + encodeURIComponent(arg) : '');
  if (location.hash === h) route(); else location.hash = h;
}
function route() {
  const { screen, arg } = parseHash();
  S.screen = screen; S.arg = arg;
  S.modelMenu = false; S.fixMenu = false; S.pal.open = false;
  enter(screen, arg);
  update();
  window.scrollTo(0, 0);
}
function enter(screen, arg) {
  if (screen === 'chat' && arg && S.chat?.id !== arg) loadChat(arg);
  if (screen === 'overview' || screen === 'runs') loadRuns();
  if (screen === 'run' && arg) { if (S.run?.summary?.id !== arg) S.run = null; S.allArts = false; loadRun(arg); }
  if (screen === 'train' && !S.defaults) loadDefaults();
  if (screen === 'adapters') loadAdapters();
  if (screen === 'eval') loadEval();
  if (screen === 'data' && !S.data) loadData();
}

// ---------------------------------------------------------------- loaders
async function loadHost() { try { S.host = await api('/api/host'); if (!S.model) S.model = S.host.default_model; } catch (e) { S.errors.host = e.message; } update(); }
async function loadHistory() { try { S.history = await api('/api/history'); } catch (e) { S.errors.history = e.message; } update(); }
async function loadRuns() { S.runsAt = Date.now(); try { S.runs = await api('/api/runs'); S.errors.runs = null; } catch (e) { S.errors.runs = e.message; } update(); }
async function loadRun(id) {
  try { const r = await api('/api/runs/' + encodeURIComponent(id)); if (S.arg === id || S.screen !== 'run') S.run = r; S.runErr = null; }
  catch (e) { S.runErr = e.message; }
  update();
}
async function loadDefaults() {
  try {
    S.defaults = await api('/api/train/defaults');
    const d = S.defaults;
    S.train.d = { expert: d.expert, epochs: String(d.epochs), lr: String(d.lr), rank: String(d.rank), alpha: String(d.alpha), layer: String(d.layer) };
  } catch (e) { S.train.err = e.message; }
  update();
}
async function loadAdapters() { try { S.adapters = await api('/api/adapters'); S.errors.adapters = null; } catch (e) { S.errors.adapters = e.message; } update(); }
async function loadEval() {
  const src = S.evSource;
  try { S.evaluation[src] = await api('/api/evaluation?source=' + src); S.errors.eval = null; } catch (e) { S.errors.eval = e.message; }
  update();
}
async function loadData() { try { S.data = await api('/api/data'); } catch (e) { S.errors.data = e.message; } update(); }
async function loadFixtures() { if (S.fixtures) return; try { S.fixtures = await api('/api/fixtures'); } catch (e) { S.fixtures = []; toast(e.message, 'var(--fail)', '!'); } update(); }

let routeTimer = null;
function previewRoute() {
  clearTimeout(routeTimer);
  if (['verified', 'composed'].includes(S.variant)) { S.preview = null; return; }
  const prompt = S.draft;
  routeTimer = setTimeout(async () => {
    if (!prompt.trim()) { S.preview = null; update(); return; }
    try { const r = await api('/api/route?prompt=' + encodeURIComponent(prompt.slice(0, 4000))); if (!['verified', 'composed'].includes(S.variant) && S.draft === prompt) { S.preview = r; update(); } } catch { /* ignore */ }
  }, 220);
}

// ---------------------------------------------------------------- studio actions
function chatFromGen(g) {
  const state = g.checks ? 'done' : 'error';
  return {
    id: g.id, prompt: g.prompt, variant: g.variant, model: g.model, raw: g.raw || '', source: g.source, sha: g.source_sha256,
    checks: g.checks, timing: g.timing || {}, tokenLimit: g.token_limit_reached, decision: g.decision, budget: g.budget, state,
    renderIssues: g.render_issues || [], verifiedAvailable: g.verified_available, recode: g.recode, techniques: g.techniques || [],
    visualRules: g.visual_rules || [],
    error: g.checks ? null : (g.error || 'This generation stopped before its reply was saved (stopped, failed, or interrupted).'),
  };
}
async function loadChat(id) {
  S.chat = { id, state: 'opening', prompt: '', raw: '' };
  S.player = null; S.routeOpen = false; S.diffWith = null;
  update();
  try {
    const g = await api('/api/generation/' + encodeURIComponent(id));
    if (S.chat?.id !== id) return;
    S.chat = chatFromGen(g);
    S.outTab = g.source != null ? 'source' : 'raw';
    if (g.last_render) api('/api/visual/render/' + encodeURIComponent(g.last_render)).then(result => {
      if (S.chat?.id === id && !S.player && result.passed && result.video) {
        S.player = { kind: 'render-approved', label: g.checks?.scene_classes?.[0] || 'Manim scene',
          started: Date.now(), pos: 0 };
        applyRenderResult(S.player, result);
        update();
      }
    }).catch(() => {});
    if (!g.decision && !g.recode) api('/api/route?prompt=' + encodeURIComponent(g.prompt.slice(0, 4000))).then(r => { if (S.chat?.id === id) { S.chat.route = r; update(); } }).catch(() => {});
  } catch (e) {
    if (S.chat?.id === id) S.chat = { id, state: 'error', prompt: '', raw: '', error: e.message };
  }
  update();
}
function setComposer(value, focus = false) {
  S.draft = value;
  const editor = document.getElementById('composer');
  if (editor) {
    editor.value = value;
    editor.style.height = 'auto';
    if (value) editor.style.height = Math.min(200, editor.scrollHeight) + 'px';
    if (focus) editor.focus();
  }
}
function restoreRequest(chat) {
  S.variant = chat.variant || S.variant;
  S.model = chat.model || S.model;
  S.budget = chat.budget || S.budget;
  setComposer(chat.prompt, true);
}
function newChat() {
  if (genActive()) { toast('A generation is still running', 'var(--warn)', '!'); go('chat', S.chat.id); return; }
  S.chat = null; S.player = null; setComposer(''); S.preview = null;
  go('chat');
  setTimeout(() => document.getElementById('composer')?.focus(), 50);
}
const genActive = () => Boolean(S.chat?.jobId || S.chat?.submitting);
function budgetPicker() {
  return `<select data-input="generation-budget" data-value="${S.budget}" aria-label="Generation budget" title="Long gives larger scenes more context and output tokens">
    <option value="standard" ${S.budget === 'standard' ? 'selected' : ''}>Standard budget</option>
    <option value="long" ${S.budget === 'long' ? 'selected' : ''}>Long budget</option>
  </select>`;
}
async function send(storyboardApproach) {
  if (genActive()) {
    if (S.chat.jobId) await api(`/api/jobs/${S.chat.jobId}/cancel`, {}).catch(() => {});
    return;
  }
  const prompt = S.draft.trim();
  if (!prompt || sendBlock()) return;
  const model = S.model || S.host?.default_model;
  const budget = ['verified', 'composed'].includes(S.variant) ? 'standard' : S.budget;
  const chat = { id: null, prompt, variant: S.variant, model, budget, state: 'queued', phase: 'starting', raw: '', frag: 0, route: S.preview, started: Date.now(), submitting: true };
  S.chat = chat;
  setComposer(''); S.player = null; S.outTab = 'raw'; S.routeOpen = false; S.preview = null; S.diffWith = null;
  history.replaceState(null, '', '#/chat'); S.arg = null;
  update();
  try {
    const job = await api('/api/jobs', { kind: 'generate', prompt, variant: chat.variant, model, budget,
      storyboard_approach: storyboardApproach });
    chat.jobId = job.id;
    pollGen(chat);
  } catch (e) { chat.state = 'error'; chat.error = e.message; }
  finally { chat.submitting = false; update(); }
}
async function pollGen(c) {
  if (!c.jobId || S.chat !== c) return;
  try {
    const j = await api(`/api/jobs/${c.jobId}?since=${c.frag}`);
    if (S.chat !== c) return;
    if (!jobActive(j)) {
      const index = S.jobs.findIndex(job => job.id === j.id);
      if (index >= 0) S.jobs[index] = j;
      else S.jobs.unshift(j);
    }
    if (j.fragments?.length) { c.raw += j.fragments.join(''); c.frag += j.fragments.length; }
    c.phase = j.phase; c.runId = j.run;
    if (j.state === 'queued') c.state = 'queued';
    else if (j.state === 'running') c.state = c.frag ? 'streaming' : 'loading';
    else if (j.state === 'done') {
      const run = j.result?.run || j.run;
      const g = await api('/api/generation/' + encodeURIComponent(run));
      if (S.chat !== c) return;
      Object.assign(c, chatFromGen(g), { route: c.route, jobId: null });
      S.outTab = g.source != null ? 'source' : 'raw';
      if (S.chat === c && S.screen === 'chat') { history.replaceState(null, '', '#/chat/' + encodeURIComponent(run)); S.arg = run; }
      loadHistory(); update();
      return;
    } else {
      c.state = j.state === 'stopped' ? 'stopped' : 'error';
      c.error = j.error; c.jobId = null; c.id = j.run;
      loadHistory(); update();
      return;
    }
    update();
  } catch { /* transient; keep polling */ }
  setTimeout(() => pollGen(c), 250);
}
function sendBlock() {
  const m = (S.host?.models || []).find(x => x.name === (S.model || S.host?.default_model));
  if (S.variant === 'baseline' && S.host && m && !m.present) return 'The selected model file is missing';
  const busy = busyJob();
  if (busy && !genActive()) return `${busy.label} is ${busy.state}`;
  return null;
}
async function startRecode(method) {
  const r = S.recode;
  if (r.pending || genActive() || busyJob() || !r.source.trim()) return;
  r.pending = true;
  r.error = null;
  update();
  try {
    const job = await api('/api/jobs', { kind: 'recode', method, source: r.source, instruction: r.instruction,
      start: Number(r.start) || null, end: Number(r.end) || null, model: S.model || S.host?.default_model,
      visual_repair: r.visualRepair || null, budget: S.budget });
    S.chat = { id: null, variant: 'recode', prompt: r.instruction.trim() || 'Recode scene',
      state: 'queued', phase: job.phase, raw: '', frag: 0, jobId: job.id, started: Date.now() };
    S.player = null; S.outTab = 'source'; S.diffWith = null; S.routeOpen = false;
    r.open = false;
    history.replaceState(null, '', '#/chat'); S.arg = null;
    pollGen(S.chat);
  } catch (e) { r.error = e.message; }
  finally { r.pending = false; update(); }
}
async function startRender(kind, extra) {
  const label = kind === 'render-fixture' ? extra.fixture : extra.scene_class;
  const player = { kind, label, state: 'rendering', started: Date.now(), pos: 0, quality: extra.quality };
  S.player = player;
  update();
  try {
    const job = await api('/api/jobs', { kind, ...extra });
    player.jobId = job.id;
    pollRender(player);
  } catch (e) { player.state = 'failed'; player.error = e.message; update(); }
}
async function pollRender(p) {
  if (S.player !== p) return;
  try {
    const j = await api('/api/jobs/' + p.jobId);
    if (S.player !== p) return;
    p.phase = j.phase;
    p.renderRun = j.result?.render_run || j.run || p.renderRun;
    if (j.state === 'done') {
      if (j.result?.passed && j.result.video) {
        applyRenderResult(p, j.result);
      }
      else { p.state = 'failed'; p.error = j.result?.error || 'The renderer reported a failure'; }
      update(); return;
    }
    if (j.state === 'failed' || j.state === 'stopped') { p.state = 'failed'; p.error = j.error; update(); return; }
    update();
  } catch { /* transient */ }
  setTimeout(() => pollRender(p), 1000);
}

function applyRenderResult(p, result) {
  Object.assign(p, { state: 'ready', video: result.video, renderRun: result.render_run || p.renderRun, quality: result.quality || p.quality,
    review: result.vision_review, audit: result.visual_review?.status ? result.visual_review : null,
    release: result.release_status, comparison: result.visual_repair, dismissed: {} });
}

async function visualAction(action, fields, done) {
  const p = S.player;
  if (!p?.renderRun || p.visualPending) return;
  p.visualPending = true; update();
  try {
    const result = await api('/api/visual/' + action, { run: p.renderRun, ...fields });
    if (S.player === p) done(result, p);
  } catch (e) { toast(e.message, 'var(--fail)', '!'); }
  finally { p.visualPending = false; update(); }
}

// ---------------------------------------------------------------- train actions
function trainOptions() {
  const t = S.train;
  return t.tab === 'domain' ? { ...t.d } : { precision: t.g.precision, streamed: t.g.streamed, pipeline: t.g.pipeline };
}
const optionsKey = () => JSON.stringify([S.train.tab, trainOptions()]);
async function runPreflight() {
  const t = S.train;
  if (t.checking || t.launching) return;
  const kind = t.tab === 'domain' ? 'domain' : 'adapter';
  const options = trainOptions();
  const key = JSON.stringify([t.tab, options]);
  t.checking = true; t.retryAt = null; t.err = null; update();
  try {
    t.pre = await api('/api/preflight', { kind, options });
    t.preKey = key;
    if (!t.pre.admitted && key === optionsKey()) t.retryAt = Date.now() + 10000;
  } catch (e) {
    t.pre = null;
    if (key === optionsKey()) t.err = e.message;
  } finally { t.checking = false; update(); }
}
function canStartTrain() {
  const t = S.train;
  return !t.checking && !t.launching && t.pre?.admitted && t.preKey === optionsKey() && !busyJob() && !S.lock?.held;
}
async function startTrain() {
  const t = S.train;
  if (!canStartTrain()) return;
  t.launching = true;
  update();
  try {
    const job = await api('/api/jobs', { kind: t.tab === 'domain' ? 'train-domain' : 'train-adapter', options: trainOptions() });
    t.liveJob = job.id; t.live = null; t.pre = null; t.preKey = null;
    S.jobs = [job, ...S.jobs];
    toast(`Started ${job.label}`);
  } catch (e) { toast(e.message, 'var(--fail)', '!'); }
  finally { t.launching = false; update(); }
}
async function loadLive() {
  const t = S.train, job = jobById(t.liveJob);
  if (!job?.run) return;
  try { t.live = await api('/api/runs/' + encodeURIComponent(job.run)); } catch { /* keep last */ }
  update();
}
function trainCommand() {
  const t = S.train, base = 'uv run --offline --no-sync manimgpt train';
  if (t.tab === 'domain') {
    const d = t.d, df = S.defaults || {}, f = [`--expert ${d.expert || df.expert || 'calculus'}`];
    if (d.epochs && d.epochs !== String(df.epochs)) f.push(`--epochs ${d.epochs}`);
    if (d.lr && d.lr !== String(df.lr)) f.push(`--lr ${d.lr}`);
    if (d.rank && d.rank !== String(df.rank)) f.push(`--rank ${d.rank}`);
    if (d.alpha && d.alpha !== String(df.alpha)) f.push(`--alpha ${d.alpha}`);
    if (d.layer && d.layer !== String(df.layer)) f.push(`--layer ${d.layer}`);
    return `${base} domain ${f.join(' ')}`;
  }
  const f = ['--dry-run'];
  if (t.g.streamed) f.push('--streamed');
  if (t.g.precision === 'FP32') f.push('--precision float32');
  if (t.g.precision === 'BF16') f.push('--precision bfloat16');
  if (t.g.pipeline) f.push('--pipeline-check');
  return `${base} adapter ${f.join(' ')}`;
}

// ---------------------------------------------------------------- palette
function palItems() {
  const items = [];
  const add = (group, label, hint, run, mono = false) => items.push({ group, label, hint, run, mono });
  [['chat', 'Studio'], ['overview', 'Overview'], ['runs', 'Runs'], ['train', 'Train'], ['adapters', 'Adapters'], ['eval', 'Evaluation'], ['data', 'Data & benchmarks']]
    .forEach(([s, l]) => add('Go to', l, s, () => go(s)));
  (S.runs || []).slice(0, 8).forEach(r => add('Runs', r.id, r.status.toLowerCase(), () => go('run', r.id), true));
  (S.adapters || []).forEach(a => add('Adapters', `${a.id} · ${a.run}`, a.role, () => go('adapters'), true));
  add('Commands', 'New chat', '', newChat);
  add('Commands', 'Toggle theme', S.theme, toggleTheme);
  add('Commands', 'Run training preflight', 'train', () => { go('train'); runPreflight(); });
  const words = S.pal.q.toLowerCase().split(/\s+/).filter(Boolean);
  return items.filter(it => words.every(w => `${it.group} ${it.label} ${it.hint}`.toLowerCase().includes(w)));
}
function openPalette() {
  S.pal = { open: true, q: '', idx: 0 };
  if (!S.runs) loadRuns();
  if (!S.adapters) loadAdapters();
  update();
  setTimeout(() => document.getElementById('palInput')?.focus(), 30);
}
function toggleTheme() {
  S.theme = S.theme === 'dark' ? 'light' : 'dark';
  try { localStorage.setItem('mgTheme', S.theme); } catch { /* storage blocked */ }
  update();
}

// ---------------------------------------------------------------- shared pieces
const ST = { PASSED: ['var(--pass)', false], RUNNING: ['var(--accent)', true], BLOCKED: ['var(--warn)', false], FAILED: ['var(--fail)', false], INCOMPLETE: ['var(--dim)', false] };
function chip(status, big) {
  const [c, p] = ST[status] || ['var(--muted)', false];
  return `<span class="chip" style="--c:${c}${big ? ';height:22px;padding:0 8px;font-size:10.5px' : ''}"><span class="led${p ? ' pulse' : ''}" style="--c:${c}"></span>${esc(status)}</span>`;
}
const led = (c, pulse) => `<span class="led${pulse ? ' pulse' : ''}" style="--c:${c}"></span>`;
const copyBtn = (text, small, label = 'COPY') => `<button class="copy${small ? ' sm' : ''}" data-act="copy" data-arg="${esc(text)}">${label}</button>`;
const shaTag = sha => `<span class="sha" title="${esc(sha)}">sha256 ${esc(shortSha(sha))}${copyBtn(sha, true)}</span>`;
const title = (h, right = '') => `<div class="head"><div style="display:flex;flex-direction:column;gap:6px"><span class="lbl">Control room</span><span class="h1">${h}</span></div>${right}</div>`;
const seg = (items, act, cls = '') => `<div class="seg ${cls}">${items.map(it => `<button class="${it.on ? 'on' : ''}" data-act="${act}" data-arg="${esc(it.v)}">${esc(it.l)}${it.n != null ? `<span class="mono" style="font-size:10.5px;color:var(--dim)">${it.n}</span>` : ''}</button>`).join('')}</div>`;
const loading = what => `<div class="skeleton">Loading ${esc(what)}…</div>`;
const errBox = msg => `<div class="err">${esc(msg)}</div>`;

// ---------------------------------------------------------------- sidebar
function sidebar() {
  const q = S.histQ.trim().toLowerCase();
  const rows = S.history.filter(r => !q || r.prompt.toLowerCase().includes(q)).slice(0, 80);
  const active = S.jobs.filter(j => j.state === 'queued' || j.state === 'running');
  const trainJob = active.find(j => j.kind.startsWith('train'));
  const nav = [
    ['overview', 'OVR', 'Overview'],
    ['runs', 'RUN', 'Runs', active.length ? [`${active.length} running`, 'var(--accent)', true] : null],
    ['train', 'TRN', 'Train', trainJob ? ['live', 'var(--accent)', true] : (S.train.pre && !S.train.pre.admitted ? ['blocked', 'var(--warn)', false] : null)],
    ['adapters', 'ADP', 'Adapters'], ['eval', 'EVL', 'Evaluation'], ['data', 'DAT', 'Data & benchmarks'],
  ];
  const dot = { pass: 'var(--pass)', warn: 'var(--warn)', fail: 'var(--fail)' };
  const av = S.ram?.available_mib, G = gaugeMax(av), z = zone(av), t = thresholds();
  const lock = S.lock?.held ? [`Lock held · ${S.lock.purpose || 'pid ' + S.lock.pid}`, 'var(--warn)', true] : ['Heavy-work lock free', 'var(--pass)', false];
  const be = S.host?.backend;
  return `<aside class="side">
  <div style="display:flex;align-items:center;gap:10px;padding:14px 14px 10px">
    <button data-act="go" data-arg="chat" title="Studio" style="width:28px;height:28px;border:1px solid var(--accent);border-radius:6px;display:grid;place-items:center;font:600 11px/1 var(--mono);color:var(--accent-ink);background:transparent;padding:0">M/</button>
    <span style="font:600 15px/1 var(--sans);letter-spacing:-.01em">ManimGPT</span>
    <span class="pill" style="margin-left:auto" title="llama-server runs with --offline; this UI listens on 127.0.0.1 only"><span style="width:5px;height:5px;border-radius:50%;border:1.5px solid var(--muted)"></span>OFFLINE</span>
  </div>
  <div style="padding:4px 10px 10px;display:flex;flex-direction:column;gap:8px">
    <button data-act="new-chat" style="height:36px;display:flex;align-items:center;gap:10px;padding:0 12px;border:1px solid var(--line2);background:var(--panel2);border-radius:8px;font:500 13px/1 var(--sans)"><span style="font:500 15px/1 var(--sans);color:var(--accent-ink)">+</span><span style="flex:1;text-align:left">New chat</span></button>
    <input data-input="histQ" value="${esc(S.histQ)}" placeholder="Search chats" aria-label="Search chats" style="height:32px;padding:0 12px;border:1px solid var(--line);border-radius:8px;background:var(--bg);outline:0;font:400 12.5px/1 var(--sans);color:var(--text)">
  </div>
  <div style="flex:1;overflow:auto;padding:0 8px 8px;display:flex;flex-direction:column;gap:1px;min-height:0">
    <div class="lbl-dim" style="padding:10px 8px 6px">Chats</div>
    ${rows.map(h => `<button class="item${S.screen === 'chat' && S.chat?.id === h.id ? ' on' : ''}" data-act="open-chat" data-arg="${esc(h.id)}" title="${esc(h.prompt)}">
      <span class="led" style="--c:${dot[h.state] || 'var(--dim)'}"></span>
      <span style="flex:1;min-width:0;font:400 13px/1.3 var(--sans);white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(h.prompt)}</span>
      <span style="font:400 10px/1 var(--mono);color:var(--dim)">${ago(h.time)}</span></button>`).join('')}
    ${rows.length ? '' : `<div style="padding:12px 8px;font:400 12px/1.4 var(--sans);color:var(--dim)">${S.history.length ? 'No chats match' : 'No generations yet'}</div>`}
    <div class="lbl-dim" style="padding:16px 8px 6px">Control room</div>
    ${nav.map(([s, code, label, badge]) => `<button class="item${S.screen === s || (s === 'runs' && S.screen === 'run') ? ' on' : ''}" data-act="go" data-arg="${s}" style="gap:10px">
      <span style="flex:none;width:28px;font:600 9.5px/1 var(--mono);color:var(--dim)">${code}</span>
      <span style="flex:1;font:500 13px/1 var(--sans)">${esc(label)}</span>
      ${badge ? `<span style="display:flex;align-items:center;gap:5px;font:500 10.5px/1 var(--mono);color:${badge[1]}">${led(badge[1], badge[2])}${badge[0]}</span>` : ''}</button>`).join('')}
  </div>
  <div style="border-top:1px solid var(--line);padding:12px 14px;display:flex;flex-direction:column;gap:10px">
    <button data-act="go" data-arg="overview" title="Available RAM · ticks: preferred ${t.preferred} / minimum ${t.minimum} / emergency ${t.emergency} MiB" style="display:flex;flex-direction:column;gap:7px;border:0;background:transparent;padding:0;text-align:left">
      <span style="display:flex;justify-content:space-between;align-items:baseline;width:100%"><span style="font:600 10px/1 var(--sans);letter-spacing:.12em;color:var(--muted)">RAM FREE</span><span style="font:500 12px/1 var(--mono)">${fmt(av)} <span style="color:var(--dim)">MiB</span></span></span>
      <span style="position:relative;display:block;width:100%;height:6px;background:var(--raise);border-radius:2px;overflow:hidden">
        <span style="position:absolute;left:0;top:0;bottom:0;width:${Math.min(100, (av || 0) / G * 100)}%;background:${z.c}"></span>
        ${[t.preferred, t.minimum, t.emergency].map(v => `<span style="position:absolute;left:${v / G * 100}%;top:0;bottom:0;border-left:1px dashed var(--text);opacity:.5"></span>`).join('')}
      </span>
    </button>
    <div style="display:flex;align-items:center;gap:7px;font:400 11px/1.2 var(--mono);color:var(--muted)">${led(lock[1], lock[2])}<span style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="${esc(lock[0])}">${esc(lock[0])}</span></div>
    <div style="display:flex;align-items:center;gap:7px;font:400 11px/1 var(--mono);color:var(--muted)">${led(be ? (be.present ? 'var(--pass)' : 'var(--fail)') : 'var(--dim)')}llama.cpp ${esc(be?.release || '…')} · ${be?.threads ?? '–'} threads</div>
    <button data-act="theme" style="height:28px;border:1px solid var(--line);background:transparent;border-radius:6px;font:500 11.5px/1 var(--sans);color:var(--muted)">${S.theme === 'dark' ? 'Light theme' : 'Dark theme'}</button>
  </div>
</aside>`;
}

// ---------------------------------------------------------------- studio
const SUGGESTIONS = [
  'Graph y = x^2 on axes and label the vertex',
  'Show the derivative of x^3 as a tangent line sliding along the curve',
  'Draw a triangle and its three angle bisectors meeting at the incenter',
  'Typeset the quadratic formula with MathTex and fade it in term by term',
];
const VERIFIED_SUGGESTIONS = [
  'Animate a secant becoming a tangent for f(x)=x^2 at x=1.',
  'Animate a linear transformation with matrix [[2, 1], [0, 1]].',
  'Animate y=x^2 from x=0 to x=2 and show four left Riemann rectangles.',
  'Animate the discrete convolution of [1, 2, -1] with [2, 1, -2].',
  'Typeset LaTeX: \\int_0^1 x\\,dx=\\frac{1}{2}',
  'Animate differentiation of f(x)=x^2',
  'Graph y = 2x^4 on [-2, 2] and mark its stationary point.',
  'Reflect point (2, 3) across the x-axis.',
  'Factor x^2 - 7^2.',
  'Display 4, then increase it by 7 and hold.',
];
function genStatus(c) {
  switch (c.state) {
    case 'opening': return ['var(--dim)', true, 'opening'];
    case 'queued': return ['var(--warn)', true, c.phase || 'waiting for the heavy-work lock'];
    case 'loading': return ['var(--accent)', true, c.phase || 'checking request'];
    case 'streaming': return ['var(--accent)', true, `streaming · ${c.frag} chunks`];
    case 'stopped': return ['var(--dim)', false, 'stopped'];
    case 'error': return ['var(--fail)', false, 'error'];
    default: {
      if (c.decision) {
        const label = { verified: 'verified plan', needs_clarification: 'clarification needed', unsupported: 'unsupported request', blocked: 'blocked' }[c.decision.status];
        return [c.decision.status === 'verified' ? 'var(--pass)' : 'var(--warn)', false, label];
      }
      const ok = c.checks?.syntax_valid && c.checks?.scene_classes?.length;
      if (c.tokenLimit) return ['var(--warn)', false, 'token limit hit'];
      if (c.renderIssues?.length) return ['var(--warn)', false, 'render preflight failed'];
      return ok ? ['var(--pass)', false, `done · ${dur(c.timing?.wall_seconds)}`] : ['var(--warn)', false, 'checks failed'];
    }
  }
}
function errorInfo(c) {
  const e = c.error || '';
  if (/model file|missing|fetch\.py/i.test(e)) return ['Model file missing', e, 'Open Overview', 'go-overview'];
  if (/holds the project lock/i.test(e)) return ['Heavy-work lock held', e, 'Retry', 'retry'];
  if (/prompt uses .* context tokens/i.test(e) && ['improved', 'baseline'].includes(c.variant) && c.budget !== 'long')
    return ['Prompt needs more context', e, 'Retry with Long budget', 'retry-long'];
  if (/memory|admission|MiB/i.test(e)) return ['Not enough free memory', e, 'Retry', 'retry'];
  if (c.state === 'stopped') return ['Stopped', e || 'Generation was stopped before the reply finished.', 'Retry', 'retry'];
  if (!c.prompt) return ['Could not open this chat', e, 'New chat', 'new-chat'];
  return ['Generation failed', e, 'Retry', 'retry'];
}
function routeSummary(r) {
  if (!r) return 'router …';
  const l = r.learned?.[0], rule = r.rules?.[0];
  const parts = [];
  if (l) parts.push(`${l.expert} ${l.score.toFixed(2)}`);
  parts.push(rule ? `rule ${rule.expert}` : 'no rule');
  return parts.join(' · ');
}
function routePanel(r) {
  if (!r) return '';
  const maxS = Math.max(...(r.learned || []).map(x => x.score), 0.0001);
  return `<div class="two" style="display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:10px">
    <div style="border:1px solid var(--line);border-radius:10px;padding:12px 14px;display:flex;flex-direction:column;gap:10px">
      <div style="display:flex;justify-content:space-between"><span class="lbl" style="font-size:10px">Learned router</span><span class="note">tf-idf + logreg · ${r.known_terms} known terms</span></div>
      ${(r.learned || []).map((x, i) => `<div style="display:grid;grid-template-columns:86px minmax(0,1fr) 40px;gap:10px;align-items:center"><span class="mono" style="font-size:12.5px">${esc(x.expert)}</span><div style="height:5px;background:var(--raise);border-radius:1px;overflow:hidden"><div style="height:100%;width:${x.score / maxS * 100}%;background:${i ? 'var(--muted)' : 'var(--accent)'}"></div></div><span class="mono" style="font-size:12.5px;text-align:right">${x.score.toFixed(2)}</span></div>`).join('') || `<span class="mono muted" style="font-size:12px">${r.router_present ? 'No prompt' : 'Router weights missing · run manimgpt train router'}</span>`}
    </div>
    <div style="border:1px solid var(--line);border-radius:10px;padding:12px 14px;display:flex;flex-direction:column;gap:10px">
      <div style="display:flex;justify-content:space-between"><span class="lbl" style="font-size:10px">Keyword rules</span><span class="note">ordered · no scores</span></div>
      ${(r.rules || []).map(x => `<div style="display:grid;grid-template-columns:86px minmax(0,1fr) auto;gap:10px;align-items:center"><span class="mono" style="font-size:12.5px">${esc(x.expert)}</span><span class="mono muted" style="font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">“${esc(x.keyword)}”</span><span class="note">rule ${x.order}</span></div>`).join('') || '<span class="mono muted" style="font-size:12px;line-height:1.4">No rule matched · falls back to manim-api</span>'}
    </div>
    <div style="grid-column:1/-1;font:400 11.5px/1.5 var(--sans);color:var(--dim)">Informational. Studio generates with the base model; routing and adapters are research comparisons (see Evaluation).</div>
  </div>`;
}
function counterpart(c) {
  if (!c?.id || !c.prompt || c.decision || c.recode) return null;
  return S.history.find(h => h.id !== c.id && h.prompt === c.prompt && h.variant !== c.variant && ['baseline', 'improved'].includes(h.variant) && h.state !== 'fail') || null;
}
function comparisonLines(c, other) {
  const draft = S.diffWith;
  if (!other || draft?.id !== other.id) return null;
  const [base, improved] = c.variant === 'baseline' ? [c.source, draft.source] : [draft.source, c.source];
  return diffLines((base || '').split('\n'), (improved || '').split('\n'));
}
function outputPanel(c) {
  const streaming = c.state === 'streaming' || c.state === 'loading' || c.state === 'queued';
  if (!c.raw && c.source == null) return '';
  const other = counterpart(c);
  const tabs = (c.decision && c.source != null) || (c.recode && !c.raw) ? [] : [['raw', 'Raw reply']];
  if (c.source != null) tabs.push(['source', c.decision ? 'Scene source' : 'Extracted source']);
  if (c.recode?.changed) tabs.push(['changes', 'Changes']);
  if (other) tabs.push(['diff', `Diff · baseline → improved`]);
  let tab = tabs.some(t => t[0] === S.outTab) ? S.outTab : tabs[tabs.length > 1 ? 1 : 0][0];
  if (streaming) tab = 'raw';
  let lines;
  if (tab === 'diff') {
    lines = comparisonLines(c, other);
  } else {
    const text = tab === 'changes' ? c.recode.diff : tab === 'source' ? c.source : c.raw;
    lines = (text || '').replace(/\n$/, '').split('\n').map(t => ({ t }));
  }
  const ch = c.checks;
  const checks = [];
  if (ch) {
    checks.push([ch.syntax_valid ? 'var(--pass)' : 'var(--fail)', 'Syntax', ch.syntax_valid ? '✓' : '✗']);
    checks.push([ch.manim_import_declared ? 'var(--pass)' : 'var(--fail)', 'Manim import', ch.manim_import_declared ? '✓' : '✗']);
    checks.push([ch.scene_classes?.length ? 'var(--pass)' : 'var(--fail)', ch.scene_classes?.length ? `Scene ${ch.scene_classes.join(', ')}` : 'No Scene class', ch.scene_classes?.length ? '✓' : '✗']);
    if (!c.decision) checks.push(c.tokenLimit ? ['var(--warn)', 'Token limit hit', '!'] : ['var(--muted)', 'Within token limit', '✓']);
    if (ch.error) checks.push(['var(--fail)', ch.error, '']);
  }
  const tm = c.timing || {};
  return `<div style="border:1px solid var(--line);border-radius:10px;overflow:hidden;background:var(--panel)">
    <div style="display:flex;align-items:center;gap:2px;padding:0 8px 0 6px;height:38px;border-bottom:1px solid var(--line)">
      ${tabs.map(([k, l]) => `<button class="tab${tab === k ? ' on' : ''}" data-act="out-tab" data-arg="${k}" ${streaming && k !== 'raw' ? 'disabled' : ''}>${l}</button>`).join('')}
      <span style="margin-left:auto" class="note">${tab === 'raw' ? 'model reply' : tab === 'changes' ? 'source diff' : 'python'}</span>
      <button class="copy" style="margin-left:8px;height:24px;padding:0 8px" data-act="copy-text" data-arg="${tab}" ${lines ? '' : 'disabled'}>COPY</button>
    </div>
    <div class="code">${lines ? codeLines(lines, streaming) : '<div class="skeleton">Loading comparison…</div>'}</div>
    ${ch ? `<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;padding:10px 12px;border-top:1px solid var(--line)">${checks.map(([col, l, m]) => `<span class="check" style="--c:${col}" title="${esc(l)}">${esc(l.length > 70 ? l.slice(0, 70) + '…' : l)} <b>${m}</b></span>`).join('')}<span class="note" style="margin-left:auto">static checks · nothing executed</span></div>` : ''}
  </div>
  ${c.state === 'done' ? `<div style="display:flex;flex-wrap:wrap;gap:6px 16px;font:400 11px/1 var(--mono);color:var(--dim)">
    <span>prompt eval <span class="muted">${tm.prompt_ms != null ? fmt(tm.prompt_ms) + ' ms' : '—'}</span></span>
    <span><span class="muted">${fx(tm.tokens_per_second, 1)}</span> tok/s</span>
    <span>wall <span class="muted">${dur(tm.wall_seconds)}</span></span>
    ${tm.input_tokens == null ? '' : `<span title="${tm.context_tokens ? fmt(tm.context_tokens) + ' context tokens' : ''}">prompt <span class="muted">${fmt(tm.input_tokens)}</span> tok</span>`}
    ${tm.completion_tokens == null ? '' : `<span>output <span class="muted">${fmt(tm.completion_tokens)}${tm.max_tokens ? ' / ' + fmt(tm.max_tokens) : ''}</span> tok</span>`}
    <span>run <button class="link mono" style="font-size:11px" data-act="go-run" data-arg="${esc(c.id)}">${esc(c.id)}</button></span></div>` : ''}`;
}
function renderBar(c) {
  if (c.state !== 'done' || (c.decision && !c.source)) return '';
  if (c.tokenLimit && c.variant !== 'recode') {
    return `<div class="banner" style="--c:var(--warn)"><div style="flex:1"><strong>Draft reached its output budget</strong><div>${c.budget === 'long' ? 'Try reducing the number of beats in this scene.' : 'Use the Long budget or revise the request.'}</div></div>${c.budget !== 'long' ? '<button class="btn" data-act="retry-long">Retry with Long budget</button>' : '<button class="btn" data-act="revise-request">Edit request</button>'}</div>`;
  }
  const issue = c.renderIssues?.join(' ') || (c.tokenLimit ? 'This draft ended at the token limit.' : '');
  if (issue) return `<div class="banner" style="--c:var(--warn)"><div style="flex:1"><strong>Scene needs a fix</strong><div>${esc(issue)}</div></div>${c.verifiedAvailable ? '<button class="btn" data-act="try-verified">Generate Verified scene</button>' : '<button class="btn" data-act="revise-request">Edit request</button>'}</div>`;
  const ok = c.checks?.syntax_valid && c.checks?.scene_classes?.length && c.source;
  const approved = c.sha && S.approvals[c.sha];
  const rendering = S.player?.state === 'rendering';
  let note, enabled = false, request = false, col = 'var(--line)';
  if (!ok) note = 'Static checks failed, so there is no complete scene to render.';
  else if (rendering) note = 'A render is in progress.';
  else if (approved) { enabled = !busyJob(); note = `Approved for sha256 ${shortSha(c.sha)} · ${approved}. Any change to the source needs a new approval.`; col = 'color-mix(in srgb,var(--pass) 40%,transparent)'; }
  else { note = 'Review and approve this exact source before running it.'; request = true; col = 'color-mix(in srgb,var(--warn) 40%,transparent)'; }
  return `<div style="display:flex;align-items:center;gap:12px;padding:10px 10px 10px 12px;border:1px solid ${col};border-radius:10px;background:var(--panel)">
    <button data-act="render-approved" ${enabled ? '' : 'disabled'} style="flex:none;height:30px;padding:0 12px;border:1px solid ${enabled ? 'var(--accent)' : 'var(--line2)'};background:${enabled ? 'var(--accent)' : 'transparent'};color:${enabled ? 'var(--on-accent)' : 'var(--dim)'};border-radius:7px;font:600 12.5px/1 var(--sans)">▶ Render</button>
    <span style="flex:1;font:400 12.5px/1.45 var(--sans);color:var(--muted)">${esc(note)}</span>
    ${ok && !rendering ? `<select data-input="render-quality" data-value="${S.renderQuality}" aria-label="Render quality"><option value="preview">Preview</option><option value="layout">Layout review</option><option value="720p">720p</option></select>` : ''}
    ${request && !rendering ? '<button class="btn" style="height:30px;padding:0 12px" data-act="open-approval">Request approval…</button>' : ''}
  </div>`;
}
function mediaUrl(path) {
  return path ? `/media/${path.split('/').map(encodeURIComponent).join('/')}?t=${encodeURIComponent(TOKEN)}` : '';
}
function localReviewView(p) {
  if (!p.audit) return '';
  const a = p.audit, issues = a.issues || [], frames = a.frames || [];
  const compare = p.comparison;
  const status = p.release === 'checked' ? 'Final · automatic checks passed' : p.release === 'reviewed' ? 'Final · manually reviewed' : 'Draft';
  const detail = a.status === 'passed' ? 'Local visual checks passed' :
    a.status === 'findings' ? 'Local visual findings' : 'Local coverage is incomplete';
  const thumbnail = (path, label) => path ?
    `<figure style="margin:0"><img src="${esc(mediaUrl(path))}" alt="${esc(label)}" style="max-width:180px;width:100%"><figcaption>${esc(label)}</figcaption></figure>` : '';
  const manual = p.quality === '720p' && p.release === 'draft';
  const timeline = a.timeline;
  const canRemember = compare?.family === 'vector_addition' ? compare.verified :
    compare?.offset === 'serial_fade' ? timeline?.complete : a.coverage === 'checked';
  const seconds = n => Number(n).toFixed(2);
  return `<section class="vision-review">
    <div class="vision-review-head"><strong>${esc(detail)}</strong><span class="mono muted">${esc(status)}</span></div>
    ${a.error ? `<div class="note">${esc(a.error)}</div>` : ''}
    ${timeline?.complete ? `<div class="note">Measured ${seconds(timeline.opening_dark_s)} s of near-black frames at the opening.</div>` : ''}
    ${frames.length ? `<div class="vision-frame-strip">${frames.map(f => `<button class="vision-frame" data-act="seek-to" data-arg="${Number(f.timestamp_s)}"><img src="${esc(mediaUrl(f.media))}" alt="${esc(f.step)}"><span>${clock(Number(f.timestamp_s))} · ${esc(f.step)}</span></button>`).join('')}</div>` : ''}
    ${issues.map(issue => `<div class="vision-issue"><div class="vision-issue-text">
      <button class="link" data-act="seek-to" data-arg="${Number(issue.timestamp_s)}">${Number(issue.timestamp_s).toFixed(2)} s · ${esc(issue.step)}</button>
      <strong>${esc(issue.detail)}</strong><span class="muted">${esc((issue.labels?.filter(Boolean).length ? issue.labels : issue.objects).join(', '))}</span>
      ${(issue.intervals || []).slice(0, 5).map(span => `<button class="link" data-act="seek-to" data-arg="${Number(span.start_s)}">${seconds(span.start_s)}–${seconds(span.end_s)} s</button>`).join('')}
      <button class="btn" data-act="visual-repair" data-arg="${esc(issue.id)}" ${p.visualPending ? 'disabled' : ''}>Fix this defect</button>
      ${manual && issue.severity === 'high' ? `<button class="btn" aria-pressed="${Boolean(p.dismissed[issue.id])}" data-act="visual-dismiss" data-arg="${esc(issue.id)}">${p.dismissed[issue.id] ? 'False finding marked' : 'Mark as false finding'}</button>` : ''}
    </div></div>`).join('')}
    ${compare ? `<div class="vision-review-head">${thumbnail(compare.before_media, compare.before_time == null ? 'Before' : `Before · ${seconds(compare.before_time)} s`)}${thumbnail(compare.after_media, compare.after_time == null ? 'After' : `After · ${seconds(compare.after_time)} s`)}</div>
      ${compare.offset != null && canRemember && !p.rule ? `<button class="btn" data-act="visual-confirm" ${p.visualPending ? 'disabled' : ''}>Remember verified correction</button>` : ''}
      ${p.rule ? `<button class="btn" data-act="visual-toggle" ${p.visualPending ? 'disabled' : ''}>${p.rule.enabled ? 'Disable remembered rule' : 'Enable remembered rule'}</button>` : ''}` : ''}
    ${manual ? `<label for="visualReason">Manual review and reasons for dismissals</label>
      <textarea id="visualReason" data-input="visual-reason" maxlength="1000">${esc(p.visualReason || '')}</textarea>
      <button class="btn" data-act="visual-release" ${p.visualPending ? 'disabled' : ''}>Confirm final clip</button>` : ''}
  </section>`;
}
function playerView(p) {
  const elapsed = (Date.now() - p.started) / 1000;
  const src = mediaUrl(p.video);
  const kindLabel = p.kind === 'render-fixture' ? 'trusted fixture' : 'approved render';
  const review = p.review;
  const reviewView = !review || review.status === 'disabled' ? '' : (() => {
    const status = review.status;
    const frames = review.frames || [];
    const frameUrl = frame => frame.media ? `/media/${frame.media.split('/').map(encodeURIComponent).join('/')}?t=${encodeURIComponent(TOKEN)}` : '';
    const timeLabel = seconds => `${Math.floor(Number(seconds) / 60)}:${String(Math.floor(Number(seconds) % 60)).padStart(2, '0')}.${String(Math.floor(Number(seconds) * 100) % 100).padStart(2, '0')}`;
    if (status !== 'analyzed') {
      const title = status === 'quota_exhausted' ? 'MiniMax usage limit reached' : status === 'disabled' ? 'Vision Critic is disabled' : 'Vision Critic could not finish';
      const detail = status === 'quota_exhausted' ? 'Frames were split and saved. The API key was accepted, but this MiniMax subscription has no remaining usage for analysis.' : (review.error || status);
      return `<div class="box" style="--c:var(--warn)"><strong>${esc(title)}</strong><div style="margin-top:4px">${esc(detail)}</div>${frames.length ? `<div class="vision-frames">${frames.map(f => `<button class="vision-frame" data-act="seek-to" data-arg="${Number(f.timestamp_s)}" title="Jump to ${timeLabel(f.timestamp_s)}"><img src="${esc(frameUrl(f))}" alt="Frame ${Number(f.index)} at ${timeLabel(f.timestamp_s)}"><span>Frame ${Number(f.index)} · ${timeLabel(f.timestamp_s)}</span></button>`).join('')}</div>` : ''}</div>`;
    }
    const issues = review.issues || [];
    const byFrame = new Map(frames.map(f => [Number(f.index), f]));
    const issueCards = issues.length ? issues.map(issue => {
      const frame = byFrame.get(Number(issue.frame));
      const img = frame && frameUrl(frame);
      const grounding = issue.grounding === 'supported' ? 'Local evidence agrees' :
        issue.grounding === 'contradicted' ? 'Local evidence contradicts this claim' : 'Needs review';
      const severityColor = issue.grounding === 'supported' && issue.severity === 'high' ? 'var(--fail)' : 'var(--muted)';
      return `<article class="vision-issue"><button class="vision-frame" data-act="seek-to" data-arg="${Number(issue.timestamp_s)}" title="Jump to ${timeLabel(issue.timestamp_s)}">${img ? `<img src="${esc(img)}" alt="Frame ${Number(issue.frame)} referenced by this finding">` : ''}<span>Frame ${Number(issue.frame)} · ${timeLabel(issue.timestamp_s)}</span></button><div class="vision-issue-text"><span class="chip" style="--c:${severityColor}">${esc(grounding)}</span><strong>${esc(issue.defect)}</strong><span class="muted">${esc(issue.local_evidence || issue.evidence)}</span>${issue.grounding !== 'contradicted' && issue.suggestion ? `<span><b>Suggested visual fix</b> ${esc(issue.suggestion)}</span>` : ''}</div></article>`;
    }).join('') : '<div class="muted" style="font-size:12px">No visible defects were found in the sampled frames.</div>';
    return `<section class="vision-review"><div class="vision-review-head"><span class="lbl">Vision Critic · ${frames.length} sampled frames</span><span class="mono muted" style="font-size:10px">${esc(review.model || 'MiniMax-M3')}</span></div>${review.summary ? `<div class="vision-summary"><div class="lbl-dim">Model summary · unverified</div>${esc(review.summary)}</div>` : ''}<div class="vision-frame-strip">${frames.map(f => `<button class="vision-frame" data-act="seek-to" data-arg="${Number(f.timestamp_s)}" title="Jump to ${timeLabel(f.timestamp_s)}"><img src="${esc(frameUrl(f))}" alt="Frame ${Number(f.index)} at ${timeLabel(f.timestamp_s)}"><span>Frame ${Number(f.index)} · ${timeLabel(f.timestamp_s)}</span></button>`).join('')}</div><div class="vision-findings"><div class="lbl-dim">Visual findings · ${issues.length}</div>${issueCards}</div><div class="vision-feedback"><label for="visionFeedback" class="lbl-dim">Correct the critic to guide future reviews</label><textarea id="visionFeedback" data-input="vision-feedback" maxlength="1000" placeholder="Example: the label is readable at full size; this is not a defect." ${p.feedbackSaved ? 'disabled' : ''}>${esc(p.feedbackText || '')}</textarea><div style="display:flex;align-items:center;gap:10px"><button class="btn" data-act="send-critic-feedback" ${p.feedbackSaved || p.feedbackPending || !p.feedbackText?.trim() ? 'disabled' : ''}>${p.feedbackPending ? 'Saving…' : p.feedbackSaved ? 'Correction saved' : 'Save correction'}</button><span class="note">Saved locally and included in later reviews.</span></div></div></section>`;
  })();
  return `<div style="display:flex;gap:14px;align-items:flex-start">
    <div style="flex:none;width:28px;height:28px;border:1px solid var(--line2);border-radius:50%;display:grid;place-items:center;font:600 10px/1 var(--mono);color:${p.state === 'failed' ? 'var(--fail)' : 'var(--pass)'}">▶</div>
    <div style="flex:1;min-width:0;display:flex;flex-direction:column;gap:10px">
      <div style="display:flex;align-items:center;gap:8px;min-height:28px;flex-wrap:wrap"><span class="mono muted" style="font-size:12px">${kindLabel}</span><span class="mono" style="font-size:12px">${esc(p.label)}</span>${p.renderRun ? `<button class="link mono" style="font-size:11px" data-act="go-run" data-arg="${esc(p.renderRun)}">${esc(p.renderRun)}</button>` : ''}${p.state === 'ready' && src ? `<a class="link mono" style="font-size:11px" href="${esc(src)}" download="${esc(p.label)}.mp4">${p.release === 'draft' ? 'Download draft MP4' : 'Download MP4'}</a>` : ''}</div>
      <div style="max-width:560px;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:var(--panel)">
        <div style="aspect-ratio:16/9;position:relative;background:repeating-linear-gradient(135deg,var(--panel2) 0 7px,var(--bg) 7px 14px)">
          ${p.state === 'rendering' ? `<div style="position:absolute;inset:0;display:flex;flex-direction:column;justify-content:center;gap:10px;padding:24px 32px"><span class="mono" style="font-size:12px;color:var(--accent-ink)">rendering in the Job Object worker · ${dur(elapsed)}</span><div class="indet"></div><span class="note">${esc(p.phase || '')}</span></div>` : ''}
          ${p.state === 'failed' ? `<div style="position:absolute;inset:0;display:flex;flex-direction:column;justify-content:center;gap:8px;padding:24px 28px;background:var(--panel)"><span style="font:600 13px/1.3 var(--sans);color:var(--fail)">Render failed</span><span class="mono muted" style="font-size:11.5px;line-height:1.5;word-break:break-word">${esc(p.error || '')}</span>${p.kind === 'render-approved' && S.chat?.verifiedAvailable ? '<button class="btn" data-act="try-verified">Generate Verified scene</button>' : ''}</div>` : ''}
          ${p.state === 'ready' ? `<video id="mgVideo" data-key="${esc(src)}" src="${src}" preload="auto" playsinline style="position:absolute;inset:0;width:100%;height:100%;background:#000"></video>` : ''}
        </div>
        <div style="display:flex;align-items:center;gap:10px;padding:8px 10px;border-top:1px solid var(--line)">
          <button id="mgPlay" data-act="play" ${p.state === 'ready' ? '' : 'disabled'} style="width:30px;height:26px;flex:none;border:1px solid var(--line2);background:var(--panel2);border-radius:6px;font:600 10px/1 var(--sans)">${p.playing ? '❚❚' : '▶'}</button>
          <div data-act="seek" style="flex:1;height:16px;display:flex;align-items:center;cursor:pointer"><div style="position:relative;width:100%;height:3px;background:var(--raise);border-radius:2px"><div id="mgSeek" style="position:absolute;left:0;top:0;bottom:0;width:${(p.pos || 0) * 100}%;background:var(--accent);border-radius:2px"></div></div></div>
          <span id="mgTime" class="mono muted" style="font-size:11px;white-space:nowrap">${p.time || '0:00 / 0:00'}</span>
        </div>
      </div>
      ${localReviewView(p)}
      ${reviewView}
    </div>
  </div>`;
}
function studio() {
  const c = S.chat, models = (S.host?.models || []).filter(m => m.status === 'inference');
  const verified = S.variant === 'verified';
  const composed = S.variant === 'composed';
  const suggestions = composed ? [
    'Show planar vector addition for u=(2,1) and v=(1,2).',
    'Animate a secant becoming a tangent for f(x)=x^2 at x=1, then show 4 left Riemann rectangles on [0, 2] on the same axes.',
    'Show 6 midpoint Riemann rectangles for f(x)=-x^3 on [-1, 2].',
  ] : verified ? VERIFIED_SUGGESTIONS : SUGGESTIONS;
  const cur = models.find(m => m.name === (S.model || S.host?.default_model));
  const dec = S.host?.decoding?.budgets?.[S.budget] || S.host?.decoding || {};
  const generating = genActive();
  const block = sendBlock();
  const canSend = generating || (S.draft.trim() && !block);
  const gs = c ? genStatus(c) : null;
  const pv = S.preview;
  let thread = '';
  if (!c && !S.player) {
    thread = `<div style="min-height:52vh;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:20px;text-align:center">
      <div style="font:600 26px/1.2 var(--sans);letter-spacing:-.02em">What should we animate?</div>
      <div style="font:400 13px/1.5 var(--sans);color:var(--muted)">${composed ? 'Combine a tangent and Riemann rectangles on one power-function graph.' : verified ? 'Choose a supported construction to get a checked scene plan.' : 'Generates Manim CE code locally. Nothing runs until you approve it.'}</div>
      <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;width:100%;max-width:620px">${suggestions.map(s => `<button data-act="suggest" data-arg="${esc(s)}" style="text-align:left;padding:12px 14px;border:1px solid var(--line);background:var(--panel);border-radius:10px;font:400 13px/1.45 var(--sans)">${esc(s)}</button>`).join('')}</div>
    </div>`;
  }
  if (c) {
    const info = (c.state === 'error' || c.state === 'stopped') ? errorInfo(c) : c.state === 'queued' ? ['Queued · waiting for the heavy-work lock', c.phase || '', 'Cancel', 'cancel-gen'] : null;
    const bannerC = c.state === 'queued' ? 'var(--warn)' : c.state === 'stopped' ? 'var(--muted)' : 'var(--fail)';
    thread += `${c.prompt ? `<div style="align-self:flex-end;max-width:78%;padding:11px 15px;background:var(--raise);border-radius:16px;font:400 14.5px/1.55 var(--sans);white-space:pre-wrap;word-break:break-word">${esc(c.prompt)}</div>` : ''}
    <div style="display:flex;gap:14px;align-items:flex-start">
      <div style="flex:none;width:28px;height:28px;border:1px solid var(--line2);border-radius:50%;display:grid;place-items:center;font:600 10px/1 var(--mono);color:var(--accent-ink)">M/</div>
      <div style="flex:1;min-width:0;display:flex;flex-direction:column;gap:12px">
        <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;min-height:28px">
          <span class="mono muted" style="font-size:12px">${[c.model, c.variant].filter(Boolean).map(esc).join(' · ')}</span>
          ${c.prompt && !['verified', 'composed'].includes(c.variant) ? `<button data-act="toggle-route" title="Prompt-router decision (informational)" style="display:inline-flex;align-items:center;gap:7px;height:24px;padding:0 9px;border:1px solid var(--line);background:transparent;border-radius:12px;white-space:nowrap;font:400 11.5px/1 var(--mono);color:var(--muted)"><span class="dim">router</span>${esc(routeSummary(c.route))}<span class="dim">${S.routeOpen ? '▴' : '▾'}</span></button>` : ''}
          <span style="display:inline-flex;align-items:center;gap:6px;font:400 11.5px/1 var(--mono);color:var(--muted)">${led(gs[0], gs[1])}${esc(gs[2])}</span>
          ${generating ? '<button class="btn" style="height:24px;padding:0 9px;font-size:11.5px" data-act="cancel-gen">Stop</button>' : ''}
        </div>
        ${S.routeOpen ? routePanel(c.route) : ''}
        ${info ? `<div class="banner" style="--c:${bannerC}">${led(bannerC, c.state === 'queued')}<div style="flex:1;display:flex;flex-direction:column;gap:5px;min-width:0"><span style="font:600 13.5px/1.35 var(--sans)">${esc(info[0])}</span><span class="mono muted" style="font-size:12px;line-height:1.55;word-break:break-word;white-space:pre-wrap">${esc(info[1])}</span></div><button class="btn" style="height:30px;padding:0 12px;background:var(--panel)" data-act="${info[3]}">${info[2]}</button></div>` : ''}
        ${c.state === 'loading' ? '<div class="indet" style="max-width:240px"></div>' : ''}
        ${c.decision ? `<div role="status">${esc(c.decision.reason)}</div>${c.decision.facts ? `<details><summary>Checked scene plan</summary><pre>${esc(JSON.stringify(c.decision.ir ? { plan: c.decision.ir, facts: c.decision.facts } : c.decision.facts, null, 2))}</pre></details>` : '<button class="btn" data-act="revise-request">Edit request</button>'}` : ''}
        ${c.decision?.ir?.family === 'vector_addition' ? `<div style="display:flex;gap:6px;flex-wrap:wrap">
          ${[['head_to_tail', 'Head to tail'], ['parallelogram', 'Parallelogram'], ['two_routes', 'Two routes']].map(([value, label]) =>
            `<button class="btn" data-act="storyboard-approach" data-arg="${value}" aria-pressed="${c.decision.ir.approach === value}" ${genActive() || busyJob() ? 'disabled' : ''}>${label}</button>`).join('')}
        </div>` : ''}
        ${c.recode ? `<div role="status">${c.recode.notes.length ? c.recode.notes.map(note => `<div>${esc(note)}</div>`).join('') : c.recode.method === 'fix' ? 'No recognized compatibility fix was needed. Review the scene or rewrite selected lines.' : 'Source checked. Review the scene before rendering.'}</div>` : ''}
        ${c.visualRules?.length ? `<div class="note">Applied visual rules · ${c.visualRules.map(rule =>
          `<span>${esc(rule.role.replaceAll('_', ' '))} ${rule.enabled ? `<button class="link" data-act="visual-disable-applied" data-arg="${esc(rule.id)}">Disable for future scenes</button>` : '(disabled for future scenes)'}</span>`).join(' ')}</div>` : ''}
        ${c.techniques?.length ? `<details data-key="techniques-${esc(c.id)}"><summary>Manim techniques</summary>${c.techniques.map(card => `<p><strong>${esc(card.title)}</strong><br>${esc(card.beats)} ${esc(card.api)}</p>`).join('')}</details>` : ''}
        ${outputPanel(c)}
        ${c.source ? '<div><button class="btn" data-act="recode-open" data-arg="current">Recode this scene</button></div>' : ''}
        ${renderBar(c)}
      </div>
    </div>`;
  }
  if (S.player) thread += playerView(S.player);
  const fx_ = S.fixtures;
  const tok = Math.max(0, Math.round(S.draft.length / 3.6));
  return `<main class="studio">
  <div style="height:52px;flex:none;display:flex;align-items:center;gap:12px;padding:0 16px;position:relative">
    ${verified ? '<span class="muted" style="padding:0 10px">Verified scene planner</span>' : `<button data-act="model-menu" style="height:34px;display:flex;align-items:center;gap:8px;padding:0 10px;border:0;background:transparent;border-radius:8px">
      <span style="font:600 14px/1 var(--sans)">${esc(cur?.name || S.model || 'model')}</span>
      <span class="mono dim" style="font-size:11px">${cur ? `${esc(cur.quantization)} · ${bytes(cur.size_bytes)}` : ''}</span>
      ${cur && !cur.present ? '<span class="chip" style="--c:var(--fail)">MISSING</span>' : ''}
      <span class="muted" style="font-size:11px">▾</span>
    </button>`}
    ${!verified && S.modelMenu ? `<div class="menu" style="top:48px;left:16px;width:340px">${models.map(m => `<button class="opt" data-act="pick-model" data-arg="${esc(m.name)}" ${m.present ? '' : 'disabled'}>
        <span style="flex:1;display:flex;flex-direction:column;gap:5px"><span class="mono" style="font-size:13px">${esc(m.name)}</span><span class="mono" style="font-size:11px;color:${m.present ? 'var(--dim)' : 'var(--fail)'}">${esc(m.quantization)} · ${bytes(m.size_bytes)}${m.present ? '' : ' · file missing · scripts/fetch.py'}${m.default ? ' · default' : ''}</span></span>
        <span style="font:600 13px/1 var(--sans);color:var(--accent-ink)">${m.name === (S.model || S.host?.default_model) ? '✓' : ''}</span></button>`).join('') || '<div class="skeleton">No inference models registered</div>'}</div>` : ''}
    <div style="flex:1"></div>
    <button data-act="palette" style="height:32px;display:flex;align-items:center;gap:10px;padding:0 8px 0 12px;border:1px solid var(--line);background:transparent;border-radius:8px;color:var(--dim);font:400 12.5px/1 var(--sans)"><span>Search</span><kbd>${MOD}</kbd></button>
  </div>
  <div id="thread" style="flex:1;overflow:auto;min-height:0">
    <div style="max-width:800px;margin:0 auto;padding:12px 28px 32px;display:flex;flex-direction:column;gap:24px">${thread}</div>
  </div>
  <div style="flex:none;padding:0 28px 18px">
    <div style="max-width:744px;margin:0 auto;display:flex;flex-direction:column;gap:8px;position:relative">
      ${S.fixMenu ? `<div class="menu" style="bottom:calc(100% + 8px);left:0;width:360px;max-height:360px;overflow:auto">
        <div class="lbl-dim" style="padding:8px 10px 6px">Trusted fixtures · render directly</div>
        ${fx_ == null ? '<div class="skeleton">Loading…</div>' : fx_.map(f => `<button class="opt" style="flex-direction:column;align-items:flex-start;gap:5px;padding:9px 10px" data-act="render-fixture" data-arg="${esc(f.id)}" ${busyJob() ? 'disabled' : ''}><span class="mono" style="font-size:12.5px">${esc(f.id)}</span><span class="mono dim" style="font-size:10.5px">${esc(f.topic)} · ${esc(f.family)} · ${esc(f.split)}</span></button>`).join('')}
      </div>` : ''}
      <div style="border:1px solid var(--line2);border-radius:18px;background:var(--panel);box-shadow:0 8px 30px rgba(0,0,0,.18);overflow:hidden">
        ${!verified && pv && S.draft.trim() ? `<div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px 14px;padding:10px 16px 0;font:400 11.5px/1 var(--mono);color:var(--muted)">
          <span class="dim">learned</span>${(pv.learned || []).map(x => `<span><span style="color:var(--text)">${esc(x.expert)}</span> ${x.score.toFixed(2)}</span>`).join('') || '<span>—</span>'}
          <span style="color:var(--line2)">|</span><span class="dim">rules</span>${(pv.rules || []).map(x => `<span style="color:var(--text)">${esc(x.expert)}</span>`).join('') || '<span>no match</span>'}
        </div>` : ''}
        <textarea id="composer" data-input="draft" rows="2" placeholder="Describe a Manim animation…" aria-label="Prompt" style="width:100%;display:block;resize:none;min-height:56px;max-height:200px;padding:12px 16px 4px;background:transparent;border:0;outline:0;font:400 15px/1.5 var(--sans);color:var(--text)">${esc(S.draft)}</textarea>
        ${verified || composed ? '' : `<div style="display:flex;align-items:center;flex-wrap:wrap;gap:8px;padding:2px 10px 4px">${budgetPicker()}<span class="mono dim" style="font-size:11px">≈${fmt(tok)} prompt tok · ${fmt(dec.context_tokens)} context · ${fmt(dec.max_tokens)} output max</span></div>`}
        <div style="display:flex;align-items:center;gap:8px;padding:6px 8px 8px 10px">
          ${seg([{ v: 'baseline', l: 'baseline', on: S.variant === 'baseline' }, { v: 'improved', l: 'improved', on: S.variant === 'improved' }, { v: 'verified', l: 'Verified', on: verified }, { v: 'composed', l: 'Composed preview', on: composed }], 'variant', 'mono')}
          <button data-act="fix-menu" style="height:30px;padding:0 10px;border:1px solid var(--line);background:${S.fixMenu ? 'var(--raise)' : 'transparent'};border-radius:8px;font:500 12px/1 var(--sans);color:var(--muted)">Fixtures</button>
          <button class="btn" data-act="recode-open" style="height:30px;padding:0 10px">Recode</button>
          <div style="flex:1"></div>
          <button data-act="send" ${canSend ? '' : 'disabled'} title="${esc(generating ? 'Stop generation' : block || 'Generate (Enter)')}" style="width:34px;height:34px;border:0;border-radius:50%;background:${canSend ? (generating ? 'var(--text)' : 'var(--accent)') : 'var(--raise)'};color:${canSend ? 'var(--on-accent)' : 'var(--dim)'};font:700 15px/1 var(--sans);display:grid;place-items:center">${generating ? '■' : '↑'}</button>
        </div>
      </div>
      <div style="text-align:center;font:400 11px/1.4 var(--sans);color:var(--dim)">${block && !generating ? esc(block) + ' · ' : ''}Runs offline on this laptop. Generated code is never executed automatically.</div>
    </div>
  </div>
</main>`;
}

// ---------------------------------------------------------------- overview
function sparkPaths(vals, ymax) {
  if (vals.length < 2) return { line: '', area: '' };
  const n = 59, x0 = (60 - vals.length) / n * 1000;
  const pts = vals.map((v, i) => [x0 + i / n * 1000, 100 - Math.min(v / ymax, 1) * 100]);
  const line = pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join('');
  return { line, area: `${line}L${pts[pts.length - 1][0].toFixed(1)},100L${pts[0][0].toFixed(1)},100Z` };
}
function runsTable(rows, compact) {
  const cols = compact ? 'minmax(180px,1.6fr) 130px 110px 110px 150px' : 'minmax(180px,1.5fr) 120px 112px 50px 110px 100px 150px';
  const head = compact ? '' : `<div style="display:grid;grid-template-columns:${cols};gap:12px;padding:10px 16px;border-bottom:1px solid var(--line)" class="th"><span>Run ID</span><span>Kind</span><span>Status</span><span>Exit</span><span>Duration</span><span>Peak WS</span><span>Started</span></div>`;
  return head + rows.map(r => `<div class="row" data-act="go-run" data-arg="${esc(r.id)}" style="display:grid;grid-template-columns:${cols};gap:12px;align-items:center;padding:${compact ? 10 : 11}px 16px;border-bottom:1px solid var(--line);font:400 12.5px/1 var(--mono)">
    <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(r.id)}</span><span class="muted">${esc(r.kind)}</span><span>${chip(r.status)}</span>
    ${compact ? '' : `<span class="muted">${r.exit ?? '—'}</span>`}<span${compact ? ' class="muted"' : ''}>${dur(r.seconds)}</span>${compact ? '' : `<span class="muted">${r.peak_mib ? mib(r.peak_mib) : '—'}</span>`}<span class="dim">${stamp(r.started)}</span></div>`).join('');
}
function overview() {
  const av = S.ram?.available_mib, total = S.ram?.total_mib, z = zone(av), t = thresholds(), G = gaugeMax(av);
  const vals = S.spark, ymax = Math.max(G, ...vals.map(v => v * 1.05));
  const sp_ = sparkPaths(vals, ymax);
  const thr = [[t.preferred, 'preferred'], [t.minimum, 'minimum'], [t.emergency, 'emergency']];
  const lock = S.lock || {};
  const host = S.host;
  return `<main class="screen"><div class="wrap">
  ${title('System overview', `<span class="mono dim" style="font-size:11.5px;white-space:nowrap">local · cpu-only · ${host ? fmt(host.ram.total_mib) + ' MiB RAM' : ''}</span>`)}
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:16px">
    <div class="card">
      <div class="card-h"><span class="lbl">Memory · available</span><span style="display:inline-flex;align-items:center;gap:6px;font:500 11px/1 var(--mono);color:${z.c}">${led(z.c)}${z.l}</span></div>
      <div style="display:grid;grid-template-columns:150px minmax(0,1fr);gap:20px;padding:24px 16px 16px">
        <div style="position:relative;height:240px">
          <div style="position:absolute;left:0;top:0;bottom:0;width:52px;background:var(--raise);border:1px solid var(--line2);border-radius:4px;overflow:hidden"><div style="position:absolute;left:0;right:0;bottom:0;height:${Math.min(100, (av || 0) / G * 100)}%;background:${z.c};opacity:.85;transition:height .6s"></div></div>
          ${thr.map(([v, l]) => `<div style="position:absolute;left:0;width:64px;bottom:${v / G * 100}%;border-top:1px dashed var(--text);opacity:.7"></div><div style="position:absolute;left:70px;bottom:${v / G * 100}%;transform:translateY(50%);display:flex;flex-direction:column;gap:2px"><span class="mono" style="font-size:11px">${fmt(v)}</span><span style="font:400 10px/1 var(--sans);color:var(--dim)">${l}</span></div>`).join('')}
          <span class="mono dim" style="position:absolute;left:0;top:-14px;font-size:10px">${fmt(G)}</span>
        </div>
        <div style="display:flex;flex-direction:column;gap:14px;min-width:0">
          <div style="display:flex;align-items:baseline;gap:10px;flex-wrap:wrap"><span style="font:500 44px/1 var(--mono);letter-spacing:-.02em">${fmt(av)}</span><span style="font:400 14px/1 var(--sans);color:var(--muted)">MiB available</span></div>
          <div style="display:flex;flex-direction:column;gap:6px"><div style="height:6px;background:var(--raise);border-radius:2px;overflow:hidden"><div style="height:100%;width:${total ? (1 - av / total) * 100 : 0}%;background:var(--line2)"></div></div><span class="mono muted" style="font-size:11.5px">${total ? fmt(total - av) : '—'} in use of ${fmt(total)} MiB total</span></div>
          <div class="grid-bg" style="position:relative;height:120px;margin-top:6px;border:1px solid var(--line);border-radius:6px">
            <svg viewBox="0 0 1000 100" preserveAspectRatio="none" style="position:absolute;inset:0;width:100%;height:100%"><path d="${sp_.area}" fill="var(--accent)" style="opacity:.08"></path><path d="${sp_.line}" fill="none" stroke="var(--accent)" style="stroke-width:1.5;vector-effect:non-scaling-stroke"></path></svg>
            ${thr.map(([v]) => `<div style="position:absolute;left:0;right:0;top:${(1 - v / ymax) * 100}%;border-top:1px dashed var(--muted);opacity:.6"></div><span class="mono dim" style="position:absolute;right:6px;top:${(1 - v / ymax) * 100}%;transform:translateY(-120%);font-size:9.5px">${fmt(v)}</span>`).join('')}
          </div>
          <div style="display:flex;justify-content:space-between;font:400 10.5px/1 var(--mono);color:var(--dim)"><span>−${vals.length} s</span><span>min ${vals.length ? fmt(Math.min(...vals)) : '—'} · max ${vals.length ? fmt(Math.max(...vals)) : '—'}</span><span>now</span></div>
        </div>
      </div>
    </div>
    <div style="display:flex;flex-direction:column;gap:16px">
      <div class="card" style="padding:14px 16px;display:flex;flex-direction:column;gap:10px">
        <span class="lbl">Heavy-work lock</span>
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap"><span class="led${lock.held ? ' pulse' : ''}" style="--c:${lock.held ? 'var(--warn)' : 'var(--pass)'};width:10px;height:10px"></span><span style="font:600 18px/1 var(--mono);color:${lock.held ? 'var(--warn)' : 'var(--pass)'}">${lock.held ? 'HELD' : 'FREE'}</span><span class="mono" style="font-size:12.5px">${lock.held ? esc(lock.purpose || '') + ' · pid ' + lock.pid : ''}</span></div>
        <span style="font:400 12.5px/1.5 var(--sans);color:var(--muted)">${lock.held ? `Held for ${dur(Date.now() / 1000 - lock.started)}. Inference, rendering and training wait for it; new jobs queue or are refused.` : 'Inference, rendering and training share one lock, so only one heavy job uses RAM at a time.'}</span>
      </div>
      <div class="card" style="padding:14px 16px;display:flex;flex-direction:column;gap:10px">
        <span class="lbl">Host</span>
        <div class="kv" style="grid-template-columns:90px minmax(0,1fr)">
          <span class="k">CPU</span><span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(host?.host?.cpu)}">${esc((host?.host?.cpu || '…').replace(/\(R\)|\(TM\)|CPU|@.*$/g, '').replace(/\s+/g, ' ').trim())} · ${host?.backend?.threads ?? '–'} threads</span>
          <span class="k">Runtime</span><span style="display:flex;align-items:center;gap:7px">${led(host?.backend?.present ? 'var(--pass)' : 'var(--fail)')}llama.cpp ${esc(host?.backend?.release || '…')} · ${host?.backend?.present ? 'installed' : 'missing'}</span>
          <span class="k">Network</span><span style="display:flex;align-items:center;gap:7px"><span class="pill">OFFLINE</span>server --offline · UI 127.0.0.1</span>
        </div>
        <div style="border-top:1px solid var(--line);padding-top:10px;display:flex;flex-direction:column;gap:8px">
          ${(host?.models || []).map(m => `<div style="display:flex;align-items:center;gap:8px;font:400 12px/1.3 var(--mono)">${led(m.present ? 'var(--pass)' : 'var(--fail)')}<span style="flex:1">${esc(m.name)} <span class="dim">${esc(m.quantization)} · ${bytes(m.size_bytes)}</span></span><span style="color:${m.present ? 'var(--pass)' : 'var(--fail)'}">${m.present ? 'present' : 'missing'}</span></div>`).join('')}
        </div>
      </div>
    </div>
  </div>
  <div class="card" style="overflow-x:auto"><div style="min-width:720px">
    <div class="card-h"><span class="lbl">Recent runs</span><button class="link" data-act="go" data-arg="runs">All runs →</button></div>
    ${S.runs ? runsTable(S.runs.slice(0, 6), true) : loading('runs')}
  </div></div>
</div></main>`;
}

// ---------------------------------------------------------------- runs
function runsScreen() {
  const rows = S.runs || [];
  const filters = [['all', 'All'], ['RUNNING', 'Running'], ['PASSED', 'Passed'], ['BLOCKED', 'Blocked'], ['FAILED', 'Failed'], ['INCOMPLETE', 'Incomplete']];
  const shown = rows.filter(r => S.runFilter === 'all' || r.status === S.runFilter);
  let body;
  if (!S.runs) body = S.errors.runs ? errBox(S.errors.runs) : loading('runs');
  else if (!rows.length) body = `<div class="empty grid-bg"><div style="display:flex;flex-direction:column;align-items:center;gap:12px;max-width:460px"><span style="font:600 17px/1.3 var(--sans)">No runs yet</span><span style="font:400 13px/1.5 var(--sans);color:var(--muted)">Every CLI or UI job writes a folder under runs/. Start one from Train, or from the CLI:</span><span class="sha" style="height:30px;padding:0 4px 0 12px;font-size:12px">uv run manimgpt train domain --expert calculus ${copyBtn('uv run --offline --no-sync manimgpt train domain --expert calculus')}</span><button class="btn primary" data-act="go" data-arg="train">Open Train</button></div></div>`;
  else body = `<div class="card" style="overflow-x:auto"><div style="min-width:880px">${runsTable(shown)}${shown.length ? '' : '<div class="skeleton">No runs with this status</div>'}</div></div>`;
  return `<main class="screen"><div class="wrap">
  ${title('Runs', seg(filters.map(([v, l]) => ({ v, l, on: S.runFilter === v, n: v === 'all' ? rows.length : rows.filter(r => r.status === v).length })), 'run-filter'))}
  ${body}
</div></main>`;
}

// ---------------------------------------------------------------- run detail
function runDetail() {
  const d = S.run;
  if (!d) return `<main class="screen"><div class="wrap"><button class="link" style="color:var(--muted);align-self:flex-start" data-act="go" data-arg="runs">← Runs</button>${S.runErr ? errBox(S.runErr) : loading('run')}</div></main>`;
  const r = d.summary, [sc, pulse] = ST[r.status] || ['var(--muted)', false];
  const current = d.stages.find(s => s.state === 'running');
  const banner = {
    PASSED: ['Completed', `Exit 0 · ${d.stages.length ? d.stages.filter(s => s.state === 'done').length + ' stages completed' : 'all outputs written'}.`],
    RUNNING: ['Running', current ? `Stage ${current.name} (${current.worker})` : 'Starting…'],
    BLOCKED: ['Blocked at memory admission', d.error || 'The admission check found less free RAM than the peak stage needs, so nothing was loaded.'],
    FAILED: ['Failed', d.error || r.error || (d.stages.find(s => s.state === 'failed')?.error) || 'See the log tail below.'],
    INCOMPLETE: ['No final report', 'The process ended before writing its report (stopped, crashed, or the laptop slept). Partial outputs are listed below.'],
  }[r.status] || [r.status, ''];
  const total = d.stages.reduce((a, s) => a + (s.seconds || 0), 0) || 1;
  const gantt = d.stages.map((s, i) => {
    const fill = s.state === 'done' ? 'color-mix(in srgb,var(--accent) 14%,transparent)' : s.state === 'running' ? 'color-mix(in srgb,var(--accent) 24%,transparent)' : s.state === 'failed' ? 'color-mix(in srgb,var(--fail) 18%,transparent)' : 'var(--panel2)';
    const bd = s.state === 'failed' ? 'var(--fail)' : s.state === 'running' ? 'var(--accent)' : 'var(--line2)';
    return { ...s, i: i + 1, fill, bd, grow: Math.max((s.seconds || 0) / total, 0.05), stC: { done: 'var(--pass)', running: 'var(--accent-ink)', failed: 'var(--fail)', stopped: 'var(--warn)' }[s.state] || 'var(--muted)' };
  });
  const t = thresholds();
  const tr = d.trace, tEnd = Math.max(...tr.map(p => p.t), total, 1);
  const ymax = Math.max(2560, Math.ceil(Math.max(...tr.map(p => p.available_mib), 0) * 1.08 / 512) * 512);
  const line = tr.map((p, i) => `${i ? 'L' : 'M'}${(p.t / tEnd * 1000).toFixed(1)},${(100 - p.available_mib / ymax * 100).toFixed(1)}`).join('');
  const minP = tr.length ? tr.reduce((a, p) => p.available_mib < a.available_mib ? p : a) : null;
  const adm = d.admission;
  let admCard = '';
  if (adm) {
    const margin = adm.available_mib - adm.required_mib, ok = margin >= 0, c = ok ? 'var(--pass)' : 'var(--warn)', scale = Math.max(adm.available_mib, adm.required_mib) * 1.15;
    admCard = `<div class="card" style="display:flex;flex-direction:column">
      <div class="card-h"><span class="lbl">Admission budget</span><span class="mono" style="font-size:10.5px;font-weight:600;color:${c}">${ok ? 'ADMITTED' : 'BLOCKED'}</span></div>
      <div style="padding:16px;display:flex;flex-direction:column;gap:14px">
        <div class="kv"><span class="k">precision</span><span>${esc(adm.precision || '—')}</span><span class="k">mode</span><span>${esc(adm.mode || 'full-model')}</span><span class="k">required</span><span>${mib(adm.required_mib)}</span><span class="k">available</span><span>${mib(adm.available_mib)}</span><span class="k">margin</span><span style="color:${c}">${margin >= 0 ? '+' : '−'}${mib(Math.abs(margin))}</span></div>
        <div style="position:relative;height:12px;background:var(--raise);border-radius:2px;margin-top:4px"><div style="position:absolute;left:0;top:0;bottom:0;width:${adm.available_mib / scale * 100}%;background:${c};opacity:.55;border-radius:2px"></div><div style="position:absolute;top:-5px;bottom:-5px;left:${adm.required_mib / scale * 100}%;border-left:2px solid var(--text)"></div></div>
        <div style="display:flex;justify-content:space-between" class="note"><span>bar = available</span><span>line = required at peak</span></div>
        <div class="box" style="--c:${c};color:var(--text)">${ok ? `Admitted with ${mib(margin)} to spare at the peak stage.` : `Blocked: ${esc(adm.first_blocked_stage || 'a stage')} needs ${mib(adm.required_mib)}; ${mib(adm.available_mib)} was free.`}</div>
      </div></div>`;
  }
  const arts = S.allArts ? d.artifacts : d.artifacts.slice(0, 10);
  return `<main class="screen" style="padding-top:24px"><div class="wrap" style="gap:16px">
  <button class="link" style="color:var(--muted);align-self:flex-start" data-act="go" data-arg="runs">← Runs</button>
  <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap"><span style="font:500 22px/1.2 var(--mono);letter-spacing:-.01em">${esc(r.id)}</span>${copyBtn(r.id)}${chip(r.status, true)}${r.synthetic ? '<span class="chip" style="--c:var(--muted);border-style:dashed;height:22px">synthetic PyTorch reference</span>' : ''}</div>
  <div style="display:flex;flex-wrap:wrap;gap:8px 24px;font:400 12px/1 var(--mono);color:var(--muted)"><span><span class="dim">kind</span> ${esc(r.kind)}</span><span><span class="dim">started</span> ${stamp(r.started)}</span><span><span class="dim">duration</span> ${dur(r.seconds)}</span><span><span class="dim">exit</span> ${r.exit ?? '—'}</span><span><span class="dim">peak WS</span> ${r.peak_mib ? mib(r.peak_mib) : '—'}</span></div>
  <div class="banner" style="--c:${sc}">${led(sc, pulse)}<div style="display:flex;flex-direction:column;gap:5px;min-width:0"><span style="font:600 13.5px/1.3 var(--sans)">${esc(banner[0])}</span><span style="font:400 12.5px/1.5 var(--sans);color:var(--muted);word-break:break-word">${esc(banner[1])}</span>${d.scope ? `<span class="mono dim" style="font-size:11px">${esc(typeof d.scope === 'string' ? d.scope : JSON.stringify(d.scope))}</span>` : ''}</div></div>
  ${gantt.length ? `<div class="card">
    <div class="card-h"><span class="lbl">Stage timeline</span><span class="note">${gantt.length} stages · ${dur(total)}</span></div>
    <div style="padding:14px 16px 6px;display:flex;gap:3px;height:56px">${gantt.map(g => `<div title="${esc(g.name)}" class="${g.state === 'running' ? 'pulse' : ''}" style="flex:${g.grow} 1 0;min-width:0;background:${g.fill};border:1px solid ${g.bd};border-radius:4px;padding:6px 7px;overflow:hidden"><div class="mono" style="font-size:10.5px;line-height:1.2;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${g.i} ${esc(g.name)}</div><div class="mono muted" style="font-size:10px;line-height:1.4;white-space:nowrap">${g.seconds != null ? dur(g.seconds) : '…'}</div></div>`).join('')}</div>
    <div style="padding:6px 0;overflow-x:auto"><div style="min-width:680px">
      <div class="th" style="display:grid;grid-template-columns:28px 110px minmax(180px,1fr) 90px 90px 110px 80px;gap:12px;padding:8px 16px"><span>#</span><span>Worker</span><span>Stage</span><span>Start</span><span>Seconds</span><span>Peak child WS</span><span>State</span></div>
      ${gantt.map(g => `<div style="display:grid;grid-template-columns:28px 110px minmax(180px,1fr) 90px 90px 110px 80px;gap:12px;padding:7px 16px;font:400 12px/1 var(--mono);border-top:1px solid var(--line)"><span class="dim">${g.i}</span><span class="muted" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(g.worker || '')}</span><span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(g.error || g.name)}">${esc(g.name)}</span><span class="muted">${fx(g.start, 2)} s</span><span>${g.seconds != null ? fx(g.seconds, 2) : '…'}</span><span class="muted">${g.peak_mib ? mib(g.peak_mib) : '—'}</span><span style="color:${g.stC}">${esc(g.state)}</span></div>`).join('')}
    </div></div>
  </div>` : ''}
  ${tr.length > 1 || adm ? `<div class="two" style="display:grid;grid-template-columns:minmax(0,1.55fr) minmax(0,1fr);gap:16px">
    ${tr.length > 1 ? `<div class="card"><div class="card-h"><span class="lbl">Memory trace · available MiB</span><span class="note">samples at stage events · ticks = stage boundaries</span></div>
      <div style="padding:16px 52px 10px 16px"><div class="grid-bg" style="position:relative;height:200px;border-left:1px solid var(--line2);border-bottom:1px solid var(--line2)">
        ${[t.preferred, t.minimum, t.emergency].map(v => `<div style="position:absolute;left:0;right:0;top:${(1 - v / ymax) * 100}%;border-top:1px dashed var(--muted);opacity:.65"></div><span class="mono dim" style="position:absolute;left:calc(100% + 6px);top:${(1 - v / ymax) * 100}%;transform:translateY(-50%);font-size:9.5px">${fmt(v)}</span>`).join('')}
        ${(() => { let last = -1; return gantt.slice(1).map(g => { const x = g.start / tEnd * 100, label = x - last > 3.5; if (label) last = x; return `<div style="position:absolute;top:0;bottom:0;left:${x}%;border-left:1px solid var(--line2)"></div>${label ? `<span class="mono dim" style="position:absolute;top:4px;left:${x}%;transform:translateX(4px);font-size:9.5px">${g.i}</span>` : ''}`; }).join(''); })()}
        <svg viewBox="0 0 1000 100" preserveAspectRatio="none" style="position:absolute;inset:0;width:100%;height:100%"><path d="${line}" fill="none" stroke="var(--accent)" style="stroke-width:1.5;vector-effect:non-scaling-stroke"></path></svg>
        ${minP ? `<div style="position:absolute;left:${minP.t / tEnd * 100}%;top:${100 - minP.available_mib / ymax * 100}%;width:7px;height:7px;margin:-3.5px 0 0 -3.5px;border-radius:50%;background:var(--bg);border:1.5px solid var(--accent)"></div><span class="mono" style="position:absolute;left:${minP.t / tEnd * 100}%;top:${100 - minP.available_mib / ymax * 100}%;transform:translate(-50%,10px);font-size:10px;color:var(--accent-ink);white-space:nowrap">min ${fmt(minP.available_mib)}</span>` : ''}
      </div><div style="display:flex;justify-content:space-between;padding-top:6px" class="note"><span>0 s</span><span>${dur(tEnd)}</span></div></div></div>` : '<div></div>'}
    ${admCard}
  </div>` : ''}
  <div class="two" style="display:grid;grid-template-columns:minmax(0,1.55fr) minmax(0,1fr);gap:16px;align-items:start">
    <div style="background:var(--bg);border:1px solid var(--line);border-radius:10px;overflow:hidden;min-width:0">
      <div style="display:flex;justify-content:space-between;padding:10px 16px;border-bottom:1px solid var(--line);background:var(--panel)"><span class="lbl">Stage log · tail</span><span class="note">stages.jsonl · stderr</span></div>
      <div style="padding:12px 16px;font:400 11.5px/1.7 var(--mono);max-height:420px;overflow:auto;white-space:pre-wrap;word-break:break-all">${d.log.length ? d.log.map(l => `<div style="color:${/FAILED|ERROR|Traceback|Error/.test(l) ? 'var(--fail)' : /exit 0/.test(l) ? 'var(--pass)' : 'var(--muted)'}">${esc(l)}</div>`).join('') : '<div class="dim">No stage events for this run kind.</div>'}</div>
    </div>
    <div style="display:flex;flex-direction:column;gap:16px;min-width:0">
      <div class="card">
        <div class="card-h"><span class="lbl">Artifacts</span><span class="note">${d.artifacts.length}${d.artifacts.length >= 60 ? '+' : ''} files</span></div>
        ${arts.map(a => { const key = `${r.id}/${a.path}`, sha = S.shas[key]; return `<div style="display:flex;flex-direction:column;gap:6px;padding:10px 16px;border-bottom:1px solid var(--line)"><div style="display:flex;justify-content:space-between;gap:10px;font:400 12px/1.2 var(--mono)"><span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(a.path)}">${esc(a.path)}</span><span class="dim" style="flex:none">${bytes(a.bytes)}</span></div>${sha ? shaTag(sha) : `<button class="copy" style="align-self:flex-start" data-act="hash" data-arg="${esc(a.path)}">${sha === null ? 'HASHING…' : 'SHA-256'}</button>`}</div>`; }).join('')}
        ${d.artifacts.length > 10 ? `<button class="link" style="padding:10px 16px;font-size:12px" data-act="all-arts">${S.allArts ? 'Show fewer' : `Show all ${d.artifacts.length}`}</button>` : ''}
      </div>
      <div class="card">
        <div class="card-h"><span class="lbl">Reproduce</span>${copyBtn(d.command)}</div>
        <div style="padding:12px 16px;font:400 11.5px/1.6 var(--mono);word-break:break-word;background:var(--bg);border-radius:0 0 10px 10px"><span class="dim">$ </span>${esc(d.command)}</div>
      </div>
    </div>
  </div>
</div></main>`;
}

// ---------------------------------------------------------------- train
function livePanel() {
  const t = S.train, job = jobById(t.liveJob);
  if (!job) return '';
  const d = t.live, active = job.state === 'queued' || job.state === 'running';
  const status = active ? 'RUNNING' : job.state === 'done' ? 'PASSED' : job.error === 'Blocked at memory admission' ? 'BLOCKED' : 'FAILED';
  const stages = d?.stages || [];
  const prog = d?.progress || [];
  const plan = prog.find(p => p.kind === 'plan');
  const steps = prog.filter(p => p.kind === 'step'), epochs = prog.filter(p => p.kind === 'epoch');
  const current = stages.find(s => s.state === 'running');
  let eta = '—';
  if (plan && steps.length > 1 && active) {
    const rate = (steps[steps.length - 1].t - steps[0].t) / (steps.length - 1);
    eta = `≈${dur(Math.max(0, plan.steps - steps[steps.length - 1].step) * rate)} of steps`;
  }
  const total = stages.reduce((a, s) => a + (s.seconds || 1), 0) || 1;
  const segs = stages.map(s => ({ name: s.name, grow: Math.max((s.seconds || 1) / total, 0.06), w: s.state === 'done' ? 100 : s.state === 'running' ? 50 : 0, bd: s.state === 'failed' ? 'var(--fail)' : s.state === 'running' ? 'var(--accent)' : 'var(--line2)', c: s.state === 'running' ? 'var(--accent-ink)' : s.state === 'failed' ? 'var(--fail)' : 'var(--muted)' }));
  let chart = '';
  if (job.kind === 'train-domain') {
    const N = plan?.steps || Math.max(steps.length, 1);
    const losses = steps.map(s => s.loss).concat(epochs.map(e => e.validation_loss), plan ? [plan.backbone_validation_loss] : []);
    const lo = losses.length ? Math.min(...losses) : 0, hi = losses.length ? Math.max(...losses) : 1, pad = (hi - lo) * 0.08 || 0.1;
    const y = v => 100 - (v - (lo - pad)) / ((hi + pad) - (lo - pad)) * 100;
    const path = steps.map((s, i) => `${i ? 'L' : 'M'}${(s.step / N * 1000).toFixed(1)},${y(s.loss).toFixed(1)}`).join('');
    chart = `<div class="two" style="display:grid;grid-template-columns:minmax(0,1fr) 180px;gap:20px;padding:12px 16px 16px">
      <div style="padding:0 0 0 40px"><div class="grid-bg" style="position:relative;height:200px;border-left:1px solid var(--line2);border-bottom:1px solid var(--line2)">
        <span class="mono dim" style="position:absolute;right:calc(100% + 6px);top:0;font-size:9.5px">${fx(hi + pad, 2)}</span><span class="mono dim" style="position:absolute;right:calc(100% + 6px);bottom:0;font-size:9.5px">${fx(lo - pad, 2)}</span>
        <svg viewBox="0 0 1000 100" preserveAspectRatio="none" style="position:absolute;inset:0;width:100%;height:100%"><path d="${path}" fill="none" stroke="var(--accent)" style="stroke-width:1.25;vector-effect:non-scaling-stroke"></path></svg>
        ${epochs.map(e => `<div style="position:absolute;left:${e.step / N * 100}%;top:0;bottom:0;border-left:1px dashed var(--line2)"></div><div style="position:absolute;left:${e.step / N * 100}%;top:${y(e.validation_loss)}%;width:8px;height:8px;margin:-4px 0 0 -4px;background:var(--pass);transform:rotate(45deg)"></div><span class="mono" style="position:absolute;left:${e.step / N * 100}%;top:${y(e.validation_loss)}%;transform:translate(-50%,-18px);font-size:10px;color:var(--pass)">${fx(e.validation_loss, 3)}</span>`).join('')}
        ${!steps.length ? '<div class="skeleton" style="position:absolute;inset:0;display:grid;place-items:center">Waiting for the first training step…</div>' : ''}
      </div><div style="display:flex;justify-content:space-between;padding-top:6px" class="note"><span>step 0</span><span>${plan ? `epochs 1–${plan.epochs} · ${plan.steps_per_epoch} steps each` : ''}</span><span>${plan ? plan.steps : ''}</span></div></div>
      <div style="display:flex;flex-direction:column;gap:14px;font:400 12px/1 var(--mono)">
        <div style="display:flex;flex-direction:column;gap:6px"><span class="dim">step</span><span style="font-size:20px">${steps.length ? steps[steps.length - 1].step : 0}${plan ? ` / ${plan.steps}` : ''}</span></div>
        <div style="display:flex;flex-direction:column;gap:6px"><span class="dim">train batch loss</span><span style="font-size:20px;color:var(--accent-ink)">${steps.length ? fx(steps[steps.length - 1].loss, 3) : '—'}</span></div>
        <div style="display:flex;flex-direction:column;gap:6px"><span class="dim">val loss · ${plan ? fx(plan.backbone_validation_loss, 3) : '—'} →</span><span style="font-size:20px;color:var(--pass)">${epochs.length ? fx(epochs[epochs.length - 1].validation_loss, 3) : '—'}</span></div>
        <div style="display:flex;align-items:center;gap:8px;color:var(--muted)"><span style="width:10px;border-top:1.5px solid var(--accent)"></span>per step<span style="width:7px;height:7px;background:var(--pass);transform:rotate(45deg);margin-left:6px"></span>val / epoch</div>
      </div></div>`;
  }
  return `<div class="card">
    <div style="display:flex;align-items:center;gap:12px;padding:12px 16px;border-bottom:1px solid var(--line);flex-wrap:wrap">
      <span class="lbl">Live</span>
      ${job.run ? `<button class="link mono" style="font-size:13px;color:var(--text)" data-act="go-run" data-arg="${esc(job.run)}">${esc(job.run)}</button>` : `<span class="mono muted" style="font-size:13px">${esc(job.label)}</span>`}
      ${chip(status)}
      <div style="flex:1"></div>
      <span class="mono muted" style="font-size:12px">stage <span style="color:var(--text)">${esc(current?.name || (active ? job.phase : '—'))}</span></span>
      ${job.kind === 'train-domain' ? `<span class="mono muted" style="font-size:12px">ETA <span style="color:var(--text)">${eta}</span></span>` : ''}
      ${active ? '<button class="btn" style="height:28px;padding:0 10px;font-size:12px" data-act="cancel-train">Stop</button>' : '<button class="btn" style="height:28px;padding:0 10px;font-size:12px" data-act="clear-live">New launch</button>'}
    </div>
    ${segs.length ? `<div style="padding:14px 16px 4px;display:flex;gap:3px">${segs.map(g => `<div style="flex:${g.grow} 1 0;min-width:0;display:flex;flex-direction:column;gap:5px"><div style="height:8px;background:var(--panel2);border:1px solid ${g.bd};border-radius:2px;overflow:hidden"><div class="${g.w === 50 ? 'pulse' : ''}" style="height:100%;width:${g.w}%;background:var(--accent);opacity:.7"></div></div><span class="mono" style="font-size:10px;line-height:1.2;color:${g.c};white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(g.name)}</span></div>`).join('')}</div>` : `<div style="padding:14px 16px" class="note">${active ? 'Waiting for the first stage event…' : ''}</div>`}
    ${chart}
    ${!active && job.state !== 'done' ? `<div class="box" style="--c:var(--fail);margin:0 16px 16px;white-space:pre-wrap;word-break:break-word">${esc(job.error || 'Failed')}${job.log_tail?.length ? '\n' + esc(job.log_tail.slice(-6).join('\n')) : ''}</div>` : ''}
  </div>`;
}
function train() {
  const t = S.train, df = S.defaults;
  const dom = t.tab === 'domain';
  const pre = t.pre, fresh = pre && t.preKey === optionsKey();
  const busy = busyJob();
  const canRun = canStartTrain();
  let hint;
  if (busy) hint = `${busy.label} is ${busy.state}; one heavy job at a time.`;
  else if (S.lock?.held) hint = `Lock held by ${S.lock.purpose || 'another task'}.`;
  else if (!pre) hint = 'Run preflight first. The CLI re-checks admission before each worker starts.';
  else if (!fresh) hint = 'Options changed since the last preflight. Re-check before running.';
  else if (!pre.admitted) hint = 'Blocked at memory admission. Free RAM, then re-check.';
  else hint = 'Preflight passed. The CLI re-checks admission before each worker starts.';
  const input = (k, label, w) => `<label class="field"${w ? ` style="width:${w}"` : ''}><span>${label}</span><input class="input" data-input="train.${k}" value="${esc(t.d[k] ?? '')}" inputmode="decimal"></label>`;
  const toggle = (k, label, note) => `<button data-act="gate-toggle" data-arg="${k}" style="display:flex;justify-content:space-between;align-items:center;gap:12px;border:0;background:transparent;padding:0;text-align:left"><span style="display:flex;flex-direction:column;gap:4px"><span style="font:500 13px/1 var(--sans)">${label}</span><span style="font:400 11.5px/1.3 var(--sans);color:var(--muted)">${note}</span></span><span class="toggle${t.g[k] ? ' on' : ''}"></span></button>`;
  const layer = Number(t.d.layer || df?.layer || 23);
  let preBody;
  if (t.checking) preBody = `<div style="padding:32px 16px;display:flex;justify-content:center;align-items:center;gap:8px;font:400 12px/1 var(--mono);color:var(--accent-ink)">${led('var(--accent)', true)}estimating stage budgets…</div>`;
  else if (t.err) preBody = errBox(t.err);
  else if (!pre) preBody = `<div style="padding:28px 16px;display:flex;flex-direction:column;align-items:center;gap:12px;text-align:center"><span style="font:400 13px/1.5 var(--sans);color:var(--muted);max-width:360px">Preflight computes each stage's required free RAM from the verified checkpoint header and compares it with what is free now. Run stays locked until it passes.</span><button class="btn solid" data-act="preflight">Run preflight</button></div>`;
  else {
    const retry = t.retryAt ? Math.max(0, Math.ceil((t.retryAt - Date.now()) / 1000)) : null;
    preBody = `<div class="th" style="display:grid;grid-template-columns:minmax(0,1fr) 86px 86px 80px 56px;gap:10px;padding:9px 16px"><span>Stage</span><span style="text-align:right">Required</span><span style="text-align:right">Available</span><span style="text-align:right">Margin</span><span style="text-align:right">Verdict</span></div>
    ${pre.stages.map(s => { const m = pre.available_mib - s.required_mib, ok = m >= 0, c = ok ? 'var(--pass)' : 'var(--warn)'; return `<div style="display:grid;grid-template-columns:minmax(0,1fr) 86px 86px 80px 56px;gap:10px;padding:8px 16px;border-top:1px solid var(--line);background:${ok ? 'transparent' : 'color-mix(in srgb,var(--warn) 6%,transparent)'};font:400 12px/1 var(--mono)"><span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(s.name)}</span><span style="text-align:right">${fmt(s.required_mib)}</span><span style="text-align:right" class="muted">${fmt(pre.available_mib)}</span><span style="text-align:right;color:${c}">${ok ? '+' : '−'}${fmt(Math.abs(m))}</span><span style="text-align:right;color:${c}">${ok ? 'ok' : 'block'}</span></div>`; }).join('')}
    ${pre.admitted ? `<div class="box" style="--c:var(--pass);margin:12px 16px 0">✓ ${esc(pre.mode)} · ${esc(pre.precision)} · peak ${mib(pre.required_mib)} · ${mib(pre.available_mib - pre.required_mib)} margin${fresh ? '' : ' · stale'}</div>` : `<div style="margin:12px 16px 0;padding:12px 14px;border:1px solid color-mix(in srgb,var(--warn) 40%,transparent);background:color-mix(in srgb,var(--warn) 9%,transparent);border-radius:7px;display:flex;flex-direction:column;gap:8px">
      <span style="font:600 13px/1.3 var(--sans);color:var(--warn)">Blocked at memory admission</span>
      <span class="mono" style="font-size:12px;line-height:1.5">${esc(pre.first_blocked_stage)} needs ${mib(pre.required_mib)} free · ${mib(pre.available_mib)} now</span>
      <span style="font:400 12.5px/1.5 var(--sans);color:var(--muted)">Close browsers or other apps to free RAM. Preflight re-checks automatically.</span>
      <div style="display:flex;align-items:center;gap:10px;margin-top:2px;flex-wrap:wrap">${retry != null ? `<span style="display:inline-flex;align-items:center;gap:6px;font:500 12px/1 var(--mono);color:var(--warn)">${led('var(--warn)', true)}auto-retry in ${retry}s</span>` : '<span class="mono muted" style="font-size:12px">auto-retry off</span>'}<div style="flex:1"></div>${retry != null ? '<button class="btn" style="height:28px;padding:0 10px;font-size:12px" data-act="stop-retry">Cancel</button>' : ''}<button class="btn" style="height:28px;padding:0 10px;font-size:12px;background:var(--panel)" data-act="preflight">Re-check now</button></div>
    </div>`}`;
  }
  return `<main class="screen"><div class="wrap">
  ${title('Train', seg([{ v: 'domain', l: 'Domain adapter', on: dom }, { v: 'gate', l: 'LoRA gate', on: !dom }], 'train-tab'))}
  ${livePanel()}
  <div class="two" style="display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);gap:16px;align-items:start">
    <div class="card">
      <div class="card-h"><span class="lbl">Configuration</span><span class="note">${dom ? 'layer-streamed · FP32' : 'one optimizer step · save · reload'}</span></div>
      <div style="padding:16px;display:flex;flex-direction:column;gap:16px">
        ${!df ? (t.err ? errBox(t.err) : loading('defaults')) : dom ? `
          <label class="field"><span>Expert</span><select class="input" data-change="train.expert" data-value="${esc(t.d.expert)}">${df.experts.map(e => `<option value="${esc(e)}"${t.d.expert === e ? ' selected' : ''}>${esc(e)}</option>`).join('')}<option value="${esc(df.control)}"${t.d.expert === df.control ? ' selected' : ''}>${esc(df.control)} (style control)</option></select></label>
          <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px">${input('epochs', 'Epochs')}${input('lr', 'Learning rate')}${input('rank', 'Rank')}${input('alpha', 'Alpha')}</div>
          <label class="field"><span>Target layer · modules</span><div style="display:flex;gap:8px"><input class="input" style="width:70px" data-input="train.layer" value="${esc(t.d.layer ?? '')}" inputmode="numeric"><span class="input" style="flex:1;display:flex;align-items:center;border-color:var(--line);color:var(--muted)">${esc(df.modules.join(', '))}</span></div></label>
          <span style="font:400 11.5px/1.45 var(--sans);color:var(--dim)">Rows: the expert's training constructions plus all validation and test rows · sequence cap ${df.sequence_cap} tokens. Comparisons refuse adapters whose configuration differs.</span>` : `
          <div style="display:flex;justify-content:space-between;align-items:center;gap:12px"><span style="display:flex;flex-direction:column;gap:4px"><span style="font:500 13px/1 var(--sans)">Precision</span><span style="font:400 11.5px/1.3 var(--sans);color:var(--muted)">Auto tries FP32, then a BF16 probe if FP32 is blocked</span></span>${seg(['Auto', 'FP32', 'BF16'].map(v => ({ v, l: v, on: t.g.precision === v })), 'gate-precision', 'mono')}</div>
          ${toggle('streamed', 'Streamed', `Read frozen blocks 0–${layer - 1} one at a time; keep block ${layer} and the head resident`)}
          ${toggle('pipeline', 'Pipeline check', 'Same workers on a random tiny Qwen2 with the pinned tokenizer (not pretrained)')}`}
        <div style="padding:10px 12px;background:var(--bg);border:1px solid var(--line);border-radius:7px;display:flex;gap:8px;align-items:flex-start"><span class="mono muted" style="flex:1;font-size:11.5px;line-height:1.55;word-break:break-word"><span class="dim">$ </span>${esc(trainCommand())}</span>${copyBtn(trainCommand())}</div>
      </div>
    </div>
    <div class="card">
      <div class="card-h"><span class="lbl">Preflight · stage budget</span><span class="note">mandatory</span></div>
      ${preBody}
      <div style="display:flex;align-items:center;gap:12px;padding:14px 16px;margin-top:12px;border-top:1px solid var(--line)">
        <span style="flex:1;font:400 12px/1.4 var(--sans);color:var(--muted)">${esc(hint)}</span>
        ${pre && !t.checking ? '<button class="btn" data-act="preflight">Re-check</button>' : ''}
        <button class="btn primary" data-act="start-train" ${canRun ? '' : 'disabled'}>${busy?.kind?.startsWith('train') ? 'Running…' : 'Run'}</button>
      </div>
    </div>
  </div>
</div></main>`;
}

// ---------------------------------------------------------------- adapters
function adaptersScreen() {
  const list = S.adapters;
  const sel = S.sel;
  const domainSel = (list || []).filter(a => sel.includes(a.run) && a.role !== 'style control').length;
  const can = sel.length >= 2 && domainSel >= 1 && !busyJob();
  let body;
  if (!list) body = S.errors.adapters ? errBox(S.errors.adapters) : loading('adapters');
  else if (!list.length) body = '<div class="empty"><span class="muted">No passed domain-adapter runs yet. Train one from the Train screen.</span></div>';
  else body = `<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:16px">${list.map(a => {
    const on = sel.includes(a.run), mc = a.match ? 'var(--pass)' : 'var(--fail)';
    const dc = a.delta == null ? 'var(--muted)' : a.delta < 0 ? 'var(--pass)' : 'var(--fail)';
    const failed = Object.entries(a.checks).filter(([, v]) => v === false).map(([k]) => k);
    return `<div class="card" style="border-color:${on ? 'var(--accent)' : 'var(--line)'};display:flex;flex-direction:column">
      <div style="display:flex;align-items:flex-start;gap:12px;padding:14px 16px 12px">
        <button data-act="sel-adapter" data-arg="${esc(a.run)}" title="Select" aria-pressed="${on}" style="flex:none;width:18px;height:18px;margin-top:2px;border:1px solid ${on ? 'var(--accent)' : 'var(--line2)'};background:${on ? 'var(--accent)' : 'transparent'};border-radius:4px;display:grid;place-items:center;font:700 11px/1 var(--sans);color:var(--on-accent);padding:0">${on ? '✓' : ''}</button>
        <div style="flex:1;display:flex;flex-direction:column;gap:6px;min-width:0"><span class="mono" style="font-size:16px">${esc(a.id)}</span><span style="font:400 12px/1 var(--sans);color:var(--muted);white-space:nowrap">${esc(a.role)} · <button class="link mono" style="font-size:11.5px" data-act="go-run" data-arg="${esc(a.run)}">${esc(a.run)}</button></span></div>
        <div style="display:flex;flex-direction:column;align-items:flex-end;gap:5px"><span class="mono" style="font-size:18px;color:${dc}">${signed(a.delta)}</span><span style="font:400 10px/1 var(--sans);color:var(--dim);white-space:nowrap" title="Teacher-forced loss change vs the backbone on ${a.delta_group === 'all_test' ? 'all test rows' : 'its domain test rows'}">Δ ${a.delta_group === 'all_test' ? 'all-test' : 'domain-test'} loss</span></div>
      </div>
      <div style="padding:0 16px 14px;display:flex;flex-direction:column;gap:10px">
        ${shaTag(a.sha256)}
        <div class="kv" style="grid-template-columns:96px minmax(0,1fr);font-size:11.5px;gap:7px 10px"><span class="k">size</span><span>${fmt(a.bytes)} bytes</span><span class="k">trainable</span><span>${fmt(a.trainable)} params · r${a.rank} α${a.alpha}</span><span class="k">targets</span><span>${esc((a.targets || []).join(', '))}</span><span class="k">backbone</span><span style="word-break:break-word">${esc(a.backbone)}</span></div>
        <span class="chip" style="--c:${mc};height:22px;align-self:flex-start" title="${esc(failed.length ? 'mismatch: ' + failed.join(', ') : 'revision, base repo, snapshot hashes and file size match')}">${led(mc)}${a.match ? 'provenance match' : 'provenance mismatch · ' + esc(failed.join(', '))}</span>
        <div style="display:flex;flex-wrap:wrap;gap:5px;border-top:1px solid var(--line);padding-top:10px">${a.constructions.map(c => `<span style="height:20px;display:inline-flex;align-items:center;padding:0 7px;border:1px solid var(--line);border-radius:10px;font:400 10.5px/1 var(--mono);color:var(--muted)">${esc(c)}</span>`).join('')}</div>
      </div></div>`;
  }).join('')}</div>`;
  return `<main class="screen"><div class="wrap">
  ${title('Adapters registry', `<div style="display:flex;align-items:center;gap:12px"><span class="mono muted" style="font-size:12px">${sel.length} selected</span><button class="btn primary" data-act="open-compare" ${can ? '' : 'disabled'} title="Select at least one domain adapter and one more">Combine / Compare</button></div>`)}
  ${body}
</div></main>`;
}
function compareModal() {
  const m = S.cmp;
  if (!m.open) return '';
  const names = (S.adapters || []).filter(a => S.sel.includes(a.run)).map(a => a.id).join(' + ');
  return `<div class="scrim" data-act="close-compare"><div class="modal" data-stop style="width:560px">
    <div style="padding:18px 20px 12px;display:flex;flex-direction:column;gap:6px"><span class="lbl">Provenance checks</span><span class="mono" style="font-size:15px;line-height:1.3">${esc(names)}</span></div>
    <div style="padding:4px 20px 14px;display:flex;flex-direction:column;gap:8px">
      ${m.checking ? `<div style="display:flex;gap:8px;align-items:center;font:400 12.5px/1.3 var(--mono);color:var(--accent-ink)">${led('var(--accent)', true)}verifying the backbone snapshot and adapter files…</div>` : ''}
      ${(m.rows || []).map(r => `<div style="display:flex;gap:10px;font:400 12.5px/1.3 var(--mono)"><span style="width:14px;font-weight:700;color:${r.ok ? 'var(--pass)' : 'var(--fail)'}">${r.ok ? '✓' : '✗'}</span><span style="color:${r.ok ? 'var(--text)' : 'var(--fail)'}">${esc(r.label)}</span></div>`).join('')}
    </div>
    ${m.reason ? `<div style="margin:0 20px 16px;padding:12px 14px;border:1px solid color-mix(in srgb,var(--fail) 40%,transparent);background:color-mix(in srgb,var(--fail) 8%,transparent);border-radius:8px;display:flex;flex-direction:column;gap:6px"><span style="font:600 13px/1.3 var(--sans);color:var(--fail)">Refused · provenance mismatch</span><span class="mono" style="font-size:12px;line-height:1.55;word-break:break-word">${esc(m.reason)}</span><span style="font:400 12px/1.5 var(--sans);color:var(--muted)">Nothing was loaded. Deselect the mismatched adapter or retrain it on the registry backbone.</span></div>` : ''}
    ${m.ok && !m.job ? `<div class="box" style="--c:var(--pass);margin:0 20px 16px">All checks passed. Comparing teacher-forced loss on 64 held-out rows takes a few minutes and holds the heavy-work lock.</div>` : ''}
    ${m.job ? `<div class="box" style="--c:var(--pass);margin:0 20px 16px">Started as job ${esc(m.job.id)} · follow it in Runs.</div>` : ''}
    ${m.error ? errBox(m.error) : ''}
    <div style="display:flex;justify-content:flex-end;gap:8px;padding:12px 20px 18px">
      <button class="btn" data-act="close-compare">Close</button>
      ${m.ok && !m.job ? `<button class="btn primary" data-act="start-compare" ${busyJob() || m.starting ? 'disabled' : ''}>Run comparison</button>` : ''}
      ${m.job ? '<button class="btn primary" data-act="go-runs-close">Open Runs</button>' : ''}
    </div>
  </div></div>`;
}

// ---------------------------------------------------------------- evaluation
function evalScreen() {
  const src = S.evSource, ev = S.evaluation[src], acc = S.evMetric === 'accuracy';
  const head = title('Evaluation', `<div style="display:flex;gap:10px;flex-wrap:wrap">${seg([{ v: 'real', l: 'Qwen2.5-Coder 0.5B', on: src === 'real' }, { v: 'synthetic', l: 'Synthetic reference', on: src === 'synthetic' }], 'ev-source')}${seg([{ v: 'loss', l: 'Loss', on: !acc }, { v: 'accuracy', l: 'Accuracy', on: acc }], 'ev-metric')}</div>`);
  if (!ev) return `<main class="screen"><div class="wrap">${head}${S.errors.eval ? errBox(S.errors.eval) : loading('evaluation')}</div></main>`;
  if (!ev.available) return `<main class="screen"><div class="wrap">${head}<div class="empty"><span class="muted">${src === 'real' ? 'No passed comparison yet. Select adapters and run Combine / Compare.' : 'No synthetic reference run yet: manimgpt train reference'}</span></div></div></main>`;
  const cells = ev.rows.flatMap(r => r.cells.map(c => acc ? c.delta_accuracy : c.delta_loss)).filter(v => v != null && !Number.isNaN(v));
  const scale = Math.max(...cells.map(Math.abs), 1e-9);
  const cellBg = (d, ref) => {
    if (ref || d == null) return 'transparent';
    const better = acc ? d > 0 : d < 0, k = Math.min(Math.abs(d) / scale, 1) * 48;
    return `color-mix(in srgb,${better ? 'var(--accent)' : 'var(--fail)'} ${k.toFixed(1)}%,transparent)`;
  };
  const gl = { all: 'all', validation: 'validation', test: 'test', in_domain: 'in-domain', off_domain: 'off-domain' };
  const ncol = ev.groups.length;
  const matrix = `<div class="card" style="overflow:auto">
    <div class="card-h"><span class="lbl">Comparison matrix · Δ vs ${esc(ev.reference)}</span><div style="display:flex;align-items:center;gap:8px" class="note"><span>better</span><div style="width:120px;height:8px;border-radius:2px;background:linear-gradient(90deg,color-mix(in srgb,var(--accent) 48%,transparent),transparent 50%,color-mix(in srgb,var(--fail) 48%,transparent))"></div><span>worse</span><span style="margin-left:8px">run</span><button class="link mono" style="font-size:10.5px" data-act="go-run" data-arg="${esc(ev.run)}">${esc(ev.run)}</button></div></div>
    <div style="min-width:820px">
      <div style="display:grid;grid-template-columns:190px repeat(${ncol},minmax(0,1fr));gap:2px;padding:8px 12px 4px"><span></span>${ev.groups.map(g => `<span class="th" style="padding:4px 6px;line-height:1.3">${esc(gl[g.id] || g.id)} <span class="mono" style="letter-spacing:0">${g.n ?? ''}</span></span>`).join('')}</div>
      <div style="padding:0 12px 12px;display:flex;flex-direction:column;gap:2px">${ev.rows.map(r => `<div style="display:grid;grid-template-columns:190px repeat(${ncol},minmax(0,1fr));gap:2px;background:${r.reference ? 'var(--raise)' : 'transparent'};border-radius:4px">
        <span class="mono" style="padding:8px 6px;font-size:12px;line-height:1.2;font-weight:${r.reference ? 600 : 400};overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(r.name)}">${esc(r.name)}</span>
        ${r.cells.map(c => { const v = acc ? c.accuracy : c.loss, d = acc ? c.delta_accuracy : c.delta_loss; return `<div style="padding:6px 8px;background:${cellBg(d, r.reference)};border-radius:3px;display:flex;justify-content:space-between;align-items:baseline;gap:6px"><span class="mono" style="font-size:12px;font-weight:500">${v == null ? '—' : acc ? pct(v) : fx(v, 3)}</span><span class="mono muted" style="font-size:10.5px">${r.reference ? 'ref' : d == null ? '' : acc ? signed(d * 100, 1) : signed(d)}</span></div>`; }).join('')}
      </div>`).join('')}</div>
    </div></div>`;
  let forest = '';
  if (ev.forest?.length) {
    const lo = Math.min(0, ...ev.forest.map(f => f.low)), hi = Math.max(0, ...ev.forest.map(f => f.high)), pad = (hi - lo) * 0.08 || 0.01;
    const x = v => ((v - (lo - pad)) / ((hi + pad) - (lo - pad))) * 100;
    const step = niceStep((hi - lo) / 5);
    const ticks = [];
    for (let v = Math.ceil((lo - pad) / step) * step; v <= hi + pad + 1e-12; v += step) ticks.push(v);
    forest = `<div class="card">
      <div class="card-h"><span class="lbl">Paired bootstrap · Δ loss vs ${esc(ev.reference)} · 95% CI</span><span class="note">paired by construction · all ${ev.groups[0]?.n ?? ''} rows</span></div>
      <div style="padding:10px 16px 14px;overflow-x:auto"><div style="min-width:620px">
        <div class="th" style="display:grid;grid-template-columns:200px minmax(0,1fr) 220px;gap:14px;padding:6px 0"><span>Condition</span><span></span><span>Estimate [95% CI]</span></div>
        ${ev.forest.map(f => { const c = f.high < 0 ? 'var(--accent-ink)' : f.low > 0 ? 'var(--fail)' : 'var(--muted)'; return `<div style="display:grid;grid-template-columns:200px minmax(0,1fr) 220px;gap:14px;align-items:center;height:30px;border-top:1px solid var(--line)">
          <span class="mono" style="font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(f.name)}">${esc(f.name)}</span>
          <div style="position:relative;height:100%"><div style="position:absolute;top:0;bottom:0;left:${x(0)}%;border-left:1px dashed var(--muted)"></div><div style="position:absolute;top:50%;left:${x(f.low)}%;width:${x(f.high) - x(f.low)}%;border-top:1.5px solid ${c}"></div><div style="position:absolute;top:50%;left:${x(f.low)}%;height:8px;margin-top:-4px;border-left:1.5px solid ${c}"></div><div style="position:absolute;top:50%;left:${x(f.high)}%;height:8px;margin-top:-4px;border-left:1.5px solid ${c}"></div><div style="position:absolute;top:50%;left:${x(f.mean)}%;width:8px;height:8px;margin:-4px 0 0 -4px;background:${c};transform:rotate(45deg)"></div></div>
          <span class="mono" style="font-size:11.5px;white-space:nowrap"><span style="color:${c}">${signed(f.mean)}</span> <span class="muted">[${signed(f.low)}, ${signed(f.high)}]</span></span></div>`; }).join('')}
        <div style="display:grid;grid-template-columns:200px minmax(0,1fr) 220px;gap:14px;border-top:1px solid var(--line2);padding-top:6px"><span></span><div style="position:relative;height:14px">${ticks.map(v => `<span class="mono dim" style="position:absolute;left:${x(v)}%;transform:translateX(-50%);font-size:10px">${Math.abs(v) < 1e-12 ? '0' : signed(v, step < 0.01 ? 3 : 2)}</span>`).join('')}</div><span style="font:400 10.5px/1.3 var(--sans);color:var(--dim)">positive = higher loss than ${esc(ev.reference)}</span></div>
      </div></div></div>`;
  }
  let routing = '';
  if (ev.routes?.length) {
    const inDom = ev.routes.filter(r => r.gold !== 'off-domain');
    const lOk = inDom.filter(r => r.learned === r.gold).length, rOk = inDom.filter(r => r.rules === r.gold).length;
    const shown = S.allRoutes ? ev.routes : ev.routes.slice(0, 12);
    const count = key => { const m = {}; ev.routes.forEach(r => { const k = r[key] || 'abstain'; m[k] = (m[k] || 0) + 1; }); return Object.entries(m).sort((a, b) => b[1] - a[1]); };
    const firsts = [['learned', count('learned')], ['rules', count('rules')]];
    const maxC = Math.max(...firsts.flatMap(([, items]) => items.map(i => i[1])), 1);
    const mark = (ok, na) => na ? ['–', 'var(--dim)'] : ok ? ['✓', 'var(--pass)'] : ['✗', 'var(--fail)'];
    routing = `<div class="two" style="display:grid;grid-template-columns:minmax(0,1.6fr) minmax(0,1fr);gap:16px;align-items:start">
      <div class="card" style="overflow-x:auto"><div style="min-width:560px">
        <div class="card-h"><span class="lbl">Routing decisions</span><span class="note">${shown.length} of ${ev.routes.length} held-out rows</span></div>
        <div class="th" style="display:grid;grid-template-columns:minmax(0,1.3fr) 90px 90px 50px 20px 90px 20px;gap:10px;padding:9px 16px"><span>Row</span><span>Gold</span><span>Learned</span><span>p</span><span></span><span>Rules</span><span></span></div>
        ${shown.map(r => { const na = r.gold === 'off-domain', [lm, lc] = mark(r.learned === r.gold, na), [rm, rc] = mark(r.rules === r.gold, na); return `<div style="display:grid;grid-template-columns:minmax(0,1.3fr) 90px 90px 50px 20px 90px 20px;gap:10px;padding:7px 16px;border-top:1px solid var(--line);font:400 12px/1 var(--mono)"><span class="dim" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(r.id)}">${esc(r.id)}</span><span class="muted">${esc(r.gold)}</span><span>${esc(r.learned || '—')}</span><span class="muted">${r.p != null ? r.p.toFixed(2) : '—'}</span><span style="color:${lc}">${lm}</span><span>${esc(r.rules || 'abstain')}</span><span style="color:${rc}">${rm}</span></div>`; }).join('')}
        ${ev.routes.length > 12 ? `<button class="link" style="padding:10px 16px;font-size:12px" data-act="all-routes">${S.allRoutes ? 'Show fewer' : `Show all ${ev.routes.length}`}</button>` : ''}
      </div></div>
      <div style="display:flex;flex-direction:column;gap:16px">
        <div class="card" style="padding:14px 16px;display:flex;flex-direction:column;gap:12px"><span class="lbl">In-domain routing accuracy</span>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px"><div style="display:flex;flex-direction:column;gap:6px"><span style="font:500 26px/1 var(--mono)">${inDom.length ? pct(lOk / inDom.length) : '—'}</span><span class="mono dim" style="font-size:11px">learned top-1 · ${lOk} / ${inDom.length}</span></div><div style="display:flex;flex-direction:column;gap:6px"><span style="font:500 26px/1 var(--mono);color:var(--muted)">${inDom.length ? pct(rOk / inDom.length) : '—'}</span><span class="mono dim" style="font-size:11px">rules top-1 · ${rOk} / ${inDom.length}</span></div></div>
          <span style="font:400 11.5px/1.45 var(--sans);color:var(--dim)">Rows whose construction belongs to a trained adapter (${esc(ev.adapters.join(', '))}); other rows count as off-domain.</span></div>
        <div class="card" style="padding:14px 16px;display:flex;flex-direction:column;gap:12px"><span class="lbl">First-choice counts · ${ev.routes.length}</span>
          ${firsts.map(([name, items]) => `<div style="display:flex;flex-direction:column;gap:6px"><span class="mono muted" style="font-size:11.5px">${name}</span>${items.map(([e, n]) => `<div style="display:grid;grid-template-columns:84px minmax(0,1fr) 24px;gap:8px;align-items:center;font:400 11.5px/1 var(--mono)"><span>${esc(e)}</span><div style="height:6px;background:var(--raise);border-radius:1px"><div style="height:100%;width:${n / maxC * 100}%;background:var(--accent);opacity:.7;border-radius:1px"></div></div><span class="muted" style="text-align:right">${n}</span></div>`).join('')}</div>`).join('')}
        </div>
      </div>
    </div>`;
  }
  return `<main class="screen"><div class="wrap">
  ${head}
  <div style="display:flex;flex-wrap:wrap;gap:8px"><span class="chip" style="--c:var(--muted);height:24px;border-radius:12px;padding:0 10px;font-weight:500;font-size:11px">${esc(ev.scope)}</span>${ev.synthetic ? '<span class="chip" style="--c:var(--warn);height:24px;border-radius:12px;padding:0 10px;border-style:dashed;font-weight:500;font-size:11px">synthetic PyTorch reference</span>' : ''}</div>
  ${matrix}${forest}${routing}
</div></main>`;
}
function niceStep(raw) {
  const p = Math.pow(10, Math.floor(Math.log10(raw || 1e-9))), n = raw / p;
  return (n < 1.5 ? 1 : n < 3 ? 2 : n < 7 ? 5 : 10) * p;
}

// ---------------------------------------------------------------- data
const PALETTE = ['#3DE0FF', '#9DB4FF', '#3DDC97', '#F2C27B', '#C7B2FF', '#FF8FA3', '#7FD1C7', '#8D99A6'];
function dataScreen() {
  const d = S.data;
  if (!d) return `<main class="screen"><div class="wrap">${title('Data &amp; benchmarks')}${S.errors.data ? errBox(S.errors.data) : loading('datasets')}</div></main>`;
  const experts = [...new Set(d.splits.flatMap(s => Object.keys(s.experts)))].sort();
  const color = e => PALETTE[experts.indexOf(e) % PALETTE.length];
  const b = d.benchmark, last = b.last_run;
  const totalCons = d.splits.reduce((a, s) => a + s.constructions, 0);
  return `<main class="screen"><div class="wrap">
  ${title('Data &amp; benchmarks')}
  <div class="two" style="display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:16px;align-items:start">
    <div class="card">
      <div class="card-h"><span class="lbl">${esc(d.dataset)} · splits</span><span class="note">${totalCons} constructions · recipe ${esc(shortSha(d.recipe_sha256))}</span></div>
      ${d.splits.map(s => { const n = Object.values(s.experts).reduce((a, v) => a + v, 0) || 1; return `<div style="display:flex;flex-direction:column;gap:10px;padding:14px 16px;border-bottom:1px solid var(--line)">
        <div style="display:flex;align-items:baseline;gap:12px;flex-wrap:wrap"><span class="mono" style="font-size:14px;width:96px">${esc(s.name)}</span><span class="mono" style="font-size:20px">${s.rows}</span><span class="mono dim" style="font-size:11px">rows · ${s.constructions} constructions</span><div style="flex:1"></div>${shaTag(s.sha256)}</div>
        <div style="display:flex;gap:2px;height:8px">${Object.entries(s.experts).map(([e, k]) => `<div title="${esc(e)} ${k}" style="width:${k / n * 100}%;background:${color(e)};border-radius:1px"></div>`).join('')}</div>
        <div style="display:flex;gap:6px 16px;flex-wrap:wrap;font:400 11px/1 var(--mono);color:var(--muted)">${Object.entries(s.experts).map(([e, k]) => `<span style="display:flex;align-items:center;gap:6px"><span style="width:8px;height:8px;border-radius:1px;background:${color(e)}"></span>${esc(e)} ${k}</span>`).join('')}</div>
      </div>`; }).join('')}
    </div>
    <div class="card" style="padding:16px;display:flex;flex-direction:column;gap:14px">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px"><div style="display:flex;flex-direction:column;gap:6px"><span class="lbl">Benchmark</span><span style="font:600 17px/1.2 var(--sans)">${esc(b.name)}</span></div><span class="chip" style="--c:var(--muted);height:22px">⊘ FROZEN</span></div>
      <div style="display:flex;align-items:baseline;gap:8px"><span style="font:500 32px/1 var(--mono)">${b.tasks}</span><span style="font:400 13px/1 var(--sans);color:var(--muted)">tasks</span></div>
      ${shaTag(b.sha256)}
      <div style="display:flex;gap:10px;align-items:flex-start;padding:10px 12px;border:1px solid var(--line2);background:var(--bg);border-radius:7px"><span style="flex:none;width:14px;height:12px;margin-top:9px;border:1.5px solid var(--text);border-radius:2px;position:relative"><span style="position:absolute;left:1px;right:1px;top:-7px;height:7px;border:1.5px solid var(--text);border-bottom:0;border-radius:5px 5px 0 0"></span></span><span style="font:400 12.5px/1.5 var(--sans)">Held out. The suite is checksum-pinned and audited against the scene corpus on every read, and only <span class="mono" style="font-size:11.5px">manimgpt benchmark</span> loads it; no training entry point does.</span></div>
      <div class="kv" style="grid-template-columns:96px minmax(0,1fr);font-size:11.5px;gap:8px 10px;border-top:1px solid var(--line);padding-top:12px">
        <span class="k">families</span><span>${Object.entries(b.families).map(([k, v]) => `${esc(k)} ${v}`).join(' · ')}</span>
        <span class="k">manim</span><span>${esc(b.manim_version)}</span>
        <span class="k">provenance</span><span style="line-height:1.4">${esc(b.provenance)}</span>
        <span class="k">last run</span><span>${last ? `<button class="link mono" style="font-size:11.5px" data-act="go-run" data-arg="${esc(last.run)}">${esc(last.run)}</button> · ${last.generations ? `${last.syntax_valid} / ${last.generations} syntax-valid` : esc(last.errors[0] || 'no generations')}` : 'none yet'}</span>
      </div>
    </div>
  </div>
</div></main>`;
}

// ---------------------------------------------------------------- overlays
function palette() {
  if (!S.pal.open) return '';
  const items = palItems();
  S.pal.idx = Math.min(S.pal.idx, Math.max(items.length - 1, 0));
  let lastGroup = null;
  return `<div class="scrim" data-act="close-palette" style="place-items:start center;padding-top:12vh"><div class="modal" data-stop style="width:600px;border-radius:10px">
    <div style="display:flex;align-items:center;gap:10px;padding:13px 16px;border-bottom:1px solid var(--line)"><span class="mono" style="font-size:15px;color:var(--accent-ink)">›</span><input id="palInput" data-input="palq" value="${esc(S.pal.q)}" placeholder="Jump to runs, adapters or commands…" aria-label="Command palette" style="flex:1;background:transparent;border:0;outline:0;font:400 15px/1.2 var(--sans);color:var(--text)"><kbd>esc</kbd></div>
    <div style="max-height:380px;overflow:auto;padding:6px">${items.map((it, i) => { const h = it.group !== lastGroup; lastGroup = it.group; return `${h ? `<div class="lbl-dim" style="padding:10px 10px 6px">${esc(it.group)}</div>` : ''}<div data-act="pal-run" data-arg="${i}" style="display:flex;align-items:center;gap:10px;padding:8px 10px;border-radius:6px;cursor:pointer;background:${i === S.pal.idx ? 'var(--raise)' : 'transparent'}"><span style="flex:1;font:${it.mono ? '400 12.5px/1.2 var(--mono)' : '500 13px/1.2 var(--sans)'};white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(it.label)}</span><span class="mono dim" style="font-size:10.5px">${esc(it.hint)}</span></div>`; }).join('')}
    ${items.length ? '' : '<div style="padding:24px;text-align:center;color:var(--muted);font:400 13px/1.4 var(--sans)">No matches</div>'}</div>
    <div style="display:flex;gap:16px;padding:9px 16px;border-top:1px solid var(--line)" class="note"><span>↑↓ navigate</span><span>↵ open</span><span>esc close</span></div>
  </div></div>`;
}
function recodeDialog() {
  const r = S.recode;
  if (!r.open) return '';
  const disabled = r.pending || genActive() || !!busyJob() || !r.source.trim();
  const number = key => `<input type="number" min="1" max="2000" data-input="recode-${key}" value="${esc(r[key])}" style="width:90px" />`;
  return `<div class="scrim" data-act="recode-close"><div class="modal" data-stop role="dialog" aria-modal="true" aria-labelledby="recodeTitle" style="width:min(740px,95vw);padding:22px;display:flex;flex-direction:column;gap:12px">
    <h2 id="recodeTitle" style="margin:0">Recode a Manim scene</h2>
    <div style="display:flex;gap:12px;align-items:center;justify-content:space-between"><label for="recodeSource">Python source</label>
      <label class="note">Open a Python file <input type="file" accept=".py,text/x-python" data-change="recode-file" /></label></div>
    <textarea id="recodeSource" data-input="recode-source" spellcheck="false" rows="12" class="mono" style="width:100%;resize:vertical;max-height:40vh;padding:10px;background:var(--bg);color:var(--text);border:1px solid var(--line2)">${esc(r.source)}</textarea>
    <div style="display:flex;gap:8px;flex-wrap:wrap">
      <button class="btn" data-act="recode-run" data-arg="check" ${disabled ? 'disabled' : ''}>Check source</button>
      <button class="btn" data-act="recode-run" data-arg="fix" ${disabled ? 'disabled' : ''}>Fix common errors</button>
    </div>
    <label for="recodeInstruction">Rewrite a section with the local model</label>
    <input id="recodeInstruction" data-input="recode-instruction" value="${esc(r.instruction)}" maxlength="1200" placeholder="What should change in this section?" />
    <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
      <label>Start line ${number('start')}</label><label>End line ${number('end')}</label>
      <button class="btn" data-act="recode-select">Use selected lines</button>
      ${budgetPicker()}
      <button class="btn" data-act="recode-run" data-arg="rewrite" ${disabled || !r.instruction.trim() || !r.start || !r.end ? 'disabled' : ''}>Rewrite lines</button>
    </div>
    ${r.error ? `<div role="alert" style="color:var(--fail)">${esc(r.error)}</div>` : ''}
    <div class="note">Review the source and changes before rendering.</div>
    <button class="btn" data-act="recode-close" style="align-self:flex-end">Close</button>
  </div></div>`;
}
function approval() {
  const c = S.chat;
  if (!S.ap.open || !c?.source) return '';
  const scenes = c.checks?.scene_classes || [];
  const scene = scenes[0] || '';
  const ok = S.ap.ack && scenes.includes(S.ap.typed.trim());
  const r = S.host?.render || {};
  return `<div class="scrim" data-act="close-approval"><div class="modal" data-stop role="dialog" aria-modal="true" aria-labelledby="apTitle" style="width:540px">
    <div style="padding:18px 20px 14px;display:flex;flex-direction:column;gap:8px">
      <div style="display:flex;align-items:center;gap:8px">${led('var(--warn)')}<span style="font:600 10.5px/1 var(--sans);letter-spacing:.12em;text-transform:uppercase;color:var(--warn)">Execution approval</span></div>
      <div id="apTitle" style="font:600 17px/1.3 var(--sans)">Render generated code on this machine?</div>
      <div style="font:400 13px/1.5 var(--sans);color:var(--muted)">This runs the reviewed Python in a Manim subprocess with your user permissions. The worker limits memory, CPU time and wall time, but it is not a security sandbox. Static checks confirm structure only.</div>
    </div>
    <div style="margin:0 20px;padding:12px 14px;display:grid;grid-template-columns:84px minmax(0,1fr);gap:7px 12px;font:400 12px/1.4 var(--mono);background:var(--bg);border:1px solid var(--line);border-radius:8px">
      <span class="dim">source</span><span title="${esc(c.sha)}" style="word-break:break-all">sha256 ${esc(c.sha)}</span>
      <span class="dim">scene</span><span>${esc(scenes.join(', '))} · ${c.source.split('\n').length} lines</span>
      <span class="dim">worker</span><span class="muted">Job Object · ${S.renderQuality === '720p' ? '1280×720 @ 24' : r.pixel_width + '×' + r.pixel_height + ' @ ' + r.frame_rate} fps · ${r.cpu_cores} cores · ${r.process_commit_limit_mib} MiB · ${r.wall_seconds_per_group} s wall</span>
      <span class="dim">scope</span><span class="muted">this hash only · this session</span>
    </div>
    <div style="padding:16px 20px;display:flex;flex-direction:column;gap:12px">
      <button data-act="ap-ack" style="display:flex;align-items:flex-start;gap:10px;border:0;background:transparent;padding:0;text-align:left"><span style="flex:none;width:16px;height:16px;margin-top:1px;border:1px solid ${S.ap.ack ? 'var(--warn)' : 'var(--line2)'};background:${S.ap.ack ? 'var(--warn)' : 'transparent'};border-radius:4px;display:grid;place-items:center;font:700 11px/1 var(--sans);color:#1A1000">${S.ap.ack ? '✓' : ''}</span><span style="font:400 13px/1.45 var(--sans)">I have read the extracted source and accept the risk of running it.</span></button>
      <button class="btn" data-act="ap-vision" aria-pressed="${Boolean(S.ap.vision)}">${S.ap.vision ? '☑' : '☐'} Cloud visual review</button>
      <span class="note">Sends sampled frames, the scene prompt, and saved review corrections to the configured MiniMax service.</span>
      <label class="field"><span style="font-weight:400">Type the scene class name to confirm</span><input class="input" id="apTyped" data-input="aptyped" value="${esc(S.ap.typed)}" placeholder="${esc(scene)}" autocomplete="off" spellcheck="false" style="height:36px;border-radius:8px"></label>
    </div>
    <div style="display:flex;justify-content:flex-end;gap:8px;padding:12px 20px 18px">
      <button class="btn" data-act="close-approval">Cancel</button>
      <button class="btn warn" data-act="approve" ${ok && !busyJob() ? '' : 'disabled'}>Approve &amp; render</button>
    </div>
  </div></div>`;
}
function toastView() {
  if (!S.toast) return '';
  return `<div style="position:fixed;bottom:24px;left:calc(50% + 130px);transform:translateX(-50%);z-index:70;display:flex;align-items:center;gap:8px;padding:9px 14px;background:var(--panel);border:1px solid var(--line2);border-radius:8px;box-shadow:var(--shadow);font:500 12px/1.3 var(--mono);max-width:min(560px,90vw)"><span style="color:${S.toast.c}">${S.toast.mark}</span><span>${esc(S.toast.msg)}</span></div>`;
}

// ---------------------------------------------------------------- render
function render() {
  document.documentElement.dataset.theme = S.theme;
  const app = document.getElementById('app');
  if (!S.auth) {
    morph(app, `<div style="min-height:100vh;display:grid;place-items:center;padding:24px"><div class="card" style="max-width:520px;padding:24px;display:flex;flex-direction:column;gap:10px"><span class="lbl" style="color:var(--warn)">Session token missing</span><span style="font:600 17px/1.3 var(--sans)">Open the link printed by <span class="mono">manimgpt ui</span></span><span style="font:400 13px/1.5 var(--sans);color:var(--muted)">This local server only answers requests that carry the token from its launch URL. Each launch makes a new token.</span></div></div>`);
    return;
  }
  const screens = { chat: studio, overview, runs: runsScreen, run: runDetail, train, adapters: adaptersScreen, eval: evalScreen, data: dataScreen };
  const thread = document.getElementById('thread');
  const stick = thread && thread.scrollHeight - thread.scrollTop - thread.clientHeight < 80;
  morph(app, sidebar() + (screens[S.screen] || studio)() + palette() + recodeDialog() + approval() + compareModal() + toastView());
  const th = document.getElementById('thread');
  if (th && stick && (S.chat?.state === 'streaming' || S.chat?.state === 'loading')) th.scrollTop = th.scrollHeight;
}

// ---------------------------------------------------------------- events
const ACT = {
  'go': a => go(a),
  'go-run': a => go('run', a),
  'go-overview': () => go('overview'),
  'go-runs-close': () => { S.cmp = { open: false }; go('runs'); },
  'new-chat': newChat,
  'open-chat': a => { if (genActive() && S.chat.id !== a) { toast('A generation is still running', 'var(--warn)', '!'); return; } go('chat', a); },
  'theme': toggleTheme,
  'palette': openPalette,
  'close-palette': () => { S.pal.open = false; update(); },
  'pal-run': a => { const it = palItems()[Number(a)]; S.pal.open = false; update(); it?.run(); },
  'copy': a => copy(a),
  'copy-text': a => {
    const c = S.chat;
    if (a === 'diff') {
      const lines = comparisonLines(c, counterpart(c));
      if (lines) copy(lines.map(({s, t}) => s + t).join('\n'));
    } else {
      copy(a === 'changes' ? c.recode.diff : a === 'raw' ? c.raw : c.source || '');
    }
  },
  'recode-open': a => {
    S.recode.visualRepair = null;
    if (a === 'current' && S.chat?.source != null) {
      Object.assign(S.recode, { source: S.chat.source, instruction: '', start: '', end: '', error: null, visualRepair: null });
    }
    S.recode.open = true;
    update();
    requestAnimationFrame(() => document.getElementById('recodeSource')?.focus());
  },
  'recode-close': () => { S.recode.open = false; update(); },
  'recode-run': startRecode,
  'recode-select': () => {
    const editor = document.getElementById('recodeSource');
    if (!editor) return;
    const { value, selectionStart, selectionEnd } = editor;
    S.recode.start = String(value.slice(0, selectionStart).split('\n').length);
    const end = selectionEnd > selectionStart && value[selectionEnd - 1] === '\n' ? selectionEnd - 1 : selectionEnd;
    S.recode.end = String(value.slice(0, end).split('\n').length);
    update();
  },
  'suggest': a => { setComposer(a, true); previewRoute(); update(); },
  'model-menu': () => { S.modelMenu = !S.modelMenu; S.fixMenu = false; update(); },
  'pick-model': a => { S.model = a; S.modelMenu = false; update(); },
  'fix-menu': () => { S.fixMenu = !S.fixMenu; S.modelMenu = false; if (S.fixMenu) loadFixtures(); update(); },
  'variant': a => { S.variant = a; previewRoute(); update(); },
  'try-verified': () => {
    setComposer(S.chat.prompt);
    S.variant = 'verified';
    send();
  },
  'storyboard-approach': value => {
    if (S.chat?.decision?.ir?.family !== 'vector_addition' || genActive() || busyJob()) return;
    restoreRequest(S.chat); send(value);
  },
  'revise-request': () => {
    restoreRequest(S.chat);
    update();
  },
  'send': send,
  'cancel-gen': () => { if (S.chat?.jobId) api(`/api/jobs/${S.chat.jobId}/cancel`, {}).catch(() => {}); },
  'retry': () => { if (S.chat?.variant === 'recode') { ACT['recode-open'](); } else if (S.chat?.prompt && !genActive()) { restoreRequest(S.chat); send(); } },
  'retry-long': () => {
    if (!S.chat?.prompt || genActive()) return;
    restoreRequest(S.chat);
    S.budget = 'long';
    send();
  },
  'toggle-route': () => { S.routeOpen = !S.routeOpen; update(); },
  'out-tab': async a => {
    S.outTab = a; update();
    if (a === 'diff') {
      const other = counterpart(S.chat);
      if (other && S.diffWith?.id !== other.id) {
        try { const g = await api('/api/generation/' + encodeURIComponent(other.id)); S.diffWith = { id: other.id, source: g.source }; } catch (e) { toast(e.message, 'var(--fail)', '!'); }
        update();
      }
    }
  },
  'render-fixture': a => { S.fixMenu = false; startRender('render-fixture', { fixture: a }); },
  'open-approval': () => { S.ap = { open: true, ack: false, typed: '' }; update(); setTimeout(() => document.getElementById('apTyped')?.focus(), 30); },
  'close-approval': () => { S.ap.open = false; update(); },
  'ap-ack': () => { S.ap.ack = !S.ap.ack; update(); },
  'ap-vision': () => { S.ap.vision = !S.ap.vision; update(); },
  'approve': () => {
    const c = S.chat, typed = S.ap.typed.trim();
    if (!S.ap.ack || !c.checks?.scene_classes?.includes(typed)) return;
    S.approvals[c.sha] = typed;
    S.ap.open = false;
    startRender('render-approved', { run: c.id, sha256: c.sha, scene_class: typed, typed_scene_class: typed, acknowledged: true, quality: S.renderQuality, vision_review: Boolean(S.ap.vision) });
  },
  'render-approved': () => {
    const c = S.chat, scene = S.approvals[c.sha];
    if (scene) startRender('render-approved', { run: c.id, sha256: c.sha, scene_class: scene, typed_scene_class: scene, acknowledged: true, quality: S.renderQuality });
  },
  'play': () => { const v = document.getElementById('mgVideo'); if (v) { if (v.paused) v.play(); else v.pause(); } },
  'seek-to': a => { const v = document.getElementById('mgVideo'); if (v && v.duration) v.currentTime = Math.max(0, Math.min(v.duration, Number(a) || 0)); },
  'visual-repair': issue => visualAction('repair', { issue }, result => {
    if (result.quality) S.renderQuality = result.quality;
    if (result.generation) { go('chat', result.generation); return; }
    Object.assign(S.recode, { open: true, source: result.source, instruction: result.instruction,
      start: result.range[0] || '', end: result.range[1] || '', visualRepair: result.repair, error: null });
  }),
  'visual-dismiss': issue => { S.player.dismissed[issue] = !S.player.dismissed[issue]; update(); },
  'visual-release': () => visualAction('release', { reason: S.player.visualReason,
    dismissed: Object.keys(S.player.dismissed).filter(id => S.player.dismissed[id]) },
  (result, p) => { p.release = result.release_status; }),
  'visual-confirm': () => visualAction('confirm', {}, (result, p) => { p.rule = result; }),
  'visual-toggle': () => visualAction('rule', { id: S.player.rule.id, enabled: !S.player.rule.enabled },
    (result, p) => { p.rule = result; }),
  'visual-disable-applied': async id => {
    const chat = S.chat;
    try {
      await api('/api/visual/rule', { id, enabled: false });
      if (S.chat === chat) chat.visualRules = chat.visualRules.map(rule => rule.id === id ? { ...rule, enabled: false } : rule);
      update();
    } catch (e) { toast(e.message, 'var(--fail)', '!'); }
  },
  'seek': (a, el, e) => { const v = document.getElementById('mgVideo'); if (!v || !v.duration) return; const r = el.getBoundingClientRect(); v.currentTime = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * v.duration; },
  'send-critic-feedback': async () => {
    const p = S.player;
    if (!p?.renderRun || !p.feedbackText?.trim() || p.feedbackPending || p.feedbackSaved) return;
    p.feedbackPending = true; update();
    try {
      await api('/api/vision-feedback', { run: p.renderRun, feedback: p.feedbackText });
      p.feedbackSaved = true;
      toast('Correction saved for future visual reviews', 'var(--pass)', '✓');
    } catch (e) { toast(e.message, 'var(--fail)', '!'); }
    finally { p.feedbackPending = false; update(); }
  },
  'run-filter': a => { S.runFilter = a; update(); },
  'hash': async a => {
    const key = `${S.run.summary.id}/${a}`;
    S.shas[key] = null; update();
    try { S.shas[key] = (await api(`/api/runs/${encodeURIComponent(S.run.summary.id)}/sha?path=${encodeURIComponent(a)}`)).sha256; }
    catch (e) { delete S.shas[key]; toast(e.message, 'var(--fail)', '!'); }
    update();
  },
  'all-arts': () => { S.allArts = !S.allArts; update(); },
  'train-tab': a => { S.train.tab = a; S.train.pre = null; S.train.retryAt = null; update(); },
  'gate-precision': a => { S.train.g.precision = a; update(); },
  'gate-toggle': a => { S.train.g[a] = !S.train.g[a]; update(); },
  'preflight': runPreflight,
  'stop-retry': () => { S.train.retryAt = null; update(); },
  'start-train': startTrain,
  'cancel-train': () => { const id = S.train.liveJob; if (id) api(`/api/jobs/${id}/cancel`, {}).then(() => toast('Stopping job')).catch(e => toast(e.message, 'var(--fail)', '!')); },
  'clear-live': () => { S.train.liveJob = null; S.train.live = null; update(); },
  'sel-adapter': a => { S.sel = S.sel.includes(a) ? S.sel.filter(x => x !== a) : [...S.sel, a]; update(); },
  'open-compare': async () => {
    const modal = { open: true, checking: true, rows: [], runs: [...S.sel] };
    S.cmp = modal; update();
    try { Object.assign(modal, await api('/api/provenance', { runs: modal.runs })); }
    catch (e) { modal.error = e.message; }
    finally { modal.checking = false; if (S.cmp === modal) update(); }
  },
  'close-compare': () => { S.cmp = { open: false }; update(); },
  'start-compare': async () => {
    const modal = S.cmp;
    if (!modal.ok || modal.job || modal.starting || busyJob()) return;
    modal.starting = true;
    update();
    try { const job = await api('/api/jobs', { kind: 'compare', runs: modal.runs }); modal.job = job; S.jobs = [job, ...S.jobs]; }
    catch (e) { modal.error = e.message; }
    finally { modal.starting = false; update(); }
  },
  'ev-source': a => { S.evSource = a; if (!S.evaluation[a]) loadEval(); update(); },
  'ev-metric': a => { S.evMetric = a; update(); },
  'all-routes': () => { S.allRoutes = !S.allRoutes; update(); },
};
const INPUT = {
  histQ: v => { S.histQ = v; },
  draft: (v, el) => { S.draft = v; el.style.height = 'auto'; el.style.height = Math.min(200, el.scrollHeight) + 'px'; previewRoute(); },
  palq: v => { S.pal.q = v; S.pal.idx = 0; },
  aptyped: v => { S.ap.typed = v; },
  'render-quality': v => { S.renderQuality = v; },
  'generation-budget': v => { S.budget = v; },
  'vision-feedback': v => { if (S.player) S.player.feedbackText = v; },
  'visual-reason': v => { if (S.player) S.player.visualReason = v; },
  'recode-source': v => { S.recode.source = v; },
  'recode-instruction': v => { S.recode.instruction = v; },
  'recode-start': v => { S.recode.start = v; },
  'recode-end': v => { S.recode.end = v; },
};
document.addEventListener('click', e => {
  const t = e.target.closest('[data-act]');
  const stop = e.target.closest('[data-stop]');
  if (stop && t && !stop.contains(t)) return;
  if (!t) {
    if (S.modelMenu || S.fixMenu) { S.modelMenu = false; S.fixMenu = false; update(); }
    return;
  }
  if (t.disabled) return;
  const fn = ACT[t.dataset.act];
  if (fn) { e.preventDefault(); fn(t.dataset.arg, t, e); }
});
document.addEventListener('input', e => {
  const k = e.target.dataset?.input;
  if (!k) return;
  if (k.startsWith('train.')) { S.train.d[k.slice(6)] = e.target.value; update(); return; }
  INPUT[k]?.(e.target.value, e.target);
  update();
});
document.addEventListener('change', e => {
  const k = e.target.dataset?.change;
  if (k?.startsWith('train.')) { S.train.d[k.slice(6)] = e.target.value; update(); }
  if (k === 'recode-file') {
    const file = e.target.files?.[0];
    if (!file) return;
    if (file.size > 30000) {
      S.recode.error = 'Use a Python file of at most 30,000 bytes.';
      update();
      return;
    }
    file.text().then(source => {
      S.recode.source = source;
      S.recode.start = ''; S.recode.end = ''; S.recode.error = null;
      update();
    }).catch(() => { S.recode.error = 'Could not read this Python file.'; update(); });
  }
});
document.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); if (S.pal.open) { S.pal.open = false; update(); } else openPalette(); return; }
  if (e.key === 'Escape') {
    if (S.pal.open) S.pal.open = false;
    else if (S.ap.open) S.ap.open = false;
    else if (S.recode.open) S.recode.open = false;
    else if (S.cmp.open) S.cmp = { open: false };
    else { S.modelMenu = false; S.fixMenu = false; }
    update(); return;
  }
  if (S.pal.open) {
    const n = palItems().length;
    if (e.key === 'ArrowDown') { e.preventDefault(); S.pal.idx = (S.pal.idx + 1) % Math.max(n, 1); update(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); S.pal.idx = (S.pal.idx - 1 + n) % Math.max(n, 1); update(); }
    else if (e.key === 'Enter') { e.preventDefault(); ACT['pal-run'](String(S.pal.idx)); }
    return;
  }
  if (e.target.id === 'composer' && e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
  if (e.target.id === 'apTyped' && e.key === 'Enter') { e.preventDefault(); ACT.approve(); }
});
// Media events do not bubble; a capturing listener still sees them.
const clock = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
['timeupdate', 'loadedmetadata', 'play', 'pause', 'ended'].forEach(type => document.addEventListener(type, e => {
  const v = e.target;
  if (v.id !== 'mgVideo' || !S.player) return;
  S.player.pos = v.duration ? v.currentTime / v.duration : 0;
  S.player.time = `${clock(v.currentTime)} / ${clock(v.duration || 0)}`;
  S.player.playing = !v.paused && !v.ended;
  const seek = document.getElementById('mgSeek'), time = document.getElementById('mgTime'), play = document.getElementById('mgPlay');
  if (seek) seek.style.width = `${S.player.pos * 100}%`;
  if (time) time.textContent = S.player.time;
  if (play) play.textContent = S.player.playing ? '❚❚' : '▶';
}, true));

// ---------------------------------------------------------------- polling
let lastJobs = '';
let stateTimer;
let statePending = false;
async function tick() {
  if (!TOKEN || document.hidden || statePending) return;
  statePending = true;
  try {
    const st = await api('/api/state');
    const known = new Map(S.jobs.map(job => [job.id, job]));
    S.ram = st.ram; S.lock = st.lock;
    S.jobs = st.jobs.map(job => {
      const previous = known.get(job.id);
      return previous && !jobActive(previous) && jobActive(job) ? previous : job;
    });
    S.spark.push(st.ram.available_mib);
    if (S.spark.length > 60) S.spark.shift();
    const sig = S.jobs.map(j => j.id + j.state).join();
    if (sig !== lastJobs) {
      lastJobs = sig;
      if (!S.train.liveJob) { const tj = S.jobs.find(j => j.kind.startsWith('train') && jobActive(j)); if (tj) S.train.liveJob = tj.id; }
      const g = S.jobs.find(j => j.kind === 'generate' && jobActive(j));
      if (g && !S.chat?.jobId && S.screen === 'chat' && !S.chat) {
        S.chat = { id: null, prompt: g.label.replace(/^generate · /, ''), state: 'queued', raw: '', frag: 0, jobId: g.id };
        pollGen(S.chat);
      }
      if (S.screen === 'runs' || S.screen === 'overview') loadRuns();
      if (S.screen === 'adapters') loadAdapters();
    }
    update();
  } catch { /* server stopped or token missing */ }
  finally {
    statePending = false;
    if (!document.hidden) stateTimer = setTimeout(tick, busyJob() || S.screen === 'overview' ? 1000 : 3000);
  }
}
document.addEventListener('visibilitychange', () => {
  clearTimeout(stateTimer);
  if (!document.hidden) tick();
});
setInterval(() => {
  if (!TOKEN || document.hidden) return;
  const t = S.train;
  if (S.screen === 'run' && S.run?.summary?.status === 'RUNNING') loadRun(S.run.summary.id);
  if (t.liveJob && (S.screen === 'train')) { const j = jobById(t.liveJob); if (j && (j.state === 'running' || j.state === 'queued' || !t.live || t.live.summary.status === 'RUNNING')) loadLive(); }
  if ((S.screen === 'runs' || S.screen === 'overview') && Date.now() - S.runsAt > 5000) loadRuns();
  if (t.retryAt && !t.checking && Date.now() >= t.retryAt && S.screen === 'train') runPreflight();
  if (S.player?.state === 'rendering' || t.retryAt) update();
}, 1500);
setInterval(() => { if (TOKEN && !document.hidden) loadHost(); }, 20000);

// ---------------------------------------------------------------- start
window.addEventListener('hashchange', route);
document.documentElement.dataset.theme = S.theme;
if (!TOKEN) S.auth = false;
if (TOKEN) { loadHost(); loadHistory(); tick(); }
route();
