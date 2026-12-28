// RulZ Model Quantization Optimizer: the page. Plain JavaScript, no build step.
'use strict';

// The launcher opens the page at #t=<token>; it is kept for this window only and taken out of the address bar.
const TOKEN = (() => {
  const m = location.hash.match(/[#&]t=([A-Za-z0-9_-]+)/);
  if (m) {
    sessionStorage.setItem('rulz-mqo-token', m[1]);
    history.replaceState(null, '', location.pathname + location.search);
  }
  return sessionStorage.getItem('rulz-mqo-token') || '';
})();
const $ = (sel, root = document) => root.querySelector(sel);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

// Lucide icons (lucide.dev, ISC licence), outline, 24-unit box.
const ICONS = {
  list: '<path d="M3 12h.01"/><path d="M3 18h.01"/><path d="M3 6h.01"/><path d="M8 12h13"/><path d="M8 18h13"/><path d="M8 6h13"/>',
  plus: '<path d="M5 12h14"/><path d="M12 5v14"/>',
  cloud: '<path d="M17.5 19H9a7 7 0 1 1 6.71-9h1.79a4.5 4.5 0 1 1 0 9Z"/>',
  cpu: '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>',
  moon: '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>',
  stop: '<circle cx="12" cy="12" r="10"/><rect x="9" y="9" width="6" height="6" rx="1"/>',
  octagonX: '<path d="m15 9-6 6"/><path d="M2.586 16.726A2 2 0 0 1 2 15.312V8.688a2 2 0 0 1 .586-1.414l4.688-4.688A2 2 0 0 1 8.688 2h6.624a2 2 0 0 1 1.414.586l4.688 4.688A2 2 0 0 1 22 8.688v6.624a2 2 0 0 1-.586 1.414l-4.688 4.688a2 2 0 0 1-1.414.586H8.688a2 2 0 0 1-1.414-.586z"/><path d="m9 9 6 6"/>',
  rotate: '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/>',
  trash: '<path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/><line x1="10" x2="10" y1="11" y2="17"/><line x1="14" x2="14" y1="11" y2="17"/>',
  folder: '<path d="m6 14 1.5-2.9A2 2 0 0 1 9.24 10H20a2 2 0 0 1 1.94 2.5l-1.54 6a2 2 0 0 1-1.95 1.5H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h3.9a2 2 0 0 1 1.69.9l.81 1.2a2 2 0 0 0 1.67.9H18a2 2 0 0 1 2 2v2"/>',
  play: '<polygon points="6 3 20 12 6 21 6 3"/>',
  loader: '<path d="M21 12a9 9 0 1 1-6.219-8.56"/>',
  check: '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
  tick: '<path d="M20 6 9 17l-5-5"/>',
  alert: '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
  xCircle: '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/>',
  clock: '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
  refresh: '<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/>',
  file: '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/>',
  terminal: '<polyline points="4 17 10 11 4 5"/><line x1="12" x2="20" y1="19" y2="19"/>',
  wallet: '<path d="M19 7V4a1 1 0 0 0-1-1H5a2 2 0 0 0 0 4h15a1 1 0 0 1 1 1v4h-3a2 2 0 0 0 0 4h3a1 1 0 0 0 1-1v-2a1 1 0 0 0-1-1"/><path d="M3 5v14a2 2 0 0 0 2 2h15a1 1 0 0 0 1-1v-4"/>',
  key: '<path d="m15.5 7.5 2.3 2.3a1 1 0 0 0 1.4 0l2.1-2.1a1 1 0 0 0 0-1.4L19 4"/><path d="m21 2-9.6 9.6"/><circle cx="7.5" cy="15.5" r="5.5"/>',
  wrench: '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/>',
  sliders: '<line x1="21" x2="14" y1="4" y2="4"/><line x1="10" x2="3" y1="4" y2="4"/><line x1="21" x2="12" y1="12" y2="12"/><line x1="8" x2="3" y1="12" y2="12"/><line x1="21" x2="16" y1="20" y2="20"/><line x1="12" x2="3" y1="20" y2="20"/><line x1="14" x2="14" y1="2" y2="6"/><line x1="8" x2="8" y1="10" y2="14"/><line x1="16" x2="16" y1="18" y2="22"/>',
  image: '<rect width="18" height="18" x="3" y="3" rx="2" ry="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/>',
  layers: '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>',
};
const icon = (name, cls = '') => `<svg class="rz-icon ${cls}" viewBox="0 0 24 24" aria-hidden="true">${ICONS[name]}</svg>`;

// ---- API ----
async function api(path, body) {
  const opts = { headers: { 'X-RulZ-Token': TOKEN } };
  if (body !== undefined) {
    opts.method = 'POST';
    opts.headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(body);
  }
  const r = await fetch(path, opts);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
  return data;
}

// ---- formatting ----
function duration(s) {
  s = Math.max(0, Math.round(s || 0));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60;
  return h ? `${h}:${String(m).padStart(2, '0')}:${String(x).padStart(2, '0')}` : `${m}:${String(x).padStart(2, '0')}`;
}
const money = (v) => (v == null ? '' : `$${Number(v).toFixed(2)}`);
const when = (t) => (t ? new Date(t * 1000).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }) : '');
const bytes = (n) => (n > 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n > 1e6 ? `${(n / 1e6).toFixed(1)} MB` : n > 1e3 ? `${Math.round(n / 1e3)} kB` : `${n} B`);

const STATUS = {
  queued: ['', 'clock', 'Queued'],
  starting: ['ok', 'dot', 'Starting'],
  running: ['ok', 'dot', 'Running'],
  stopping: ['warn', 'loader', 'Stopping'],
  succeeded: ['ok', 'check', 'Finished'],
  failed: ['danger', 'xCircle', 'Failed'],
  stopped: ['', 'stop', 'Stopped'],
  cancelled: ['', 'xCircle', 'Cancelled'],
  killed: ['danger', 'octagonX', 'Ended at once'],
  lost: ['warn', 'alert', 'No exit code'],
};
function statusBadge(status) {
  const [kind, ic, word] = STATUS[status] || ['', 'alert', status];
  const mark = ic === 'dot' ? '<span class="rz-dot"></span>' : icon(ic, ic === 'loader' ? 'spin' : '');
  return `<span class="rz-badge ${kind ? 'rz-badge--' + kind : ''}">${mark}${esc(word)}</span>`;
}
const targetBadge = (j) => (j.target === 'vast'
  ? `<span class="rz-badge">${icon('cloud')}vast.ai</span>`
  : `<span class="rz-badge">${icon('cpu')}This PC</span>`);
const isActive = (j) => ['queued', 'starting', 'running', 'stopping'].includes(j.status);
const kindWord = (j) => (j.dry_run ? 'Dry run' : { run: 'Run', verify: 'Verify', build: 'Build', calibrate: 'Calibrate', measure: 'Measure', depth: 'Block test', blocks: { prune: 'Remove blocks', lora: 'Fit a LoRA' }[j.args?.[0]] || 'Blocks' }[j.command] || j.command);

function progressBar(j) {
  if (!isActive(j) || j.status === 'queued') return '';
  const p = j.progress || {};
  if (p.step && p.steps) return `<div class="rz-progress" role="progressbar" aria-valuenow="${p.step}" aria-valuemax="${p.steps}"><div class="rz-progress__fill" style="width:${Math.min(100, (100 * p.step) / p.steps)}%"></div></div>`;
  return '<div class="rz-progress" role="progressbar"><div class="rz-progress__fill rz-progress__fill--busy"></div></div>';
}
function phaseText(j) {
  const p = j.progress || {};
  if (j.status === 'queued') return j.queue_note || 'Waiting';
  let t = p.phase || (isActive(j) ? 'Starting' : '');
  if (p.step && p.steps) t += ` ${p.step}/${p.steps}`;
  if (p.detail) t += ` (${p.detail})`;
  return t;
}
function costOf(j) {
  if (j.cost_final != null) return { value: money(j.cost_final), sub: 'final, from remote_run.json' };
  if (j.cost_so_far != null) return { value: '≈ ' + money(j.cost_so_far), sub: `at $${j.progress.rate.toFixed(3)}/hour` };
  if (j.progress && j.progress.estimate_usd != null) return { value: money(j.progress.estimate_usd), sub: `estimate, limit ${money(j.progress.limit_usd)}` };
  return null;
}

// ---- state ----
const S = { page: 'jobs', state: null, selected: null, logEnd: -1, logJob: null, follow: true, vast: null, vastTimer: 0, busy: false };

// ---- shell ----
function setPage(page) {
  S.page = page;
  document.querySelectorAll('.nav').forEach((b) => b.setAttribute('aria-current', b.dataset.page === page ? 'page' : 'false'));
  S.logJob = null;
  showTools(page);
  render();
  $('#page').scrollTop = 0;
}

// ---- the tools (the dashboard: job builder, mix, verify) ----
// One frame for all three pages, made the first time and kept, so a loaded report or a half-written job stays.
const TOOL_PAGES = ['job', 'mix', 'verify'];
const themeName = () => (document.documentElement.dataset.theme === 'light' ? 'light' : 'dark');
function showTools(page) {
  const on = TOOL_PAGES.includes(page);
  $('#page').classList.toggle('tools-mode', on);
  $('#view').hidden = on;
  $('#tools-host').hidden = !on;
  if (!on) return;
  const f = $('#tools-frame');
  if (!f) {
    $('#tools-host').innerHTML = `<iframe id="tools-frame" title="Job builder, mix and verify" src="/tools?page=${page}&theme=${themeName()}"></iframe>`;
    return;
  }
  try { f.contentWindow.mqoTools.show(page); } catch (e) {}
}
// The tools once their page has loaded.
async function tools(page) {
  setPage(page);
  for (let i = 0; i < 200; i++) {
    try {
      const w = $('#tools-frame').contentWindow;
      if (w.mqoTools && w.document.readyState === 'complete') return w.mqoTools;
    } catch (e) {}
    await new Promise((r) => setTimeout(r, 50));
  }
  throw new Error('The tools page did not open.');
}
// What the tools page calls.
window.mqoApp = {
  token: () => TOKEN,
  runJob(path) { S.newJobPath = path; setPage('new'); },
};
document.querySelectorAll('.nav').forEach((b) => b.addEventListener('click', () => setPage(b.dataset.page)));

function themeButton() {
  const light = document.documentElement.dataset.theme === 'light';
  $('#theme-btn').innerHTML = icon(light ? 'moon' : 'sun');
  $('#theme-btn').title = light ? 'Dark theme' : 'Light theme';
  $('#mark').src = light ? 'mark-light.png' : 'mark.png';
}
$('#theme-btn').addEventListener('click', () => {
  const light = document.documentElement.dataset.theme !== 'light';
  if (light) document.documentElement.dataset.theme = 'light'; else delete document.documentElement.dataset.theme;
  try { localStorage.setItem('rulz-mqo-theme', light ? 'light' : 'dark'); } catch (e) {}
  themeButton();
  try { $('#tools-frame').contentWindow.mqoTools.setTheme(themeName()); } catch (e) {}
});
themeButton();

$('#quit-btn').addEventListener('click', () => {
  const running = (S.state?.jobs || []).filter(isActive).length;
  const checking = (S.state?.jobs || []).some((j) => j.cleanup?.state === 'checking');
  confirmDialog({
    title: 'Quit the app?',
    body: (checking ? '<p>The app is still looking for the vast.ai instance of a job you ended at once. If you quit now, it goes on when you open the app again; until then the instance may cost money.</p>' : '') + (running
      ? `<p>${running} job${running > 1 ? 's are' : ' is'} still running or queued. Running jobs carry on without the app and show here again when you open it. Queued jobs wait until you open it again.</p>`
      : `<p>Closes the window and stops the app in the background.${checking ? '' : ' Nothing is running.'}</p>`),
    ok: 'Quit', danger: false,
    action: async () => { await api('/api/quit', {}); document.body.innerHTML = '<div class="empty" style="padding-top:20vh">RulZ Model Quantization Optimizer has quit. You can close this window.</div>'; window.close(); },
  });
});

function toast(message, kind = 'danger') {
  const el = document.createElement('div');
  el.className = `notice notice--${kind} toast`;
  el.setAttribute('role', 'alert');
  el.innerHTML = `${icon(kind === 'ok' ? 'check' : 'alert')}<div>${esc(message)}</div>`;
  document.body.appendChild(el);
  setTimeout(() => el.remove(), 6000);
}

function confirmDialog({ title, body, ok, danger = true, action }) {
  const overlay = $('#overlay');
  overlay.innerHTML = `<div class="scrim"><div class="rz-dialog" role="dialog" aria-modal="true" aria-labelledby="dlg-title">
    <div class="rz-dialog__head"><h2 class="rz-dialog__title" id="dlg-title">${esc(title)}</h2></div>
    <div class="rz-dialog__body">${body}</div>
    <div class="rz-dialog__foot"><button class="rz-btn rz-btn--secondary" data-x="cancel">Cancel</button>
    <button class="rz-btn ${danger ? 'rz-btn--danger' : 'rz-btn--primary'}" data-x="ok">${esc(ok)}</button></div></div></div>`;
  const close = () => { overlay.innerHTML = ''; document.removeEventListener('keydown', onKey); };
  const onKey = (e) => { if (e.key === 'Escape') close(); };
  document.addEventListener('keydown', onKey);
  $('[data-x="cancel"]', overlay).addEventListener('click', close);
  $('.scrim', overlay).addEventListener('click', (e) => { if (e.target.classList.contains('scrim')) close(); });
  const okBtn = $('[data-x="ok"]', overlay);
  okBtn.addEventListener('click', async () => {
    okBtn.disabled = true;
    try { await action(); close(); } catch (e) { okBtn.disabled = false; toast(e.message); }
  });
  $('[data-x="cancel"]', overlay).focus();
}

function railCard() {
  const jobs = S.state?.jobs || [];
  const running = jobs.filter((j) => ['starting', 'running', 'stopping'].includes(j.status));
  const queued = jobs.filter((j) => j.status === 'queued');
  const card = $('#running-card');
  if (!running.length && !queued.length) { card.innerHTML = '<strong>Nothing running</strong>Start a job from New job.'; }
  else {
    card.innerHTML = `<strong>${running.length} running${queued.length ? `, ${queued.length} queued` : ''}</strong>` +
      running.slice(0, 3).map((j) => `<div>${esc(j.name)}: ${esc(phaseText(j))}</div>`).join('');
  }
  const c = $('#count-jobs');
  c.hidden = !(running.length + queued.length);
  c.textContent = running.length + queued.length;
}

// ---- pages ----
function render() {
  const v = $('#view');
  if (TOOL_PAGES.includes(S.page)) return;
  if (S.page === 'jobs') return renderJobs(v);
  if (S.page === 'new') return renderNew(v);
  if (S.page === 'vast') return renderVast(v);
  if (S.page === 'settings') return renderSettings(v);
}

// Jobs
function renderJobs(v) {
  const jobs = S.state?.jobs || [];
  if (!$('#jobs-root', v)) {
    v.innerHTML = `<div id="jobs-root">
      <div class="page-head"><div><h1>Jobs</h1><p class="lead">Every measurement, verify and build you started, on this PC or on a rented vast.ai GPU.</p></div>
      <button class="rz-btn rz-btn--primary" id="to-new">${icon('plus')}New job</button></div>
      <div class="jobs-layout"><div class="job-list" id="job-list"></div><div class="detail" id="detail"></div></div></div>`;
    $('#to-new', v).addEventListener('click', () => setPage('new'));
    S.logJob = null;
    S.listHtml = null;
  }
  if (!S.selected || !jobs.find((j) => j.id === S.selected)) S.selected = jobs[0]?.id || null;
  const list = $('#job-list', v);
  const html = jobs.length ? jobs.map((j) => {
    const cost = costOf(j);
    return `<button class="job-row" data-id="${esc(j.id)}" aria-current="${j.id === S.selected}">
      <div class="job-row__top"><span class="job-row__name">${esc(j.name)}</span>${statusBadge(j.status)}</div>
      ${progressBar(j)}
      <div class="job-row__meta"><span>${icon(j.target === 'vast' ? 'cloud' : 'cpu', 'rz-icon-sm')}${esc(kindWord(j))}</span>
      <span>${esc(phaseText(j) || when(j.created))}</span>
      ${j.started ? `<span class="tabular">${icon('clock', 'rz-icon-sm')}${duration(j.elapsed)}</span>` : ''}
      ${cost ? `<span class="tabular">${esc(cost.value)}</span>` : ''}</div></button>`;
  }).join('') : `<div class="card empty">${icon('layers')}<div>No jobs yet.</div><div class="caption">Start one from <b>New job</b>.</div></div>`;
  if (html !== S.listHtml) {  // most polls bring nothing new
    S.listHtml = list.innerHTML = html;
    list.querySelectorAll('.job-row').forEach((b) => b.addEventListener('click', () => { S.selected = b.dataset.id; S.logJob = null; renderJobs(v); }));
  }
  renderDetail($('#detail', v));
}

async function renderDetail(el) {
  if (!S.selected) { el.innerHTML = ''; return; }
  if (S.detailBusy) return;  // one request at a time, or the log would get the same lines twice
  S.detailBusy = true;
  try { await renderDetailNow(el); } finally { S.detailBusy = false; }
}

async function renderDetailNow(el) {
  const id = S.selected;
  let d;
  try { d = await api(`/api/jobs/${encodeURIComponent(id)}?offset=${S.logJob === id ? S.logEnd : -1}`); } catch (e) { return; }
  if (S.selected !== id || S.page !== 'jobs') return;
  if (S.logJob !== id) {
    el.innerHTML = `<div class="detail-head"><div class="detail-title" id="d-title"></div><div class="btn-row" id="d-actions"></div></div>
      <div id="d-notice"></div><div class="tiles" id="d-tiles"></div>
      <div class="card card-pad" id="d-results" hidden></div>
      <div class="card card-pad"><div class="log-head"><div class="label">${'Log'}</div>
        <label class="rz-check"><input type="checkbox" id="d-follow" ${S.follow ? 'checked' : ''}><span class="rz-check__box">${icon('tick')}</span><span class="rz-check__label">Follow</span></label></div>
        <pre class="log" id="d-log" tabindex="0" aria-label="Job log"></pre></div>`;
    $('#d-follow', el).addEventListener('change', (e) => { S.follow = e.target.checked; });
    S.logJob = id;
    S.logEnd = -1;
  }
  $('#d-title', el).innerHTML = `<h2>${esc(d.name)}</h2><div class="badges">${statusBadge(d.status)}${targetBadge(d)}<span class="rz-badge">${esc(kindWord(d))}</span></div>
    <div class="cmd">${esc(d.display)}</div>`;
  const acts = [];
  if (isActive(d)) {
    acts.push(`<button class="rz-btn rz-btn--danger" data-a="stop">${icon('stop')}${d.status === 'queued' ? 'Cancel' : 'Stop'}</button>`);
    if (d.status !== 'queued') acts.push(`<button class="rz-btn rz-btn--ghost" data-a="kill">${icon('octagonX')}End at once</button>`);
  } else {
    acts.push(`<button class="rz-btn rz-btn--secondary" data-a="retry">${icon('rotate')}Run again</button>`);
    acts.push(`<button class="rz-btn rz-btn--ghost" data-a="remove" title="Forget this job">${icon('trash')}Remove</button>`);
  }
  if (d.run_dir) acts.push(`<button class="rz-btn rz-btn--secondary" data-a="open">${icon('folder')}Run folder</button>`);
  $('#d-actions', el).innerHTML = acts.join('');
  $('#d-actions', el).querySelectorAll('button').forEach((b) => b.addEventListener('click', () => jobAction(d, b.dataset.a, b)));

  const p = d.progress || {};
  const notices = [];
  if (d.error || p.error) notices.push(`<div class="notice notice--danger">${icon('alert')}<div>${esc(d.error || p.error)}</div></div>`);
  if (d.status === 'stopping' && d.target === 'vast') notices.push(`<div class="notice notice--warn">${icon('loader', 'spin')}<div>Stopping: the vast.ai instance is destroyed first, then the job ends.</div></div>`);
  if (d.status === 'killed' && d.target === 'vast' && !d.dry_run) notices.push(cleanupNotice(d.cleanup));
  if (p.destroy_failed && !isActive(d)) notices.push(`<div class="notice notice--danger">${icon('alert')}<div>The vast.ai instance may still be running and costing money. Destroy it on the <b>vast.ai</b> page.</div></div>`);
  if (d.status === 'succeeded' && !d.dry_run) notices.push(`<div class="notice notice--ok">${icon('check')}<div>Finished in ${duration(d.elapsed)}.</div></div>`);
  $('#d-notice', el).innerHTML = notices.join('');

  const tiles = [];
  const stepSub = p.step && p.steps && isActive(d) ? `${p.step} of ${p.steps}${p.detail ? ' · ' + p.detail : ''}` : (d.status === 'queued' ? d.queue_note : '');
  const stepName = d.status === 'queued' ? 'Queued' : (p.phase || (isActive(d) ? 'Starting' : STATUS[d.status]?.[2] || d.status));
  tiles.push(tile('Step', stepName, stepSub, 'tile--wide'));
  tiles.push(tile('Time', d.started ? duration(d.elapsed) : 'Not started', d.started ? `since ${when(d.started)}` : when(d.created)));
  const cost = costOf(d);
  if (cost) tiles.push(tile('Cost', cost.value, cost.sub));
  if (p.gpu) tiles.push(tile('GPU', p.gpu, p.instance ? `instance ${p.instance}` : `offer ${p.offer_id}`));
  $('#d-tiles', el).innerHTML = tiles.join('');

  const res = d.results;
  const rbox = $('#d-results', el);
  if (res && res.exists && (res.files.length || res.images)) {
    rbox.hidden = false;
    rbox.innerHTML = `<div class="log-head"><div class="label">Results</div><span class="caption">${esc(res.dir)}</span></div><div class="files">` +
      res.files.map((f) => `<div class="file">${icon('file')}<span class="file__name">${esc(f.name)}</span><span class="caption tabular">${bytes(f.bytes)} · ${when(f.mtime)}</span>
        ${f.name === 'report.json' ? `<button class="rz-btn rz-btn--sm rz-btn--secondary" data-tool="mix" data-path="${esc(res.dir + '/' + f.name)}">${icon('sliders')}Choose the mix</button>` : ''}
        ${f.name === 'verify.json' ? `<button class="rz-btn rz-btn--sm rz-btn--secondary" data-tool="verify" data-path="${esc(res.dir + '/' + f.name)}">${icon('image')}Compare images</button>` : ''}
        <button class="rz-btn rz-btn--sm rz-btn--ghost" data-open="${esc(res.dir + '/' + f.name)}">Show</button></div>`).join('') +
      (res.images ? `<div class="file">${icon('layers')}<span class="file__name">${res.images} PNG image${res.images > 1 ? 's' : ''}</span></div>` : '') +
      (res.remote_run ? `<div class="file">${icon('cloud')}<span class="file__name">vast.ai: ${esc(res.remote_run.outcome)}, ${esc(res.remote_run.gpu)}, ${Number(res.remote_run.hours || 0).toFixed(2)} h, ${money(res.remote_run.cost_usd)}</span></div>` : '') +
      '</div>';
    rbox.querySelectorAll('[data-open]').forEach((b) => b.addEventListener('click', () => api('/api/open', { path: b.dataset.open }).catch((e) => toast(e.message))));
    rbox.querySelectorAll('[data-tool]').forEach((b) => b.addEventListener('click', async () => {
      try {
        const t = await tools(b.dataset.tool);
        await (b.dataset.tool === 'mix' ? t.openReport(b.dataset.path) : t.openVerify(b.dataset.path));
      } catch (e) { toast(e.message); }
    }));
  } else rbox.hidden = true;

  const log = $('#d-log', el);
  if (d.log.reset) log.innerHTML = '';
  if (d.log.text) {
    log.insertAdjacentHTML('beforeend', d.log.text.split(/\r?\n/).filter((l, i, a) => i < a.length - 1 || l).map((line) => {
      const cls = line.startsWith('[mqo-app]') ? 'app' : /^(mqo: error|Traceback|\w*Error\b|RuntimeError|\[mqo\] warning)/.test(line) ? 'err' : line.startsWith('[mqo]') ? 'mqo' : '';
      return `<span class="${cls}">${esc(line)}</span>\n`;
    }).join(''));
    if (log.childNodes.length > 6000) { while (log.childNodes.length > 5000) log.removeChild(log.firstChild); }
    if (S.follow) log.scrollTop = log.scrollHeight;
  }
  S.logEnd = d.log.end;
}
function cleanupNotice(c) {
  const ids = (c && c.destroyed || []).join(', ');
  if (!c) return `<div class="notice notice--warn">${icon('alert')}<div>The job was ended at once. Make sure its instance is gone on the <b>vast.ai</b> page.</div></div>`;
  if (c.state === 'checking') return `<div class="notice notice--warn">${icon('loader', 'spin')}<div>Ended at once. Looking for this job's vast.ai instance to destroy it${ids ? ` (destroyed: ${esc(ids)})` : ''}; this takes about 3 minutes.${c.error ? ` Last try: ${esc(c.error)}` : ''}</div></div>`;
  if (c.state === 'done') return `<div class="notice notice--ok">${icon('check')}<div>Ended at once. ${ids ? `Destroyed vast.ai instance ${esc(ids)}.` : 'No vast.ai instance of this job was found.'} The <b>vast.ai</b> page shows what is left on your account.</div></div>`;
  return `<div class="notice notice--danger">${icon('alert')}<div>Ended at once, but the check for its vast.ai instance did not finish${c.error ? ` (${esc(c.error)})` : ''}. Destroy it on the <b>vast.ai</b> page if it is there.</div></div>`;
}
const vastRent = (limit, hours) => `<p>This rents a vast.ai GPU. It costs at most ${limit != null ? money(limit) : 'the job\'s spend limit'}${hours != null ? ` and runs at most ${esc(hours)} hours` : ''}; the instance is destroyed when the job ends or is stopped.</p>` +
  `<p>Hugging Face and Civitai tokens from the environment or .env are copied to the instance for its downloads, unless the job sets <code>vast.send_tokens</code> to false. Tokens saved only in the launcher stay on this PC.</p>`;
const tile = (label, value, sub, cls = '') => `<div class="tile ${cls}"><div class="tile__label">${esc(label)}</div><div class="tile__value" title="${esc(value)}">${esc(value)}</div>${sub ? `<div class="tile__sub">${esc(sub)}</div>` : ''}</div>`;

function jobAction(d, a, btn) {
  const id = encodeURIComponent(d.id);
  const after = () => refresh();
  if (a === 'open') return api('/api/open', { path: d.run_dir }).catch((e) => toast(e.message));
  if (a === 'retry') {
    const again = () => api(`/api/jobs/${id}/retry`, {}).then((r) => { S.selected = r.id; S.logJob = null; after(); });
    if (d.target === 'vast' && d.command === 'run' && !d.dry_run) {
      return confirmDialog({ title: 'Run this vast.ai job again?', body: vastRent((d.progress || {}).limit_usd), ok: 'Rent and start', danger: false, action: again });
    }
    if (btn) btn.disabled = true;
    return again().catch((e) => { if (btn) btn.disabled = false; toast(e.message); });
  }
  if (a === 'stop' && d.status === 'queued') return api(`/api/jobs/${id}/stop`, {}).then(after).catch((e) => toast(e.message));
  if (a === 'stop') {
    return confirmDialog({
      title: 'Stop this job?',
      body: d.target === 'vast'
        ? '<p>The job stops as with Ctrl+C: the vast.ai instance is destroyed first, so it costs nothing more. Results already copied to this PC stay.</p><p>Results still on the instance are lost.</p>'
        : '<p>The job stops as with Ctrl+C. What it wrote so far stays in the run folder; a half-done step is not finished.</p>',
      ok: 'Stop job', action: () => api(`/api/jobs/${id}/stop`, {}).then(after),
    });
  }
  if (a === 'kill') {
    return confirmDialog({
      title: 'End this job at once?',
      body: '<p>Ends the process without letting it clean up. Use it only when <b>Stop</b> does not work.</p>' +
        (d.target === 'vast' ? '<p>The app then looks for this job\'s vast.ai instance for about 3 minutes and destroys it. Results still on the instance are lost.</p>' : ''),
      ok: 'End at once', action: () => api(`/api/jobs/${id}/kill`, {}).then(after),
    });
  }
  if (a === 'remove') {
    return confirmDialog({
      title: 'Remove this job?',
      body: '<p>Removes the job and its log from this list. The run folder and its results are not touched.</p>',
      ok: 'Remove', action: () => api(`/api/jobs/${id}/remove`, {}).then(() => { S.selected = null; S.logJob = null; after(); }),
    });
  }
}

// New job
const KINDS = [
  ['run', 'Run', 'Measure the model; build and verify too when the job has a recipe.'],
  ['dry-run', 'Dry run', 'Show the plan and, for vast.ai, the offer and cost. Loads nothing.'],
  ['verify', 'Verify', 'Build the mix from a recipe and compare it with the original.'],
  ['build', 'Build', 'Write the mixed model from a recipe, without rendering.'],
  ['depth', 'Block test', 'Find out which transformer blocks the model can do without. Always runs on this PC.'],
  ['blocks-prune', 'Remove blocks', 'Write a smaller, faster copy of a model without the blocks you name.'],
  ['blocks-lora', 'Fit a LoRA', 'Renumber a LoRA so that it works with a model whose blocks were removed.'],
  ['custom', 'Other command', 'Any mqo command, typed as you would after python -m mqo.'],
];
function renderNew(v) {
  const files = S.state?.job_files || [];
  v.innerHTML = `<div class="page-head"><div><h1>New job</h1><p class="lead">Pick a job file and what to do with it. Local jobs that use the GPU wait in a queue; vast.ai jobs start at once.</p></div></div>
  <div class="two-col"><div class="stack">
    <section class="card card-pad section">
      <div class="section-head"><span class="rz-tint rz-tint--blue">${icon('file')}</span><h2>Job file</h2></div>
      <div class="field"><label for="nj-pick">Recent and example jobs</label>
        <select class="input" id="nj-pick"><option value="">Choose…</option>${files.map((f) => `<option value="${esc(f.path)}">${esc(f.name)} (${f.from === 'example' ? 'example' : 'recent'}) · ${esc(f.path)}</option>`).join('')}</select></div>
      <div class="field"><label for="nj-file">Job file</label>
        <div class="input-row"><input class="input mono" id="nj-file" placeholder="C:/path/to/job.json" spellcheck="false">
        <button class="rz-btn rz-btn--secondary" id="nj-browse">${icon('folder')}Browse</button></div>
        <span class="hint">Make one with the dashboard's Job builder, or copy an example. Paths inside it are relative to the file.</span></div>
    </section>
    <section class="card card-pad section">
      <div class="section-head"><span class="rz-tint rz-tint--violet">${icon('play')}</span><h2>What to do</h2></div>
      <div class="seg" role="radiogroup">${KINDS.map(([k, t, d], i) => `<label><input type="radio" name="kind" value="${k}" ${i === 0 ? 'checked' : ''}><span><b>${t}</b><i>${d}</i></span></label>`).join('')}</div>
      <div id="nj-extra" style="margin-top:20px"></div>
    </section>
    <div class="btn-row"><button class="rz-btn rz-btn--primary rz-btn--lg" id="nj-start">${icon('play')}Start job</button><span class="hint" id="nj-why"></span></div>
  </div>
  <aside class="card card-pad" id="nj-summary"><div class="label">About this job</div><p class="hint">Choose a job file to see its target, model and run folder.</p></aside></div>`;

  const fileInput = $('#nj-file', v);
  $('#nj-pick', v).addEventListener('change', (e) => { if (e.target.value) { fileInput.value = e.target.value; summarize(); } });
  fileInput.addEventListener('change', summarize);
  $('#nj-browse', v).addEventListener('click', () => pickPath(fileInput, 'json', 'Choose a job file').then(summarize));
  v.querySelectorAll('input[name="kind"]').forEach((r) => r.addEventListener('change', extra));
  $('#nj-start', v).addEventListener('click', start);
  let loadedJob = null;

  function extra() {
    const kind = $('input[name="kind"]:checked', v).value;
    const x = $('#nj-extra', v);
    const pathField = (id, label, hint, kindOfFile) => `<div class="field"><label for="${id}">${label}</label><div class="input-row">
      <input class="input mono" id="${id}" spellcheck="false"><button class="rz-btn rz-btn--secondary" data-browse="${id}" data-kind="${kindOfFile}">${icon('folder')}Browse</button></div>${hint ? `<span class="hint">${hint}</span>` : ''}</div>`;
    if (kind === 'run') {
      x.innerHTML = loadedJob && loadedJob.job.target === 'vast'
        ? `<label class="rz-check"><input type="checkbox" id="nj-local"><span class="rz-check__box">${icon('tick')}</span><span><span class="rz-check__label">Run on this PC instead of vast.ai</span><span class="rz-check__hint">Ignores the job's vast.ai settings and waits in the local queue.</span></span></label>`
        : '';
    } else if (kind === 'verify') {
      x.innerHTML = pathField('nj-recipe', 'Recipe', 'The recipe.json exported from the dashboard.', 'json');
    } else if (kind === 'build') {
      x.innerHTML = pathField('nj-recipe', 'Recipe', '', 'json') + pathField('nj-model', 'Model', 'The original .safetensors file.', 'model') + pathField('nj-out', 'Output file', 'Where to write the mixed model.', 'save');
    } else if (kind === 'blocks-prune') {
      x.innerHTML = pathField('nj-model', 'Model', 'The .safetensors file to copy. It is only read.', 'model') +
        `<div class="field"><label for="nj-drop">Blocks to remove</label><input class="input mono" id="nj-drop" placeholder="6-11,13,15" spellcheck="false"><span class="hint">Numbers and ranges from the block test, counted from 0. For a model with two kinds of blocks, name them: <span class="mono">double_blocks:3 single_blocks:5-9</span>.</span></div>` +
        pathField('nj-out', 'Output file', 'A new file. An existing one is never replaced.', 'save');
    } else if (kind === 'blocks-lora') {
      x.innerHTML = pathField('nj-lora', 'LoRA', 'A LoRA made for the full model. It is only read.', 'model') +
        pathField('nj-model', 'Smaller model', 'The file that <b>Remove blocks</b> wrote.', 'model') +
        pathField('nj-out', 'Output file', 'A new file. An existing one is never replaced.', 'save');
    } else if (kind === 'custom') {
      x.innerHTML = `<div class="field"><label for="nj-args">Command</label><input class="input mono" id="nj-args" placeholder="inspect C:/models/model.safetensors" spellcheck="false"><span class="hint">Runs with the Python set in Settings. Examples: <span class="mono">inspect model.safetensors</span>, <span class="mono">check-sources hf:owner/repo/file.safetensors</span>.</span></div>`;
    } else x.innerHTML = '';
    x.querySelectorAll('[data-browse]').forEach((b) => b.addEventListener('click', () => pickPath($('#' + b.dataset.browse, v), b.dataset.kind, 'Choose a file')));
    const needsFile = ['run', 'dry-run', 'verify', 'depth'].includes(kind);
    fileInput.closest('section').style.opacity = needsFile ? '' : '.55';
  }

  async function summarize() {
    const path = fileInput.value.trim();
    const box = $('#nj-summary', v);
    loadedJob = null;
    if (!path) { extra(); return; }
    try {
      loadedJob = await api('/api/jobfile?path=' + encodeURIComponent(path));
      const j = loadedJob.job;
      const vast = j.vast || {};
      const model = (j.model && j.model.source) || (j.compare ? 'compare job: several models' : '');
      box.innerHTML = `<div class="label" style="margin-bottom:12px">${esc(j.name || 'Unnamed job')}</div><dl class="kv">
        <dt>Runs on</dt><dd>${j.target === 'vast' ? `vast.ai, ${esc((vast.gpu_names || ['RTX 5090']).join(' or '))}` : `this PC${j.local && j.local.cuda_device != null ? `, GPU ${esc(j.local.cuda_device)}` : ''}`}</dd>
        ${j.target === 'vast' ? `<dt>Limits</dt><dd>${money(vast.max_total_usd)} and ${esc(vast.max_hours ?? 4)} hours</dd>` : ''}
        <dt>Model</dt><dd class="mono">${esc(model)}</dd>
        <dt>Recipe</dt><dd>${j.recipe ? `<span class="mono">${esc(j.recipe)}</span> (builds and verifies)` : 'none: measures only'}</dd>
        <dt>Run folder</dt><dd class="mono">${esc(loadedJob.run_dir)}</dd></dl>
        ${j.target === 'vast' ? `<p class="hint" style="margin:16px 0 0">Try a dry run first: it shows the offer and the estimated cost without renting.</p>` : ''}`;
    } catch (e) {
      box.innerHTML = `<div class="notice notice--danger">${icon('alert')}<div>${esc(e.message)}</div></div>`;
    }
    extra();
  }

  if (S.newJobPath) {  // from Run this job in the job builder
    fileInput.value = S.newJobPath;
    S.newJobPath = null;
    summarize();
  }

  async function start() {
    const kind = $('input[name="kind"]:checked', v).value;
    const val = (id) => ($('#' + id, v) ? $('#' + id, v).value.trim() : '');
    const body = { kind, job_file: fileInput.value.trim(), recipe: val('nj-recipe'), model: val('nj-model'), out: val('nj-out'),
      lora: val('nj-lora'), drop: val('nj-drop'),
      args: val('nj-args'), force_local: !!($('#nj-local', v) && $('#nj-local', v).checked) };
    const btn = $('#nj-start', v);
    const go = async () => {
      const rec = await api('/api/jobs', body);
      S.selected = rec.id;
      await refresh();
      setPage('jobs');
    };
    const j = loadedJob && loadedJob.job;
    if (kind === 'run' && j && j.target === 'vast' && !body.force_local) {
      const vast = j.vast || {};
      return confirmDialog({ title: 'Rent a vast.ai GPU?', body: vastRent(vast.max_total_usd, vast.max_hours ?? 4), ok: 'Rent and start', danger: false, action: go });
    }
    btn.disabled = true;
    try { await go(); } catch (e) { $('#nj-why', v).textContent = e.message; btn.disabled = false; }
  }
  extra();
}

async function pickPath(input, kind, title) {
  try {
    const r = await api('/api/browse', { kind, title, initial: input.value.trim() || null });
    if (r.path) { input.value = r.path; input.dispatchEvent(new Event('change')); }
  } catch (e) { toast(e.message); }
}

// vast.ai
async function renderVast(v, force) {
  if (!$('#vast-root', v)) {
    v.innerHTML = `<div id="vast-root"><div class="page-head"><div><h1>vast.ai</h1><p class="lead">Every instance on your account, whether a job here rented it or not. A job destroys its own instance when it ends; use this page to check, and to destroy one that was left behind.</p></div>
      <button class="rz-btn rz-btn--secondary" id="vast-refresh">${icon('refresh')}Refresh</button></div><div id="vast-body"><div class="empty">${icon('loader', 'spin')}</div></div></div>`;
    $('#vast-refresh', v).addEventListener('click', () => renderVast(v, true));
    force = true;
  }
  if (force || !S.vast || Date.now() - S.vastTimer > 15000) {
    S.vastTimer = Date.now();
    try { S.vast = await api('/api/vast'); } catch (e) { S.vast = { error: e.message, instances: [] }; }
  }
  if (S.page !== 'vast') return;
  const d = S.vast, body = $('#vast-body', v);
  const ours = d.instances.filter((i) => i.ours);
  const cv = $('#count-vast');
  cv.hidden = !d.instances.length; cv.textContent = d.instances.length;
  const rate = d.instances.reduce((a, i) => a + (Number(i.dph_total) || 0), 0);
  body.innerHTML = (d.error ? `<div class="notice notice--${S.state?.secrets?.VAST_API_KEY ? 'danger' : 'info'}" style="margin-bottom:20px">${icon(S.state?.secrets?.VAST_API_KEY ? 'alert' : 'key')}<div>${esc(d.error)}</div></div>` : '') +
    `<div class="tiles" style="margin-bottom:20px">${tile('Balance', d.balance == null ? '–' : money(d.balance), 'vast.ai credit')}
      ${tile('Instances', String(d.instances.length), `${ours.length} rented by mqo`)}${tile('Spending now', `$${rate.toFixed(3)}/h`, 'all instances together')}</div>` +
    (d.instances.length ? `<div class="table-wrap"><table class="grid"><thead><tr><th>Instance</th><th>Label</th><th>GPU</th><th>State</th><th>Price</th><th>Job here</th><th></th></tr></thead><tbody>` +
      d.instances.map((i) => `<tr><td class="mono">${esc(i.id)}</td><td class="mono">${esc(i.label || '')}</td><td>${esc((i.num_gpus > 1 ? i.num_gpus + '× ' : '') + (i.gpu_name || ''))}</td>
        <td>${esc(i.actual_status || i.cur_state || '')}${i.status_msg ? `<div class="caption">${esc(String(i.status_msg).slice(0, 80))}</div>` : ''}</td>
        <td class="tabular">$${Number(i.dph_total || 0).toFixed(3)}/h</td>
        <td>${i.job ? `<a href="#" data-job="${esc(i.job.id)}">${esc(i.job.name)}</a> ${statusBadge(i.job.status)}` : `<span class="caption">${i.ours ? 'not from this app' : 'not an mqo instance'}</span>`}</td>
        <td><button class="rz-btn rz-btn--sm rz-btn--danger" data-destroy="${esc(i.id)}">${icon('trash')}Destroy</button></td></tr>`).join('') + '</tbody></table></div>'
      : (d.error ? '' : `<div class="card empty">${icon('cloud')}<div>No instances. Nothing is being charged.</div></div>`));
  body.querySelectorAll('[data-job]').forEach((a) => a.addEventListener('click', (e) => { e.preventDefault(); S.selected = a.dataset.job; setPage('jobs'); }));
  body.querySelectorAll('[data-destroy]').forEach((b) => b.addEventListener('click', () => {
    const inst = d.instances.find((i) => String(i.id) === b.dataset.destroy);
    confirmDialog({
      title: `Destroy instance ${inst.id}?`,
      body: `<p>Destroys <b>${esc(inst.label || 'this instance')}</b> (${esc(inst.gpu_name || '')}) on vast.ai. Its disk and everything on it are deleted and cannot be brought back.</p>` +
        (inst.job && ['running', 'starting', 'stopping'].includes(inst.job.status) ? `<p>The job <b>${esc(inst.job.name)}</b> is still using it and will fail. To keep the results it has made, use <b>Stop</b> on the job instead.</p>` : '') +
        (!inst.ours ? '<p>This instance was not rented by mqo. Make sure it is not in use elsewhere.</p>' : ''),
      ok: 'Destroy instance', action: () => api(`/api/vast/${encodeURIComponent(inst.id)}/destroy`, {}).then(() => renderVast(v, true)),
    });
  }));
}

// Settings
function renderSettings(v) {
  const st = S.state;
  if (!st) return;
  const s = st.settings, sec = st.secrets;
  const FROM = { environment: 'from the environment', '.env': 'from .env', launcher: "from the launcher's Settings" };
  const keyRow = (k, what) => `<div class="file">${icon('key')}<span class="file__name">${k}</span><span class="caption">${what}${sec[k] ? ` · ${esc(FROM[sec[k]] || sec[k])}` : ''}</span>${sec[k] ? `<span class="rz-badge rz-badge--ok">${icon('check')}Set</span>` : `<span class="rz-badge">${icon('xCircle')}Not set</span>`}</div>`;
  v.innerHTML = `<div class="page-head"><div><h1>Settings</h1><p class="lead">Kept in ${esc(st.data)}.</p></div></div>
  <div class="two-col"><div class="stack">
    <section class="card card-pad section"><div class="section-head"><span class="rz-tint rz-tint--teal">${icon('terminal')}</span><h2>Running jobs</h2></div>
      <div class="field"><label for="st-py">Python for jobs</label><div class="input-row"><input class="input mono" id="st-py" value="${esc(s.python)}" spellcheck="false">
        <button class="rz-btn rz-btn--secondary" id="st-py-browse">${icon('folder')}Browse</button></div>
        <span class="hint">The Python of your ComfyUI venv (C:\\ai\\ComfyUI\\venv\\Scripts\\python.exe): the engine imports ComfyUI and its packages.</span></div>
      <div class="field"><label for="st-max">Local jobs at the same time</label><select class="input" id="st-max" style="max-width:220px">
        ${[1, 2, 3, 4].map((n) => `<option ${n === s.max_local ? 'selected' : ''}>${n}</option>`).join('')}</select>
        <span class="hint">Local runs share the GPU and the RAM, so more wait in the queue. Dry runs and vast.ai jobs never wait.</span></div>
      <div class="btn-row"><button class="rz-btn rz-btn--primary" id="st-save">Save</button><span class="hint" id="st-msg"></span></div></section>
    <section class="card card-pad section"><div class="section-head"><span class="rz-tint rz-tint--amber">${icon('key')}</span><h2>Keys</h2></div>
      <p class="hint" style="margin-top:0">Read from the environment, then the .env file in the program folder, then the keys saved in the launcher's Settings. A key set in .env, even to nothing, wins over the launcher's. The app never shows them.</p>
      <div class="files">${keyRow('VAST_API_KEY', 'vast.ai jobs')}${keyRow('HF_TOKEN', 'gated Hugging Face models')}${keyRow('CIVITAI_TOKEN', 'Civitai downloads')}</div>
      <div class="btn-row" style="margin-top:16px"><button class="rz-btn rz-btn--secondary" id="st-env">${icon('folder')}Open program folder</button></div></section>
  </div>
  <aside class="card card-pad"><div class="label" style="margin-bottom:12px">Folders</div><dl class="kv"><dt>Program</dt><dd class="mono">${esc(st.project)}</dd><dt>App data</dt><dd class="mono">${esc(st.data)}</dd></dl>
    <div class="btn-row" style="margin-top:16px"><button class="rz-btn rz-btn--secondary rz-btn--sm" id="st-data">${icon('folder')}Open app data</button></div></aside></div>`;
  $('#st-py-browse', v).addEventListener('click', () => pickPath($('#st-py', v), 'exe', 'Choose python.exe'));
  $('#st-env', v).addEventListener('click', () => api('/api/open', { path: st.project }).catch((e) => toast(e.message)));
  $('#st-data', v).addEventListener('click', () => api('/api/open', { path: st.data }).catch((e) => toast(e.message)));
  $('#st-save', v).addEventListener('click', async () => {
    try {
      await api('/api/settings', { python: $('#st-py', v).value.trim(), max_local: Number($('#st-max', v).value) });
      $('#st-msg', v).textContent = 'Saved.';
      refresh();
    } catch (e) { $('#st-msg', v).textContent = e.message; }
  });
}

// ---- polling ----
let lostSince = 0;
let asking = 0;
let askedAt = 0;
async function refresh() {
  asking++;
  askedAt = Date.now();
  try {
    S.state = await api('/api/state');
    lostSince = 0;
    railCard();
    if (S.page === 'jobs') renderJobs($('#view'));
    else if (S.page === 'vast') renderVast($('#view'));
    else if (S.page === 'settings' && !$('#st-py')) renderSettings($('#view'));
    else if (S.page === 'new' && !$('#nj-file')) renderNew($('#view'));
  } catch (e) {
    if (!lostSince) lostSince = Date.now();
    if (Date.now() - lostSince > 4000) $('#running-card').innerHTML = '<strong>App not reachable</strong>It may have quit. Start it again from the RulZ launcher.';
  } finally { asking--; }
}
// Never a second question while the app still works on the first. A hidden window asks once a minute only, so that the
// app does not quit as unused.
setInterval(() => { if (!asking && (!document.hidden || Date.now() - askedAt >= 60000)) refresh(); }, 1500);
document.addEventListener('visibilitychange', () => { if (!document.hidden && !asking) refresh(); });
refresh();
