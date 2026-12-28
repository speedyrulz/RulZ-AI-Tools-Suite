// The dashboard (dashboard/index.html) inside the app: the app's Open and Save dialogs, files read from and saved
// to the PC through the app's API, and the link back to the app (Run this job). The server adds this script before
// the dashboard's own; the dashboard itself is unchanged and still works as the standalone claude.ai artifact.
// It runs in the app's own frame (same origin), which gives it the API token.
'use strict';

(function () {
  const PAGES = { mix: 'optimize', verify: 'verify', job: 'job' };
  const root = document.documentElement;
  const params = new URLSearchParams(location.search);

  function token() {
    try {
      const t = sessionStorage.getItem('rulz-mqo-token');
      if (t) return t;
    } catch (e) {}
    try { return window.parent.mqoApp.token(); } catch (e) { return ''; }
  }

  async function api(path, body) {
    const opts = { headers: { 'X-RulZ-Token': token() } };
    if (body !== undefined) {
      opts.method = 'POST';
      opts.headers['Content-Type'] = 'application/json';
      opts.body = JSON.stringify(body);
    }
    const r = await fetch(path, opts);
    if (!r.ok) {
      const data = await r.json().catch(() => ({}));
      const err = new Error(data.error || 'HTTP ' + r.status);
      err.status = r.status;
      throw err;
    }
    return r;
  }

  const readFile = (path) => api('/api/file?path=' + encodeURIComponent(path));
  const browse = async (kind, title, initial) => (await (await api('/api/browse', { kind, title, initial: initial || '' })).json()).path;

  // --- paths (the server always answers with full Windows or POSIX paths) ---
  const sep = (p) => (p.indexOf('\\') !== -1 ? '\\' : '/');
  const dirOf = (p) => p.slice(0, Math.max(p.lastIndexOf('/'), p.lastIndexOf('\\')));
  const baseOf = (p) => p.slice(Math.max(p.lastIndexOf('/'), p.lastIndexOf('\\')) + 1);
  // An image a verify.json names, in its folder or below; null for anything else (a full path, a network path,
  // ..), so opening a verify.json from someone else reads nothing outside its own folder.
  function join(dir, rel) {
    if (/^([A-Za-z]:|[\\/])/.test(rel) || rel.split(/[\\/]+/).some((part) => part === '..')) return null;
    const s = sep(dir);
    return dir + s + rel.replace(/[\\/]+/g, s);
  }

  // Every .png a verify.json names (baseline, mixed, references), as written: paths relative to its folder.
  function pngPaths(obj) {
    const out = [];
    (function walk(v) {
      if (typeof v === 'string') { if (/\.png$/i.test(v) && out.indexOf(v) === -1) out.push(v); }
      else if (Array.isArray(v)) v.forEach(walk);
      else if (v && typeof v === 'object') Object.keys(v).forEach((k) => walk(v[k]));
    })(obj);
    return out;
  }

  // The parsed text, or an error for a file the dashboard would refuse at once: what is open then stays as it is.
  function check(text, kind) {
    let obj = null;
    try { obj = JSON.parse(text); } catch (e) {}
    if (!obj || obj.schema !== 'mqo/1' || obj.kind !== kind || (kind === 'report' && !Array.isArray(obj.layers))) {
      throw new Error('This file is not a ' + kind + '.json written by this app, so it was not opened. Choose the ' + kind + '.json of a run.');
    }
    return obj;
  }

  // Whether the dashboard takes the file it is given next. It reads files later, then either hides its error banner
  // (taken) or says there what is wrong. A file given after this one replaces it: then the answer is no.
  let answer = null;
  function taken() {
    if (answer) answer(false);
    return new Promise((resolve) => {
      const banner = document.getElementById('error-banner');
      const watch = new MutationObserver(() => answer(banner.hidden));
      answer = (yes) => { answer = null; watch.disconnect(); resolve(yes); };
      watch.observe(banner, { attributes: true, childList: true, characterData: true, subtree: true });
    });
  }

  let feeding = false;  // the dashboard's input changes because of feed()

  // Hand files to the dashboard as if they were picked in its own file input.
  function feed(inputId, files) {
    const input = document.getElementById(inputId);
    const dt = new DataTransfer();
    files.forEach((f) => dt.items.add(f));
    input.files = dt.files;
    const done = taken();
    feeding = true;
    try { input.dispatchEvent(new Event('change', { bubbles: true })); } finally { feeding = false; }
    return done;
  }

  const last = { report: '', verify: '' };

  async function openReport(path) {
    const blob = await (await readFile(path)).blob();
    check(await blob.text(), 'report');
    if (!await feed('report-file-input', [new File([blob], baseOf(path), { type: 'application/json' })])) return;
    last.report = path;
    note('mqo-report-note', 'Opened ' + path, 'good');
  }

  async function openVerify(path) {
    const text = await (await readFile(path)).text();
    const parsed = check(text, 'verify');
    const files = [new File([text], baseOf(path), { type: 'application/json' })];
    const missing = [];
    for (const rel of pngPaths(parsed).slice(0, 400)) {
      try {
        const full = join(dirOf(path), rel);
        if (!full) throw new Error('outside the folder');
        files.push(new File([await (await readFile(full)).blob()], baseOf(rel), { type: 'image/png' }));
      } catch (e) {
        missing.push(rel);
      }
    }
    if (!await feed('verify-files-input', files)) return;
    last.verify = path;
    note('mqo-verify-note', 'Opened ' + path + (files.length > 1 ? ' with ' + (files.length - 1) + ' image' + (files.length > 2 ? 's' : '') : '') +
      (missing.length ? '; not found: ' + missing.length + ' (' + missing.slice(0, 3).join(', ') + (missing.length > 3 ? ', …' : '') + ')' : ''),
      missing.length ? 'bad' : 'good');
  }

  // The dashboard's own picker, drop zones and Load Example open files without the bridge: once such a file is on
  // screen, the note and the folder for Save recipe.json no longer belong to it.
  function forgetWhenReplaced() {
    const watch = (id, type, filesOf, forget) => {
      const el = document.getElementById(id);
      if (el) el.addEventListener(type, async (ev) => { if (!feeding && filesOf(ev) && await taken()) forget(); }, true);
    };
    const report = () => { last.report = ''; note('mqo-report-note', ''); };
    const verify = () => note('mqo-verify-note', '');
    const some = (files) => !!files && files.length > 0;
    // Images alone are added to the verify.json that is open.
    const json = (files) => Array.from(files || []).some((f) => /\.json$/i.test(f.name));
    watch('btn-load-example', 'click', () => true, report);
    watch('report-file-input', 'change', (ev) => some(ev.target.files), report);
    watch('report-drop-zone', 'drop', (ev) => some(ev.dataTransfer && ev.dataTransfer.files), report);
    watch('verify-files-input', 'change', (ev) => json(ev.target.files), verify);
    watch('verify-drop-zone', 'drop', (ev) => json(ev.dataTransfer && ev.dataTransfer.files), verify);
  }

  // Save a .json the dashboard made: the app's Save dialog, then ask before replacing a file.
  async function save(text, suggested, noteId) {
    try {
      JSON.parse(text);
    } catch (e) {
      return note(noteId, 'There is nothing valid to save yet.', 'bad');
    }
    const path = await browse('save-json', 'Save ' + baseOf(suggested), suggested);
    if (!path) return null;
    try {
      await api('/api/savefile', { path, text });
    } catch (e) {
      if (e.status !== 409) throw e;
      if (!window.confirm(path + ' exists. Replace it?')) return null;
      await api('/api/savefile', { path, text, overwrite: true });
    }
    note(noteId, 'Saved ' + path, 'good');
    return path;
  }

  function note(id, text, kind) {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = text;
    el.className = 'mqo-host-note' + (kind ? ' ' + kind : '');
  }

  function button(label, primary, onClick) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'btn btn-sm' + (primary ? ' btn-primary' : '');
    b.textContent = label;
    b.addEventListener('click', async () => {
      b.disabled = true;
      try { await onClick(); } catch (e) { showError(e.message); } finally { b.disabled = false; }
    });
    return b;
  }

  function row(after, noteId, buttons) {
    if (!after || !after.parentNode) return null;  // the dashboard changed: no row, the other buttons still come
    const r = document.createElement('div');
    r.className = 'mqo-host-row';
    buttons.forEach((b) => r.appendChild(b));
    const n = document.createElement('span');
    n.id = noteId;
    n.className = 'mqo-host-note';
    r.appendChild(n);
    after.parentNode.insertBefore(r, after.nextSibling);
    return r;
  }

  function showError(text) {
    const banner = document.getElementById('error-banner');
    const t = document.getElementById('error-banner-text');
    if (banner && t) { t.textContent = text; banner.hidden = false; } else window.alert(text);
  }

  function setTheme(theme) {
    root.setAttribute('data-theme', theme === 'light' ? 'light' : 'dark');
  }

  function show(page) {
    if (!PAGES[page]) page = 'mix';
    root.setAttribute('data-mqo-page', page);
    const tab = location.hash.replace(/^#/, '');
    // Mix keeps Layers when it was open there; the other pages have one tab each.
    const want = page === 'mix' && (tab === 'optimize' || tab === 'layers') ? tab : PAGES[page];
    if (tab !== want) location.hash = want;
  }

  // Before the dashboard starts: the app's look, and the tab it opens on (it reads the address).
  root.setAttribute('data-mqo', '');
  setTheme(params.get('theme'));
  {
    const page = PAGES[params.get('page')] ? params.get('page') : 'mix';
    root.setAttribute('data-mqo-page', page);
    history.replaceState(null, '', location.pathname + location.search + '#' + PAGES[page]);
  }

  // After it has started (its script runs before DOMContentLoaded): the app's buttons.
  document.addEventListener('DOMContentLoaded', function () {
    forgetWhenReplaced();
    // The app's Open buttons lead; the dashboard's own file pickers stay, as secondary ones.
    document.querySelectorAll('#report-drop-zone label.btn-primary, #verify-drop-zone label.btn-primary')
      .forEach((l) => l.classList.remove('btn-primary'));
    const actions = document.querySelector('.header-actions');
    if (actions) {
      actions.insertBefore(button('Open report.json…', true, async () => {
        const path = await browse('json', 'Open report.json', last.report);
        if (path) await openReport(path);
      }), actions.firstChild);
      const n = document.createElement('span');
      n.id = 'mqo-report-note';
      n.className = 'mqo-host-note';
      actions.appendChild(n);
    }
    const verifyZone = document.getElementById('verify-drop-zone');
    if (verifyZone) {
      row(verifyZone.closest('.card-header') || verifyZone, 'mqo-verify-note', [button('Open verify.json…', true, async () => {
        const path = await browse('json', 'Open verify.json (its images are found from it)', last.verify);
        if (path) await openVerify(path);
      })]);
    }
    const recipeBtn = document.getElementById('btn-copy-recipe');
    if (recipeBtn) {
      recipeBtn.parentNode.insertBefore(button('Save recipe.json…', false, async () => {
        const warn = document.getElementById('recipe-example-warning');
        if (warn && !warn.hidden && !window.confirm('This recipe is for the example report, not a model of yours. Save it anyway?')) return;
        await save(document.getElementById('recipe-json-textarea').value,
          last.report ? dirOf(last.report) + sep(last.report) + 'recipe.json' : 'recipe.json', 'mqo-recipe-note');
      }), recipeBtn);
      recipeBtn.className = 'btn btn-sm';
      row(recipeBtn.closest('.code-toolbar'), 'mqo-recipe-note', []);
    }
    const jobBtn = document.getElementById('btn-copy-job');
    if (jobBtn) {
      let saved = '';
      let savedText = '';
      const text = () => document.getElementById('job-json-textarea').value;
      const run = button('Run this job…', false, async () => {
        // The builder may have changed since the save: run only what is in the file.
        if (text() !== savedText) {
          run.hidden = true;
          return note('mqo-job-note', 'The job has changed since it was saved: save it again to run it.', 'bad');
        }
        window.parent.mqoApp.runJob(saved);
      });
      run.hidden = true;
      jobBtn.parentNode.insertBefore(button('Save job.json…', true, async () => {
        let dir = '';
        try { dir = localStorage.getItem('rulz-mqo-job-dir') || ''; } catch (e) {}
        const name = (document.getElementById('job-name').value.trim() || 'job').replace(/[^A-Za-z0-9._-]+/g, '-');
        const current = text();
        const path = await save(current, dir ? dir + sep(dir) + name + '.json' : name + '.json', 'mqo-job-note');
        if (!path) return;
        saved = path;
        savedText = current;
        try { localStorage.setItem('rulz-mqo-job-dir', dirOf(path)); } catch (e) {}
        run.hidden = !(window.parent && window.parent.mqoApp);
      }), jobBtn);
      jobBtn.className = 'btn btn-sm';
      row(jobBtn.closest('.code-toolbar'), 'mqo-job-note', [run]);
    }
  });

  // What the app page calls (same origin).
  window.mqoTools = {
    show,
    setTheme,
    openReport: (p) => openReport(p).catch((e) => showError(e.message)),
    openVerify: (p) => openVerify(p).catch((e) => showError(e.message)),
  };
  // For the tests.
  window.mqoTools._internal = { pngPaths, join, dirOf, baseOf };
})();
