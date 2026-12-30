// New job, as a step-by-step guide that builds the job as you go. Plain JavaScript, no build step.
// The page never sends a whole job: it keeps a list of changes to the server's object (a new job starts from the
// server's template) and sends that list. Loaded before app.js; nothing here runs until the New job page is shown.
// It uses app.js's api, esc, icon, toast, confirmDialog, vastRent, pickPath, setPage, refresh and S when it does.
'use strict';

(function () {
  // ================================================================ pure logic (node tests load this)
  const isObj = (v) => !!v && typeof v === 'object' && !Array.isArray(v);
  // An integer too large for JavaScript is kept as its text.
  const isBig = (v) => isObj(v) && typeof v.__big === 'string';
  const clone = (v) => (v === undefined ? undefined : JSON.parse(JSON.stringify(v)));
  const get = (o, path) => path.reduce((a, k) => (a == null || typeof a !== 'object' ? undefined : a[k]), o);
  const startsWith = (path, head) => head.length <= path.length && head.every((k, i) => path[i] === k);
  const samePath = (a, b) => a.length === b.length && startsWith(a, b);

  function equal(a, b) {
    if (a === b) return true;
    if (Array.isArray(a)) return Array.isArray(b) && a.length === b.length && a.every((x, i) => equal(x, b[i]));
    if (isObj(a) && isObj(b)) {
      const ka = Object.keys(a), kb = Object.keys(b);
      return ka.length === kb.length && ka.every((k) => k in b && equal(a[k], b[k]));
    }
    return false;
  }

  function applyOne(o, ch) {
    const path = ch.path;
    let at = o;
    for (let i = 0; i < path.length - 1; i++) {
      if (at[path[i]] == null) {
        if (ch.remove) return;
        at[path[i]] = {};
      }
      at = at[path[i]];
      if (!at || typeof at !== 'object') return;
    }
    const last = path[path.length - 1];
    if (ch.remove) {
      if (Array.isArray(at)) at.splice(last, 1); else delete at[last];
    } else at[last] = 'int' in ch ? { __big: ch.int } : clone(ch.value);
  }
  // The job after the changes, as the server's rules make it.
  function applyChanges(base, changes) {
    const o = clone(base) || {};
    changes.forEach((c) => applyOne(o, c));
    return o;
  }
  // A job from the server, with the integers it cannot hold put back as text.
  function fromServer(job, bigints) {
    const o = clone(job) || {};
    (bigints || []).forEach((b) => applyOne(o, { path: b.path, int: b.text }));
    return o;
  }

  const makeOp = (path, value) => (value === undefined ? { path, remove: true } : isBig(value) ? { path, int: value.__big } : { path, value: clone(value) });

  // Set (or, with undefined, remove) a key. A control put back to what it was drops its change. Changes before
  // `from` are being saved and are left as they are.
  function setValue(base, changes, path, value, from = 0) {
    let i = changes.length - 1;
    while (i >= from && !samePath(changes[i].path, path)) i--;
    if (i >= from) {
      const later = changes.slice(i + 1);
      const blocked = later.some((c) => startsWith(c.path, path) || startsWith(path, c.path) ||
        (c.remove && typeof c.path[c.path.length - 1] === 'number' && startsWith(path, c.path.slice(0, -1))));
      if (!blocked) {
        const prev = get(applyChanges(base, changes.slice(0, i)), path);
        const rest = changes.slice(0, i).concat(later);
        if (prev === undefined ? value === undefined : value !== undefined && equal(prev, value)) return rest;
        const next = changes.slice();
        next[i] = makeOp(path, value);
        return next;
      }
    }
    const now = get(applyChanges(base, changes), path);
    if (now === undefined ? value === undefined : value !== undefined && equal(now, value)) return changes;
    return changes.concat([makeOp(path, value)]);
  }

  // Append to a list. A list the job does not have yet is set whole (compare, build and input_files must be).
  function addItem(base, changes, listPath, item) {
    const list = get(applyChanges(base, changes), listPath);
    return changes.concat([Array.isArray(list) ? makeOp(listPath.concat(list.length), item) : makeOp(listPath, [item])]);
  }

  function removeItem(base, changes, path, from = 0) {
    const list = get(applyChanges(base, changes), path.slice(0, -1));
    if (!Array.isArray(list) || path[path.length - 1] >= list.length) return changes;
    let k = changes.length - 1;
    while (k >= from && !samePath(changes[k].path, path)) k--;
    // An item this list of changes added, still the last one: forget it was added.
    if (k >= from && path[path.length - 1] === list.length - 1 && get(applyChanges(base, changes.slice(0, k)), path) === undefined &&
      !changes.slice(k + 1).some((c) => c.remove && startsWith(path, c.path.slice(0, -1)) && !startsWith(c.path, path))) {
      return changes.filter((c, i) => i < k || !startsWith(c.path, path));
    }
    return changes.concat([{ path, remove: true }]);
  }

  // A list of plain values (seeds, GPU names), item by item.
  function setList(base, changes, path, values, from = 0) {
    const old = get(applyChanges(base, changes), path);
    if (!Array.isArray(old)) return setValue(base, changes, path, values.length ? values : undefined, from);
    let next = changes;
    for (let i = 0; i < Math.min(old.length, values.length); i++) next = setValue(base, next, path.concat(i), values[i], from);
    for (let i = old.length; i < values.length; i++) next = addItem(base, next, path, values[i]);
    for (let i = old.length - 1; i >= values.length; i--) next = removeItem(base, next, path.concat(i), from);
    return next;
  }

  const intValue = (t) => {
    if (!/^\s*-?\d+\s*$/.test(t)) return null;
    const n = Number(t);
    return Number.isSafeInteger(n) ? n : { __big: t.trim() };
  };
  const numText = (v) => (v == null ? '' : isBig(v) ? v.__big : String(v));

  // ---- the level of testing ----
  const LEVELS = [['quick', 'Quick'], ['standard', 'Standard'], ['thorough', 'Thorough']];
  const levelChanges = (info, action, key) => (((info || {}).levels || {})[action === 'depth' ? 'depth' : 'run'] || {})[key] || [];
  function levelName(info, action, job) {
    for (const [key] of LEVELS) {
      const list = levelChanges(info, action, key);
      if (list.length && list.every((c) => (c.remove ? get(job, c.path) === undefined : equal(get(job, c.path), 'int' in c ? { __big: c.int } : c.value) ||
        // sampled steps a level asks for are lowered to the calibration steps
        (isSampledSteps(c.path) && get(job, c.path) === get(job, ['calibration', 'steps']) && get(job, c.path) < c.value)))) return key;
    }
    return 'custom';
  }
  const isSampledSteps = (p) => samePath(p, ['measure', 'sensitivity', 'steps']) || samePath(p, ['depth', 'steps']);
  function applyLevel(info, action, key, base, changes, from = 0) {
    let next = changes;
    levelChanges(info, action, key).forEach((c) => {
      next = setValue(base, next, c.path, c.remove ? undefined : 'int' in c ? { __big: c.int } : c.value, from);
    });
    const job = applyChanges(base, next);
    const max = get(job, ['calibration', 'steps']);
    for (const p of [['measure', 'sensitivity', 'steps'], ['depth', 'steps']]) {
      if (typeof max === 'number' && get(job, p) > max) next = setValue(base, next, p, max, from);
    }
    return next;
  }
  const LEVEL_WORDS = {
    'calibration.steps': (v) => `${v} steps per render`, 'calibration.seeds': (v) => `${v.length} seed${v.length === 1 ? '' : 's'}`,
    'calibration.max_tokens_per_layer': (v) => `${v} tokens per layer`, 'calibration.timestep_samples': (v) => `${v} timestep samples`,
    'measure.bench_iters': (v) => `${v} benchmark iterations`, 'measure.benchmark': (v) => (v ? 'speed test' : 'no speed test'),
    'measure.sensitivity.enabled': (v) => (v ? 'model-output test' : 'no model-output test'), 'measure.sensitivity.steps': (v) => `${v} sampled steps`,
    'measure.sensitivity.runs': (v) => `${v} run${v === 1 ? '' : 's'} for the model-output test`, 'measure.sensitivity.granularity': (v) => `tests by ${v}`,
    'verify.seeds': (v) => `${v.length} comparison image${v.length === 1 ? '' : 's'} per prompt`,
    'depth.steps': (v) => `${v} sampled steps`, 'depth.runs': (v) => `${v} run${v === 1 ? '' : 's'} for single blocks`,
    'depth.set_runs': (v) => `${v} run${v === 1 ? '' : 's'} for groups of blocks`, 'depth.max_drop': (v) => `groups of up to ${v} blocks`,
  };
  const levelText = (info, action, key) => levelChanges(info, action, key)
    .map((c) => (!c.remove && LEVEL_WORDS[c.path.join('.')] ? LEVEL_WORDS[c.path.join('.')](c.value) : '')).filter(Boolean).join(', ');

  // ---- names, blocks, the steps of a goal ----
  const baseName = (p) => String(p || '').replace(/[\\/]+$/, '').split(/[\\/]/).pop() || '';
  const dirName = (p) => { const s = String(p || ''); return s.slice(0, Math.max(s.lastIndexOf('/'), s.lastIndexOf('\\')) + 1); };
  const stem = (p) => baseName(p).replace(/\.(safetensors|json|ckpt|pt)$/i, '');
  function modelName(source) {
    const s = String(source || '').trim();
    const civ = s.match(/^civitai:(\d+)/i) || s.match(/modelVersionId=(\d+)/i);
    if (civ) return 'civitai-' + civ[1];
    return stem(s.split(/[?#]/)[0].replace(/@[0-9a-f]{7,}(?=\/)/i, ''));
  }
  const suggestOut = (model, n) => (model && n ? `${dirName(model)}${stem(model)}_minus${n}.safetensors` : '');
  // How many blocks "6-11,13" or "double_blocks:3 single_blocks:5-9" names.
  function countBlocks(text) {
    let n = 0;
    String(text || '').replace(/[A-Za-z_]+:/g, ' ').split(/[\s,;]+/).forEach((part) => {
      const m = part.match(/^(\d+)(?:-(\d+))?$/);
      if (m) n += m[2] ? Math.max(0, m[2] - m[1] + 1) : 1;
    });
    return n;
  }
  // depth.protect as text and back: "blocks:0 single_blocks:2-4".
  const protectText = (p) => (isObj(p) ? Object.entries(p).map(([k, v]) => `${k}:${[].concat(v).join(',')}`).join(' ') : '');
  function parseProtect(text, stack = 'blocks') {
    const out = {};
    for (const part of String(text).trim().split(/[\s;]+(?=[A-Za-z_])|;/).filter(Boolean)) {
      const m = part.trim().match(/^(?:([A-Za-z_]+):)?\s*([\d,\s-]*)$/);
      if (!m) return null;
      const list = out[m[1] || stack] || (out[m[1] || stack] = []);
      for (const r of m[2].split(/[,\s]+/).filter(Boolean)) {
        const x = r.match(/^(\d+)(?:-(\d+))?$/);
        if (!x || Number(x[2] || x[1]) - Number(x[1]) > 1000) return null;
        for (let i = Number(x[1]); i <= Number(x[2] || x[1]); i++) list.push(i);
      }
    }
    return out;
  }

  const GOALS = [
    ['run', 'Make a model smaller', 'Measure the model and, with a recipe, write and check the smaller file.'],
    ['depth', 'Find removable blocks', 'Test which parts of the model it can do without.'],
    ['prune', 'Remove blocks', 'Write a smaller, faster copy of a model without the blocks you name.'],
    ['lora', 'Fit a LoRA', 'Make a LoRA work with a model whose blocks were removed.'],
    ['mix', 'Build or verify a mix', 'Use a recipe to write a mixed model, or compare it with the original.'],
    ['open', 'Open an existing job', 'Look at a job file, change it and run it.'],
  ];
  const STEP_NAMES = { goal: 'Goal', model: 'Model', workflow: 'Workflow', scenes: 'Test scenes', where: 'Where', review: 'Review',
    blocks: 'Blocks', newfile: 'New file', lora: 'LoRA', smaller: 'Smaller model', mix: 'What to do', recipe: 'Recipe', jobfile: 'Job file', job: 'Job' };
  const JOB_STEPS = ['model', 'workflow', 'scenes', 'where', 'review'];
  function stepsFor(st) {
    const g = st.goal;
    if (g === 'run' || g === 'depth') return ['goal', ...JOB_STEPS];
    if (g === 'prune') return ['goal', 'model', 'blocks', 'newfile', 'review'];
    if (g === 'lora') return ['goal', 'lora', 'smaller', 'newfile', 'review'];
    if (g === 'mix') return st.mix === 'build' ? ['goal', 'mix', 'recipe', 'model', 'newfile', 'review']
      : st.mix === 'verify' ? ['goal', 'mix', 'jobfile', 'recipe', 'review'] : ['goal', 'mix'];
    if (g === 'open') return st.origin.kind === 'file' ? ['goal', 'job', ...JOB_STEPS] : ['goal', 'job'];
    return ['goal'];
  }
  // Goals that edit a job file; the others start one command with a few fields.
  const usesJob = (st) => st.goal === 'run' || st.goal === 'depth' || (st.goal === 'open' && st.origin.kind === 'file');
  const actionOf = (st) => (st.goal === 'depth' ? 'depth' : st.goal === 'open' ? st.action : 'run');
  // Only a rental rents. remote: the files are uploaded to another machine (a rental, or one the user already rents).
  const rents = (action, job, forceLocal) => action === 'run' && job.target === 'vast' && !forceLocal;
  const remote = (job) => job.target === 'vast' || job.target === 'instance';

  // ---- the run folder ----
  // The server keeps an absolute folder the changes set, and otherwise picks one for a new file or a copy.
  const isAbsolute = (p) => /^([a-z]:[\\/]|[\\/])/i.test(String(p || ''));
  const setsRunDir = (c) => c.path[0] === 'output' && (c.path.length === 1 ? isObj(c.value) && 'dir' in c.value : c.path[1] === 'dir');
  // The folder to show in the field: the user's, or the file's own when it is saved in place. '' = chosen for them.
  function runDirShown(st) {
    const inPlace = st.origin.kind === 'file' && !!st.openInfo && !!st.openInfo.in_place;
    const dir = get(applyChanges(st.base, st.changes), ['output', 'dir']);
    if (st.changes.some(setsRunDir)) return isAbsolute(dir) ? dir : '';
    return inPlace ? dir || '' : '';
  }
  function setRunDir(dir) {
    // What a save in flight is sending stays where it is.
    G.changes = G.changes.flatMap((c, i) => {
      if (i < G.frozen || !setsRunDir(c)) return [c];
      if (c.path.length > 1) return [];
      const { dir: gone, ...rest } = c.value;
      return [{ path: c.path, value: rest }];
    });
    // Kept as a change even when it is the text already there: without one the server picks the folder of a copy.
    if (dir) G.changes = G.changes.concat({ path: ['output', 'dir'], value: dir });
  }

  // ---- settings the guide has no control for ----
  const SHOWN = {
    schema: 1, kind: 1, name: 1, target: 1, model: { source: 1 }, workflow: 1, model_node: 1, recipe: 1, extra_files: 1, input_files: 1,
    calibration: { prompts: 1, seeds: 1, steps: 1, max_tokens_per_layer: 1, timestep_samples: 1 },
    measure: { formats: 1, benchmark: 1, bench_iters: 1, sensitivity: { enabled: 1, granularity: 1, steps: 1, runs: 1 } },
    verify: { enabled: 1, seeds: 1, lpips: 1, references: 1, seed_floor: 1 },
    depth: { steps: 1, runs: 1, set_runs: 1, max_drop: 1, protect: 1 },
    output: { dir: 1, model_dir: 1 }, local: { comfy_root: 1, cuda_device: 1 },
    vast: { instance_id: 1, gpu_names: 1, min_vram_gb: 1, max_dph: 1, max_total_usd: 1, max_hours: 1, disk_gb: 1, comfy_repo: 1, comfy_ref: 1 },
  };
  function hiddenSettings(job, shown = SHOWN, head = '') {
    const out = [];
    for (const [k, v] of Object.entries(job || {})) {
      if (v === null) continue;
      const s = shown[k];
      if (!Object.prototype.hasOwnProperty.call(shown, k)) out.push(head + k);
      else if (s !== 1 && isObj(v)) out.push(...hiddenSettings(v, s, head + k + '.'));
    }
    return out;
  }

  // ---- the old Job builder's draft ----
  const OLD_DEFAULTS = {
    name: 'flux2-klein-9b-mix', workflow: 'workflows/flux2klein_calib.json', source: 'hf:black-forest-labs/FLUX.2-klein-9B/flux-2-klein-9b.safetensors',
    prompts: ['a red fox in snow', 'cinematic portrait of an astronaut under neon rain', 'intricate clockwork owl perched on brass gears'],
  };
  // The changes to the template that make the draft, or null: no draft, not a job, or never touched.
  function draftChanges(raw) {
    const old = /^\/home\/[^/]+\/ComfyUI(?=\/|$)/;
    let job;
    try { job = JSON.parse(raw, (k, v) => (typeof v === 'string' && old.test(v) ? v.replace(old, 'C:/ai/ComfyUI') : v)); } catch (e) { return null; }
    if (!isObj(job) || job.schema !== 'mqo/1' || job.kind !== 'job') return null;
    const same = job.name === OLD_DEFAULTS.name && job.workflow === OLD_DEFAULTS.workflow && (job.model || {}).source === OLD_DEFAULTS.source &&
      equal((job.calibration || {}).prompts, OLD_DEFAULTS.prompts);
    if (same) return null;
    return Object.keys(job).filter((k) => k !== 'schema' && k !== 'kind').map((k) => ({ path: [k], value: job[k] }));
  }

  // ---- what the page adds by itself to a new job (never to an opened one) ----
  const itemKey = (list, item) => `${list}:${list === 'extra_files' ? `${item.comfy_folder}/${item.name}` : item.name}`;
  const fileIn = (list, folder, name) => (Array.isArray(list) ? list.findIndex((x) => x && x.comfy_folder === folder && x.name === name) : -1);
  const inputIn = (list, name) => (Array.isArray(list) ? list.findIndex((x) => x && x.name === name) : -1);
  function autoChanges(st) {
    if (st.origin.kind !== 'new' || (st.goal !== 'run' && st.goal !== 'depth') || !st.base) return st.changes;
    let ch = st.changes;
    const job = applyChanges(st.base, ch);
    const source = get(job, ['model', 'source']);
    if (!st.nameTouched && source && modelName(source)) ch = setValue(st.base, ch, ['name'], modelName(source), ch.length);
    const gpus = (st.info && st.info.gpus) || [];
    if (gpus.length === 1 && !st.changes.some((c) => startsWith(c.path, ['local', 'cuda_device']))) {
      ch = setValue(st.base, ch, ['local', 'cuda_device'], gpus[0].index, ch.length);
    }
    const wf = st.workflow;
    if (st.goal === 'run' && remote(job) && wf && wf.ok) {
      // st.own holds the files the user took out again.
      for (const f of wf.files || []) {
        const item = { comfy_folder: f.comfy_folder, name: f.name, source: f.local_path };
        if (f.local_path && !st.own[itemKey('extra_files', item)] && fileIn(applyChanges(st.base, ch).extra_files, f.comfy_folder, f.name) < 0) {
          ch = addItem(st.base, ch, ['extra_files'], item);
        }
      }
      for (const f of wf.inputs || []) {
        const item = { source: f.local_path, name: f.name };
        if (f.local_path && !st.own[itemKey('input_files', item)] && inputIn(applyChanges(st.base, ch).input_files, f.name) < 0) {
          ch = addItem(st.base, ch, ['input_files'], item);
        }
      }
    }
    return ch;
  }

  // ================================================================ state
  const STORE = 'mqo_guide';
  const freshPlain = () => ({ recipe: '', model: '', out: '', lora: '', drop: '', args: '', jobPath: '', smaller: '', forceLocal: false });
  const fresh = () => ({
    goal: null, mix: null, action: 'run', origin: { kind: 'new' }, base: null, changes: [], plain: freshPlain(), own: {}, nameTouched: false,
    outTouched: false, openInfo: null, info: null, infoError: '', model: null, models: {}, workflow: null, check: null, checkError: '',
    keys: {}, seq: {}, waiting: {}, bad: {}, saving: false, frozen: 0, conflict: null, offer: null, sets: null, open: {}, sheet: false,
    account: null,  // the vast.ai instances, as /api/vast answered
  });
  let G = fresh();
  let rootEl = null;
  let timer = 0;
  let looked = false;

  const PASSING = ['jobDir', 'openPath'];  // fields that are not part of the job
  const store = () => { try { return window.localStorage; } catch (e) { return null; } };
  const eff = () => autoChanges(G);
  const job = () => applyChanges(G.base || {}, eff());
  const hasEdits = () => G.changes.length > 0 || Object.entries(G.plain).some(([k, v]) => !PASSING.includes(k) && !!v);

  function persist() {
    const s = store();
    if (!s || G.offer) return;
    try {
      if (G.goal && hasEdits()) {
        s.setItem(STORE, JSON.stringify({ goal: G.goal, mix: G.mix, action: G.action, origin: G.origin, base: G.origin.kind === 'file' ? G.base : undefined, changes: G.changes,
          plain: Object.fromEntries(Object.entries(G.plain).filter(([k]) => !PASSING.includes(k))), own: G.own, nameTouched: G.nameTouched, outTouched: G.outTouched }));
      } else s.removeItem(STORE);
    } catch (e) {}
  }

  // What was left behind: unsaved edits, or a draft of the old Job builder.
  function findOffer() {
    const s = store();
    if (!s) return null;
    try {
      const kept = JSON.parse(s.getItem(STORE) || 'null');
      if (kept && kept.goal && Array.isArray(kept.changes)) return { type: 'resume', kept };
      if (!s.getItem('mqo_guide_draft_answered')) {
        const changes = draftChanges(s.getItem('mqo_job_draft') || '');
        if (changes) return { type: 'draft', changes };
      }
    } catch (e) {}
    return null;
  }

  function reset(goal = null) {
    const keep = { info: G.info, open: {} };
    G = Object.assign(fresh(), keep);
    G.goal = goal;
    if (G.info) G.base = fromServer(G.info.template, []);
  }

  async function loadInfo() {
    lookForOffer();
    try {
      G.info = await api('/api/guide/info', {});
      G.infoError = '';
      if (G.origin.kind === 'new') G.base = fromServer(G.info.template, []);
    } catch (e) { G.infoError = e.message; }
    changed();
  }

  // What was left behind is looked up once, before anything can write over it.
  function lookForOffer() {
    if (looked) return;
    looked = true;
    if (!G.goal) G.offer = findOffer();
  }

  // After any change: keep it, draw it, and ask the server what it thinks in a moment.
  function changed() {
    persist();
    draw();
    clearTimeout(timer);
    timer = setTimeout(sync, 300);
  }

  // The user's vast.ai instances, for "My vast.ai instance": asked once, and again by Refresh.
  async function loadAccount(again) {
    if (G.waiting.account || (G.account && !again)) return;
    const state = G;
    G.waiting.account = true;
    draw();
    let reply;
    try { reply = await api('/api/vast'); } catch (e) { reply = { instances: [], error: e.message }; }
    if (state !== G) return;
    G.waiting.account = false;
    G.account = reply;
    if (!again) return draw();
    forget('check');  // the app has just looked at the account again
    sync();
  }

  // One request per kind; a late answer to an older question is dropped.
  async function ask(kind, key, path, body) {
    if (G.keys[kind] === key) return;
    const state = G;
    G.keys[kind] = key;
    const n = (G.seq[kind] = (G.seq[kind] || 0) + 1);
    G.waiting[kind] = true;
    let reply = null, error = '';
    try { reply = await api(path, body); } catch (e) { error = e.message; }
    if (state !== G || G.seq[kind] !== n) return;
    G.waiting[kind] = false;
    if (kind === 'check') { G.check = reply; G.checkError = error; }
    else if (kind === 'workflow') G.workflow = reply || { ok: false, message: error };
    else {
      G.models[kind] = reply || { ok: false, message: error };
      if (kind === 'model') normalise(body.source, reply);
    }
    persist();
    draw();
    if (kind === 'workflow') sync();  // it may add files to a new job
  }
  // A pasted page address is stored in the form the engine reads. Only for a source the user put there.
  function normalise(asked, reply) {
    if (!usesJob(G) || !reply || !reply.ok || !reply.source || reply.source === asked) return;
    if (get(job(), ['model', 'source']) !== asked || !G.changes.some((c) => c.path[0] === 'model')) return;
    G.pasted = { from: asked, to: reply.source };
    set(['model', 'source'], reply.source);
    sync();
  }
  function forget(kind) {
    G.seq[kind] = (G.seq[kind] || 0) + 1;
    G.keys[kind] = '';
    G.waiting[kind] = false;
    if (kind === 'check') { G.check = null; G.checkError = ''; } else if (kind === 'workflow') G.workflow = null; else delete G.models[kind];
  }

  // The model on the page now: of the job, or the field of a command.
  function modelSource() {
    const steps = stepsFor(G);
    const source = usesJob(G) ? get(job(), ['model', 'source']) : steps.includes('smaller') ? G.plain.smaller : steps.includes('model') ? G.plain.model : '';
    return typeof source === 'string' ? source : '';
  }
  // What the last answer about the model must have been asked with to be about this one.
  const modelKey = () => { const source = modelSource(); return source ? JSON.stringify([source, G.origin.path]) : ''; };

  function sync() {
    clearTimeout(timer);
    if (!G.base || G.offer) return;
    const j = job();
    const origin = G.origin;
    if (usesJob(G) && actionOf(G) === 'run' && j.target === 'instance') loadAccount();
    const source = modelSource();
    if (source) ask('model', modelKey(), '/api/guide/model', usesJob(G) ? { source, origin } : { source });
    else forget('model');
    const wf = usesJob(G) ? get(j, ['workflow']) : '';
    if (typeof wf === 'string' && wf) {
      const key = JSON.stringify([wf, j.model_node ?? null, origin.path, get(j, ['local', 'comfy_root'])]);
      if (G.keys.workflow !== key) G.workflow = null;
      ask('workflow', key, '/api/guide/workflow', { path: wf, origin, changes: G.changes });
    } else forget('workflow');
    if (usesJob(G)) {
      const body = { origin, changes: eff(), action: actionOf(G) };
      ask('check', JSON.stringify(body), '/api/guide/check', body);
    } else forget('check');
    draw();
  }
  const checkIsCurrent = () => G.keys.check === JSON.stringify({ origin: G.origin, changes: eff(), action: actionOf(G) }) && !G.waiting.check;

  // ---- problems and whether Start is possible ----
  function problems() {
    const out = [];
    const need = (ok, step, text) => { if (!ok) out.push({ step, level: 'block', text }); };
    const p = G.plain;
    if (!G.goal) need(false, 'goal', 'Choose what you want to do.');
    else if (usesJob(G)) {
      const steps = stepsFor(G);
      ((G.check && G.check.problems) || []).forEach((x) => out.push({ ...x, step: steps.includes(x.step) ? x.step : 'review' }));
      if (actionOf(G) === 'verify') need(p.recipe, 'job', 'Choose the recipe file to verify with.');
    } else if (G.goal === 'open') need(false, 'job', 'Choose a job file to open.');
    else if (G.goal === 'prune') {
      need(p.model, 'model', 'Choose the model to copy.');
      const m = G.models.model;
      if (p.model && m && !m.ok) need(false, 'model', m.message);
      if (m && m.ok && m.kind === 'remote') need(false, 'model', 'Removing blocks needs a model file on this PC.');
      if (m && m.ok && m.can_prune === false) need(false, 'model', m.why_not || 'This model cannot lose blocks.');
      need(p.drop, 'blocks', 'Say which blocks to remove.');
      need(p.out, 'newfile', 'Name the new file.');
    } else if (G.goal === 'lora') {
      need(p.lora, 'lora', 'Choose the LoRA.');
      need(p.smaller, 'smaller', 'Choose the model whose blocks were removed.');
      need(p.out, 'newfile', 'Name the new file.');
    } else if (G.goal === 'mix') {
      if (!G.mix) need(false, 'mix', 'Choose whether to build the file, or build and compare.');
      else if (G.mix === 'build') {
        need(p.recipe, 'recipe', 'Choose the recipe file.');
        need(p.model, 'model', 'Choose the original model.');
        need(p.out, 'newfile', 'Name the new file.');
      } else {
        need(p.jobPath, 'jobfile', 'Choose the job file.');
        need(p.recipe, 'recipe', 'Choose the recipe file.');
      }
    }
    Object.values(G.bad).forEach((b) => out.push({ step: b.step, level: 'block', text: b.message }));
    return out;
  }
  const blocking = () => problems().filter((p) => p.level === 'block');
  const busy = () => !!G.waiting.model || (!!G.base && modelKey() !== (G.keys.model || '')) || !!G.waiting.workflow || (usesJob(G) && !checkIsCurrent() && !G.checkError);
  const ready = () => !!G.goal && !G.saving && !busy() && !blocking().length && !(usesJob(G) && G.checkError);

  // ================================================================ actions
  function edit(fn) {
    G.conflict = null;
    fn();
    changed();
  }
  const set = (path, value) => { G.changes = setValue(G.base, G.changes, path, value, G.frozen); };
  const FILE_LISTS = ['extra_files', 'input_files'];
  // Items the page added by itself come after the user's. Before one of them is changed by its number, the page's
  // additions to that list are taken into the changes; the user's own items need no such thing.
  function own(list, index) {
    const mine = applyChanges(G.base, G.changes)[list];
    if (index < (Array.isArray(mine) ? mine.length : 0)) return;
    G.changes = G.changes.concat(eff().slice(G.changes.length).filter((c) => c.path[0] === list));
  }
  const add = (path, item) => { G.changes = addItem(G.base, G.changes, path, item); };
  function drop(path) {
    if (FILE_LISTS.includes(path[0])) {
      const item = get(job(), path);
      own(path[0], path[1]);
      if (item && item.name) G.own[itemKey(path[0], item)] = true;
    }
    G.changes = removeItem(G.base, G.changes, path, G.frozen);
  }

  async function openFile(path, keep) {
    try {
      const r = await api('/api/guide/open', { path });
      if (!keep) reset('open');
      G.goal = 'open';
      G.origin = r.origin;
      G.base = fromServer(r.job, r.bigints);
      G.openInfo = r;
      const actions = r.actions || [];
      G.action = actions.includes(G.action) ? G.action : actions.includes('run') ? 'run' : actions[0] || 'run';
      changed();
      return r;
    } catch (e) { toast(e.message); return null; }
  }

  // Ask before leaving behind edits that are not saved.
  function unlessEdited(go) {
    lookForOffer();
    if (!hasEdits() && !G.offer) return go();
    return confirmDialog({ title: 'Replace your unfinished job?', body: '<p>Changes you have not saved are dropped.</p>', ok: 'Replace', action: async () => { G.offer = null; await go(); } });
  }

  // From another page: a new guide with the given goal.
  function begin(goal, fields = {}) {
    unlessEdited(() => {
      reset(goal);
      Object.assign(G.plain, fields.plain || {});
      G.sets = fields.sets || null;
      setPage('new');
      changed();
    });
  }

  function chooseGoal(goal) {
    if (goal === G.goal) return;
    const jobGoal = (g) => g === 'run' || g === 'depth';
    const go = () => {
      const keep = jobGoal(goal) && jobGoal(G.goal);
      if (!keep) reset(goal);
      else { G.goal = goal; forget('check'); }
      changed();
    };
    if ((jobGoal(goal) && jobGoal(G.goal)) || !hasEdits()) return go();
    return unlessEdited(go);
  }

  // Edits of list items go by position, and an edit of a whole list or group replaces it: they fit another version of
  // the file only when those parts are the same.
  const fits = (kept, base) => kept.changes.every((c) => {
    const at = c.path.findIndex((k) => typeof k === 'number');
    const path = at < 0 ? c.path : c.path.slice(0, at);
    const was = get(kept.base, path), now = get(base, path);
    const whole = [c.value, was, now].some((v) => v !== null && typeof v === 'object');
    return (at < 0 && !whole) || (!!kept.base && equal(was, now));
  });

  async function resume() {
    const { kept } = G.offer;
    if (kept.origin && kept.origin.kind === 'file') {
      const offer = G.offer;
      reset('open');
      G.offer = offer;
      const r = await openFile(kept.origin.path, true);
      if (!r) { G.offer = { ...offer, gone: true }; return draw(); }
      if (r.origin.rev !== (offer.rev || kept.origin.rev)) {  // again when it changed since the question on the page
        G.offer = { ...offer, changedFile: true, rev: r.origin.rev, lost: !fits(kept, G.base) };
        return draw();
      }
    } else reset(kept.goal);
    G.offer = null;
    for (const k of ['goal', 'mix', 'action', 'changes', 'own', 'nameTouched', 'outTouched']) if (kept[k] !== undefined) G[k] = kept[k];
    Object.assign(G.plain, kept.plain || {});
    changed();
  }
  function discard() {
    const s = store();
    try { if (s) { if (G.offer.type === 'draft') s.setItem('mqo_guide_draft_answered', 'no'); else s.removeItem(STORE); } } catch (e) {}
    reset();
    changed();
  }
  function takeDraft() {
    const { changes } = G.offer;
    const s = store();
    try { if (s) s.setItem('mqo_guide_draft_answered', 'yes'); } catch (e) {}
    reset('run');
    G.changes = changes;
    G.nameTouched = true;
    changed();
  }

  // Save the job; returns the server's answer, or null when it could not (the reason is on the page).
  async function save(copy = false) {
    if (G.saving || !usesJob(G)) return null;
    const sent = eff();
    const state = G;
    const origin = G.origin;
    G.saving = true;
    G.frozen = G.changes.length;
    G.conflict = null;
    draw();
    try {
      const r = await api('/api/guide/save', { origin, changes: sent, copy });
      if (state !== G) return null;
      const later = G.changes.slice(G.frozen);
      G.origin = r.origin;
      G.base = fromServer(r.job, r.bigints);
      G.changes = later;
      G.saving = false;
      G.frozen = 0;
      G.openInfo = { ...(G.openInfo || {}), actions: (G.openInfo && G.openInfo.actions) || [actionOf(G)], in_place: true, why_copy: null, run_dir: r.run_dir };
      if (r.copied) toast(`Saved as a new file: ${r.origin.path}`, 'ok');
      changed();
      return r;
    } catch (e) {
      if (state !== G) return null;
      G.saving = false;
      G.frozen = 0;
      if (e.status === 409) G.conflict = { code: e.code, text: e.message };
      if (e.status !== 409 || copy) toast(e.message);
      draw();
      return null;
    }
  }

  // The yes to renting: rent_ok is sent from this dialog's OK and from nowhere else.
  function askRent(body, usd, hours, failed) {
    confirmDialog({ title: 'Rent a vast.ai GPU?', body: vastRent(usd, hours), ok: 'Rent and start', danger: false,
      action: () => submit({ ...body, rent_ok: true }).catch((e) => { if (!failed || e.status !== 409) throw e; failed(e); }) });
  }
  // Returns 'asked' when the server wants that yes first.
  async function submit(body, failed) {
    let rec;
    try {
      rec = await api('/api/jobs', body);
    } catch (e) {
      if (e.status !== 409 || e.code !== 'rents' || body.rent_ok) throw e;
      askRent(body, (e.data || {}).max_total_usd, (e.data || {}).max_hours, failed);
      return 'asked';
    }
    // The command was started: its fields are done with.
    if (body.kind !== 'custom') {
      if (usesJob(G)) G.plain.forceLocal = false; else reset();
      persist();
    }
    S.selected = rec.id;
    S.logJob = null;
    await refresh();
    setPage('jobs');
  }
  // Save, then start: what runs is the file that was saved.
  async function run(dryRun) {
    if (!ready() && usesJob(G)) return;
    const action = actionOf(G);
    const forceLocal = G.plain.forceLocal;
    const recipe = G.plain.recipe;
    const saved = await save(false);
    if (!saved) return;
    const kind = dryRun ? (action === 'depth' ? 'depth-dry-run' : 'dry-run') : action;
    const body = { kind, job_file: saved.origin.path, rev: saved.origin.rev };
    if (action === 'verify') body.recipe = recipe;
    if (forceLocal && action === 'run') body.force_local = true;
    const fail = (e) => {
      if (e.status === 409) { G.conflict = { code: e.code, text: e.message }; draw(); }
      else toast(e.message);
    };
    if (!dryRun && rents(action, saved.job, forceLocal)) {
      const vast = saved.job.vast || {};
      return askRent(body, vast.max_total_usd, vast.max_hours ?? 4, fail);
    }
    try { await submit(body, fail); } catch (e) { fail(e); }
  }

  // The goals that start one command.
  async function runCommand() {
    if (!ready()) return;
    const p = G.plain;
    const m = G.models.model;
    const file = (v) => (m && m.ok && m.path ? m.path : v);
    const body = G.goal === 'prune' ? { kind: 'blocks-prune', model: file(p.model), drop: p.drop, out: p.out }
      : G.goal === 'lora' ? { kind: 'blocks-lora', lora: p.lora, model: file(p.smaller), out: p.out }
        : G.mix === 'build' ? { kind: 'build', recipe: p.recipe, model: file(p.model), out: p.out }
          : { kind: 'verify', job_file: p.jobPath, recipe: p.recipe };
    G.saving = true;
    draw();
    try {
      if (await submit(body) === 'asked') { G.saving = false; draw(); }
    } catch (e) { G.saving = false; toast(e.message); draw(); }
  }
  async function runCustom() {
    try { await submit({ kind: 'custom', args: G.plain.args }); } catch (e) { toast(e.message); }
  }
  const start = () => (usesJob(G) ? run(false) : runCommand());

  // ================================================================ what the page shows
  const G_ICONS = {
    flag: '<path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/><line x1="4" x2="4" y1="22" y2="15"/>',
    scissors: '<circle cx="6" cy="6" r="3"/><path d="M8.12 8.12 12 12"/><path d="M20 4 8.12 15.88"/><circle cx="6" cy="18" r="3"/><path d="M14.8 14.8 20 20"/>',
    target: '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    minus: '<path d="M5 12h14"/>',
  };
  const ic = (name, cls = '') => (G_ICONS[name] ? `<svg class="rz-icon ${cls}" viewBox="0 0 24 24" aria-hidden="true">${G_ICONS[name]}</svg>` : icon(name, cls));
  const STEP_LOOK = { goal: ['neutral', 'target'], model: ['blue', 'layers'], workflow: ['violet', 'file'], scenes: ['amber', 'image'],
    where: ['teal', 'cpu'], review: ['orange', 'check'], blocks: ['pink', 'scissors'], newfile: ['pink', 'folder'], lora: ['violet', 'sliders'],
    smaller: ['blue', 'layers'], mix: ['neutral', 'sliders'], recipe: ['violet', 'file'], jobfile: ['blue', 'file'], job: ['blue', 'file'] };
  const QUESTIONS = { goal: 'What do you want to do?', model: 'Which model?', workflow: 'Which ComfyUI workflow renders it?', scenes: 'What should it be tested with?',
    where: 'Where should it run?', review: 'Ready to go?', blocks: 'Which blocks should be removed?', newfile: 'Where should the new file go?',
    lora: 'Which LoRA?', smaller: 'Which model had its blocks removed?', mix: 'Build the file, or also compare it?', recipe: 'Which recipe?',
    jobfile: 'Which job file?', job: 'Which job?' };
  // Simple drawings for the choices of the goal.
  const PICS = {
    run: '<rect x="56" y="24" width="56" height="72" rx="6" opacity=".45"/><path d="M122 60h22m-8-8 8 8-8 8" class="line"/><rect x="154" y="40" width="32" height="44" rx="5"/>',
    depth: '<rect x="70" y="24" width="100" height="14" rx="4"/><rect x="70" y="44" width="100" height="14" rx="4" opacity=".35"/><rect x="70" y="64" width="100" height="14" rx="4"/><rect x="70" y="84" width="100" height="14" rx="4" opacity=".35"/>',
    prune: '<rect x="58" y="30" width="34" height="60" rx="5"/><rect x="103" y="30" width="34" height="60" rx="5" opacity=".25"/><rect x="148" y="30" width="34" height="60" rx="5"/><path d="M106 26l28 68" class="line"/>',
    lora: '<rect x="62" y="34" width="64" height="52" rx="6" opacity=".45"/><rect x="140" y="44" width="34" height="32" rx="5"/><path d="M126 60h14" class="line"/>',
    mix: '<rect x="66" y="30" width="30" height="60" rx="4"/><rect x="105" y="30" width="30" height="60" rx="4" opacity=".6"/><rect x="144" y="30" width="30" height="60" rx="4" opacity=".3"/>',
    open: '<path d="M70 36h36l10 12h54v44H70z" opacity=".5"/><path d="M80 60h92l-12 32H70z"/>',
  };

  const c0 = () => G.check || {};
  const helpers = () => {
    const invalid = (key) => (G.bad[key] ? `<p class="g-bad" role="alert">${esc(G.bad[key].message)}</p>` : '');
    const shown = (key, value) => (G.bad[key] ? G.bad[key].text : value);
    return { invalid, shown };
  };
  const hint = (text) => (text ? `<p class="rz-setting__hint">${text}</p>` : '');
  // A labelled field. f says what it writes: {path, type} into the job, or {plain: name}.
  function field({ key, label, value, path, type = 'text', plain, browse, help = '', placeholder = '' }) {
    const { invalid, shown } = helpers();
    const id = 'g-' + key;
    const data = plain ? `data-plain="${plain}"` : `data-path="${esc(JSON.stringify(path))}" data-type="${type}"`;
    return `<div class="g-field" data-k="${esc(key)}"><label for="${esc(id)}">${esc(label)}</label><div class="g-row">
      <input class="rz-input" id="${esc(id)}" data-key="${esc(key)}" ${data} value="${esc(shown(key, value ?? ''))}" placeholder="${esc(placeholder)}" spellcheck="false" autocomplete="off">
      ${browse ? `<button type="button" class="rz-btn rz-btn--secondary" data-act="browse" data-for="${esc(id)}" data-kind="${browse}" aria-label="Browse: ${esc(label)}">${ic('folder')}Browse</button>` : ''}</div>${invalid(key)}${hint(help)}</div>`;
  }
  const numberField = (j, path, label, help, type = 'int') => field({ key: path.join('.'), label, path, type, value: numText(get(j, path)), help });
  const textField = (j, path, label, help, browse, type = 'text') => field({ key: path.join('.'), label, path, type, value: get(j, path) ?? '', help, browse });
  const listField = (j, path, label, help, type = 'ints') => field({ key: path.join('.'), label, path, type, value: (Array.isArray(get(j, path)) ? get(j, path) : []).map(numText).join(', '), help });
  const check = (path, label, on, help = '', extra = '') => `<label class="rz-check" data-k="${esc(path.join('.'))}"><input type="checkbox" data-key="${esc(path.join('.'))}" data-path="${esc(JSON.stringify(path))}" data-type="bool" ${extra} ${on ? 'checked' : ''}><span class="rz-check__box">${ic('tick')}</span><span><span class="rz-check__label">${esc(label)}</span>${help ? `<span class="rz-check__hint">${help}</span>` : ''}</span></label>`;
  const notice = (kind, text, extra = '') => `<div class="rz-status rz-status--${kind}" data-k="n-${kind}">${ic(kind === 'ok' ? 'check' : kind === 'wait' ? 'clock' : 'alert')}<span>${text}${extra}</span></div>`;
  const advanced = (step, inner) => `<details class="g-adv" data-k="adv" data-d="${step}" ${G.open[step] ? 'open' : ''}><summary>Advanced</summary><div class="g-adv__body">${inner}</div></details>`;
  const radio = (act, value, on, cls, inner, first) => `<button type="button" role="radio" aria-checked="${on}" tabindex="${on || first ? 0 : -1}" class="${cls}" data-act="${act}" data-value="${esc(value)}" data-key="${act}:${esc(value)}" data-k="${esc(value)}">${inner}</button>`;
  const choices = (label, act, list, current) => `<div class="rz-choices" role="radiogroup" aria-label="${esc(label)}" data-k="${act}">${list.map(([v, t, x, pic], i) =>
    radio(act, v, v === current, 'rz-choice', `${pic ? `<span class="rz-choice__pic"><svg viewBox="0 0 240 120" aria-hidden="true">${pic}</svg></span>` : ''}${v === current ? `<span class="rz-choice__on">${ic('tick')}</span>` : ''}<span class="rz-choice__body"><span class="rz-choice__t">${esc(t)}</span><span class="rz-choice__x">${esc(x)}</span></span>`,
      !list.some(([w]) => w === current) && i === 0)).join('')}</div>`;

  function modelFacts(m, waiting) {
    if (waiting) return notice('wait', 'Looking at the model…');
    if (!m) return '';
    if (!m.ok) return notice('warn', esc(m.message));
    const stacks = (m.stacks || []).map((s) => `${s.count} ${s.name}`).join(', ');
    const facts = [['Name', m.name], ['Size', m.bytes != null ? bytes(m.bytes) : ''], ['Format', m.dtype ? m.dtype + (m.quantized ? ' (already quantized)' : '') : ''],
      ['Blocks', stacks], ['Removed', m.pruned ? Object.entries(m.pruned).map(([k, v]) => `${v.original - v.kept} of ${v.original} ${k}`).join(', ') : '']];
    return `<dl class="g-facts" data-k="facts">${facts.filter((f) => f[1]).map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join('')}</dl>${m.message ? notice('wait', esc(m.message)) : ''}`;
  }

  // ---- the cards ----
  const CARD = {
    goal(j) {
      return choices('Goal', 'goal', GOALS.map(([v, t, x]) => [v, t, x, PICS[v]]), G.goal) +
        advanced('goal', (usesJob(G) ? field({ key: 'name', label: 'Job name', path: ['name'], type: 'name', value: j.name ?? '', help: 'Also names the job file.' }) : '') +
          field({ key: 'args', label: 'Other command', plain: 'args', value: G.plain.args, help: 'Any mqo command, typed as you would after <span class="mono">python -m mqo</span>. Runs with the Python set in Settings.', placeholder: 'inspect C:/models/model.safetensors' }) +
          `<div><button type="button" class="rz-btn rz-btn--secondary" data-act="custom" data-key="custom" ${G.plain.args ? '' : 'disabled'}>${ic('terminal')}Run this command</button></div>`);
    },
    model(j) {
      if (!usesJob(G)) {
        const help = G.goal === 'prune' ? 'The .safetensors file to copy. It is only read.' : 'The original .safetensors file.';
        return field({ key: 'model', label: 'Model file', plain: 'model', value: G.plain.model, browse: 'model', help }) + modelFacts(G.models.model, G.waiting.model);
      }
      if (j.compare) {
        const list = (j.compare.models || []).map((m) => `<li>${esc(m.label || m.tag)}: <span class="mono">${esc(m.source)}</span></li>`).join('');
        return `<p class="rz-setting__hint">This job compares several models. They are kept as they are.</p><ul class="g-list">${list}</ul>`;
      }
      const loader = G.workflow && G.workflow.loader;
      return textField(j, ['model', 'source'], 'Model file or address', 'A file on this PC, or paste a Hugging Face or Civitai address.', 'model') +
        (!get(j, ['model', 'source']) && loader && loader.local_path ? `<div><button type="button" class="rz-btn rz-btn--secondary" data-act="loader-model" data-key="loader-model">${ic('file')}Use the model this workflow loads</button><p class="rz-setting__hint mono">${esc(loader.file)}</p></div>` : '') +
        modelFacts(G.models.model, G.waiting.model);
    },
    workflow(j) {
      const w = G.workflow;
      const info = G.info || {};
      const examples = (info.example_workflows || []).map((x) => `<option value="${esc(x.path)}" ${x.path === j.workflow ? 'selected' : ''}>${esc(x.name)}</option>`).join('');
      let found = '';
      if (G.waiting.workflow) found = notice('wait', 'Reading the workflow…');
      else if (w && !w.ok) found = notice('warn', esc(w.message));
      else if (w) found = workflowFound(j, w);
      return textField(j, ['workflow'], 'Workflow file', 'A ComfyUI workflow saved with Workflow &gt; Export (API).', 'json') +
        (examples ? `<div class="g-field" data-k="examples"><label for="g-example">Or an example</label><select class="rz-select" id="g-example" data-key="example" data-pick="workflow"><option value="">Choose…</option>${examples}</select></div>` : '') +
        found + advanced('workflow', textField(j, ['model_node'], 'Model node', 'Leave empty to find the model loader by itself.') +
          fileList(j, 'extra_files', 'Extra files', ['comfy_folder', 'name', 'source'], ['ComfyUI folder', 'File name', 'Where to get it']) +
          fileList(j, 'input_files', 'Input images', ['source', 'name'], ['File on this PC', 'Name in the workflow']) +
          textField(j, ['local', 'comfy_root'], 'ComfyUI folder', '', 'folder'));
    },
    scenes(j) {
      const action = actionOf(G);
      let out = '';
      if (j.compare) out = '<p class="rz-setting__hint">This job compares several models with its own scenes. They are kept as they are.</p>';
      else {
        const prompts = get(j, ['calibration', 'prompts']) || [];
        const found = ((G.workflow && G.workflow.prompts) || []).filter((p) => p && !prompts.includes(p));
        out = `<div class="g-scenes" data-k="scenes">${prompts.map((p, i) => `<div class="g-field" data-k="p${i}"><label for="g-prompt-${i}">Scene ${i + 1}</label><div class="g-row">
            <textarea class="rz-input g-text" id="g-prompt-${i}" data-key="prompt${i}" data-path="${esc(JSON.stringify(['calibration', 'prompts', i]))}" data-type="text" rows="2">${esc(p)}</textarea>
            <button type="button" class="rz-iconbtn" data-act="del-scene" data-value="${i}" data-key="del-scene:${i}" aria-label="Remove scene ${i + 1}" title="Remove scene">${ic('trash')}</button></div></div>`).join('')}</div>
          <div data-k="add-scene"><button type="button" class="rz-btn rz-btn--secondary" data-act="add-scene" data-key="add-scene">${ic('plus')}Add a scene</button></div>` +
          (found.length ? `<div class="g-found" data-k="found"><p class="rz-setting__hint">Prompts found in the workflow:</p>${found.map((p) => `<button type="button" class="rz-btn rz-btn--secondary g-wrapbtn" data-act="use-prompt" data-value="${esc(p)}" data-key="use:${esc(p)}">${ic('plus')}${esc(p)}</button>`).join('')}</div>` : '');
      }
      const level = levelName(G.info, action, j);
      out += `<div data-k="level"><p class="g-label" id="g-level-label">How thorough?</p>
        <div class="rz-seg" role="radiogroup" aria-labelledby="g-level-label">${LEVELS.map(([v, t], i) => radio('level', v, level === v, 'rz-seg__b', t, level === 'custom' && i === 0)).join('')}${level === 'custom' ? radio('level', 'custom', true, 'rz-seg__b', 'Custom', false) : ''}</div>
        <ul class="g-list">${LEVELS.map(([v, t]) => { const x = levelText(G.info, action, v); return x ? `<li><b>${t}:</b> ${esc(x)}.</li>` : ''; }).join('')}</ul></div>`;
      return out + advanced('scenes', action === 'depth' ? depthFields(j) : measureFields(j));
    },
    where(j) {
      const action = actionOf(G);
      const info = G.info || {};
      const onPc = action !== 'run';
      let out = '';
      if (action === 'depth') out += '<p class="rz-setting__hint" data-k="pc-only">The block test always runs on this PC.</p>';
      else if (onPc) out += '<p class="rz-setting__hint" data-k="pc-only">This always runs on this PC.</p>';
      else out += choices('Where to run', 'target', [['local', 'This PC', 'Uses your own graphics card.'], ['vast', 'vast.ai', 'Rents a graphics card by the hour. It costs money.'], ['instance', 'My vast.ai instance', 'Uses a machine you already rent. It is never stopped or destroyed.']], remote(j) ? j.target : 'local');
      const vast = !onPc && j.target === 'vast';
      const mine = !onPc && j.target === 'instance';
      if ((vast || mine) && G.origin.kind === 'file') out += `<label class="rz-check" data-k="force"><input type="checkbox" data-key="force" data-plain="forceLocal" ${G.plain.forceLocal ? 'checked' : ''}><span class="rz-check__box">${ic('tick')}</span><span><span class="rz-check__label">Run on this PC instead</span><span class="rz-check__hint">Ignores the vast.ai settings and waits in the local queue.</span></span></label>`;
      if (vast) {
        if (info.vast_key === false) out += notice('warn', 'A vast.ai key is needed. Add it in Settings.', '<button type="button" class="rz-status__go" data-act="settings" data-key="settings">Go to Settings</button>');
        out += `<div class="rz-settings" data-k="vast">${listField(j, ['vast', 'gpu_names'], 'Graphics cards', 'Names, separated by commas.', 'names')}
          ${numberField(j, ['vast', 'max_total_usd'], 'Most money in total (USD)', '', 'num')}${numberField(j, ['vast', 'max_dph'], 'Most per hour (USD)', '', 'num')}
          ${numberField(j, ['vast', 'max_hours'], 'Most hours', 'Empty means 4.', 'num')}</div>`;
      }
      if (mine) out += ownInstance(j, info);
      if ((vast || mine) && !G.plain.forceLocal) out += problems().filter((p) => p.step === 'where' && p.level === 'warn').map((p, i) => `<div data-k="warn${i}">${notice('warn', esc(p.text))}</div>`).join('');
      if ((!vast && !mine) || G.plain.forceLocal) out += gpuChoice(j, info);
      return out + advanced('where', (mine ? '' : numberField(j, ['vast', 'min_vram_gb'], 'Smallest graphics memory to rent (GB)', '', 'num') +
        numberField(j, ['vast', 'disk_gb'], 'Disk to rent (GB)', '', 'num')) + textField(j, ['vast', 'comfy_repo'], 'ComfyUI code address', '') +
        textField(j, ['vast', 'comfy_ref'], 'ComfyUI version (branch, tag or commit)', ''));
    },
    blocks() {
      const sets = G.sets;
      let out = '';
      if (sets && sets.length) {
        out += `<p class="rz-setting__hint" data-k="sets-hint">Measured by the block test. Choose one, or type your own numbers below.</p>
          <div class="g-sets" role="radiogroup" aria-label="Measured sets of blocks" data-k="sets">${sets.map((s, i) => radio('set', String(i), G.plain.drop === s.drop, 'rz-choice rz-choice--sm g-set',
          `<b>Remove ${esc(s.size)} block${s.size === 1 ? '' : 's'}</b><span>${s.change != null ? `Output changes by ${(100 * s.change).toFixed(1)}%. ` : ''}${s.speedup != null ? `One model step runs ${Number(s.speedup).toFixed(2)} times as fast.` : ''}</span><span class="mono">${esc(s.drop)}</span>`,
          i === 0 && !sets.some((x) => x.drop === G.plain.drop))).join('')}</div>`;
      }
      return out + field({ key: 'drop', label: 'Blocks to remove', plain: 'drop', value: G.plain.drop, placeholder: '6-11,13,15',
        help: 'Numbers and ranges, counted from 0. For a model with two kinds of blocks, name them: <span class="mono">double_blocks:3 single_blocks:5-9</span>.' });
    },
    newfile() {
      const help = G.goal === 'mix' ? 'Where to write the mixed model.' : 'A new file. An existing one is never replaced.';
      return field({ key: 'out', label: 'New file', plain: 'out', value: G.plain.out, browse: 'save', help });
    },
    lora: () => field({ key: 'lora', label: 'LoRA file', plain: 'lora', value: G.plain.lora, browse: 'model', help: 'A LoRA made for the full model. It is only read.' }),
    smaller: () => field({ key: 'smaller', label: 'Smaller model', plain: 'smaller', value: G.plain.smaller, browse: 'model', help: 'The file that Remove blocks wrote.' }) + modelFacts(G.models.model, G.waiting.model),
    mix: () => choices('What to do with the recipe', 'mix', [['build', 'Build the file', 'Write the mixed model, without rendering.'], ['verify', 'Build and compare', 'Also render images and compare them with the original.']], G.mix),
    recipe: () => field({ key: 'recipe', label: 'Recipe file', plain: 'recipe', value: G.plain.recipe, browse: 'json', help: 'The recipe.json saved on the Mix page.' }),
    jobfile: () => field({ key: 'jobPath', label: 'Job file', plain: 'jobPath', value: G.plain.jobPath, browse: 'json', help: 'The job that says which model and workflow to use.' }),
    job() {
      const files = (S.state && S.state.job_files) || [];
      const current = G.origin.kind === 'file' ? G.origin.path : '';
      let out = `<div class="g-field" data-k="pick"><label for="g-job">Recent and example jobs</label><select class="rz-select" id="g-job" data-key="job" data-pick="job"><option value="">Choose…</option>${files.map((f) => `<option value="${esc(f.path)}" ${f.path === current ? 'selected' : ''}>${esc(f.name)} (${f.from === 'example' ? 'example' : 'recent'})</option>`).join('')}</select></div>` +
        field({ key: 'open', label: 'Or a job file', plain: 'openPath', value: G.plain.openPath ?? current, browse: 'json', help: '' }) +
        `<div data-k="openbtn"><button type="button" class="rz-btn rz-btn--secondary" data-act="open-path" data-key="open-path">${ic('file')}Open this file</button></div>`;
      if (current) {
        const info = G.openInfo || {};
        const why = { example: 'This is an example. It stays as it is: saving makes your own copy.', in_use: 'A job is using this file, so saving makes a copy.', app: 'This file belongs to the app, so saving makes a copy.' }[info.why_copy];
        out += `<p class="rz-setting__hint mono" data-k="path">${esc(current)}</p>` + (why ? notice('wait', why) : '');
        const hidden = hiddenSettings(job());
        if (hidden.length) out += `<p class="rz-setting__hint" data-k="hidden">This job also has settings this page does not show (${esc(hidden.join(', '))}). They are kept as they are.</p>`;
        const words = { run: ['Run it', 'Measure, and build and verify when it has a recipe.'], depth: ['Block test', 'Find removable blocks.'], verify: ['Verify', 'Build from a recipe and compare.'], calibrate: ['Calibrate only', 'Render the test scenes and record them.'], measure: ['Measure only', 'Measure the layers.'] };
        out += choices('What to do with it', 'action', (info.actions || []).filter((a) => words[a]).map((a) => [a, ...words[a]]), G.action);
        if (G.action === 'verify') out += CARD.recipe();
      }
      return out;
    },
    review(j) {
      const probs = problems();
      const link = (p) => `<li class="g-problem g-problem--${p.level}" data-k="${esc(p.step + p.text)}">${ic('alert')}<span>${esc(p.text)} <button type="button" class="g-link" data-act="goto" data-value="${p.step}" ${p.text === 'The job has no name.' ? 'data-field="name" ' : ''}data-key="goto:${p.step}:${esc(p.text)}">Go to ${esc(STEP_NAMES[p.step])}</button></span></li>`;
      let out = `<dl class="g-facts" data-k="summary">${rows(j).map((r) => `<dt>${esc(r.name)}</dt><dd>${esc(r.value || 'Not set')}</dd>`).join('')}</dl>`;
      if (probs.length) out += `<ul class="g-problems" data-k="problems">${probs.map(link).join('')}</ul>`;
      if (usesJob(G)) {
        const c = G.check || {};
        out += `<dl class="g-facts" data-k="places">${c.target ? `<dt>Job file</dt><dd class="mono">${esc(c.target)}</dd>` : ''}${c.run_dir ? `<dt>Results</dt><dd class="mono">${esc(c.run_dir)}</dd>` : ''}${c.run_dir_before && c.run_dir_before !== c.run_dir ? `<dt>Earlier results stay in</dt><dd class="mono">${esc(c.run_dir_before)}</dd>` : ''}</dl>`;
        if (G.checkError) out += notice('error', esc(G.checkError), '<button type="button" class="rz-status__go" data-act="recheck" data-key="recheck">Try again</button>');
      } else out += `<p class="rz-setting__hint" data-k="where-cmd">Runs on this PC and shows on the Jobs page.${G.plain.out && (G.goal !== 'mix' || G.mix === 'build') ? ` Writes <span class="mono">${esc(G.plain.out)}</span>.` : ''}</p>`;
      const action = actionOf(G);
      out += `<div class="g-actions" data-k="actions">
        ${usesJob(G) && (action === 'run' || action === 'depth') ? `<button type="button" class="rz-btn rz-btn--secondary" data-act="plan" data-key="plan" ${ready() ? '' : 'disabled'}>${ic('list')}Check the plan</button>` : ''}
        ${usesJob(G) ? `<button type="button" class="rz-btn rz-btn--secondary" data-act="save" data-key="save" ${G.saving || Object.keys(G.bad).length ? 'disabled' : ''}>${ic('file')}Save</button>` : ''}</div>`;
      if (usesJob(G)) {
        const runDir = runDirShown(G);
        out += advanced('review', field({ key: 'output.dir', label: 'Run folder', path: ['output', 'dir'], value: runDir, browse: 'folder',
          placeholder: c0().run_dir ? `${c0().run_dir} (chosen for you)` : 'Chosen for you', help: 'Where the results are written. Left empty, it is chosen for you.' }) +
          textField(j, ['output', 'model_dir'], 'Model folder', 'Where built models are written.', 'folder') +
          field({ key: 'jobdir', label: 'Folder for job files', plain: 'jobDir', value: G.plain.jobDir ?? (G.info || {}).job_dir, browse: 'folder', help: 'Empty means the default. Changes where new job files are saved.' }) +
          `<div><button type="button" class="rz-btn rz-btn--secondary" data-act="jobdir" data-key="set-jobdir">Use this folder</button></div>`);
      }
      return out;
    },
  };

  function workflowFound(j, w) {
    const rows = [];
    const row = (label, name, ok, extra = '') => rows.push(`<li class="g-found__row" data-k="${esc(label + name)}"><span class="rz-badge ${ok ? 'rz-badge--ok' : 'rz-badge--warn'}">${ic(ok ? 'check' : 'alert')}${ok ? 'Found' : 'Not found'}</span><span><b>${esc(label)}</b> <span class="mono">${esc(name)}</span></span>${extra}</li>`);
    const KIND = { text_encoders: 'Text encoder', clip: 'Text encoder', vae: 'VAE', loras: 'LoRA', diffusion_models: 'Model', unet: 'Model' };
    const extra = Array.isArray(j.extra_files) ? j.extra_files : [];
    const inputs = Array.isArray(j.input_files) ? j.input_files : [];
    if (w.loader) row('Model loader', `${w.loader.class_type}: ${w.loader.file}`, !!w.loader.local_path);
    (w.files || []).forEach((f) => {
      const at = fileIn(extra, f.comfy_folder, f.name);
      let more = '';
      if (!f.local_path) {
        more = field({ key: `missing:${f.comfy_folder}/${f.name}`, label: `Where is ${f.name}?`, plain: `file:${f.comfy_folder}/${f.name}`, value: at >= 0 ? extra[at].source : '', help: 'A file on this PC or a Hugging Face or Civitai address.' });
      } else if (at < 0 && G.origin.kind === 'file' && remote(j)) {
        more = `<button type="button" class="rz-btn rz-btn--sm rz-btn--secondary" data-act="add-file" data-value="${esc(f.comfy_folder + '/' + f.name)}" data-key="add-file:${esc(f.name)}">${ic('plus')}Add to the files to upload</button>`;
      }
      row(KIND[f.comfy_folder] || f.comfy_folder, f.name, !!f.local_path || at >= 0, more);
    });
    (w.inputs || []).forEach((f) => {
      const at = inputIn(inputs, f.name);
      let more = '';
      if (!f.local_path) more = field({ key: `missing-input:${f.name}`, label: `Where is ${f.name}?`, plain: `input:${f.name}`, value: at >= 0 ? inputs[at].source : '', browse: 'file' });
      else if (at < 0 && G.origin.kind === 'file' && remote(j)) more = `<button type="button" class="rz-btn rz-btn--sm rz-btn--secondary" data-act="add-input" data-value="${esc(f.name)}" data-key="add-input:${esc(f.name)}">${ic('plus')}Add to the files to upload</button>`;
      row('Input image', f.name, !!f.local_path || at >= 0, more);
    });
    let pick = '';
    if ((w.loaders || []).length > 1) {
      pick = `<div class="g-field" data-k="loaders"><label for="g-loader">Which loader has the model to test?</label><select class="rz-select" id="g-loader" data-key="loader" data-pick="loader">${w.loaders.map((l) => `<option value="${esc(l.node)}" ${w.loader && String(w.loader.node) === String(l.node) ? 'selected' : ''}>${esc(`${l.node}: ${l.class_type}, ${l.file}`)}</option>`).join('')}</select></div>`;
    }
    return pick + `<ul class="g-found" data-k="found">${rows.join('')}</ul>`;
  }

  function fileList(j, list, title, keys, labels) {
    const items = Array.isArray(j[list]) ? j[list] : [];
    return `<div class="g-filelist" data-k="${list}"><p class="g-label">${title}</p>${items.map((item, i) => `<div class="g-item" data-k="i${i}">${keys.map((k, n) =>
      textField(j, [list, i, k], `${labels[n]} ${i + 1}`, '')).join('')}<button type="button" class="rz-iconbtn" data-act="del-item" data-value="${list}:${i}" data-key="del:${list}:${i}" aria-label="Remove ${title.toLowerCase()} ${i + 1}">${ic('trash')}</button></div>`).join('')}
      <div data-k="add"><button type="button" class="rz-btn rz-btn--sm rz-btn--secondary" data-act="add-item" data-value="${list}" data-key="add:${list}">${ic('plus')}Add</button></div></div>`;
  }

  function measureFields(j) {
    const formats = [...new Set([...((G.info && G.info.formats) || []), ...(get(j, ['measure', 'formats']) || [])])];
    const on = (path, dflt = false) => (get(j, path) === undefined ? dflt : get(j, path) === true);
    const sens = get(j, ['measure', 'sensitivity']);
    const sensOn = isObj(sens) && sens.enabled !== false;
    return listField(j, ['calibration', 'seeds'], 'Seeds', 'Numbers, separated by commas.') + numberField(j, ['calibration', 'steps'], 'Steps per render', '') +
      numberField(j, ['calibration', 'max_tokens_per_layer'], 'Most tokens per layer', '') + numberField(j, ['calibration', 'timestep_samples'], 'Timestep samples', '') +
      `<div data-k="formats"><p class="g-label">Formats to measure</p>${formats.map((f) => `<label class="rz-check" data-k="${esc(f)}"><input type="checkbox" data-key="fmt:${esc(f)}" data-member="${esc(JSON.stringify(['measure', 'formats']))}" data-item="${esc(f)}" ${(get(j, ['measure', 'formats']) || []).includes(f) ? 'checked' : ''}><span class="rz-check__box">${ic('tick')}</span><span class="rz-check__label">${esc(f)}</span></label>`).join('')}</div>` +
      check(['measure', 'benchmark'], 'Speed test', on(['measure', 'benchmark'])) + numberField(j, ['measure', 'bench_iters'], 'Speed test iterations', '') +
      check(['verify', 'enabled'], 'Compare images after building', on(['verify', 'enabled']), 'Needs a recipe.') +
      listField(j, ['verify', 'seeds'], 'Seeds for the comparison images', '') + check(['verify', 'lpips'], 'Score how alike the images look (LPIPS)', on(['verify', 'lpips'], true)) +
      `<label class="rz-check" data-k="refint8"><input type="checkbox" data-key="refint8" data-member="${esc(JSON.stringify(['verify', 'references']))}" data-item="int8_convrot" ${(get(j, ['verify', 'references']) || []).includes('int8_convrot') ? 'checked' : ''}><span class="rz-check__box">${ic('tick')}</span><span class="rz-check__label">Also compare with a model that is all int8</span></label>` +
      check(['verify', 'seed_floor'], 'Also render the original with other seeds', on(['verify', 'seed_floor']), 'Shows how different two images of the same model are.') +
      check(['measure', 'sensitivity', 'enabled'], 'Model-output test', sensOn, 'Slower: runs the model again for each group of layers.') +
      `<div class="g-field" data-k="gran"><label for="g-gran">Model-output test: what to test at once</label><select class="rz-select" id="g-gran" data-key="gran" data-path="${esc(JSON.stringify(['measure', 'sensitivity', 'granularity']))}" data-type="text">${[['group', 'Groups of layers'], ['linear', 'Each layer'], ['block', 'Whole blocks']].map(([v, t]) => `<option value="${v}" ${((sens && sens.granularity) || 'group') === v ? 'selected' : ''}>${t}</option>`).join('')}</select></div>` +
      numberField(j, ['measure', 'sensitivity', 'steps'], 'Model-output test: sampled steps', '') + numberField(j, ['measure', 'sensitivity', 'runs'], 'Model-output test: runs', '');
  }

  const depthFields = (j) => listField(j, ['calibration', 'seeds'], 'Seeds', 'Numbers, separated by commas.') + numberField(j, ['calibration', 'steps'], 'Steps per render', '') +
    numberField(j, ['depth', 'steps'], 'Sampled steps', 'Empty means up to 4.') + numberField(j, ['depth', 'runs'], 'Runs for single blocks', 'Empty means 1.') +
    numberField(j, ['depth', 'set_runs'], 'Runs for groups of blocks', 'Empty means 1. 0 tests single blocks only.') +
    numberField(j, ['depth', 'max_drop'], 'Most blocks to remove in one group', 'Empty means 16.') +
    field({ key: 'protect', label: 'Protected blocks', path: ['depth', 'protect'], type: 'protect', value: protectText(get(j, ['depth', 'protect'])), help: 'Never removed automatically. Numbers, or <span class="mono">single_blocks:2-4</span>. Empty means block 0.' });

  // "My vast.ai instance": which one, the limits of the job, and that the machine stays on.
  function ownInstance(j, info) {
    const chosen = get(j, ['vast', 'instance_id']);
    let list = '';
    if (info.vast_key === false) {
      list = notice('warn', 'A vast.ai key is needed to see your instances. Add it in Settings.', '<button type="button" class="rz-status__go" data-act="settings" data-key="settings">Go to Settings</button>');
    } else list = instanceList(chosen);
    return `<div data-k="own"><p class="g-label">Which instance?</p><div data-k="own-list">${list}</div></div>
      <div data-k="own-refresh"><button type="button" class="rz-btn rz-btn--sm rz-btn--secondary" data-act="account" data-key="account" ${G.waiting.account ? 'disabled' : ''}>${ic('refresh')}Refresh</button></div>
      <div class="rz-settings" data-k="own-limits">${numberField(j, ['vast', 'max_total_usd'], 'Most money for this job (USD)', 'The job stops here. The instance stays on.', 'num')}
        ${numberField(j, ['vast', 'max_hours'], 'Most hours', 'The job stops here. The instance stays on.', 'num')}</div>
      <div data-k="own-cost">${notice('warn', 'Your instance keeps costing money after the job, until you stop it on vast.ai.')}</div>`;
  }
  function instanceList(chosen) {
    const a = G.account;
    if (!a || G.waiting.account) return notice('wait', 'Reading your vast.ai account…');
    const all = Array.isArray(a.instances) ? a.instances : [];
    if (a.error && !all.length) return notice('error', esc(a.error));
    const sorted = all.slice().sort((x, y) => (x.why_not ? 1 : 0) - (y.why_not ? 1 : 0));  // those that can be used first
    const firstFree = sorted.find((i) => !i.why_not);
    const item = (i) => {
      const on = !i.why_not && i.id === chosen;
      const card = `${i.num_gpus > 1 ? i.num_gpus + '× ' : ''}${i.gpu_name || 'Graphics card not known'}`;
      const state = String(i.status_msg || i.actual_status || i.cur_state || '').slice(0, 80);
      return `<button type="button" role="radio" aria-checked="${on}" tabindex="${on || (i === firstFree && !sorted.some((x) => !x.why_not && x.id === chosen)) ? 0 : -1}" class="rz-choice rz-choice--sm g-set" data-act="instance" data-value="${esc(i.id)}" data-key="instance:${esc(i.id)}" data-k="i${esc(i.id)}" ${i.why_not ? 'disabled' : ''}><b>${esc(card)}</b><span>$${Number(i.dph_total || 0).toFixed(3)}/hour</span><span class="mono">${esc(i.label ? `${i.label} (instance ${i.id})` : `Instance ${i.id}`)}</span>${state ? `<span>${esc(state)}</span>` : ''}${i.why_not ? `<span>Cannot be used: ${esc(i.why_not)}.</span>` : ''}</button>`;
    };
    let out = '';
    if (!all.some((i) => i.actual_status === 'running')) out += `<div data-k="none">${notice('wait', 'No instance of yours is running. Start one on vast.ai, then press Refresh.')}</div>`;
    if (chosen && !all.some((i) => i.id === chosen)) out += `<div data-k="gone">${notice('warn', `Instance ${esc(chosen)}, chosen before, is not on your account any more.`)}</div>`;
    if (sorted.length) out += `<div class="g-sets" role="radiogroup" aria-label="Your instances" data-k="instances">${sorted.map(item).join('')}</div>`;
    return out;
  }

  function gpuChoice(j, info) {
    const gpus = info.gpus || [];
    const cur = get(j, ['local', 'cuda_device']);
    if (info.gpu_error || !gpus.length) {
      return (info.gpu_error ? notice('warn', esc(info.gpu_error)) : '') + numberField(j, ['local', 'cuda_device'], 'Graphics card number', 'Counted from 0.');
    }
    return `<div data-k="gpus"><p class="g-label">Which graphics card?</p>${choices('Graphics card', 'gpu', gpus.map((g) => [String(g.index), g.name, `${g.vram_gb} GB graphics memory, card ${g.index}`]), cur === undefined || cur === null ? '' : numText(cur))}</div>`;
  }

  // The value of each step, for the path, the ticket and the review.
  function stepValue(id, j) {
    const p = G.plain;
    const m = G.models.model;
    switch (id) {
      case 'goal': return (GOALS.find((g) => g[0] === G.goal) || [])[1] || '';
      case 'model': return usesJob(G) ? (j.compare ? 'Several models' : (m && m.ok && m.name) || baseName(get(j, ['model', 'source']))) : baseName(p.model);
      case 'workflow': return baseName(j.workflow);
      case 'scenes': {
        if (j.compare) return 'From the job';
        const n = (get(j, ['calibration', 'prompts']) || []).length;
        const lv = levelName(G.info, actionOf(G), j);
        return n ? `${n} scene${n === 1 ? '' : 's'}, ${(LEVELS.find((l) => l[0] === lv) || [0, 'Custom'])[1]}` : '';
      }
      case 'where': {
        if (actionOf(G) === 'run' && j.target === 'vast' && !p.forceLocal) return 'vast.ai';
        if (actionOf(G) === 'run' && j.target === 'instance' && !p.forceLocal) {
          const id = get(j, ['vast', 'instance_id']);
          const inst = ((G.account || {}).instances || []).find((i) => i.id === id);
          return id ? `Your instance ${id}${inst && inst.gpu_name ? `, ${inst.gpu_name}` : ''}` : '';
        }
        const idx = get(j, ['local', 'cuda_device']);
        const gpu = (((G.info || {}).gpus) || []).find((g) => g.index === idx);
        return gpu ? gpu.name : idx === undefined || idx === null ? (blocking().some((x) => x.step === 'where') ? 'Choose a card' : 'This PC') : `This PC, card ${numText(idx)}`;
      }
      case 'blocks': return p.drop ? `${countBlocks(p.drop)} blocks` : '';
      case 'newfile': return baseName(p.out);
      case 'lora': return baseName(p.lora);
      case 'smaller': return baseName(p.smaller);
      case 'mix': return G.mix === 'build' ? 'Build the file' : G.mix === 'verify' ? 'Build and compare' : '';
      case 'recipe': return baseName(p.recipe);
      case 'jobfile': return baseName(p.jobPath);
      case 'job': return G.origin.kind === 'file' ? j.name || baseName(G.origin.path) : '';
      default: return '';
    }
  }
  function rows(j) {
    const out = stepsFor(G).filter((id) => id !== 'review').map((id) => ({ id, name: STEP_NAMES[id], value: stepValue(id, j) }));
    if (usesJob(G) && j.recipe) out.push({ id: 'job', name: 'Recipe', value: baseName(j.recipe) + ' (builds and verifies)' });
    return out;
  }

  function statusLine() {
    const block = blocking()[0];
    if (G.conflict) {
      return notice('error', `${esc(G.conflict.code === 'in_use' ? 'A job is using this file, so it was not changed.' : 'This job file changed on disk since you opened it, so it was not saved.')}`,
        `<button type="button" class="rz-status__go" data-act="copy" data-key="copy">Save as a copy</button><button type="button" class="rz-status__go" data-act="reload" data-key="reload">Reload the file</button>`);
    }
    if (G.saving) return notice('wait', 'Saving…');
    if (busy()) return notice('wait', 'Checking…');
    if (usesJob(G) && G.checkError) return notice('error', esc(G.checkError), '<button type="button" class="rz-status__go" data-act="recheck" data-key="recheck2">Try again</button>');
    if (block) return notice('warn', esc(block.text), `<button type="button" class="rz-status__go" data-act="goto" data-value="${block.step}" data-key="status-goto">Go to ${esc(STEP_NAMES[block.step])}</button>`);
    return notice('ok', 'Ready to start');
  }

  function pathHtml(j) {
    const probs = blocking();
    const items = stepsFor(G).map((id, i) => {
      const bad = !!G.goal && probs.some((p) => p.step === id);
      const [tint, icn] = STEP_LOOK[id];
      const value = stepValue(id, j) || (id === 'review' ? '' : 'Not set');
      return `<li data-k="${id}"><button type="button" class="rz-path__btn" data-act="goto" data-value="${id}" data-key="path:${id}"><span class="rz-tint rz-tint--round rz-tint--${tint} rz-path__node">${ic(icn)}${bad ? '<span class="rz-path__flag" aria-hidden="true">!</span>' : ''}</span><span class="rz-path__name">${i + 1} ${esc(STEP_NAMES[id])}</span><span class="rz-path__val ${bad ? 'rz-path__val--warn' : ''}">${esc(value)}${bad ? '<span class="g-sr"> (needs attention)</span>' : ''}</span></button></li>`;
    });
    const ok = ready();
    items.push(`<li data-k="start"><button type="button" class="rz-path__btn" data-act="goto" data-value="review" data-key="path:start"><span class="rz-tint rz-tint--round rz-tint--neutral rz-path__node ${ok ? 'rz-path__node--ready' : ''}">${ic('flag')}</span><span class="rz-path__name">Start</span><span class="${ok ? 'rz-path__val--ready' : 'rz-path__val--warn'}">${ok ? 'Ready' : 'Not ready'}</span></button></li>`);
    return `<ol class="rz-path__list">${items.join('')}</ol>`;
  }

  function cardsHtml(j) {
    const steps = stepsFor(G);
    return steps.map((id, i) => {
      const [tint, icn] = STEP_LOOK[id];
      return `<section class="rz-panelcard" id="g-card-${id}" data-k="${id}" aria-labelledby="g-h-${id}"><div class="rz-panelcard__top"><span class="rz-tint rz-tint--${tint}">${ic(icn)}</span><div><span class="rz-panelcard__step">Step ${i + 1} of ${steps.length}</span><h2 class="rz-panelcard__h" id="g-h-${id}" tabindex="-1">${esc(QUESTIONS[id])}</h2></div></div>${CARD[id](j)}</section>`;
    }).join('');
  }

  function ticketHtml(j) {
    const probs = blocking();
    const parts = rows(j).map((r) => {
      const bad = !!G.goal && probs.some((p) => p.step === r.id);
      return `<li class="rz-ticket__part ${bad ? 'rz-ticket__part--warn' : ''}" data-k="${esc(r.name)}"><span class="rz-ticket__m ${bad || !r.value ? 'rz-ticket__m--warn' : ''}">${bad || !r.value ? '!' : ic('tick')}</span><span class="rz-ticket__n">${esc(r.name)}</span><span class="rz-ticket__v">${esc(r.value || 'Not set')}</span></li>`;
    }).join('');
    return `<div class="rz-ticket__scroll ${G.sheet ? 'is-open' : ''}" data-k="scroll" id="g-sheet"><h2 class="rz-ticket__h">Your job</h2><ul class="rz-ticket__parts">${parts}</ul></div>
      <div class="rz-ticket__foot" data-k="foot"><button type="button" class="rz-btn rz-btn--sm rz-btn--ghost g-sheetbtn" data-act="sheet" data-key="sheet" aria-expanded="${G.sheet}" aria-controls="g-sheet">${ic('list')}${G.sheet ? 'Hide summary' : 'Show summary'}</button>
      <div class="g-status" role="status" aria-live="polite" data-k="status">${statusLine()}</div>
      <button type="button" class="rz-btn rz-btn--primary rz-btn--lg" data-act="start" data-key="start" data-k="start" ${ready() ? '' : 'disabled'}>${ic('play')}Start</button></div>`;
  }

  function offerHtml() {
    const o = G.offer;
    if (!o) return '';
    const btn = (act, text, primary) => `<button type="button" class="rz-btn ${primary ? 'rz-btn--primary' : 'rz-btn--secondary'}" data-act="${act}" data-key="${act}">${text}</button>`;
    const box = (title, text, buttons) => `<section class="rz-panelcard" data-k="offer"><h2 class="rz-panelcard__h">${title}</h2><p class="rz-setting__hint">${text}</p><div class="g-actions">${buttons}</div></section>`;
    if (o.type === 'draft') return box('You have an unfinished job from the old Job builder', 'Carry on with it here? The old draft is kept either way.', btn('draft', 'Continue with it', true) + btn('discard', 'Start over'));
    if (o.gone) return box('The job you were editing could not be opened', 'Its file may have been moved or deleted.', btn('discard', 'Start over', true));
    if (o.lost) return box('The job file has changed since you edited it', 'Your unsaved edits no longer fit the file as it is now, so they cannot be applied.', btn('discard', 'Start over', true));
    if (o.changedFile) return box('The job file has changed since you edited it', 'Apply your edits to the file as it is now, or drop them.', btn('resume', 'Apply my edits', true) + btn('discard', 'Start over'));
    const k = o.kept;
    const what = (GOALS.find((g) => g[0] === k.goal) || [])[1] || 'A job';
    return box('Continue where you left off', `${esc(what)}${k.origin && k.origin.path ? `, ${esc(baseName(k.origin.path))}` : ''}: you have changes that were not saved.`, btn('resume', 'Continue where you left off', true) + btn('discard', 'Start over'));
  }

  function view() {
    if (G.infoError) return { offer: notice('error', esc(G.infoError), '<button type="button" class="rz-status__go" data-act="reinfo" data-key="reinfo">Try again</button>'), path: '', cards: '', ticket: '' };
    if (!G.info) return { offer: notice('wait', 'Loading…'), path: '', cards: '', ticket: '' };
    if (G.offer) return { offer: offerHtml(), path: '', cards: '', ticket: '' };
    const j = job();
    return { offer: '', path: pathHtml(j), cards: cardsHtml(j), ticket: ticketHtml(j) };
  }

  // ================================================================ drawing without losing the place
  // Change the page to match the new HTML, keeping the elements that are still there: the focus, the caret, the
  // scroll position and open sections stay.
  const keyOf = (n) => (n.nodeType === 1 ? n.getAttribute('data-k') : null);
  const alike = (a, b) => a.nodeType === b.nodeType && a.nodeName === b.nodeName && keyOf(a) === keyOf(b);
  function morph(from, to) {
    const keyed = new Map();
    from.childNodes.forEach((n) => { if (keyOf(n) !== null) keyed.set(keyOf(n), n); });
    let ref = from.firstChild;
    for (const next of Array.from(to.childNodes)) {
      const k = keyOf(next);
      const old = k !== null ? keyed.get(k) : ref && keyOf(ref) === null ? ref : null;
      keyed.delete(k);
      if (old && old.parentNode === from && alike(old, next)) {
        if (old === ref) ref = ref.nextSibling; else from.insertBefore(old, ref);
        patch(old, next);
      } else from.insertBefore(next, ref);
    }
    while (ref) { const n = ref.nextSibling; from.removeChild(ref); ref = n; }
  }
  function patch(old, next) {
    if (old.nodeType !== 1) { if (old.nodeValue !== next.nodeValue) old.nodeValue = next.nodeValue; return; }
    const keepOpen = old.nodeName === 'DETAILS';
    for (const a of Array.from(old.attributes)) if (!next.hasAttribute(a.name) && !(keepOpen && a.name === 'open')) old.removeAttribute(a.name);
    for (const a of Array.from(next.attributes)) if (old.getAttribute(a.name) !== a.value && !(keepOpen && a.name === 'open')) old.setAttribute(a.name, a.value);
    const focused = document.activeElement === old;
    if (old.nodeName === 'TEXTAREA') { if (!focused && old.value !== next.value) old.value = next.value; return; }
    morph(old, next);
    if (old.nodeName === 'INPUT') {
      if (old.type === 'checkbox') old.checked = next.hasAttribute('checked');
      else if (!focused) old.value = next.getAttribute('value') ?? '';
    } else if (old.nodeName === 'SELECT') {
      const chosen = next.querySelector('option[selected]') || next.querySelector('option');
      if (chosen) old.value = chosen.value;
    }
  }

  function draw() {
    if (!rootEl || !rootEl.isConnected) return;
    const html = view();
    for (const [name, content] of Object.entries(html)) {
      const el = rootEl.querySelector(`[data-region="${name}"]`);
      if (el.__html === content) continue;
      el.__html = content;
      const t = document.createElement('template');
      t.innerHTML = content;
      morph(el, t.content);
      el.hidden = !content;
    }
    const path = rootEl.querySelector('[data-region="path"]');
    path.style.setProperty('--n', String(path.querySelectorAll('li').length || 1));
  }

  // ================================================================ events
  const stepOfElement = (el) => { const c = el.closest('.rz-panelcard'); return (c && c.getAttribute('data-k')) || 'review'; };

  // What a copy and paste leaves around a file or an address: spaces, line ends and quotes. The box keeps the typed text.
  const tidy = (s) => s.trim().replace(/^"+|"+$/g, '').trim();
  const isAddress = (path) => path[path.length - 1] === 'source' || samePath(path, ['workflow']) || samePath(path, ['recipe']);

  function onField(el) {
    const key = el.dataset.key;
    const value = el.type === 'checkbox' ? el.checked : el.value;
    if (el.dataset.pick) {
      if (!value) return;
      if (el.dataset.pick === 'job') return unlessEdited(() => openFile(value));
      return edit(() => set(el.dataset.pick === 'loader' ? ['model_node'] : ['workflow'], value));
    }
    if (el.dataset.member) {
      const path = JSON.parse(el.dataset.member);
      const list = get(job(), path) || [];
      const next = value ? list.concat(el.dataset.item) : list.filter((x) => x !== el.dataset.item);
      return edit(() => { G.changes = setList(G.base, G.changes, path, next, G.frozen); });
    }
    if (el.dataset.plain) return edit(() => plainField(el.dataset.plain, value));
    if (!el.dataset.path) return;
    const path = JSON.parse(el.dataset.path);
    const type = el.dataset.type;
    const bad = (message) => edit(() => { G.bad[key] = { step: stepOfElement(el), text: value, message }; });
    delete G.bad[key];
    if (type === 'bool') return edit(() => {
      if (samePath(path, ['measure', 'sensitivity', 'enabled']) && !isObj(get(job(), ['measure', 'sensitivity']))) set(['measure', 'sensitivity'], value ? { enabled: true } : undefined);
      else set(path, value);
    });
    if (type === 'int' || type === 'num') {
      if (!value.trim()) return edit(() => set(path, undefined));
      const n = type === 'int' ? intValue(value) : Number.isFinite(Number(value)) ? Number(value) : null;
      return n === null ? bad(type === 'int' ? 'Type a whole number.' : 'Type a number.') : edit(() => set(path, n));
    }
    if (type === 'ints' || type === 'names') {
      const parts = value.split(type === 'ints' ? /[,\s]+/ : ',').map((s) => s.trim()).filter(Boolean);
      const list = type === 'ints' ? parts.map(intValue) : parts;
      if (list.includes(null)) return bad('Type whole numbers, separated by commas.');
      return edit(() => { G.changes = setList(G.base, G.changes, path, list, G.frozen); });
    }
    if (type === 'protect') {
      const p = parseProtect(value);
      if (!p) return bad('Write block numbers like 0, 2-4 or single_blocks:3.');
      return edit(() => set(path, value.trim() ? p : undefined));
    }
    edit(() => {
      if (samePath(path, ['model', 'source']) && G.pasted && tidy(value) === G.pasted.from) set(path, G.pasted.to);
      else if (samePath(path, ['output', 'dir'])) {
        const dir = value.trim();
        if (dir && !isAbsolute(dir)) G.bad[key] = { step: 'review', text: value, message: 'Give the full path of a folder.' };
        else setRunDir(dir);
      } else if (type === 'name') {
        G.nameTouched = !!value;
        if (value) set(path, value); else G.changes = G.changes.filter((c) => c.path[0] !== 'name');  // empty: from the model again
      } else if (samePath(path, ['model_node'])) set(path, value.trim() || null);
      else {
        if (FILE_LISTS.includes(path[0])) own(path[0], path[1]);
        set(path, isAddress(path) ? tidy(value) : value);
      }
    });
  }

  function plainField(name, value) {
    const file = name.match(/^(file|input):(.*)$/s);
    if (file) {
      value = tidy(value);
      const list = file[1] === 'file' ? 'extra_files' : 'input_files';
      const j = job();
      const items = Array.isArray(j[list]) ? j[list] : [];
      const cut = file[2].indexOf('/');
      const folder = file[2].slice(0, cut), fname = file[1] === 'file' ? file[2].slice(cut + 1) : file[2];
      const at = file[1] === 'file' ? fileIn(items, folder, fname) : inputIn(items, fname);
      if (at >= 0) {
        if (!value) return drop([list, at]);
        own(list, at);
        set([list, at, 'source'], value);
      }
      else if (value) add([list], file[1] === 'file' ? { comfy_folder: folder, name: fname, source: value } : { source: value, name: fname });
      return;
    }
    G.plain[name] = value;
    if (name === 'out') G.outTouched = !!value;
    if (name === 'drop' || name === 'model') suggest();
  }
  function suggest() {
    if (G.goal === 'prune' && !G.outTouched) G.plain.out = suggestOut(G.plain.model, countBlocks(G.plain.drop));
  }

  function goTo(step, button) {
    const card = rootEl && rootEl.querySelector(`#g-card-${step}`);
    if (!card) return;
    G.sheet = false;
    draw();
    const calm = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    // The problem "The job has no name" leads to the name field, which is under Advanced.
    const name = button?.dataset.field === 'name' && card.querySelector('input[data-key="name"]');
    if (name) name.closest('details').open = G.open.goal = true;
    // The field is near the end of a long card, so it is the field that is brought into view.
    (name || card).scrollIntoView({ behavior: calm ? 'auto' : 'smooth', block: name ? 'center' : 'start' });
    (name || card.querySelector('h2')).focus({ preventScroll: true });
  }

  const ACTS = {
    goal: chooseGoal,
    mix: (v) => edit(() => { G.mix = v; }),
    action: (v) => edit(() => { G.action = v; }),
    target: (v) => {
      edit(() => {
        set(['target'], v);
        if (v !== 'instance') set(['vast', 'instance_id'], undefined);  // only that choice names an instance
      });
      if (v === 'instance') loadAccount(true);
    },
    instance: (v) => edit(() => set(['vast', 'instance_id'], Number(v))),
    account: () => loadAccount(true),
    gpu: (v) => edit(() => set(['local', 'cuda_device'], Number(v))),
    level: (v) => { if (v !== 'custom') edit(() => { G.changes = applyLevel(G.info, actionOf(G), v, G.base, G.changes, G.frozen); G.bad = {}; }); },
    set: (v) => edit(() => { G.plain.drop = G.sets[Number(v)].drop; suggest(); }),
    'add-scene': () => edit(() => add(['calibration', 'prompts'], '')),
    'del-scene': (v) => edit(() => drop(['calibration', 'prompts', Number(v)])),
    'use-prompt': (v) => edit(() => {
      const list = get(job(), ['calibration', 'prompts']) || [];
      const empty = list.indexOf('');
      if (empty >= 0) set(['calibration', 'prompts', empty], v); else add(['calibration', 'prompts'], v);
    }),
    'add-item': (v) => edit(() => add([v], v === 'extra_files' ? { comfy_folder: '', name: '', source: '' } : { source: '', name: '' })),
    'del-item': (v) => edit(() => { const [list, i] = v.split(':'); drop([list, Number(i)]); }),
    'add-file': (v) => {
      const f = G.workflow.files.find((x) => `${x.comfy_folder}/${x.name}` === v);
      if (f) edit(() => add(['extra_files'], { comfy_folder: f.comfy_folder, name: f.name, source: f.local_path }));
    },
    'add-input': (v) => {
      const f = G.workflow.inputs.find((x) => x.name === v);
      if (f) edit(() => add(['input_files'], { source: f.local_path, name: f.name }));
    },
    'loader-model': () => edit(() => set(['model', 'source'], G.workflow.loader.local_path)),
    'open-path': () => { const p = (G.plain.openPath || '').trim(); if (p) unlessEdited(() => openFile(p)); },
    goto: goTo,
    start,
    plan: () => run(true),
    save: () => save(false).then((r) => { if (r) toast(`Saved: ${r.origin.path}`, 'ok'); }),
    copy: () => save(true),
    reload: () => openFile(G.origin.path),
    recheck: () => { forget('check'); changed(); },
    reinfo: loadInfo,
    custom: runCustom,
    settings: () => setPage('settings'),
    jobdir: async () => {
      try {
        await api('/api/settings', { job_dir: (G.plain.jobDir ?? G.info.job_dir ?? '').trim() });
        delete G.plain.jobDir;
        await loadInfo();
        forget('check');
        changed();
        toast('Folder for job files saved.', 'ok');
      } catch (e) { toast(e.message); }
    },
    resume,
    discard,
    draft: takeDraft,
    sheet: () => { G.sheet = !G.sheet; draw(); },
  };

  function attach(el) {
    el.addEventListener('input', (e) => { const t = e.target; if (t.matches('input:not([type="checkbox"]), textarea')) onField(t); });
    // Capture: Browse fills a field and reports a change that does not bubble.
    el.addEventListener('change', (e) => { if (e.target.matches('input, textarea, select')) onField(e.target); }, true);
    el.addEventListener('click', (e) => {
      const b = e.target.closest('[data-act]');
      if (!b || b.disabled) return;
      if (b.dataset.act === 'browse') return pickPath(rootEl.querySelector('#' + CSS.escape(b.dataset.for)), b.dataset.kind, 'Choose a file');
      ACTS[b.dataset.act](b.dataset.value, b);
    });
    el.addEventListener('keydown', (e) => {
      const radioEl = e.target.closest && e.target.closest('[role="radio"]');
      if (!radioEl) return;
      const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      if (!step) return;
      e.preventDefault();
      const all = Array.from(radioEl.closest('[role="radiogroup"]').querySelectorAll('[role="radio"]:not([disabled])'));
      const next = all[(all.indexOf(radioEl) + step + all.length) % all.length];
      next.focus();
      next.click();
    });
    el.addEventListener('toggle', (e) => { if (e.target.dataset && e.target.dataset.d) G.open[e.target.dataset.d] = e.target.open; }, true);
  }

  // The New job page.
  function render(v) {
    v.innerHTML = `<div id="guide-root" class="g-root"><div class="page-head"><div><h1>New job</h1><p class="lead">Answer a few questions; the job is built as you go. Local jobs that use the GPU wait in a queue.</p></div></div>
      <div data-region="offer" class="g-offer"></div><nav class="rz-path g-path" data-region="path" aria-label="Steps"></nav>
      <div class="g-layout"><div class="g-cards" data-region="cards"></div><aside class="rz-ticket g-ticket" data-region="ticket" aria-label="Your job"></aside></div></div>`;
    rootEl = v.querySelector('#guide-root');
    attach(rootEl);
    G.account = null;  // the account is looked at again on each visit
    lookForOffer();
    draw();
    loadInfo();
  }
  // A new answer from the app (the list of job files).
  function poll() {
    const key = JSON.stringify((S.state && S.state.job_files) || []);
    if (key !== G.files) { G.files = key; draw(); }
  }

  window.Guide = {
    render, poll, begin, morph,
    open: (path) => unlessEdited(async () => { if (await openFile(path)) setPage('new'); }),
    // for the tests
    pure: { equal, get, applyChanges, fromServer, setValue, addItem, removeItem, setList, intValue, levelName, applyLevel, levelText,
      modelName, suggestOut, countBlocks, parseProtect, protectText, stepsFor, hiddenSettings, draftChanges, autoChanges },
    test: {
      get state() { return G; }, fresh: () => { G = fresh(); looked = false; return G; }, sync, view, ready, problems, run, runCommand, save,
      openFile, loadInfo, ACTS, onField, plainField, findOffer, resume, edit, unlessEdited,
    },
  };
})();
