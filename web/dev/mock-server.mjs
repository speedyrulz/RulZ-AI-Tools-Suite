// A stand-in for the Trainer's /app and /api/v1 for looking at web/dist (not part of the build or the stamp).
//   node dev/mock-server.mjs [live-run] [port]
//   live-run: normal (default) | race | worst | idle: which fixture run is the live job (the others are finished records).
//   GET /mock/live?id=normal|race|worst|idle switches it while the server runs (the page reloads to see it).
//   GET /mock/phase?p=train|setup|setup0|count sets what the live job is doing: training (default), setting up with a
//   share, setting up with none, or counting its own work (caching pictures). The run page's band shows each differently.
// Speaks just enough WebSocket (hello, subscribe with a run id, event, ping) to drive the pill, the list and the run
// page: run.status as a full answer then diffs, runs, queue, run.images, gpus. Pictures are served from the phase 0
// mocks' img/ folder when it is there (set MOCK_IMG), else as plain tinted squares.
import { createServer } from 'node:http'
import { createHash } from 'node:crypto'
import { readFileSync, existsSync, statSync } from 'node:fs'
import { join, dirname, extname } from 'node:path'
import { fileURLToPath } from 'node:url'

const DIST = join(dirname(fileURLToPath(import.meta.url)), '..', 'dist')
const IMG = process.env.MOCK_IMG || ''
const scenario = process.argv[2] || 'normal'
const port = Number(process.argv[3] || 8791)
const TOKEN = 'mock-token-1'
const NOW = Math.floor(Date.now() / 1000)

// ---------- deterministic noise ----------
function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296 } }
const hash = (s) => { let h = 2166136261; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619) } return h >>> 0 }

// ---------- fixture runs ----------
const LONG = 'elena_flux2_klein_lora_v12_final_with_a_really_long_experiment_name_attempt_17'
const ERR = 'RuntimeError: CUDA out of memory. Tried to allocate 2.50 GiB (GPU 0; 31.37 GiB total capacity; 28.91 GiB already allocated; 1.21 GiB free; 29.5 GiB reserved in total by PyTorch). If reserved memory is >> allocated memory try setting max_split_size_mb to avoid fragmentation.'
const RACERS = ['rank16_lr1e-4', 'rank32_lr5e-5', 'oft_r8_lr1e-4', 'keel_r32_lr2e-4']

// kind: live-capable runs carry a status; record-only runs (files false) have none
const DEFS = [
  { key: 'normal', id: 'history:elena_keel_r32-20261208-091200', job: 'elena_keel_r32', name: 'elena_keel_r32', total: 3000, step: 1200, model: 'Krea 2 Raw', adapter: 'Keel r32', best: [51.2, 1000], live: true },
  { key: 'race', id: 'history:elena_race_v4-20261208-080000', job: 'elena_race_v4', name: 'elena_race_v4', total: 4000, step: 1600, model: 'Krea 2 Raw', adapter: 'LoRA r16 (race of 4)', best: [48.7, 1400], live: true, race: true },
  { key: 'worst', id: 'history:' + LONG + '-20261208-070000', job: LONG, name: LONG, total: 30000, step: 12400, model: 'FLUX.2 Klein 9B', adapter: 'LoKr r16', best: [57.9, 11800], live: true, worst: true },
  { key: 'done', id: 'history:character_keel_r32-20261207-120000', job: 'character_keel_r32', name: 'character_keel_r32', total: 3000, step: 3000, model: 'Krea 2 Raw', adapter: 'Keel r32', best: [53.4, 2600], state: 'finished', experiment: { name: 'seeds', arm: 'seed 1' } },
  { key: 'seed2', id: 'history:character_keel_seed2-20261207-130000', job: 'character_keel_seed2', name: 'character_keel_seed2', total: 3000, step: 3000, model: 'Krea 2 Raw', adapter: 'Keel r32', best: [52.1, 2800], state: 'finished', experiment: { name: 'seeds', arm: 'seed 2' } },
  { key: 'stopped', id: 'history:character_oft_r8-20261207-090000', job: 'character_oft_r8', name: 'character_oft_r8', total: 3000, step: 1400, model: 'Krea 2 Raw', adapter: 'OFT r8', best: [44.0, 1200], state: 'stopped' },
  { key: 'failed', id: 'history:character_lokr-20261206-200000', job: 'character_lokr', name: 'character_lokr', total: 3000, step: 640, model: 'FLUX.2 Klein 9B', adapter: 'LoKr r16', best: null, state: 'failed', error: ERR },
  { key: 'interrupted', id: 'history:night_run-20261205-230000', job: 'night_run', name: 'night_run', total: 6000, step: 2210, model: 'Z-Image Base', adapter: 'LoRA r32', best: [39.5, 2000], state: 'stopped', interrupted: true },
  { key: 'record', id: 'history:old_study-20261101-100000', job: 'old_study', name: 'old_study (kept record)', total: 2000, step: 2000, model: 'SDXL', adapter: 'LoRA r16', best: [41.3, 1800], state: 'finished', files: false },
  { key: 'vast', id: 'history:vast-61204417-8f3a', job: 'elena_vast', name: 'elena_vast', total: 3000, step: 3000, model: 'Krea 2 Raw', adapter: 'Keel r32', best: [50.8, 2400], state: 'finished', files: false, vast: true },
  { key: 'nodata', id: 'local:3f9a0b7c11d24e5a8b6c0d1e', job: 'first_try', name: 'first_try', total: 3000, step: 0, model: 'Krea 2 Raw', adapter: 'LoRA r16', best: null, state: 'stopped', files: true, nodata: true }
]
const byKey = Object.fromEntries(DEFS.map((d) => [d.key, d]))
let liveKey = byKey[scenario] && byKey[scenario].live ? scenario : scenario === 'idle' ? 'idle' : 'normal'
const isLive = (d) => d.key === liveKey
const stateOf = (d) => (isLive(d) ? 'running' : d.state || 'finished')
const startedOf = (d, i) => NOW - 3600 * (i + 1) * 3
const imgNames = () => ['IMG_4013', 'IMG_4022', 'IMG_4028', 'IMG_4037', 'IMG_4040', 'IMG_4052', 'IMG_4056', 'IMG_4062', 'IMG_4070', 'IMG_4077', 'IMG_4083', 'IMG_4090']
const imgUrl = (n) => `/mockimg/${imgNames()[((n % 12) + 12) % 12]}.jpg`

function probeRows(d) {
  const R = rng(hash(d.job))
  const out = []
  const names = d.race ? RACERS : null
  for (let s = 200; s <= d.step; s += 200) {
    const bestStep = d.best ? d.best[1] : 800
    const bestV = d.best ? d.best[0] : 40
    const k = Math.max(120, bestStep * 0.4)
    const g = (x) => 1 - Math.exp(-x / k)
    const mk = (name, bonus) => {
      let v = s <= bestStep ? 10 + (bestV - 10) * g(s) / g(bestStep) : bestV - (0.6 + (s - bestStep) / 500)
      v = Math.round((v + bonus + (R() - 0.5) * 1.2) * 10) / 10
      const pre = name ? name + '_' : ''
      return {
        step: s, combined_ema: v, face_ema: Math.min(99, Math.round(v * 1.5 * 10) / 10), body_ema: Math.round((v + 1) * 10) / 10,
        face_norm_ema: Math.min(99, Math.round(v * 1.55 * 10) / 10), body_norm_ema: Math.round((v + 1.2) * 10) / 10,
        face_norm: Math.min(99, Math.round((v * 1.55 + (R() - 0.5) * 6) * 10) / 10), body_norm: Math.round((v + (R() - 0.5) * 5) * 10) / 10,
        lr_factor: 1, face_bias: 0, best: bestV, best_step: bestStep, since_improve: 0,
        images: [1, 2, 3].flatMap((n) => ['face', 'body'].map((kind) => `probes/${pre}step${String(s).padStart(6, '0')}_${kind}_${n}.png`))
      }
    }
    if (names) names.forEach((n, i) => out.push(mk(n, -i * 2.5)))
    else out.push(mk('', 0))
  }
  return out
}

function lossList(d, n) {
  const R = rng(hash(d.job) + 1)
  const out = []
  const from = Math.max(0, d.step - n)
  for (let s = from + 1; s <= d.step; s++) out.push(Math.round(Math.max(0.17, 0.205 + 0.345 * Math.exp(-s / 230) + (R() - 0.5) * (0.07 * Math.exp(-s / 700) + 0.03)) * 10000) / 10000)
  return out
}

const sim = {} // live run key -> mutable step state
function statusOf(d) {
  if (d.nodata || d.files === false) return null
  const probes = probeRows(d)
  const last = probes[probes.length - 1]
  const live = isLive(d)
  const st = {
    stage: live ? (d.worst ? 'training' : 'training') : d.state === 'failed' ? 'error' : d.state === 'finished' ? 'finished' : 'stopped',
    stage_since: NOW - 1260, stage_frac: null, resolution: '1024', step: d.step, total: d.total,
    loss: 0.0812, avg_loss: 0.0903, lr: 9.1e-5, eta: live ? 11100 : null, elapsed: 5200, done: !live && d.state === 'finished',
    error: d.state === 'failed' ? d.error : null,
    losses: lossList(d, 2000), id_losses: d.step > 100 ? lossList(d, 60).map((v, i) => [d.step - 60 + i + 1, v * 0.5 + 0.1]).filter((_, i) => i % 4 === 0) : [],
    probes, likeness: last ? { best: d.best ? d.best[0] : last.combined_ema, best_step: d.best ? d.best[1] : last.step, since_improve: 1, lr_factor: 1, normalize: true, combined_ema: last.combined_ema } : null,
    lr_working: 8.6e-5, braked_share: 0.18, samples: [], saved: []
  }
  if (live && d.worst) {
    st.resume_notice = 'Resumed from step 12,000 of an earlier run: the optimizer state was not kept, so the first steps use a fresh Adam estimate and the loss may jump for a few hundred steps.'
    st.likeness_notice = 'No face scores in this run: the face model could not be loaded (the download failed). Training goes on. To get likeness scores, stop the run and start it again: the download is tried again at the start.'
    st.merge_notice = 'Merge LoRA 1 (film-look.safetensors): 12 of its 240 entries match no layer of Krea 2 (diffusion model) and are not merged (e.g. img_in, txt_in, final_layer). Merge LoRA 2 (soft-light.safetensors): strength 0 merges nothing.'
    st.slowdown = { level: 'warn', message: 'Steps are 2.4 times slower than at the start: another program may be using the GPU, or the card is throttling (temperature 87 C).' }
    st.error = null
  }
  if (live && d.race) {
    const names = RACERS
    st.race = {
      names, round: 2, alive: names.slice(0, 3), dropped: { [names[3]]: 1 }, manual: [], finished: [], drifted: [names[3]], follow: false, leader: names[0], winner: null,
      awaiting: null, active: names[1], lanes: [], parallel: false, scores: Object.fromEntries(names.map((n, i) => [n, 46 - i * 2.1])),
      score_steps: Object.fromEntries(names.map((n) => [n, 1600])), estimate: { total: 9600 }, history: [{ round: 1, scores: {} }],
      settings: { [names[0]]: 'rank 16, lr 1e-4', [names[1]]: 'rank 32, lr 5e-5', [names[2]]: 'OFT r8', [names[3]]: 'Keel r32' }
    }
    st.race_step = 400
  }
  addDetails(d, st)
  return st
}

// everything the Charts view draws: a clock (not for the stopped run: it shows the no-clock note), gradient norms,
// identity scores, the loss and region watches, region sweeps
function addDetails(d, st) {
  const R = rng(hash(d.job) + 7)
  if (d.key !== 'stopped') {
    const rows = []
    const every = Math.max(1, Math.round(d.step / 200))
    for (let s = 0; s <= d.step; s += every) rows.push([s, Math.round(s * 41) / 10, Math.round(s * 46) / 10])
    if (rows[rows.length - 1][0] !== d.step) rows.push([d.step, d.step * 4.1, d.step * 4.6])
    st.clock = { v: 1, rows, every: 1, partial: false, shared: false }
    if (d.race) { st.clock_racers = Object.fromEntries(RACERS.map((n) => [n, st.clock])); st.clock_of = RACERS[1] }
  }
  const n = Math.min(d.step, 2000)
  st.grad_norms = Array.from({ length: n }, (_, i) => Math.round((0.35 + 0.5 * Math.exp(-i / 500) + R() * 0.25 + (R() > 0.985 ? 0.9 : 0)) * 1000) / 1000)
  st.grad_clip = 1
  st.grad_norm = st.grad_norms[st.grad_norms.length - 1]
  if (d.step < 200) return
  st.face_ref_similarity = 0.78
  st.body_refs = true
  st.face_scores = []
  for (let s = 200; s <= d.step; s += 200) for (let k = 0; k < 4; k++) {
    const base = 18 + 34 * (1 - Math.exp(-s / 700)) + (R() - 0.5) * 8
    st.face_scores.push({ step: s, prompt_index: k, combined_norm: Math.round(base * 10) / 10, face_norm: Math.round((base * 1.4) * 10) / 10, body_norm: Math.round((base * 0.8) * 10) / 10, skipped: k === 3 && s % 400 === 0 })
  }
  st.loss_watch = {
    epoch: 7, step: d.step, counts: { fitting: 41, slow: 4, 'too hard': 1 }, median: 0.123, active: 46, total: 46,
    rows: Array.from({ length: 31 }, (_, i) => ({ path: `img${i}`, image: `IMG_${4000 + i * 7}.jpg`, verdict: i % 11 === 0 ? 'slow' : 'fitting', residual: Math.round((0.1 + R() * 0.1) * 1000) / 1000, ema: Math.round((0.1 + R() * 0.1) * 1000) / 1000, trend: Math.round((R() - 0.6) * 200) / 10, multiplier: Math.round((0.8 + R() * 0.4) * 100) / 100, seen: 7 }))
  }
  st.region_watch = {
    epoch: 7, step: d.step,
    rows: Array.from({ length: 12 }, (_, i) => ({ path: `rw${i}`, image: `IMG_${4000 + i * 11}.jpg`, background: Math.round((R() - 0.5) * 100) / 100, clothes: Math.round((R() - 0.5) * 100) / 100, sweep_background: Math.round(R() * 100) / 100, sweep_clothes: Math.round(R() * 100) / 100, weights: 'face 1.0 / bg 0.6', cells: '12 / 8 / 20 / 30 / 30', seen: 7 }))
  }
  st.block_audit = { step: d.step, line: 'blocks 3 to 9 carry most of the face change; blocks 20 to 24 barely move' }
  const sweepRows = (scale) => { const out = []; for (let s = 250; s <= d.step; s += 250) { const g = 1 - Math.exp(-s / 800); const row = { step: s, train: {}, held: {} }; for (const r of ['face', 'hair', 'skin', 'clothes', 'background', 'subject']) { row.train[r] = Math.round(Math.min(0.97, g * scale * (0.9 + R() * 0.1)) * 1000) / 1000; row.held[r] = Math.round(Math.min(0.97, g * scale * 0.75 * (0.9 + R() * 0.1)) * 1000) / 1000 } out.push(row) } return out }
  if (d.race) {
    st.region_sweep_race = { configs: RACERS.map((c, i) => ({ index: i, config: c, step: d.step, line: `subject ${40 + i * 5}% gone`, history: sweepRows(0.9 - i * 0.1), dropped: i === 3 })) }
  } else {
    st.region_sweep = { step: d.step, line: 'face 61% hair 48% skin 70% clothes 22% background 12%', history: sweepRows(0.85), best: [0.58, Math.max(250, d.step - 500)] }
  }
}

function answerOf(d) {
  const state = stateOf(d)
  const live = isLive(d)
  return {
    id: d.id, canonical: d.id, kind: d.id.split(':')[0], state, interrupted: !!d.interrupted,
    where: d.vast ? { place: 'vast.ai', detail: 'RTX 5090 · $1.23' } : { place: 'this PC', detail: '' }, files: d.files !== false,
    status: statusOf(d),
    record: d.files === false || d.nodata ? { probes: { combined: probeRows({ ...d, race: false }).map((p) => [p.step, p.combined_ema]), face: probeRows({ ...d, race: false }).map((p) => [p.step, p.face_norm_ema]), body: probeRows({ ...d, race: false }).map((p) => [p.step, p.body_norm_ema]) }, identity: { normalized: true }, step: d.step, total: d.total, state } : null,
    activity: live ? { text: 'training 21 min · 41% CPU · status 2 s ago', line: `step ${d.step} loss 0.081`, stale: false, since: 1260, frac: null } : null,
    notes: {
      near_duplicates: live && d.worst ? 'Near duplicates: 3 photo pairs look the same (0.97, 0.96, 0.95). Only 2 copies of each photo are used per epoch (copy limit 2); remove one of each pair.' : '',
      working_rate: '', region_watch: '',
      second_gpu: live && d.worst ? { title: 'GPU 1 job', value: 'Loading models', detail: 'for 3 min', sub: 'next: sweep_b (2 queued)', dot: 'rz-dot--ok' } : null
    }
  }
}

function rowOf(d, i) {
  const state = stateOf(d)
  return {
    id: d.id, kind: d.id.split(':')[0], job: d.job, label: '', name: d.name, state, interrupted: !!d.interrupted, step: d.step, total: d.total,
    where: d.vast ? { place: 'vast.ai', detail: 'RTX 5090 · $1.23' } : { place: 'this PC', detail: '' }, adapter: d.adapter, lr: 1e-4, model: d.model,
    best: d.best ? { score: d.best[0], step: d.best[1] } : null, last: null, started: startedOf(d, i), updated: startedOf(d, i) + 3000,
    error: d.state === 'failed' ? d.error : null, experiment: d.experiment || null, files: d.files !== false
  }
}

const QUEUE_ROWS = [
  { id: 'queue:q1', entry: 'q1', job: 'elena_keel_r32_seed4', label: 'elena_keel_r32 seed 4', added: NOW - 600, position: 0, steps: 3000, model: 'Krea 2 Raw', adapter: 'Keel r32' },
  { id: 'queue:q2', entry: 'q2', job: 'elena_oft_r8_b', label: '', added: NOW - 500, position: 1, steps: 2500, model: 'Krea 2 Raw', adapter: 'OFT r8' },
  { id: 'queue:q3', entry: 'q3', job: 'anime_style_v2', label: '', added: NOW - 400, position: 2, steps: 4000, model: 'Z-Image Base', adapter: 'LoRA r32' }
]
const queueInfo = () => ({ paused: queuePaused, waiting: scenario === 'idle' ? [] : QUEUE_ROWS, recent: [], after: null, autostop: null })
let listRev = 1
const listBody = () => ({ rev: String(listRev), runs: DEFS.map(rowOf), queue: queueInfo(), history: { folder: 'E:/runs/_history', missing: false, moving: false } })

let phase = 'train'
function currentRun() {
  if (liveKey === 'idle') return { id: null, job: '', state: 'idle', stage: null, step: null, total: null, frac: null, eta_seconds: null, setup: false, setup_frac: null, activity: null }
  const d = byKey[liveKey]
  const st = sim[liveKey] ?? (sim[liveKey] = { step: d.step })
  const act = (text, line) => ({ text, line, stale: false })
  if (phase === 'setup' || phase === 'setup0') return { id: d.id, job: d.job, state: 'running', stage: 'Loading the model', step: 0, total: d.total, frac: 0, eta_seconds: null, setup: true, setup_frac: phase === 'setup' ? 0.35 : null, activity: act('setting up 2 min · status 1 s ago', 'loading transformer') }
  if (phase === 'count') return { id: d.id, job: d.job, state: 'running', stage: 'caching latents', step: 3, total: 62, frac: 3 / 62, eta_seconds: null, setup: false, setup_frac: null, activity: act('caching 1 min · status 1 s ago', 'cached 3 of 62 pictures') }
  return { id: d.id, job: d.job, state: 'running', stage: 'training', step: st.step, total: d.total, frac: st.step / d.total, eta_seconds: Math.round((d.total - st.step) * 4.1), setup: false, setup_frac: null, activity: { text: 'training 21 min · 41% CPU · status 2 s ago', line: `step ${st.step} loss 0.081`, stale: false } }
}
const appState = () => ({
  version: '4.75.0', local: true, instance: null, run: currentRun(), queue: { waiting: scenario === 'idle' ? 0 : 3, paused: false }, autostop: { armed: false, seconds_left: null },
  machine: { free_gb: liveKey === 'worst' ? 38 : 412.3, level: liveKey === 'worst' ? 'warning' : 'ok', rows: [{ label: 'runs', free: liveKey === 'worst' ? 38 : 412.3, total: 1863, path: 'C:/runs' }, { label: 'models', free: 900, total: 1863, path: 'D:/models' }] },
  credit: null
})
const gpusBody = () => ({
  gpus: [{ index: 0, name: 'RTX 5090', vram_used: 21914, vram_total: 32768, load: 97 }, { index: 1, name: 'RTX 3090', vram_used: 3174, vram_total: 24576, load: 12 }],
  ram: { used: 41.2, total: 128 }, bucket_download: liveKey === 'worst' ? { state: 'running', gb: 6.4 } : null
})
const picturesOf = (d) => {
  if (d.nodata) return { rev: '1', source: 'none', probes: [], samples: [], newest: [] }
  const probes = probeRows(d.race ? { ...d, race: false } : d)
  const steps = [...new Set(probes.map((p) => p.step))]
  const prompts = ['portrait, soft window light', 'full body on a beach', 'sitting at a cafe table', 'in a snowy forest']
  return {
    rev: String(sim[d.key]?.step ?? d.step), source: d.files === false ? 'kept' : 'folder',
    probes: steps.map((s, si) => ({ step: s, summary: `step ${s}`, images: [1, 2, 3].flatMap((n) => ['face', 'body'].map((kind, ki) => ({ url: imgUrl(si * 3 + n * 2 + ki), kind, seed: n, combined: 40 + si * 0.6 + n * 1.3 + ki }))) })),
    samples: steps.map((s, si) => ({ step: s, summary: `step ${s}`, images: prompts.map((p, pi) => ({ url: imgUrl(si + pi * 3), media: 'image', prompt_index: pi, prompt: p })) })),
    newest: []
  }
}

const runUrl = (d, rest) => `/api/v1/runs/${encodeURIComponent(d.id)}${rest}`
function mapsOf(d) {
  if (d.nodata || d.files === false || d.queued) return { steps: [], probes: [], sigmas: [], words: [], captures: [], source: 'none' }
  const R = rng(hash(d.job) + 3)
  const grid = (f) => ({ h: 8, w: 8, v: Array.from({ length: 64 }, (_, i) => Math.max(0, f(i % 8, Math.floor(i / 8)) + (R() - 0.5) * 0.04)) })
  const steps = [0, 300, 600, 900, 1200].filter((s) => s <= Math.max(300, d.step))
  const sig = ['0.25', '0.5', '0.75']
  return {
    steps, sigmas: [0.25, 0.5, 0.75], words: ['elena'], source: d.files === false ? 'kept' : 'folder',
    probes: [0, 1].map((i) => ({ id: String(i), image: `probe_${i}.jpg`, source: `IMG_${4013 + i * 9}.jpg`, pair: false, url: imgUrl(i * 3 + 1) })),
    captures: steps.map((s, ci) => ({
      step: s, epoch: s / 150, bleed: s === 0 ? null : 0.2 + ci * 0.02,
      maps: Object.fromEntries([0, 1].map((p) => [String(p), Object.fromEntries(sig.map((lv) => [lv, {
        loss: grid((x, y) => (0.5 - ci * 0.08) * (1 - Math.hypot(x - 3.5, y - 3.5) / 8) + 0.2),
        effect: ci === 0 ? undefined : grid((x, y) => Math.max(0, 0.6 - Math.hypot(x - 3.5, y - 3) / 6) * ci / 4),
        effect_off: ci === 0 ? undefined : grid((x, y) => Math.max(0, 0.3 - Math.hypot(x - 3.5, y - 3) / 10) * ci / 4),
        attn: grid((x, y) => Math.max(0, 0.5 - Math.hypot(x - 4, y - 2.5) / 7))
      }]))]))
    }))
  }
}
function savedOf(d) {
  if (d.files === false || d.queued || d.nodata) return { groups: [], states: [], zips: { loras: null, logs: null, probes: null, samples: null }, comfyui: false }
  const f = (step, best) => ({ name: `${d.job}_step${String(step).padStart(6, '0')}.safetensors`, url: runUrl(d, `/files/${d.job}_step${step}.safetensors`), size: 187_000_000 + step * 1000, modified: NOW - 3600 + step, step, kind: 'lora', likeness: 30 + step / 60, best: !!best })
  const steps = [d.step, Math.max(250, d.step - 250), Math.max(250, d.step - 500)].filter((s, i, a) => a.indexOf(s) === i)
  return {
    groups: [{ title: 'Final and best', files: [{ ...f(d.step, false), name: `${d.job}.safetensors`, step: d.step }, { ...f(d.best ? d.best[1] : d.step, true), name: `${d.job}_best.safetensors` }] }, { title: 'Checkpoints', files: steps.map((s) => f(s, false)) }],
    states: [{ name: 'state_step001000', size: 1_200_000_000 }], zips: { loras: runUrl(d, '/zip/loras'), logs: runUrl(d, '/zip/logs'), probes: runUrl(d, '/zip/probes'), samples: d.step > 500 ? runUrl(d, '/zip/samples') : null }, comfyui: !d.vast
  }
}
function configOf(d) {
  const config = { job_name: d.job, arch: d.model, steps: d.total, learning_rate: 1e-4, rank: 32, alpha: 32, batch_size: 1, optimizer: 'adamw', sample_every: 250, probe_every: 200, lora_targets: ['attn', 'mlp'], seed: 42, resolution: 1024, trigger_word: 'elena', dropout: 0, face_gain: 1.5 }
  return { config, missing: ['mixed_precision_note'], changed: ['steps', 'learning_rate', 'rank', 'alpha', 'sample_every', 'face_gain', 'trigger_word'] }
}
const SCHEMA = { version: 1, sections: [], families: [], levels: [], settings: [
  { key: 'job_name', label: 'Job name', section: 'Goal and model', section_order: 1, order: 1, default: 'my_lora' }, { key: 'arch', label: 'Model', section: 'Goal and model', section_order: 1, order: 2, default: 'Krea 2 Raw' },
  { key: 'trigger_word', label: 'Trigger word', section: 'Dataset', section_order: 2, order: 3, default: '' }, { key: 'steps', label: 'Steps', section: 'Training', section_order: 3, order: 1, default: 2000 },
  { key: 'learning_rate', label: 'Learning rate', section: 'Training', section_order: 3, order: 2, default: 0.0002 }, { key: 'batch_size', label: 'Batch size', section: 'Training', section_order: 3, order: 3, default: 1 },
  { key: 'optimizer', label: 'Optimizer', section: 'Training', section_order: 3, order: 4, default: 'adamw' }, { key: 'rank', label: 'Rank', section: 'Adapter', section_order: 4, order: 1, default: 16 },
  { key: 'alpha', label: 'Alpha', section: 'Adapter', section_order: 4, order: 2, default: 16 }, { key: 'face_gain', label: 'Face gain', section: 'Likeness', section_order: 5, order: 1, default: 1 },
  { key: 'sample_every', label: 'Sample every', section: 'Previews and saving', section_order: 6, order: 1, default: 500 }
] }
let notifyChannels = [{ id: 'c1', kind: 'ntfy', url_masked: 'https://ntfy.sh/****', has_url: true, enabled: true, events: ['run_finished', 'run_failed'], pictures: false }]
const notifyBody = () => ({ channels: notifyChannels, kinds: { ntfy: 'ntfy', discord: 'Discord webhook', webhook: 'Generic JSON webhook' }, events: { local: { run_finished: 'A run on this PC finished', run_failed: 'A run on this PC failed', queue_empty: 'The queue is empty' }, fleet: { fleet_run_done: 'A vast.ai run finished' }, spend: { budget: 'vast.ai spend passed your daily budget' } }, defaults: ['run_finished', 'run_failed'], errors: {} })
let afterAction = 'nothing'
let historyFolder = 'E:/runs/_history'
let queuePaused = false
let comfyFolder = ''
let comfySubs = false
const isVastMock = false
const settingsBody = () => ({ local: true, history: { folder: historyFolder, missing: false, moving: false }, notify: { configured: notifyChannels.length > 0, channels: notifyChannels.length }, after: { action: afterAction, counting: false, seconds_left: null, notice: '' }, autostop: null, native_dialog: false })
function mutate(req, res, p) {
  if (req.headers['x-rulz-token'] !== TOKEN) return json(res, { error: 'token', message: 'Missing token.' }, 401)
  let raw = ''
  req.on('data', (c) => { raw += c })
  req.on('end', () => {
    let body = {}
    try { body = raw ? JSON.parse(raw) : {} } catch { /* none */ }
    let m
    if (p === '/api/v1/queue/pause') { queuePaused = !!body.paused; listRev += 1; return json(res, { paused: queuePaused }) }
    if (p === '/api/v1/queue/clear') { QUEUE_ROWS.length = 0; listRev += 1; return json(res, { ok: true }) }
    if ((m = /^\/api\/v1\/queue\/([^/]+)\/move$/.exec(p))) {
      const i = QUEUE_ROWS.findIndex((r) => r.entry === decodeURIComponent(m[1]))
      if (i < 0) return json(res, { error: 'run', message: 'No such waiting run.' }, 404)
      const [row] = QUEUE_ROWS.splice(i, 1)
      QUEUE_ROWS.splice(Math.max(0, Math.min(QUEUE_ROWS.length, Number(body.to) || 0)), 0, row)
      QUEUE_ROWS.forEach((r, k) => { r.position = k })
      listRev += 1
      return json(res, { ok: true })
    }
    if ((m = /^\/api\/v1\/queue\/([^/]+)$/.exec(p)) && req.method === 'DELETE') {
      const i = QUEUE_ROWS.findIndex((r) => r.entry === decodeURIComponent(m[1]))
      if (i >= 0) QUEUE_ROWS.splice(i, 1)
      QUEUE_ROWS.forEach((r, k) => { r.position = k })
      listRev += 1
      return json(res, { ok: true })
    }
    if (p === '/api/v1/runs/remove') { for (const id of body.ids || []) { const i = DEFS.findIndex((d) => d.id === id); if (i >= 0 && !isLive(DEFS[i])) DEFS.splice(i, 1) } listRev += 1; return json(res, { ok: true }) }
    if ((m = /^\/api\/v1\/runs\/([^/]+)$/.exec(p)) && req.method === 'PATCH') { const d = findRun(m[1]); if (!d) return json(res, { error: 'run', message: 'No such run.' }, 404); d.name = body.label || d.job; listRev += 1; return json(res, { ok: true }) }
    if ((m = /^\/api\/v1\/runs\/([^/]+)\/trim$/.exec(p))) return json(res, { refused: null, keep: body.keep, count: 4, bytes: 748_000_000, gb: 0.7, target: '_trimmed_20261208', files: ['a_step000250.safetensors', 'a_step000500.safetensors', 'a_step000750.safetensors', 'a_step001000.safetensors'], kept_steps: [1250, 1500], moved: !!body.apply, summary: `${body.apply ? 'Moved' : 'Would move'} 4 files (0.7 GB) into _trimmed_20261208; keeps the newest ${body.keep}.` })
    if ((m = /^\/api\/v1\/runs\/([^/]+)\/comfyui$/.exec(p))) { if (!comfyFolder) return json(res, { error: 'comfyui_folder', message: 'Set the ComfyUI LoRA folder first.' }, 409); if (!body.how && !globalThis.__copied) { globalThis.__copied = true; return json(res, { error: 'exists', message: `${body.name} is already in E:/ComfyUI/loras with other contents.` }, 409) } return json(res, { message: `${body.name} is copied to ComfyUI.` }) }
    if ((m = /^\/api\/v1\/runs\/([^/]+)\/report$/.exec(p))) return json(res, { ok: true, files: [] })
    if (p === '/api/v1/settings/notify') { notifyChannels = (body.channels || []).map((c, i) => ({ id: c.id || `n${i}`, kind: c.kind, url_masked: c.url ? 'https://****' : (notifyChannels.find((x) => x.id === c.id)?.url_masked || ''), has_url: true, enabled: c.enabled, events: c.events, pictures: c.pictures })); return json(res, notifyBody()) }
    if (p === '/api/v1/settings/comfyui' && req.method === 'PUT') {
      const f = String(body.folder || '').trim()
      if (f.includes('bad')) return json(res, { error: 'bad', message: `Not a folder: ${f}. Nothing was saved.` }, 400)
      comfyFolder = f; comfySubs = !!body.subfolders
      return json(res, { ok: true, message: 'ComfyUI LoRA folder saved' })
    }
    if (p === '/api/v1/settings/comfyui/detect') return json(res, { found: ['\\wsl.localhost\Ubuntu-24.04\home\jeff\ComfyUI\models\loras'] })
    if (p === '/api/v1/settings/notify/test') return json(res, { ok: true, error: '' })
    if (p === '/api/v1/settings/after') { afterAction = body.action || 'nothing'; return json(res, { ok: true, action: afterAction, command: body.command || '' }) }
    if (p === '/api/v1/settings/after/cancel') return json(res, { ok: true, cancelled: true })
    if (p === '/api/v1/settings/history') {
      if (!body.mode) return json(res, { plan: { path: String(body.folder).replace(/\\/g, '/'), old: historyFolder, files: 42, bytes: 318_000_000, has_old: true, warnings: [] } })
      historyFolder = String(body.folder).replace(/\\/g, '/'); return json(res, { ok: true, result: { path: historyFolder, method: body.mode, files: 42, bytes: 318_000_000, leftovers: [] } })
    }
    if (/^\/api\/v1\/runs\/[^/]+\/(stop|kill|race\/drop|race\/pick)$/.test(p)) return json(res, { message: p.endsWith('stop') ? 'Stop requested; the trainer will save the LoRA after the current step.' : 'Done.' })
    return json(res, { ok: true })
  })
}

// ---------- http ----------
const TYPES = { '.js': 'text/javascript', '.css': 'text/css', '.png': 'image/png', '.html': 'text/html', '.jpg': 'image/jpeg' }
const json = (res, body, status = 200) => { res.writeHead(status, { 'content-type': 'application/json', 'cache-control': 'no-store' }); res.end(JSON.stringify(body)) }
const queuedAnswer = (d) => ({ id: d.id, canonical: d.id, kind: 'queue', state: 'queued', interrupted: false, where: { place: 'this PC', detail: '' }, files: false, status: null, record: null, activity: null, notes: { near_duplicates: '', working_rate: '', region_watch: '', second_gpu: null } })
const findRun = (raw) => {
  const id = decodeURIComponent(raw)
  const q = QUEUE_ROWS.find((r) => r.id === id)
  if (q) return { id: q.id, job: q.job, name: q.label || q.job, state: 'queued', queued: true, step: 0, total: q.steps }
  return DEFS.find((d) => d.id === id)
}

const server = createServer((req, res) => {
  const url = new URL(req.url, 'http://x')
  const p = url.pathname
  if (p === '/api/v1/state') return json(res, appState())
  if (p === '/mock/phase') { phase = url.searchParams.get('p') || 'train'; listRev += 1; broadcastAll(); return json(res, { phase }) }
  if (p === '/mock/live') { liveKey = url.searchParams.get('id') || 'normal'; listRev += 1; broadcastAll(); return json(res, { live: liveKey }) }
  if (p === '/api/v1/runs') return json(res, listBody())
  let m = /^\/api\/v1\/runs\/([^/]+)\/(status|pictures|log|config|saved|maps)$/.exec(p)
  if (m) {
    const d = findRun(m[1])
    if (!d) return json(res, { error: 'run', message: 'No such run.' }, 404)
    if (m[2] === 'status') return json(res, d.queued ? queuedAnswer(d) : answerOf(d))
    if (m[2] === 'pictures') return json(res, picturesOf(d))
    if (m[2] === 'log') return json(res, { lines: Array.from({ length: 80 }, (_, i) => `[${new Date((NOW + i) * 1000).toISOString().slice(11, 19)}] step ${d.step - 80 + i} loss ${(0.2 + (i % 7) * 0.004).toFixed(4)} lr 9.10e-05`), size: 40000, url: d.files === false || d.queued ? null : runUrl(d, '/files/train.log'), console: d.state === 'failed' ? ['Traceback (most recent call last):', 'torch.OutOfMemoryError: CUDA out of memory.'] : [] })
    if (m[2] === 'maps') return json(res, mapsOf(d))
    if (m[2] === 'saved') return json(res, savedOf(d))
    if (m[2] === 'config') return json(res, configOf(d))
    return json(res, {})
  }
  m = /^\/api\/v1\/runs\/([^/]+)$/.exec(p)
  if (m) { const d = findRun(m[1]); return d ? json(res, { id: d.id, canonical: d.id, kind: 'history', job: d.job, state: stateOf(d), step: d.step, total: d.total, where: 'this PC' }) : json(res, { error: 'run', message: 'No such run.' }, 404) }
  if (p === '/api/v1/schema') return json(res, SCHEMA)
  if (p === '/api/v1/settings' && req.method === 'GET') return json(res, settingsBody())
  if (p === '/api/v1/settings/comfyui' && req.method === 'GET') return json(res, { folder: comfyFolder, subfolders: comfySubs, available: !isVastMock })
  if (p === '/api/v1/settings/notify' && req.method === 'GET') return json(res, notifyBody())
  if (/^\/api\/v1\/runs\/[^/]+\/(likeness\.xlsx|zip\/\w+|files\/.*)$/.test(p)) { res.writeHead(200, { 'content-type': 'application/octet-stream' }); return res.end('mock') }
  if (req.method !== 'GET' && req.method !== 'HEAD' && p.startsWith('/api/v1/')) return mutate(req, res, p)
  if (req.method === 'POST' && /^\/api\/v1\/runs\/[^/]+\/(stop|kill|report|race\/drop|race\/pick)$/.test(p)) {
    if (req.headers['x-rulz-token'] !== TOKEN) return json(res, { error: 'token', message: 'Missing token.' }, 401)
    return json(res, { message: p.endsWith('stop') ? 'Stop requested; the trainer will save the LoRA after the current step.' : 'Done.' })
  }
  if (p.startsWith('/mockimg/')) {
    const f = IMG ? join(IMG, p.slice(9)) : ''
    if (f && existsSync(f) && statSync(f).isFile()) { res.writeHead(200, { 'content-type': 'image/jpeg', 'cache-control': 'no-cache' }); return res.end(readFileSync(f)) }
    res.writeHead(200, { 'content-type': 'image/svg+xml' })
    const h = hash(p) % 360
    return res.end(`<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256"><rect width="256" height="256" fill="hsl(${h} 35% 40%)"/></svg>`)
  }
  if (p === '/') { res.writeHead(307, { location: '/app/' }); return res.end() }
  if (p === '/classic') { res.writeHead(200, { 'content-type': 'text/plain' }); return res.end('classic UI (mock)') }
  if (p === '/app') { res.writeHead(302, { location: '/app/' }); return res.end() }
  if (p.startsWith('/app/')) {
    const rel = p.slice(5)
    const file = join(DIST, rel)
    if (rel && file.startsWith(DIST) && existsSync(file) && statSync(file).isFile()) {
      res.writeHead(200, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream', 'cache-control': 'no-cache' })
      return res.end(readFileSync(file))
    }
    const html = readFileSync(join(DIST, 'index.html'), 'utf8').replace('__RULZ_TOKEN__', TOKEN)
    res.writeHead(200, { 'content-type': 'text/html; charset=utf-8', 'cache-control': 'no-store' })
    return res.end(html)
  }
  res.writeHead(404); res.end()
})

// ---------- websocket ----------
function frame(text) {
  const p = Buffer.from(text)
  let head
  if (p.length < 126) head = Buffer.from([0x81, p.length])
  else if (p.length < 65536) head = Buffer.from([0x81, 126, p.length >> 8, p.length & 255])
  else { head = Buffer.alloc(10); head[0] = 0x81; head[1] = 127; head.writeBigUInt64BE(BigInt(p.length), 2) }
  return Buffer.concat([head, p])
}
function decode(buf) {
  let len = buf[1] & 127
  let off = 2
  if (len === 126) { len = buf.readUInt16BE(2); off = 4 } else if (len === 127) { len = Number(buf.readBigUInt64BE(2)); off = 10 }
  const mask = buf.subarray(off, off + 4)
  const out = Buffer.alloc(len)
  for (let i = 0; i < len; i++) out[i] = buf[off + 4 + i] ^ mask[i % 4]
  return out.toString()
}

const clients = new Set()
const send = (c, topic, data) => { try { c.socket.write(frame(JSON.stringify({ type: 'event', topic, data }))) } catch { /* closed */ } }

function pushTopic(c, topic, first) {
  if (!c.topics.has(topic)) return
  if (topic === 'current') send(c, 'current', { run: appState().run, queue: appState().queue, autostop: appState().autostop })
  else if (topic === 'machine') send(c, 'machine', { machine: appState().machine, credit: null })
  else if (topic === 'runs') send(c, 'runs', { rev: String(listRev) })
  else if (topic === 'queue') send(c, 'queue', queueInfo())
  else if (topic === 'gpus') send(c, 'gpus', gpusBody())
  else if (topic === 'run.images' && c.run) { const d = findRun(c.run); if (d) send(c, 'run.images', { id: d.id, rev: String(sim[d.key]?.step ?? d.step) }) }
  else if (topic === 'run.log' && c.run && first) { const d = findRun(c.run); if (d) send(c, 'run.log', { id: d.id, reset: true, lines: Array.from({ length: 40 }, (_, i) => `step ${(sim[d.key]?.step ?? d.step) - 40 + i} loss 0.2${i % 10}`) }) }
  else if (topic === 'run.status' && c.run && first) { const d = findRun(c.run); if (d) send(c, 'run.status', { id: c.run, full: answerOf(d) }) }
}
function broadcastAll() { clients.forEach((c) => c.topics.forEach((t) => pushTopic(c, t, true))) }

// the live run moves on: current every second, a diff for run.status, run.images when a probe would land
setInterval(() => {
  if (liveKey === 'idle') return
  const d = byKey[liveKey]
  const st = sim[liveKey] ?? (sim[liveKey] = { step: d.step })
  st.step = Math.min(d.total, st.step + 3)
  const R = rng(st.step)
  const loss = Math.round((0.2 + R() * 0.1) * 10000) / 10000
  clients.forEach((c) => {
    pushTopic(c, 'current', false)
    pushTopic(c, 'gpus', false)
    if (c.topics.has('run.log') && c.run === d.id) send(c, 'run.log', { id: d.id, append: [`step ${st.step} loss ${loss} lr 9.10e-05`] })
    if (c.topics.has('run.status') && c.run === d.id) {
      send(c, 'run.status', { id: d.id, diff: { set: { step: st.step, loss, avg_loss: loss, eta: Math.round((d.total - st.step) * 4.1) }, slide: { losses: { drop: 3, append: [loss, loss, loss] } } }, rest: { activity: { text: 'training 21 min · 41% CPU · status 1 s ago', line: `step ${st.step} loss ${loss}`, stale: false, since: 1260, frac: null } } })
    }
  })
}, 1000)
setInterval(() => clients.forEach((c) => { pushTopic(c, 'runs', false); pushTopic(c, 'queue', false); pushTopic(c, 'machine', false); pushTopic(c, 'run.images', false) }), 3000)

server.on('upgrade', (req, socket) => {
  const key = req.headers['sec-websocket-key']
  const accept = createHash('sha1').update(key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64')
  socket.write(`HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`)
  const c = { socket, topics: new Set(), run: null }
  clients.add(c)
  socket.on('data', (buf) => {
    const op = buf[0] & 15
    if (op === 8) return socket.end()
    if (op !== 1) return
    let msg
    try { msg = JSON.parse(decode(buf)) } catch { return }
    if (msg.type === 'hello') socket.write(frame(JSON.stringify({ type: 'hello', version: '4.75.0' })))
    if (msg.type === 'subscribe') {
      c.topics = new Set(msg.topics || [])
      c.run = msg.run || null
      c.topics.forEach((t) => pushTopic(c, t, true))
    }
  })
  socket.on('close', () => clients.delete(c))
  socket.on('error', () => clients.delete(c))
})

server.listen(port, '127.0.0.1', () => console.log(`mock on http://127.0.0.1:${port}/app/ (live: ${liveKey})`))
