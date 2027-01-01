// An in-memory stand-in for main, for working on the window in a plain browser. ?scene= picks what it starts with, ?theme= the
// theme. Loaded only when there is no real `window.upscaler`.
import { H3_LICENCE, LICENCES, NO_SKIN, NO_TAOMATE, type Answer, type Api, type AppState, type Box, type Job, type Known, type OpenSource, type Project, type Result, type SourceInfo } from '@shared/types'
import { clockOf } from '@shared/geometry'
import { withoutPhoto } from '@shared/photos'
import type { Store } from '../store'
import type { Command } from '@shared/commands'
import { clip, DEMO, picture, portrait } from './demo'
import { HELPER_SCENES, helperAt, makeHelper, type HelperScene } from './helper'

export const SCENES = ['empty', 'no-engine', 'broken', 'installing', 'engine', 'own', 'open', 'looking', 'boxes', 'hdr', 'taomate', 'skin', 'skin-look', 'skin-none', 'known', 'remember', 'follow', 'follow-lost', 'running', 'downloading', 'stopping', 'done', 'error', 'results', 'results-empty', 'compare', 'compare-picture', 'picture', 'project', ...HELPER_SCENES] as const
type Scene = (typeof SCENES)[number]

const GB = 1e9
const params = new URLSearchParams(location.search)
const scene: Scene = SCENES.find((s) => s === params.get('scene')) ?? 'empty'
const theme = params.get('theme') === 'light' ? 'light' : 'dark'

const video: SourceInfo = {
  path: 'C:\\Videos\\harbor-and-shop.mp4', name: 'harbor-and-shop.mp4', kind: 'video', width: DEMO.width, height: DEMO.height, frames: DEMO.frames,
  fps: DEMO.fps, start: 0, seconds: DEMO.frames / DEMO.fps, counted: true, audio: true, hdr: false, playable: true, bytes: 4_812_345, stamp: 'harbor-and-shop.mp4|4812345|1'
}
const still: SourceInfo = { ...video, path: 'C:\\Pictures\\shop.png', name: 'shop.png', kind: 'image', frames: 1, seconds: 0, audio: false, bytes: 812_345, stamp: 'shop.png|812345|1' }

const boat: Box = { id: 'b1', name: 'Boat', text: 'An orange fishing boat with a white cabin', photo: null, size: 0.24, trust: 1, moves: true, keys: { '0': [205, 500], '30': [482, 500], '59': [752, 500] } }
const sign: Box = { id: 'b2', name: 'Shop sign', text: 'A round green sign with the word OPEN', photo: null, size: 0.3, trust: 0.8, moves: false, keys: { '60': [930, 210] } }

const project = (info: SourceInfo, patch: Partial<Project> = {}): Project => ({ stamp: info.stamp, clock: clockOf(info), mode: 'upscale', speed: 'fast', size: 'fullhd', how: 'one', faithful: true, cuts: info.kind === 'video' ? DEMO.cuts : [0], skipped: [], boxes: [], taomate: NO_TAOMATE, skin: NO_SKIN, ...patch })

const job = (patch: Partial<Job> = {}): Job => ({
  id: 'j1', state: 'running', stage: 'The whole picture', detail: 'Drawing detail, step 3 of 8', progress: 0.42, elapsed: 130, left: 178, part: { n: 1, of: 3 }, shot: { n: 1, of: 2 },
  download: null, kept: 0, error: null, sourceName: video.name, sourceStamp: video.stamp, mode: 'upscale', resultId: null, note: null, ...patch
})

export async function makeFakeApi(): Promise<Api> {
  document.documentElement.dataset.theme = theme
  const isPicture = scene === 'picture' || scene === 'compare-picture'
  // Drawing the demo clips takes some seconds, so a scene makes only those it shows. Without a second one the first stands in.
  const withFile = ['open', 'boxes', 'running', 'downloading', 'stopping', 'done', 'error', 'looking', 'hdr', 'taomate', 'skin', 'skin-look', 'skin-none', 'known', 'remember', 'follow', 'follow-lost', 'project', 'helper', 'helper-setup', 'helper-online', 'helper-key', 'helper-talk', 'helper-card', 'helper-running'].includes(scene)
  const compares = ['results', 'compare', 'boxes', 'done'].includes(scene)
  let before = isPicture ? picture(80, 640, true) : withFile || compares ? await clip(640, true) : ''
  const after = isPicture ? picture(80, 1920, false) : compares ? await clip(1280, false) : before
  const spots = [
    { name: 'Shot 1: Boat', width: 0.24, points: [[0, 0.16, 0.69], [0.42, 0.59, 0.69]] as [number, number, number][] },
    { name: 'Shot 2: Shop sign', width: 0.3, points: [[0.42, 0.727, 0.29], [0.75, 0.727, 0.29]] as [number, number, number][] }
  ]
  const result = (n: number, patch: Partial<Result> = {}): Result => ({
    id: `r${n}`, name: `harbor-and-shop_fullhd${n > 1 ? `_${n}` : ''}.mp4`, kind: 'video', mode: 'upscale', speed: 'fast', size: 'fullhd', width: 1920, height: 1088, hdr: false, faithful: true, skin: false, fps: DEMO.fps,
    created: Date.UTC(2026, 11, 30, 14, 5) - n * 7_300_000, seconds: 318 + n * 95, files: [{ name: `harbor-and-shop_fullhd${n > 1 ? `_${n}` : ''}.mp4`, path: 'C:\\Videos\\RulZ Video Upscaler\\a.mp4', url: after, exists: true }],
    before: { name: video.name, url: before, exists: true }, spots, thumb: picture([20, 80, 125][n % 3] ?? 80, 480, false), note: null, ...patch
  })
  const results: Result[] = [
    result(1, isPicture ? { name: 'shop_fullhd.png', kind: 'image', spots: spots.slice(1).map((s) => ({ ...s, name: 'Shop sign' })) } : {}),
    result(2, { mode: 'objects', name: 'harbor-and-shop_boxes.mp4', width: 1280, height: 720 }),
    result(3, { name: 'harbor-and-shop_shot-1.mp4', files: [1, 2, 3].map((i) => ({ name: `harbor-and-shop_shot-${i}.mp4`, path: 'C:\\a.mp4', url: after, exists: true })) }),
    result(4, { name: 'shop_2k.png', kind: 'image', width: 2048, height: 1152, size: '2k', thumb: picture(80, 480, false), files: [{ name: 'shop_2k.png', path: 'C:\\a.png', url: picture(80, 1920, false), exists: true }], before: { name: still.name, url: picture(80, 640, true), exists: true }, spots: [] }),
    result(5, { name: 'balloons_hdr.mp4', mode: 'hdr', hdr: true, files: [{ name: 'balloons_hdr.mp4', path: 'C:\\a.mp4', url: null, exists: false }], thumb: null, spots: [] }),
    result(6, { name: 'harbor-and-shop_fullhd_taomate.mp4', mode: 'taomate', height: 1080, spots: [] }),
    result(7, { name: 'harbor-and-shop_skin.mp4', mode: 'skin', skin: true, width: 1280, height: 720, spots: [] })
  ]
  const known: Known[] = ['boxes', 'taomate', 'known', 'remember'].includes(scene) ? [
    { id: 'k1', kind: 'person', name: 'Ana', text: 'A woman with short dark hair and a red coat', photo: { id: 'p3', name: 'ana.jpg', url: portrait(0, true) }, added: 1 },
    { id: 'k2', kind: 'person', name: 'Ana', text: 'A girl with a yellow rain jacket', photo: { id: 'p4', name: 'ana-2.jpg', url: portrait(1, true) }, added: 2 },
    { id: 'k3', kind: 'thing', name: 'Shop sign', text: 'A round green sign with the word OPEN', photo: null, added: 3 }
  ] : []
  /** As the engine answers for something that moves much: a place every second frame. */
  const lively = Object.fromEntries(Array.from({ length: 30 }, (_, i) => [String(i * 2), [214 + i * 18.6, 500 + 14 * Math.sin(i / 3)] as [number, number]]))
  const open = (info: SourceInfo, patch: Partial<Project> = {}): OpenSource => ({ info, url: before, preview: 'none', looking: false, following: null, project: project(info, patch), turn: 1, revision: 1, opened: null })
  const engineOff = ['no-engine', 'installing', 'broken'].includes(scene)
  const own = scene === 'own'

  let state: AppState = {
    seq: 1, version: '1.0.0', opening: null, notice: scene === 'project' ? { id: 1, tone: 'info', text: 'The project was opened. Undo brings back what was here before.' } : null,
    settings: {
      theme, outputDir: 'C:\\Users\\You\\Videos\\RulZ Video Upscaler', engineDir: 'C:\\Users\\You\\AppData\\Local\\RulZ Video Upscaler\\engine', engineSource: own ? 'own' : 'app',
      ownWangp: own ? 'D:\\AI\\Wan2GP' : null, extraModels: null, gpu: null, keepLoaded: 5, licences: { ltx: withFile && scene !== 'open' ? LICENCES.ltx : null, wangp: engineOff ? null : LICENCES.wangp }, h3Licence: null
    },
    engine: {
      status: scene === 'no-engine' ? 'missing' : scene === 'installing' ? 'installing' : scene === 'broken' ? 'broken' : 'ready', source: own ? 'own' : 'app', folder: engineOff ? null : 'C:\\engine\\wangp', version: engineOff ? null : own ? '25.0' : '24.11',
      tested: !own, problem: scene === 'broken' ? 'Some files of the engine are missing. Install it again, your models are kept.' : null,
      checks: [
        { id: 'gpu', status: 'ok', text: 'NVIDIA GeForce RTX 4080 Super with 16 GB of memory.' },
        { id: 'driver', status: scene === 'no-engine' ? 'fail' : 'ok', text: scene === 'no-engine' ? 'The NVIDIA driver is too old (560.94). The engine needs 580 or newer.' : 'The NVIDIA driver is new enough (591.12).' },
        { id: 'disk', status: 'warn', text: 'Drive C: has 71 GB free. That is enough, but not by much.' },
        { id: 'memory', status: 'ok', text: 'This PC has 64 GB of memory.' }
      ],
      gpus: [{ uuid: 'GPU-1', name: 'NVIDIA GeForce RTX 4080 Super', memoryMb: 16376, driver: '591.12' }, ...(own ? [{ uuid: 'GPU-2', name: 'NVIDIA GeForce RTX 3060', memoryMb: 12288, driver: '591.12' }] : [])],
      install: scene === 'installing' ? { text: 'Downloading the Python packages', step: 4, steps: 7, done: 1.31 * GB, total: 3.94 * GB } : null,
      outcome: null, models: scene === 'open' || own ? 'partial' : engineOff ? 'unknown' : 'ready',
      modelsMissing: scene === 'open' || own ? [{ name: 'ltx-2.5-22b-distilled-int8.safetensors', bytes: 19.48 * GB }, { name: 'gemma4-12b-ltx-v1-int8.safetensors', bytes: 12.92 * GB }, { name: 'refine-details-1.0.safetensors', bytes: 1.31 * GB }] : [],
      hdrMissing: engineOff ? null : [{ name: 'ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors', bytes: 1.31 * GB }],
      taomateMissing: engineOff ? null : [{ name: 'minimax_h3_ref2va_pruned_int8.safetensors', bytes: 21.4 * GB }, { name: 'qwen3_vl_text_encoder_int8.safetensors', bytes: 14.6 * GB }, { name: 'taomate_refvsr_1550_adapter_bf16.safetensors', bytes: 1.6 * GB }, { name: 'minimax_h3_vae.safetensors', bytes: 4.1 * GB }],
      taomateFits: engineOff ? null : true,
      running: !engineOff, busy: null, held: scene === 'engine', partsBytes: engineOff ? null : 2.4 * GB, updateReady: false
    },
    source:
      scene === 'picture' ? open(still, { boxes: [{ ...sign, keys: { '0': [930, 210] } }] })
        : scene === 'looking' ? { ...open(video, { cuts: null }), looking: true }
          : scene === 'project' ? { ...open(video, { boxes: [boat, sign] }), opened: { revision: 1, before: project(video, { boxes: [sign] }) } }
          : withFile ? open(video, scene === 'open' ? {} : { boxes: [scene === 'follow' ? { ...boat, moves: true, keys: lively } : boat, sign], skipped: [108], mode: scene === 'hdr' || scene === 'taomate' || scene === 'skin' ? scene : 'upscale', skin: { ...NO_SKIN, on: scene.startsWith('skin') }, taomate: scene === 'taomate' ? { photos: [{ id: 't1', photo: { id: 'p1', name: 'sign-close-up.jpg', url: picture(80, 320, false) }, text: 'the shop sign', shot: 60 }], text: '', repaint: 0.65 } : NO_TAOMATE }) : null,
    job:
      scene === 'running' || scene === 'helper-running' ? job()
        : scene === 'downloading' ? job({ state: 'running', stage: 'Getting the models', detail: 'Only this one time', progress: 0.03, left: null, part: null, shot: null, download: { name: 'ltx-2.5-22b-distilled-int8.safetensors', done: 7.92 * GB, total: 19.48 * GB, speed: 46e6 } })
          : scene === 'stopping' ? job({ state: 'stopping' })
            : scene === 'done' ? job({ state: 'done', progress: 1, elapsed: 413, resultId: 'r1', note: 'Shot 3 was left as it is.' })
              : scene === 'error' ? job({ state: 'error', error: 'Your graphics card ran out of memory in shot 1. Choose Full HD, or cut the shot in two with Cut here.' }) : null,
    results: after ? results : [],
    known,
    helper: helperAt(scene)
  }

  const listeners = new Set<(s: AppState) => void>()
  const push = (patch: Partial<AppState>): void => {
    state = { ...state, ...patch, seq: state.seq + 1 }
    listeners.forEach((l) => l(state))
  }
  const engine = (patch: Partial<AppState['engine']>): void => push({ engine: { ...state.engine, ...patch } })
  const settings = (patch: Partial<AppState['settings']>): void => push({ settings: { ...state.settings, ...patch } })
  const ok = (): Promise<Answer> => Promise.resolve({ ok: true, value: null })
  const done = <T>(value: T): Promise<Answer<T>> => Promise.resolve({ ok: true, value })
  const no = (message: string): Promise<{ ok: false; message: string }> => Promise.resolve({ ok: false, message })
  const patchJob = (patch: Partial<Job>): void => {
    if (state.job) push({ job: { ...state.job, ...patch } })
  }
  let ticking: ReturnType<typeof setInterval> | undefined

  const runJob = (): void => {
    let share = 0
    clearInterval(ticking)
    push({ job: job({ id: `j${state.seq}`, state: 'starting', stage: 'Starting the engine', detail: '', progress: 0, elapsed: 0, left: null, part: null, shot: null, sourceName: state.source?.info.name, sourceStamp: state.source?.info.stamp }) })
    ticking = setInterval(() => {
      share += 0.01
      if (share >= 1) {
        clearInterval(ticking)
        const made = { ...result(9), id: `r${state.seq}`, created: Date.now() }
        push({ results: [made, ...state.results] })
        patchJob({ state: 'done', progress: 1, left: 0, elapsed: 20, resultId: made.id })
      } else patchJob({ state: 'running', stage: share < 0.6 ? 'The whole picture' : 'Boat', detail: `Drawing detail, step ${1 + Math.floor((share * 24) % 8)} of 8`, progress: share, elapsed: share * 20, left: (1 - share) * 400, part: { n: share < 0.6 ? 1 : 2, of: 2 }, shot: null })
    }, 200)
  }

  // In the browser's console: command('add-box', { x: 50, y: 50 })
  let perform: ((ask: { id: number; command: Command }) => void) | null = null
  let asks = 0
  const waiting = new Map<number, (answer: Answer<unknown>) => void>()
  const command = (cmd: Command['cmd'], args: Command['args'] = {}): Promise<Answer<unknown>> => new Promise((resolve) => {
    if (!perform) return resolve({ ok: false, message: 'The window does not listen yet.' })
    waiting.set(++asks, resolve)
    perform({ id: asks, command: { cmd, args } })
  })
  Object.assign(window, { command })
  const helper = makeHelper({ now: () => state.helper, push: (patch) => push({ helper: { ...state.helper, ...patch } }), command, render: runJob })

  const api: Api = {
    state: () => Promise.resolve(state),
    onState: (l) => {
      listeners.add(l)
      return () => listeners.delete(l)
    },
    setSettings: (patch) => (settings(patch), ok()),
    pickFolder: (kind) => {
      if (kind === 'wangp') {
        settings({ ownWangp: 'D:\\AI\\Wan2GP', engineSource: 'own' })
        engine({ source: 'own' })
      }
      if (kind === 'models') settings({ extraModels: 'D:\\AI\\models' })
      return done('D:\\AI')
    },
    clearFolder: (kind) => {
      settings(kind === 'wangp' ? { ownWangp: null, engineSource: 'app' } : { extraModels: null })
      if (kind === 'wangp') engine({ source: 'app' })
      return ok()
    },
    agree: (which) => (settings({ licences: { ...state.settings.licences, [which]: LICENCES[which] } }), ok()),
    agreeH3: (basis) => (settings({ h3Licence: { version: H3_LICENCE, basis } }), ok()),
    openDialog: async () => {
      before ||= await clip(640, true)
      push({ source: { ...open(video), revision: state.seq } })
      return ok()
    },
    openDropped: async (file) => {
      if (/\.rulzupscale$/i.test(file.name)) {
        before ||= await clip(640, true)
        push({ source: { ...open(video, { boxes: [boat, sign] }), revision: state.seq, opened: { revision: state.seq, before: null } } })
        return ok()
      }
      if (!/\.(mp4|mov|mkv|webm|avi|png|jpe?g|webp)$/i.test(file.name)) return no(`${file.name} is not a video or a picture that the app can open.`)
      before ||= await clip(640, true)
      push({ source: { ...open({ ...video, name: file.name, stamp: `${file.name}|1` }), revision: state.seq } })
      return ok()
    },
    openResultAsSource: () => (push({ source: { ...open(video), revision: state.seq } }), ok()),
    closeSource: () => (push({ source: null }), ok()),
    saveProject: (p) => (state.source ? push({ source: { ...state.source, project: p } }) : undefined, ok()),
    saveProjectFile: () => done({ name: 'harbor-and-shop.rulzupscale', photos: 0, noted: [] }),
    findCuts: () => {
      if (!state.source) return no('No video is open.')
      push({ source: { ...state.source, looking: true } })
      setTimeout(() => state.source && push({ source: { ...state.source, looking: false, revision: state.source.revision + 1, project: { ...state.source.project, cuts: DEMO.cuts, skipped: [] } } }), 1500)
      return ok()
    },
    thumbs: (frames, width) => done(frames.map((f) => picture(f, width, true))),
    skinShot: async ({ face }) => {
      await new Promise((r) => setTimeout(r, 700))
      if (scene === 'skin-none') return no('No face in this picture is big enough. Move to a moment where a face is closer.')
      const faces: [number, number][] = [[0.3, 0.4], [0.7, 0.4]]
      const at = face ? faces.findIndex(([x]) => x === face[0]) : 0
      return done({ before: portrait(at, false), after: portrait(at, true), width: 1080, height: 720, faces, face: at })
    },
    followFace: async ({ box, frame, shot: [start, end], centre: [x, y], size }) => {
      const of = state.source
      if (!of) return no('No video is open.')
      for (let share = 0; share <= 1; share += 0.05) {
        push({ source: state.source && { ...state.source, following: { box, share } } })
        await new Promise((r) => setTimeout(r, 120))
        if (!state.source?.following) return done(null)
      }
      push({ source: state.source && { ...state.source, following: null } })
      const to = scene === 'follow-lost' ? Math.round((frame + end) / 2) : end - 1
      const keys = Object.fromEntries(Array.from({ length: Math.ceil((to - start + 1) / 4) }, (_, i) => [String(start + i * 4), [x + 90 * Math.sin((start + i * 4 - frame) / 9), y + 12 * Math.sin((start + i * 4 - frame) / 5)] as [number, number]]))
      return done({ keys, size, from: start, to: start + (Object.keys(keys).length - 1) * 4, tooLarge: false, ends: [null, to < end - 1 ? 'gone' : null] })
    },
    stopFollowing: () => (push({ source: state.source && { ...state.source, following: null } }), ok()),
    pickPhoto: () => done({ id: 'p1', name: 'sign-close-up.jpg', url: picture(80, 320, false) }),
    dropPhoto: (file) => done({ id: 'p2', name: file.name, url: picture(80, 320, false) }),
    remember: (given, _agreed, replace) => {
      const rest = state.known.filter((k) => k.id !== replace)
      push({ known: [...rest, { ...given, id: `k${state.seq}`, added: Date.now() }].sort((a, b) => a.name.localeCompare(b.name) || a.added - b.added) })
      return ok()
    },
    forget: (id, everywhere) => {
      const photo = everywhere ? state.known.find((k) => k.id === id)?.photo?.id : undefined
      const { source } = state
      push({
        known: state.known.filter((k) => k.id !== id),
        ...(photo && source ? { source: { ...source, project: withoutPhoto(source.project, [photo]), revision: source.revision + 1 } } : {})
      })
      return done(photo ? [photo] : [])
    },
    forgetEverything: () => (push({ known: [], source: null, job: null, results: state.results.map((r) => ({ ...r, spots: r.spots.map((s, i) => ({ ...s, name: `Box ${i + 1}` })) })) }), ok()),
    start: () => (runJob(), ok()),
    stop: (force) => {
      clearInterval(ticking)
      patchJob({ state: force ? 'stopped' : 'stopping', left: null })
      if (!force && !params.has('slow')) setTimeout(() => patchJob({ state: 'stopped' }), 1500)
      return ok()
    },
    showResult: ok,
    playResult: ok,
    removeResult: (id) => (push({ results: state.results.filter((r) => r.id !== id) }), ok()),
    checkEngine: ok,
    install: () => (engine({ status: 'installing', install: { text: 'Downloading WanGP', step: 1, steps: 7, done: 20e6, total: 109e6 } }), ok()),
    cancelInstall: () => (engine({ status: 'missing', install: null, outcome: { ok: false, message: 'The installation was stopped. What was downloaded is kept, so it goes on from there next time.' } }), ok()),
    checkModels: () => {
      engine({ models: 'checking' })
      setTimeout(() => engine({ models: 'ready', modelsMissing: [] }), 1500)
      return ok()
    },
    releaseMemory: () => (engine({ held: false }), ok()),
    measureParts: ok,
    clearParts: () => (engine({ partsBytes: 0 }), ok()),
    engineLog: () => done(Array.from({ length: 60 }, (_v, i) => `12:0${Math.floor(i / 10)}:${String((i * 7) % 60).padStart(2, '0')}  step ${i + 1} of the demo log`)),
    onCommand: (listener) => {
      perform = listener
      return () => {
        if (perform === listener) perform = null
      }
    },
    commandsReady: ok,
    commandDone: (id, answer) => {
      waiting.get(id)?.(answer)
      waiting.delete(id)
      return ok()
    },
    ...helper,
    openLink: ok,
    openFolder: ok
  }
  return api
}

/** Puts the window where the scene is about. */
export function showScene(store: Store): void {
  if (scene === 'skin-look' || scene === 'skin-none') store.lookAtSkin(true)
  if (HELPER_SCENES.includes(scene as HelperScene)) store.showHelper(true)
  if (scene === 'known') store.openDialog({ kind: 'settings' })
  if (scene === 'remember') {
    store.chooseBox('b1')
    store.openDialog({ kind: 'remember', given: { name: 'Ana', text: 'A woman with short dark hair', photo: { id: 'p3', name: 'ana.jpg', url: portrait(0, true) } } })
  }
  if (scene === 'results' || scene === 'results-empty') store.go('results')
  if (scene === 'compare' || scene === 'compare-picture') store.compare('r1')
  if (scene === 'engine' || scene === 'own' || (scene === 'installing' && params.get('page') === 'engine') || (scene === 'no-engine' && params.get('page') === 'engine')) store.go('engine')
}
