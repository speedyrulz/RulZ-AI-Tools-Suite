// S4 phase 1 crash tests: the real stores and handlers wired as src/main/index.ts wires them (as helpers/guidedJobs),
// plus (1) a kill switch over the guided store's scene writes and the Writing store's writes, which stops the app at
// a chosen write ("before" or "after" it) and fails every write after it, as a process that died would; (2) Approve's
// crash points; (3) an optional recorder; (4) a chat that answers by the request's reply schema.
import { mkdtempSync, readFileSync, renameSync, writeFileSync, existsSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { vi } from 'vitest'
import type { GuidedSceneChange, GuidedSceneResult } from '../../src/shared/guided'
import { sceneFolderPath, type GuidedContinuityRecord, type GuidedSceneIndex, type GuidedSceneJob } from '../../src/shared/guidedScene'
import type { ChatRequest, StreamEvent } from '../../src/shared/types'
import { guidedHandlers } from '../../src/main/guided/ipc'
import { GuidedRuns } from '../../src/main/guided/runs'
import { SceneBusy, type ApprovePoint } from '../../src/main/guided/scenes'
import { GuidedStore, guidedSceneFiles, guidedWorkOf } from '../../src/main/guided/store'
import type { GuidedRecorder } from '../../src/main/guided/trainingEntries'
import { ModelGate } from '../../src/main/modelGate'
import { sha256 } from '../../src/main/novel/files'
import { NovelStore } from '../../src/main/novel/store'
import { storeAdapter } from '../../src/main/writing/adapters'
import type { WritingChat, WritingModel, WritingModels } from '../../src/main/writing/runs'
import { dirs } from './guidedScene'

vi.setConfig({ testTimeout: 60_000 })

/** One write the kill switch sees: the store and method, and its arguments. */
export interface WriteCall {
  where: 'scene' | 'novel'
  name: string
  args: unknown[]
}

export type KillRule = (c: WriteCall, n: number) => 'before' | 'after' | 'fail' | null

export interface Killer {
  dead: boolean
  rule: KillRule | null
  /** Every write seen, in order (also the ones that ran before the kill). */
  log: WriteCall[]
}

const SCENE_WRITES = /^(write|remove|stage|rename|setDamaged)/
const NOVEL_WRITES = new Set(['statePatch', 'outlinePatch', 'createGuidedEntry', 'deleteEntry', 'settleGuidedEntryUndo', 'saveFile', 'projectPatch'])

async function guarded<T>(k: Killer, c: WriteCall, run: () => Promise<T>): Promise<T> {
  if (k.dead) throw new Error(`dead: ${c.name}`)
  k.log.push(c)
  const what = k.rule?.(c, k.log.length - 1) ?? null
  if (what === 'before') {
    k.dead = true
    throw new Error(`killed before ${c.name}`)
  }
  if (what === 'fail') throw new Error(`The write of ${c.name} failed.`)
  const out = await run()
  if (what === 'after') {
    k.dead = true
    throw new Error(`killed after ${c.name}`)
  }
  return out
}

function wrapTx<T extends object>(tx: T, k: Killer): T {
  return new Proxy(tx, {
    get(t, key) {
      const v = Reflect.get(t, key, t) as unknown
      if (typeof v !== 'function') return v
      const fn = (v as (...a: unknown[]) => unknown).bind(t)
      if (typeof key === 'string' && SCENE_WRITES.test(key)) return (...args: unknown[]) => guarded(k, { where: 'scene', name: key, args }, async () => fn(...args))
      return fn
    }
  })
}

function wrapStore(store: GuidedStore, k: Killer): GuidedStore {
  return new Proxy(store, {
    get(t, key) {
      const v = Reflect.get(t, key, t) as unknown
      if (typeof v !== 'function') return v
      const fn = (v as (...a: unknown[]) => unknown).bind(t)
      if (key === 'scene') return (f: string, id: string, body: (tx: object) => unknown) => fn(f, id, (tx: object) => body(wrapTx(tx, k)))
      return fn
    }
  })
}

function wrapNovel(novel: NovelStore, k: Killer): NovelStore {
  return new Proxy(novel, {
    get(t, key) {
      const v = Reflect.get(t, key, t) as unknown
      if (typeof v !== 'function') return v
      const fn = (v as (...a: unknown[]) => unknown).bind(t)
      if (typeof key === 'string' && NOVEL_WRITES.has(key)) return (...args: unknown[]) => guarded(k, { where: 'novel', name: key, args }, async () => fn(...args))
      return fn
    }
  })
}

/** What the model answers, by the reply schema: summary, newEntities, changes or findings. Mutable between phases. */
export interface Answers {
  summary: string
  entities: { name: string; kind?: string; description?: string }[]
  changes: unknown[]
}

export function schemaChat(a: Answers): { chat: WritingChat; requests: ChatRequest[] } {
  const handlers = new Map<string, (e: StreamEvent) => void>()
  const requests: ChatRequest[] = []
  const chat: WritingChat = {
    countText: async (_m, t) => Math.ceil(t.length / 4),
    countTokens: async (_m, msgs) => Math.ceil(msgs.reduce((n, m) => n + String(m.content).length, 0) / 4),
    start: async (req) => {
      requests.push(req)
      const schema = String((req as unknown as { sampling?: { jsonSchema?: string } }).sampling?.jsonSchema ?? '')
      let text: string
      if (schema.includes('newEntities')) text = JSON.stringify({ newEntities: a.entities.map((e) => ({ name: e.name, kind: e.kind ?? 'character', aliases: [], description: e.description ?? `${e.name} is here.` })) })
      else if (schema.includes('"changes"')) text = JSON.stringify({ changes: a.changes })
      else text = JSON.stringify({ summary: a.summary })
      const id = req.requestId
      setTimeout(() => {
        handlers.get(id)?.({ type: 'delta', requestId: id, content: text } as StreamEvent)
        handlers.get(id)?.({ type: 'done', requestId: id, stats: { stopReason: 'stop' } } as StreamEvent)
      }, 2)
    },
    abort: (id) => handlers.get(id)?.({ type: 'done', requestId: id, stats: { stopReason: 'stopped' } } as StreamEvent),
    subscribe: (id, h) => {
      handlers.set(id, h)
      return () => void handlers.delete(id)
    }
  }
  return { chat, requests }
}

const MODEL: WritingModel = { modelId: 'm1', instanceId: 'i1', contextLength: 65536 }

export interface S4Wiring {
  novel: NovelStore
  store: GuidedStore
  killer: Killer
  crash: { at: ApprovePoint | null }
  jobEvents: GuidedSceneJob[]
  sceneEvents: GuidedSceneChange[]
  requests: ChatRequest[]
  call: <T = GuidedSceneResult>(channel: keyof ReturnType<typeof guidedHandlers>, ...args: unknown[]) => Promise<T>
}

export function wireS4(base: string, answers: Answers, opts: { recorder?: GuidedRecorder } = {}): S4Wiring {
  const busy = new SceneBusy()
  const killer: Killer = { dead: false, rule: null, log: [] }
  const realNovel = new NovelStore({
    rootSetting: () => '',
    documents: () => join(base, 'Documents'),
    trashItem: async (p) => renameSync(p, join(base, `recycle-${Date.now()}-${Math.random().toString(36).slice(2)}`)),
    emit: () => undefined,
    watch: false,
    guidedFiles: guidedSceneFiles,
    sceneBusy: (f, id) => busy.busy(f, id),
    guidedWork: guidedWorkOf
  })
  const novel = wrapNovel(realNovel, killer)
  const realStore = new GuidedStore({ withScene: (f, id, fn) => realNovel.withScene(f, id, fn) })
  const store = wrapStore(realStore, killer)
  const gate = new ModelGate()
  const models: WritingModels = { list: () => [], ready: (id) => ({ ...MODEL, modelId: id ?? MODEL.modelId }), ensure: async () => MODEL }
  const { chat, requests } = schemaChat(answers)
  const runs = new GuidedRuns({ store: storeAdapter(realNovel), chat, models, gate, guided: realStore, holds: (o, f) => realNovel.ownersOf(f).includes(o), emit: () => undefined })
  const jobEvents: GuidedSceneJob[] = []
  const sceneEvents: GuidedSceneChange[] = []
  const crash: { at: ApprovePoint | null } = { at: null }
  const h = guidedHandlers({
    novel,
    store,
    runs,
    emitScene: (c) => sceneEvents.push(c),
    crashPoint: (p) => {
      if (crash.at === p) {
        killer.dead = true
        throw new Error(`crash at ${p}`)
      }
    },
    ...(opts.recorder ? { recorder: opts.recorder } : {}),
    sceneJobs: {
      novel: {
        hold: async (f, o) => void (await realNovel.openProject(f, o)),
        release: (f, o) => realNovel.closeProject(f, o),
        statePatch: (f, ops, g) => novel.statePatch(f, ops, g),
        createGuidedEntry: (f, r, g) => novel.createGuidedEntry(f, r, g),
        deleteEntry: (f, id, g) => novel.deleteEntry(f, id, g),
        settleGuidedEntryUndo: (f, id, t, hh, n) => novel.settleGuidedEntryUndo(f, id, t, hh, n)
      },
      chat,
      models,
      gate,
      busy,
      holds: (o, f) => realNovel.ownersOf(f).includes(o),
      emit: (j) => jobEvents.push(j),
      throttleMs: 0,
      flushMs: 0
    }
  })
  const call = <T>(channel: keyof typeof h, ...args: unknown[]): Promise<T> => h[channel]('window', ...args) as Promise<T>
  return { novel: realNovel, store: realStore, killer, crash, jobEvents, sceneEvents, requests, call }
}

/** "Lantern": chapter 1 with scenes A and B, chapter 2 with C; a bible entry Mara. */
export async function s4Project(answers: Answers, opts: { recorder?: GuidedRecorder } = {}) {
  const base = mkdtempSync(join(tmpdir(), 'guided-s4c-'))
  dirs.push(base)
  const w = wireS4(base, answers, opts)
  let st = await w.novel.createProject('Lantern')
  const folder = st.folder
  const c1 = st.outline.chapters[0].id
  st = await w.novel.outlinePatch(folder, [
    { op: 'addScene', chapterId: c1, sceneId: 's-bbbbbbbbb', title: 'B', index: null },
    { op: 'addChapter', chapterId: 'c-two222222', sceneId: 's-ccccccccc', title: 'Two', index: null }
  ])
  await w.novel.createEntry(folder, 'Mara', 'character')
  const A = st.outline.chapters[0].scenes[0]
  const B = st.outline.chapters[0].scenes[1]
  const C = st.outline.chapters[1].scenes[0]
  const fileOf = (s: { file: string }): string => join(folder, 'manuscript', s.file)
  writeFileSync(fileOf(A), 'Mara rowed out at dawn.\n')
  const hashOf = (s: { file: string }): string => (existsSync(fileOf(s)) ? sha256(readFileSync(fileOf(s))) : '')
  const sceneDir = (id: string): string => join(folder, ...sceneFolderPath(id).split('/'))
  return { base, folder, w, c1, A, B, C, fileOf, hashOf, sceneDir, answers }
}
export type S4Project = Awaited<ReturnType<typeof s4Project>>

/** A fresh app on the same disk (same answers object), with the project open. */
export async function restart(p: S4Project, opts: { recorder?: GuidedRecorder } = {}): Promise<S4Project> {
  const w = wireS4(p.base, p.answers, opts)
  await w.novel.openProject(p.folder)
  return { ...p, w }
}

export const recordOf = (p: S4Project, id: string): GuidedContinuityRecord => JSON.parse(readFileSync(join(p.sceneDir(id), 'continuity.json'), 'utf8')) as GuidedContinuityRecord
export const indexOf = (p: S4Project, id: string): GuidedSceneIndex => JSON.parse(readFileSync(join(p.sceneDir(id), 'index.json'), 'utf8')) as GuidedSceneIndex

/** Waits until the scene job has ended and returns its last event. */
export async function ended(w: S4Wiring, jobId: string, ms = 20_000): Promise<GuidedSceneJob> {
  const until = Date.now() + ms
  for (;;) {
    const last = [...w.jobEvents].reverse().find((j) => j.id === jobId)
    if (last && (last.status === 'done' || last.status === 'stopped' || last.status === 'error')) {
      await new Promise((r) => setTimeout(r, 30))
      return last
    }
    if (Date.now() > until) throw new Error(`job ${jobId} did not end: ${JSON.stringify(last)}`)
    await new Promise((r) => setTimeout(r, 5))
  }
}

export async function waitFor(cond: () => boolean | Promise<boolean>, ms = 20_000): Promise<void> {
  const end = Date.now() + ms
  while (!(await cond())) {
    if (Date.now() > end) throw new Error('timed out')
    await new Promise((r) => setTimeout(r, 10))
  }
}
