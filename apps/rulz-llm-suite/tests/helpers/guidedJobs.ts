// Shared set-up of the S3 engine phase 2 tests (guided-scene-runs, guided-continuity): the real stores and handlers,
// wired with scene jobs as src/main/index.ts wires them, on a scripted chat that answers each request in turn.
import { mkdtempSync, readFileSync, renameSync, writeFileSync, existsSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { vi } from 'vitest'
import type { GuidedSceneChange, GuidedSceneResult } from '../../src/shared/guided'
import { guidedTextHash, newGuidedId, newSceneIndex, sceneFolderPath, type GuidedSceneIndex, type GuidedSceneJob, type GuidedVersionMeta } from '../../src/shared/guidedScene'
import { wordCount } from '../../src/shared/novelText'
import type { ChatRequest, StreamEvent } from '../../src/shared/types'
import { guidedHandlers } from '../../src/main/guided/ipc'
import type { LastGuidedModels } from '../../src/main/guided/lastModels'
import { GuidedRuns } from '../../src/main/guided/runs'
import { SceneBusy } from '../../src/main/guided/scenes'
import { GuidedStore, guidedSceneFiles, guidedWorkOf } from '../../src/main/guided/store'
import { ModelGate } from '../../src/main/modelGate'
import { sha256 } from '../../src/main/novel/files'
import { NovelStore } from '../../src/main/novel/store'
import { storeAdapter } from '../../src/main/writing/adapters'
import type { WritingChat, WritingModel, WritingModels } from '../../src/main/writing/runs'
import { dirs } from './guidedScene'
import { recorderDeps, type RecorderOpts } from './recorderModes'

vi.setConfig({ testTimeout: 30_000 })

/** One scripted answer: the text (sent in a few deltas), how it ends, and an optional hold before it starts. */
export type Reply = string | { text: string; stopReason?: string; error?: string; hold?: Promise<void>; chunks?: number }

export interface Script {
  replies: Reply[]
  requests: ChatRequest[]
  chat: WritingChat
}

export function scriptedChat(replies: Reply[] = []): Script {
  const handlers = new Map<string, (e: StreamEvent) => void>()
  const aborted = new Set<string>()
  const requests: ChatRequest[] = []
  const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 2))
  const s: Script = {
    replies,
    requests,
    chat: {
      countText: async (_m, t) => Math.ceil(t.length / 4),
      countTokens: async (_m, msgs) => Math.ceil(msgs.reduce((n, m) => n + String(m.content).length, 0) / 4),
      start: async (req) => {
        requests.push(req)
        const r0 = s.replies.shift() ?? ''
        const r = typeof r0 === 'string' ? { text: r0 } : r0
        const id = req.requestId
        void (async () => {
          await tick()
          if (r.hold) await r.hold
          const n = Math.max(1, r.chunks ?? 3)
          const size = Math.ceil(r.text.length / n) || 1
          for (let i = 0; i < r.text.length && !aborted.has(id); i += size) {
            handlers.get(id)?.({ type: 'delta', requestId: id, content: r.text.slice(i, i + size) } as StreamEvent)
            await tick()
          }
          if (aborted.has(id)) return
          if (r.error) handlers.get(id)?.({ type: 'error', requestId: id, error: r.error } as StreamEvent)
          else handlers.get(id)?.({ type: 'done', requestId: id, stats: { stopReason: r.stopReason ?? 'stop' } } as StreamEvent)
        })()
      },
      abort: (id) => {
        aborted.add(id)
        handlers.get(id)?.({ type: 'done', requestId: id, stats: { stopReason: 'stopped' } } as StreamEvent)
      },
      subscribe: (id, h) => {
        handlers.set(id, h)
        return () => void handlers.delete(id)
      }
    }
  }
  return s
}

const MODEL: WritingModel = { modelId: 'm1', instanceId: 'i1', contextLength: 32768 }

export interface JobWiring {
  novel: NovelStore
  store: GuidedStore
  busy: SceneBusy
  gate: ModelGate
  script: Script
  models: { loaded: boolean; ensure: () => Promise<WritingModel> }
  sceneEvents: GuidedSceneChange[]
  jobEvents: GuidedSceneJob[]
  h: ReturnType<typeof guidedHandlers>
  call: <T = GuidedSceneResult>(channel: keyof ReturnType<typeof guidedHandlers>, ...args: unknown[]) => Promise<T>
  callAs: <T = GuidedSceneResult>(owner: string, channel: keyof ReturnType<typeof guidedHandlers>, ...args: unknown[]) => Promise<T>
  /** The draft's crash point (sceneRuns endDraft): set it and the draft's end stops there as a crash would. */
  crash: { draftAt: 'draftIndexed' | null }
}

/** 0.61.0 (two models): a test may bring its own models fake and the last-pair default. */
export interface JobExtras {
  models?: WritingModels
  lastModels?: LastGuidedModels
}

export function wireJobs(base: string, script: Script = scriptedChat(), opts: RecorderOpts = {}, extras: JobExtras = {}): JobWiring {
  const busy = new SceneBusy()
  const crash: JobWiring['crash'] = { draftAt: null }
  const novel = new NovelStore({
    rootSetting: () => '',
    documents: () => join(base, 'Documents'),
    trashItem: async (p) => renameSync(p, join(base, `recycle-${Date.now()}-${Math.random().toString(36).slice(2)}`)),
    emit: () => undefined,
    watch: false,
    guidedFiles: guidedSceneFiles,
    sceneBusy: (f, id) => busy.busy(f, id),
    guidedWork: guidedWorkOf
  })
  const sceneEvents: GuidedSceneChange[] = []
  const jobEvents: GuidedSceneJob[] = []
  const store = new GuidedStore({ withScene: (f, id, fn) => novel.withScene(f, id, fn) })
  const gate = new ModelGate()
  const m: JobWiring['models'] = { loaded: true, ensure: async () => MODEL }
  // A ready model answers with the id asked for (null = the "active" one, m1).
  const models: WritingModels = extras.models ?? { list: () => [], ready: (id) => (m.loaded ? { ...MODEL, modelId: id ?? MODEL.modelId } : undefined), ensure: () => m.ensure() }
  const runs = new GuidedRuns({ store: storeAdapter(novel), chat: script.chat, models, gate, guided: store, holds: (o, f) => novel.ownersOf(f).includes(o), emit: () => undefined, ...(extras.lastModels ? { lastModels: extras.lastModels } : {}) })
  const h = guidedHandlers({
    novel,
    store,
    runs,
    emitScene: (c) => sceneEvents.push(c),
    ...(extras.lastModels ? { lastModels: extras.lastModels } : {}),
    ...recorderDeps(novel, store, opts),
    sceneJobs: {
      novel: {
        hold: async (f, o) => void (await novel.openProject(f, o)),
        release: (f, o) => novel.closeProject(f, o),
        statePatch: (f, ops, g) => novel.statePatch(f, ops, g),
        createGuidedEntry: (f, r, g) => novel.createGuidedEntry(f, r, g),
        deleteEntry: (f, id, g) => novel.deleteEntry(f, id, g),
        settleGuidedEntryUndo: (f, id, t, h, n) => novel.settleGuidedEntryUndo(f, id, t, h, n)
      },
      chat: script.chat,
      models,
      gate,
      busy,
      holds: (o, f) => novel.ownersOf(f).includes(o),
      emit: (j) => jobEvents.push(j),
      throttleMs: 0,
      flushMs: 0,
      crashPoint: (point) => {
        if (crash.draftAt === point) throw new Error(`crash at ${point}`)
      }
    }
  })
  const callAs = <T>(owner: string, channel: keyof typeof h, ...args: unknown[]): Promise<T> => h[channel](owner, ...args) as Promise<T>
  const call = <T>(channel: keyof typeof h, ...args: unknown[]): Promise<T> => callAs<T>('window', channel, ...args)
  return { novel, store, busy, gate, script, models: m, sceneEvents, jobEvents, h, call, callAs, crash }
}

/** "Lantern": chapter 1 with scenes A and B, chapter 2 with C; scene A's file holds a line; a bible entry Mara. */
export async function jobsProject(replies: Reply[] = [], opts: RecorderOpts = {}, extras: JobExtras = {}) {
  const base = mkdtempSync(join(tmpdir(), 'guided-s3j-'))
  dirs.push(base)
  const w = wireJobs(base, scriptedChat(replies), opts, extras)
  let st = await w.novel.createProject('Lantern')
  const folder = st.folder
  const c1 = st.outline.chapters[0].id
  st = await w.novel.outlinePatch(folder, [
    { op: 'addScene', chapterId: c1, sceneId: 's-bbbbbbbbb', title: 'B', index: null },
    { op: 'addChapter', chapterId: 'c-two222222', sceneId: 's-ccccccccc', title: 'Two', index: null }
  ])
  const mara = await w.novel.createEntry(folder, 'Mara', 'character')
  const A = st.outline.chapters[0].scenes[0]
  const B = st.outline.chapters[0].scenes[1]
  const C = st.outline.chapters[1].scenes[0]
  const fileOf = (s: { file: string }): string => join(folder, 'manuscript', s.file)
  writeFileSync(fileOf(A), 'Mara rowed out at dawn.\n')
  const hashOf = (s: { file: string }): string => (existsSync(fileOf(s)) ? sha256(readFileSync(fileOf(s))) : '')
  const sceneDir = (id: string): string => join(folder, ...sceneFolderPath(id).split('/'))
  return { base, folder, w, c1, A, B, C, mara, fileOf, hashOf, sceneDir }
}
export type JobsProject = Awaited<ReturnType<typeof jobsProject>>

/** Waits until the scene job has ended (done, stopped or error) and returns its last event. */
export async function jobEnd(w: JobWiring, jobId: string, ms = 15_000): Promise<GuidedSceneJob> {
  const until = Date.now() + ms
  for (;;) {
    const last = [...w.jobEvents].reverse().find((j) => j.id === jobId)
    if (last && (last.status === 'done' || last.status === 'stopped' || last.status === 'error')) {
      // The job's own last writes (hold release, `then`) settle on the next ticks.
      await new Promise((r) => setTimeout(r, 20))
      return last
    }
    if (Date.now() > until) throw new Error(`job ${jobId} did not end: ${JSON.stringify(last)}`)
    await new Promise((r) => setTimeout(r, 5))
  }
}

/** Waits for a condition (polling). */
export async function until(cond: () => boolean | Promise<boolean>, ms = 15_000): Promise<void> {
  const end = Date.now() + ms
  while (!(await cond())) {
    if (Date.now() > end) throw new Error('timed out')
    await new Promise((r) => setTimeout(r, 5))
  }
}

/** The started job of a result (throws when the result is not ok or has no job). */
export function jobOf(r: GuidedSceneResult): GuidedSceneJob {
  if (!r.ok || !r.job) throw new Error(`no job: ${JSON.stringify(r)}`)
  return r.job
}

/** Seeds a scene in review with one finished version. */
export async function seedVersion(p: JobsProject, sceneId: string, text: string): Promise<{ versionId: string; textHash: string }> {
  const versionId = newGuidedId('v')
  const textHash = guidedTextHash(text)
  // Read before the scene step: a NovelStore call never runs inside one (lock order).
  const scene = (await p.w.novel.projectState(p.folder)).outline.chapters.flatMap((c) => c.scenes).find((s) => s.id === sceneId)
  if (!scene) throw new Error('no such scene')
  const fileBase = p.hashOf(scene)
  await p.w.store.scene(p.folder, sceneId, async (tx) => {
    const now = tx.now()
    await tx.writeVersion(versionId, text)
    const meta: GuidedVersionMeta = { id: versionId, from: 'draft', parent: null, planId: null, note: '', modelId: 'm1', at: now, finish: 'done', words: wordCount(text), textHash, beats: null }
    const ix: GuidedSceneIndex = { ...newSceneIndex(sceneId, 'review', now), versions: [meta], activeVersion: versionId, fileBase }
    await tx.writeIndex(ix)
  })
  return { versionId, textHash }
}

export const json = (v: unknown): string => JSON.stringify(v)
export const qaReply = (questions = 2): string => json({ recap: 'Mara rows to the light.', questions: Array.from({ length: questions }, (_, i) => ({ question: `Question ${i + 1}?`, suggestions: ['Yes, this', 'No, that'] })) })
export const planReply = (over: Record<string, unknown> = {}): string =>
  json({ beats: ['Mara rows out', 'The light is dark', 'Oskar waits'], pov: 'Mara', present: ['Mara', 'Oskar'], where: 'The lighthouse', mood: 'tense', mustInclude: [], avoid: [], targetWords: 900, ending: 'The lamp comes on.', ...over })
