// Shared set-up of the S3 engine phase 1 tests (guided-scene-store, guided-trash, guided-approve, guided-scene-ipc):
// a real Writing store and guided store on a temp folder, wired as src/main/index.ts wires them.
import { mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync, existsSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { vi } from 'vitest'
import { join } from 'node:path'
import type { GuidedSceneChange, GuidedSceneResult } from '../../src/shared/guided'
import { guidedTextHash, newGuidedId, newSceneIndex, sceneFolderPath, type GuidedSceneIndex, type GuidedSceneJob, type GuidedVersionMeta } from '../../src/shared/guidedScene'

/** A live scene job for a scene (status writing). */
export function liveJob(folder: string, sceneId: string): GuidedSceneJob {
  return { id: 'job-1', folder, sceneId, kind: 'draft', status: 'writing', versionId: null, progress: null, chars: 0, stream: null, raw: null, error: null, warnings: [], result: null, then: null, startedAt: 0, endedAt: null }
}
import { wordCount } from '../../src/shared/novelText'
import type { StreamEvent } from '../../src/shared/types'
import { guidedHandlers } from '../../src/main/guided/ipc'
import { GuidedRuns } from '../../src/main/guided/runs'
import { SceneBusy, type ApprovePoint } from '../../src/main/guided/scenes'
import { GuidedStore, guidedSceneFiles, guidedWorkOf } from '../../src/main/guided/store'
import type { GuidedRecorder } from '../../src/main/guided/trainingEntries'
import { ModelGate } from '../../src/main/modelGate'
import { sha256 } from '../../src/main/novel/files'
import { NovelStore } from '../../src/main/novel/store'
import { storeAdapter } from '../../src/main/writing/adapters'
import type { WritingChat } from '../../src/main/writing/runs'

// Each test does many real file writes; under the full suite's load 5 s is not enough on Windows.
vi.setConfig({ testTimeout: 30_000 })

export const dirs: string[] = []
export function cleanDirs(): void {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
}

function silentChat(): WritingChat {
  const handlers = new Map<string, (e: StreamEvent) => void>()
  return {
    countText: async (_m, t) => Math.ceil(t.length / 4),
    countTokens: async () => 100,
    start: async () => undefined,
    abort: (id) => handlers.get(id)?.({ type: 'done', requestId: id, stats: { stopReason: 'stopped' } } as StreamEvent),
    subscribe: (id, h) => {
      handlers.set(id, h)
      return () => void handlers.delete(id)
    }
  }
}

export interface Wiring {
  novel: NovelStore
  store: GuidedStore
  busy: SceneBusy
  events: GuidedSceneChange[]
  crash: { at: ApprovePoint | null }
  /** Live scene jobs by scene id (phase 2 runs them; tests fake one). */
  jobs: Map<string, GuidedSceneJob>
  h: ReturnType<typeof guidedHandlers>
  call: <T = GuidedSceneResult>(channel: keyof ReturnType<typeof guidedHandlers>, ...args: unknown[]) => Promise<T>
  callAs: <T = GuidedSceneResult>(owner: string, channel: keyof ReturnType<typeof guidedHandlers>, ...args: unknown[]) => Promise<T>
}

/** Builds the stores for `documents` (a fresh app run on the same disk when called again). */
export function wire(base: string, opts: { recorder?: GuidedRecorder } = {}): Wiring {
  const busy = new SceneBusy()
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
  const store = new GuidedStore({ withScene: (f, id, fn) => novel.withScene(f, id, fn) })
  const runs = new GuidedRuns({
    store: storeAdapter(novel),
    chat: silentChat(),
    models: { list: () => [], ready: () => ({ modelId: 'm1', instanceId: 'i1', contextLength: 8192 }), ensure: async () => ({ modelId: 'm1', instanceId: 'i1', contextLength: 8192 }) },
    gate: new ModelGate(),
    guided: store,
    holds: (owner, f) => novel.ownersOf(f).includes(owner),
    emit: () => undefined
  })
  const events: GuidedSceneChange[] = []
  const crash: { at: ApprovePoint | null } = { at: null }
  const jobs = new Map<string, GuidedSceneJob>()
  const h = guidedHandlers({
    sceneJob: (_f, id) => jobs.get(id) ?? null,
    novel,
    store,
    runs,
    emitScene: (c) => events.push(c),
    crashPoint: (p) => {
      if (crash.at === p) throw new Error(`crash at ${p}`)
    },
    ...(opts.recorder ? { recorder: opts.recorder } : {})
  })
  const callAs = <T>(owner: string, channel: keyof typeof h, ...args: unknown[]): Promise<T> => h[channel](owner, ...args) as Promise<T>
  const call = <T>(channel: keyof typeof h, ...args: unknown[]): Promise<T> => callAs<T>('window', channel, ...args)
  return { novel, store, busy, events, crash, jobs, h, call, callAs }
}

/** A project "Lantern" with two chapters: c1 (scenes A, B), c2 (scene C); scene A's file holds some words. */
export async function project(opts: { recorder?: GuidedRecorder } = {}) {
  const base = mkdtempSync(join(tmpdir(), 'guided-s3-'))
  dirs.push(base)
  const w = wire(base, opts)
  let st = await w.novel.createProject('Lantern')
  const folder = st.folder
  const c1 = st.outline.chapters[0].id
  st = await w.novel.outlinePatch(folder, [
    { op: 'addScene', chapterId: c1, sceneId: 's-bbbbbbbbb', title: 'B', index: null },
    { op: 'addChapter', chapterId: 'c-two222222', sceneId: 's-ccccccccc', title: 'Two', index: null }
  ])
  const A = st.outline.chapters[0].scenes[0]
  const B = st.outline.chapters[0].scenes[1]
  const C = st.outline.chapters[1].scenes[0]
  const fileOf = (s: { file: string }): string => join(folder, 'manuscript', s.file)
  writeFileSync(fileOf(A), 'Mara rowed out at dawn.\n')
  const hashOf = (s: { file: string }): string => (existsSync(fileOf(s)) ? sha256(readFileSync(fileOf(s))) : '')
  const sceneDir = (id: string): string => join(folder, ...sceneFolderPath(id).split('/'))
  return { base, folder, w, c1, c2: 'c-two222222', A, B, C, fileOf, hashOf, sceneDir }
}
export type Project = Awaited<ReturnType<typeof project>>

/** Seeds a scene in review with one finished version (written through the real scene step). */
export async function seedReview(p: Project, sceneId: string, text: string, opts: { fileBase?: string | null; planSaved?: boolean } = {}): Promise<{ versionId: string; textHash: string }> {
  const versionId = newGuidedId('v')
  const textHash = guidedTextHash(text)
  await p.w.store.scene(p.folder, sceneId, async (tx) => {
    const now = tx.now()
    await tx.writeVersion(versionId, text)
    const meta: GuidedVersionMeta = { id: versionId, from: 'draft', parent: null, planId: null, note: '', modelId: 'm1', at: now, finish: 'done', words: wordCount(text), textHash, beats: null }
    const ix: GuidedSceneIndex = { ...newSceneIndex(sceneId, 'review', now), versions: [meta], activeVersion: versionId, fileBase: opts.fileBase === undefined ? null : opts.fileBase }
    await tx.writeIndex(ix)
  })
  return { versionId, textHash }
}

/** The scene's index.json as on disk. */
export function indexOf(p: Project, sceneId: string): GuidedSceneIndex {
  return JSON.parse(readFileSync(join(p.sceneDir(sceneId), 'index.json'), 'utf8')) as GuidedSceneIndex
}
