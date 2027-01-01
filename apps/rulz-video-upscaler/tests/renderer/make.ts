// Things the tests start from: a video, a project, the app's state and an Api that writes down what it was asked.
import type { Command } from '@shared/commands'
import type { HelperState } from '@shared/helper'
import { NO_SKIN, NO_TAOMATE, type Answer, type Api, type AppState, type Box, type EngineState, type Job, type Known, type OpenSource, type Project, type Result, type SourceInfo } from '@shared/types'

export const info = (more: Partial<SourceInfo> = {}): SourceInfo => ({
  path: 'C:\\Videos\\clip.mp4', name: 'clip.mp4', kind: 'video', width: 1280, height: 720, frames: 144, fps: 24, start: 0, seconds: 6, counted: true, audio: true, hdr: false, playable: true, bytes: 2e6, stamp: 'clip-1', ...more
})

export const picture = (more: Partial<SourceInfo> = {}): SourceInfo => info({ name: 'photo.png', kind: 'image', frames: 1, fps: 0, seconds: 0, audio: false, stamp: 'photo-1', ...more })

export const project = (more: Partial<Project> = {}): Project => ({ stamp: 'clip-1', clock: { frames: 144, fps: 24, start: 0, counted: true }, mode: 'upscale', speed: 'fast', size: 'fullhd', how: 'one', faithful: true, cuts: [0, 60, 108], skipped: [], boxes: [], taomate: NO_TAOMATE, skin: NO_SKIN, ...more })

export const box = (more: Partial<Box> = {}): Box => ({ id: 'b1', name: 'Boat', text: '', photo: null, size: 0.25, trust: 1, moves: false, keys: { '0': [640, 360] }, ...more })

export const known = (more: Partial<Known> = {}): Known => ({ id: 'k1', kind: 'person', name: 'Ana', text: 'a woman in red', photo: { id: 'p1', name: 'ana.png', url: 'photo://p1' }, added: 1, ...more })

export const engine = (more: Partial<EngineState> = {}): EngineState => ({
  status: 'ready', source: 'app', folder: 'C:\\Engine\\wangp', version: '25.0', tested: true, problem: null, checks: [], gpus: [], install: null, outcome: null, models: 'ready', modelsMissing: [], hdrMissing: [], taomateMissing: [], taomateFits: true, running: false,
  busy: null, held: false, partsBytes: null, updateReady: false, ...more
})

export const source = (more: Partial<OpenSource> = {}): OpenSource => ({ info: info(), url: 'upscaler://clip', preview: 'none', looking: false, following: null, project: project(), turn: 1, revision: 1, opened: null, ...more })

export const job = (more: Partial<Job> = {}): Job => ({
  id: 'j1', state: 'running', stage: 'Rendering', detail: '', progress: 0.5, elapsed: 60, left: null, part: null, shot: null, download: null, kept: 0, error: null, sourceName: 'clip.mp4', sourceStamp: 'clip-1',
  mode: 'upscale', resultId: null, note: null, ...more
})

export const result = (more: Partial<Result> = {}): Result => ({
  id: 'r1', name: 'clip_fullhd.mp4', kind: 'video', mode: 'upscale', speed: 'fast', size: 'fullhd', width: 1920, height: 1088, hdr: false, faithful: true, skin: false, fps: 24, created: 0, seconds: 60,
  files: [{ name: 'clip_fullhd.mp4', path: 'C:\\Videos\\clip_fullhd.mp4', url: 'upscaler://r1', exists: true }], before: { name: 'clip.mp4', url: 'upscaler://clip', exists: true }, spots: [], thumb: null, note: null, ...more
})

export const helper = (more: Partial<HelperState> = {}): HelperState => ({
  setup: { server: 'ollama', url: 'http://127.0.0.1:11434/v1', model: 'qwen3:8b', sharesCard: true, agreed: null }, place: 'pc', hasKey: false, models: null, looking: false, busy: null, talk: [], card: null, problem: null, ...more
})

export const app = (more: Partial<AppState> = {}): AppState => ({
  seq: 1, version: '0.1.0', opening: null, source: source(), job: null, results: [], known: [], notice: null, engine: engine(),
  helper: helper({ setup: { server: null, url: '', model: '', sharesCard: true, agreed: null }, place: null, problem: { text: 'Set up the helper first.', fix: 'setup' } }),
  settings: { theme: 'dark', outputDir: 'C:\\Videos', engineDir: 'C:\\Engine', engineSource: 'app', ownWangp: null, extraModels: null, gpu: null, keepLoaded: 5, licences: { ltx: '2026-11-11', wangp: '2.0' }, h3Licence: null }, ...more
})

export interface FakeApi {
  api: Api
  /** Sends a command as main does, and gives what the window answers. */
  send(command: Command): Promise<Answer<unknown>>
  /** Every call in order: its name and what came with it. */
  calls: [string, ...unknown[]][]
  names(): string[]
  /** What a call answers. Without an entry it answers that it worked. */
  answers: Record<string, () => Promise<Answer<unknown>>>
  /** Sends a state as main does. */
  push(state: AppState): void
}

export function fakeApi(first: AppState): FakeApi {
  let state = first
  const listeners = new Set<(s: AppState) => void>()
  const calls: FakeApi['calls'] = []
  const answers: FakeApi['answers'] = {}
  let perform: Parameters<Api['onCommand']>[0] | null = null
  let ready = false
  const waiting: ((answer: Answer<unknown>) => void)[] = []
  const own = {
    state: () => Promise.resolve(state),
    onState: (listener: (s: AppState) => void) => {
      listeners.add(listener)
      return () => listeners.delete(listener)
    },
    onCommand: (listener: NonNullable<typeof perform>) => {
      perform = listener
      return () => { perform = null }
    },
    commandsReady: () => {
      ready = perform !== null
      return Promise.resolve({ ok: true, value: null })
    },
    commandDone: (id: number, answer: Answer<unknown>) => {
      calls.push(['commandDone', id])
      waiting[id]?.(answer)
      return Promise.resolve({ ok: true, value: null })
    }
  }
  const api = new Proxy(own as unknown as Api, {
    get: (target, name: string) =>
      name in target ? target[name as keyof Api] : (...args: unknown[]) => {
        calls.push([name, ...args])
        return answers[name]?.() ?? Promise.resolve({ ok: true, value: name === 'thumbs' ? (args[0] as number[]).map((f) => `t${f}`) : null })
      }
  })
  const send = (command: Command): Promise<Answer<unknown>> => new Promise((resolve, reject) => {
    if (!perform || !ready) return reject(new Error('The window does not listen.'))
    perform({ id: waiting.push(resolve) - 1, command })
  })
  return { api, send, calls, answers, names: () => calls.map((c) => c[0]), push: (s) => { state = s; listeners.forEach((l) => l(s)) } }
}

/** Lets everything that waits for an answer go on. */
export const settle = async (): Promise<void> => {
  for (let i = 0; i < 12; i++) await Promise.resolve()
}
