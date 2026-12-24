/// <reference lib="dom" />
// Small window stores with a fake IPC: late answers, a search changed before "Load more", an update check that could not
// read anything, and read-aloud audio that does not play.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { DatasetRun } from '@shared/dataset'

const h = vi.hoisted(() => ({
  toast: Object.assign(vi.fn(), { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() }),
  invoke: vi.fn(),
  listeners: new Map<string, (p: unknown) => void>()
}))
vi.mock('sonner', () => ({ toast: h.toast }))
vi.mock('../src/renderer/src/lib/api', () => ({
  invoke: (...a: unknown[]) => h.invoke(...a),
  on: (channel: string, fn: (p: unknown) => void) => {
    h.listeners.set(channel, fn)
    return () => undefined
  },
  errorMessage: (e: unknown) => (e instanceof Error ? e.message : String(e))
}))

beforeEach(() => {
  vi.resetModules()
  h.invoke.mockReset()
  h.listeners.clear()
  for (const f of [h.toast, h.toast.error, h.toast.message, h.toast.success, h.toast.warning]) f.mockClear()
})

describe('window stores', () => {
  it('model updates: a check that could read no repository does not say every model is the newest', async () => {
    const { useModelUpdates } = await import('../src/renderer/src/stores/modelUpdates')
    h.invoke.mockResolvedValue({ models: [{ modelId: 'm1', repo: 'a/b', state: 'unknown', files: [], error: 'Hugging Face could not be reached.' }], skipped: 0, checkedAt: 1, running: false })
    await useModelUpdates.getState().check()
    const said = [h.toast, h.toast.error, h.toast.message, h.toast.success, h.toast.warning].flatMap((f) => f.mock.calls.map((c) => String(c[0])))
    expect(said).toEqual(['1 model could not be checked.'])
    h.toast.warning.mockClear()
    h.invoke.mockResolvedValue({ models: [{ state: 'updated' }, { state: 'unknown' }, { state: 'unknown' }, { state: 'current' }], skipped: 0, checkedAt: 1, running: false })
    await useModelUpdates.getState().check()
    expect(h.toast.warning.mock.calls[0][0]).toBe('1 model has a newer version on Hugging Face. 2 models could not be checked.')
    h.invoke.mockResolvedValue({ models: [{ state: 'current' }], skipped: 0, checkedAt: 1, running: false })
    await useModelUpdates.getState().check()
    expect(h.toast.success.mock.calls).toEqual([['Every model is the newest version.']])
  })

  it('dataset runs: opening a second run is not undone by the late answer of the first', async () => {
    const { useDataset } = await import('../src/renderer/src/stores/dataset')
    const answers = new Map<string, (r: DatasetRun) => void>()
    h.invoke.mockImplementation((_c: string, id: string) => new Promise((r) => answers.set(id, r)))
    const a = useDataset.getState().open('a')
    const b = useDataset.getState().open('b')
    answers.get('b')!({ id: 'b' } as DatasetRun)
    await b
    answers.get('a')!({ id: 'a' } as DatasetRun)
    await a
    expect(useDataset.getState().run?.id).toBe('b')
    // The same for New run.
    const again = useDataset.getState().open('a')
    await useDataset.getState().open(null)
    answers.get('a')!({ id: 'a' } as DatasetRun)
    await again
    expect(useDataset.getState().run).toBeNull()
  })

  it('discover: Load more goes on with the search the list came from, not with text typed since', async () => {
    const { useDiscover } = await import('../src/renderer/src/stores/discover')
    h.invoke.mockResolvedValue({ repos: [{ id: 'x/qwen' }], nextCursor: 'CURSOR' })
    useDiscover.getState().setQuery('qwen')
    await useDiscover.getState().search()
    useDiscover.getState().setQuery('llama')
    await useDiscover.getState().search(true)
    expect(h.invoke.mock.calls.at(-1)![1]).toMatchObject({ query: 'qwen', cursor: 'CURSOR' })
  })

  it('read aloud: a part that cannot be played does not make the next two play over each other', async () => {
    const playing: { onended: (() => void) | null }[] = []
    let made = 0
    class FakeAudio {
      onended: (() => void) | null = null
      onerror: (() => void) | null = null
      play(): Promise<void> {
        // As Chromium with audio it cannot decode: the error event, and play() rejects.
        if (made++ === 0) {
          return Promise.resolve().then(() => {
            this.onerror?.()
            throw new Error('NotSupportedError')
          })
        }
        playing.push(this)
        return Promise.resolve()
      }
      pause(): void {
        // Nothing to stop.
      }
    }
    vi.stubGlobal('Audio', FakeAudio)
    try {
      const { useVoice } = await import('../src/renderer/src/stores/voice')
      h.invoke.mockImplementation((channel: string) => (channel === 'voice:speak' ? new Promise(() => undefined) : Promise.resolve()))
      void useVoice.getState().speak('m', 'text')
      await Promise.resolve()
      for (let part = 0; part < 3; part++) h.listeners.get('voice:audio')!({ id: 'm', part, wav: new Uint8Array(4), last: part === 2 })
      await new Promise((r) => setTimeout(r, 10))
      expect(playing).toHaveLength(1)
      playing[0].onended?.()
      expect(playing).toHaveLength(2)
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it('read aloud: stopping and at once restarting a message plays the second reading', async () => {
    const played: unknown[] = []
    vi.stubGlobal('Audio', class {
      play(): Promise<void> {
        played.push(this)
        return Promise.resolve()
      }
      pause(): void {
        // Nothing to stop.
      }
    })
    try {
      const { useVoice } = await import('../src/renderer/src/stores/voice')
      const answers: { resolve: (r: unknown) => void; reject: (e: Error) => void }[] = []
      h.invoke.mockImplementation((channel: string) => (channel === 'voice:speak' ? new Promise((resolve, reject) => answers.push({ resolve, reject })) : Promise.resolve()))
      const again = (): void => {
        useVoice.getState().stop()
        void useVoice.getState().speak('again', 'text')
      }
      void useVoice.getState().speak('again', 'text')
      again()
      again()
      // The stopped readings end only now, one as done and one with an error.
      answers[0].resolve({ ok: true })
      answers[1].reject(new Error('stopped'))
      await new Promise((r) => setTimeout(r, 0))
      expect(useVoice.getState()).toMatchObject({ speakingId: 'again', preparing: true })
      h.listeners.get('voice:audio')!({ id: 'again', part: 0, wav: new Uint8Array(4), last: true })
      expect(played).toHaveLength(1)
      useVoice.getState().stop()
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it.each(['wbench:list', 'wbench:prompts'])('writing benchmark: prompts are not saved over a file that was not read (%s fails)', async (bad) => {
    vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
    vi.stubGlobal('window', { matchMedia: () => ({ matches: false, addEventListener: () => undefined }) })
    try {
      const { useWbench } = await import('../src/renderer/src/stores/wbench')
      h.invoke.mockImplementation((channel: string) => (channel === bad ? Promise.reject(new Error('locked')) : Promise.resolve([])))
      await useWbench.getState().init()
      expect(await useWbench.getState().savePrompts([{ id: 'p', title: 'P', text: 'A scene.', builtin: false }])).toBe(false)
      expect(h.invoke.mock.calls.map((c) => c[0])).not.toContain('wbench:savePrompts')
    } finally {
      vi.unstubAllGlobals()
    }
  })
})
