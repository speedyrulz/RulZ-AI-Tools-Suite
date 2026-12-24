// The window's "Run my app" button: a late answer must not bring back what an event has already replaced.
import { afterEach, describe, expect, it, vi } from 'vitest'

const PROJECT = 'C:\\p'
interface Run {
  running: boolean
}
interface Store {
  run: Run | null
  open: (path: string) => Promise<unknown>
  startRun: () => Promise<void>
}

afterEach(() => {
  vi.unstubAllGlobals()
  vi.resetModules()
})

async function open(): Promise<{ store: () => Store; tell: (run: Run) => void; answer: (run: Run) => void }> {
  vi.resetModules()
  const listeners = new Map<string, (p: unknown) => void>()
  let answer!: (run: Run) => void
  const state = {
    project: { path: PROJECT, name: 'p', lastOpened: 1 },
    timeline: [], tasks: [], running: false, prompt: null, notes: [], runCommand: null, memory: '', context: null
  }
  vi.stubGlobal('window', {
    rulz: {
      invoke: (channel: string) =>
        channel === 'run:start' ? new Promise<Run>((r) => (answer = r)) : Promise.resolve(channel === 'projects:open' ? state : channel === 'run:state' ? { running: false } : null),
      on: (channel: string, fn: (p: unknown) => void) => (listeners.set(channel, fn), () => undefined)
    }
  })
  // Through a variable: the renderer's code is typechecked with its own settings, not the tests'.
  const modulePath = '../src/renderer/src/stores/workspace'
  const { useWorkspace } = (await import(modulePath)) as { useWorkspace: { getState: () => Store } }
  await useWorkspace.getState().open(PROJECT)
  await vi.waitFor(() => expect(useWorkspace.getState().run).toEqual({ running: false }))
  return {
    store: () => useWorkspace.getState(),
    tell: (run) => listeners.get('run:event')!({ type: 'state', projectPath: PROJECT, state: run }),
    answer: (run) => answer(run)
  }
}

describe('the answer to "Run my app"', () => {
  it('is shown when nothing newer was told', async () => {
    const w = await open()
    const started = w.store().startRun()
    w.answer({ running: true })
    await started
    expect(w.store().run).toEqual({ running: true })
  })

  it('does not bring back an app that has ended before the answer came', async () => {
    const w = await open()
    const started = w.store().startRun()
    w.tell({ running: true })
    w.tell({ running: false })
    w.answer({ running: true })
    await started
    expect(w.store().run).toEqual({ running: false })
  })
})
