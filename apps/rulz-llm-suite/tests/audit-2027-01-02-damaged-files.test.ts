// The message about the app's own JSON files that could not be parsed.
import { beforeEach, expect, it, vi } from 'vitest'
import type { DamagedFile } from '@shared/ipc'

const h = vi.hoisted(() => ({ toast: { warning: vi.fn() } }))
vi.mock('sonner', () => ({ toast: h.toast }))

const bad = (name: string): DamagedFile => ({ path: `C:\\data\\${name}`, keptAs: `C:\\data\\${name}.corrupt-20270102T101500` })
let early: DamagedFile[] = []
let tell: (f: DamagedFile) => void = () => undefined
vi.stubGlobal('window', {
  rulz: {
    invoke: async (ch: string) => (ch === 'app:damagedFiles' ? early : null),
    on: (_ch: string, fn: (f: DamagedFile) => void) => {
      tell = fn
      return () => undefined
    }
  }
})

beforeEach(() => {
  vi.useFakeTimers()
  vi.resetModules()
  vi.clearAllMocks()
})

it('a file found before the window was ready is told once', async () => {
  early = [bad('settings.json')]
  const { watchDamagedFiles } = await import('../src/renderer/src/lib/damagedFiles')
  watchDamagedFiles()
  tell(early[0])
  await vi.advanceTimersByTimeAsync(1000)
  tell(early[0])
  await vi.advanceTimersByTimeAsync(1000)
  expect(h.toast.warning).toHaveBeenCalledTimes(1)
  const [title, opts] = h.toast.warning.mock.calls[0]
  expect(title).toBe('settings.json was damaged, so what was in it is not used.')
  expect(opts.description).toContain('settings.json.corrupt-20270102T101500')
  expect(opts.duration).toBeGreaterThan(30_000)
})

it('several files at once make one message, and a later one makes its own', async () => {
  early = [bad('a.json'), bad('b.json'), { path: 'C:\\data\\c.json', keptAs: null }]
  const { watchDamagedFiles } = await import('../src/renderer/src/lib/damagedFiles')
  watchDamagedFiles()
  await vi.advanceTimersByTimeAsync(1000)
  expect(h.toast.warning.mock.calls.map((c) => c[0])).toEqual(['3 files were damaged, so what was in them is not used.'])
  expect(h.toast.warning.mock.calls[0][1].description).toContain('c.json (no copy could be kept)')
  tell(bad('d.json'))
  await vi.advanceTimersByTimeAsync(1000)
  expect(h.toast.warning).toHaveBeenCalledTimes(2)
})
