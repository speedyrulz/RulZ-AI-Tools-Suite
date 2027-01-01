// The command line, the pipe and the whole app together: what several programs and the person do at the same time.
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import { run } from '../../src/cli/run'
import { CommandPipe } from '../../src/main/commandPipe'
import { clip, fakeView, later, release, startApp, type TestApp, until } from './helpers'

vi.mock('../../src/main/files', async (load) => ({ ...(await load<typeof import('../../src/main/files')>()), freeBytes: async () => 500e9 }))

const HERE = { state: 'ready', missing: [], hdr: [], taomate: [] }

interface Ran {
  code: number
  rows: any[]
  err: string
}

async function withPipe(how: Record<string, unknown> = {}): Promise<{ a: TestApp; cli: (...words: string[]) => Promise<Ran> }> {
  const a = await startApp({ how: { models: HERE, ...how } })
  const dataDir = join(a.root, 'data')
  const pipe = new CommandPipe({ dataDir, run: (given) => a.app.commands.run(given) })
  await pipe.start()
  later(() => pipe.close())
  const cli = async (...words: string[]): Promise<Ran> => {
    let [out, err] = ['', '']
    const code = await run([...words, '--json'], {
      cwd: join(a.root, 'clips'), dataDir, version: '1', program: 'x', startApp: () => Promise.reject(new Error('It runs.')), out: (t) => void (out += t), err: (t) => void (err += t),
      terminal: false, columns: () => 80, signal: new AbortController().signal, lookMs: 5
    })
    return { code, err, rows: out.split('\n').filter(Boolean).map((l) => JSON.parse(l)) }
  }
  for (const name of ['a.mp4', 'b.mp4', 'c.mp4']) clip(a.root, name)
  return { a, cli }
}

describe('a row of files', () => {
  it('works, and each file is the one that was asked for', async () => {
    const { a, cli } = await withPipe()
    const r = await cli('render', 'a.mp4', 'b.mp4', '--size', '2k')
    expect(r).toMatchObject({ code: 0, rows: [{ ok: true, value: { file: 'a.mp4' } }, { ok: true, value: { file: 'b.mp4' } }, { done: 2, failed: 0, notStarted: 0 }] })
    expect(a.toWindow.filter((c) => c.cmd === 'set')).toHaveLength(2)
  })

  it('never reports the render of another one as its own', async () => {
    const { a, cli } = await withPipe({ job: 'hang' })
    const both = [cli('render', 'a.mp4', 'c.mp4', '--size', '2k'), cli('render', 'b.mp4', '--size', 'fullhd')]
    // One of them gives way at once; the other one renders its own file until it is stopped.
    const first = await Promise.race(both)
    expect(first.code).toBe(1)
    expect(first.rows[0]).toMatchObject({ ok: false, message: expect.stringMatching(/another one was opened|running already|about to begin/) })
    const file = await until(() => a.state().job?.sourceName)
    expect((await cli('stop')).code).toBe(0)
    const rows = (await Promise.all(both)).flatMap((r) => r.rows).filter((r) => r.file)
    expect(rows.map((r) => r.ok)).not.toContain(true)
    expect(rows.find((r) => /was stopped/.test(r.message)).file.endsWith(file)).toBe(true)
    expect(rows.some((r) => r.file.endsWith('c.mp4'))).toBe(false)
  })

  it('leaves alone what the person opened in between', async () => {
    const { a, cli } = await withPipe()
    a.window.does = async (command, state) => {
      if (command.cmd === 'show' && a.state().source?.info.name === 'a.mp4' && !a.state().opening) await a.call('openDropped', clip(a.root, 'mine.mp4'))
      return fakeView(command, state)
    }
    const r = await cli('render', 'a.mp4', 'b.mp4', '--size', '2k', '--skin')
    expect(r.code).toBe(1)
    expect(r.rows).toMatchObject([{ ok: false, message: expect.stringMatching(/another one was opened/) }, { done: 0, failed: 1, notStarted: 1 }])
    expect(a.toWindow.some((c) => c.cmd === 'set' || c.cmd === 'skin')).toBe(false)
    expect(a.state()).toMatchObject({ job: null, source: { info: { name: 'mine.mp4' } } })
  })

  it('ends with a stop while the models are looked for, and while a file is opened', async () => {
    for (const [how, when] of [
      [{ modelMs: 150 }, (a: TestApp) => a.state().engine.busy],
      [{ hold: true }, (a: TestApp) => a.state().source?.looking]
    ] as const) {
      const { a, cli } = await withPipe(how)
      const mine = cli('render', 'a.mp4', 'b.mp4')
      await until(() => when(a))
      expect((await cli('stop')).code).toBe(0)
      release(a)
      const r = await mine
      expect(r.rows).toMatchObject([{ ok: false, message: 'The render was stopped before it began.' }, { done: 0, failed: 1, notStarted: 1 }])
      expect([r.code, a.state().job]).toEqual([1, null])
    }
  })

  it('ends at the first file when the models are missing', async () => {
    const { a, cli } = await withPipe({ models: null })
    const r = await cli('render', '*.mp4')
    expect(r.rows).toMatchObject([{ ok: false, message: expect.stringMatching(/--download/) }, { done: 0, failed: 1, notStarted: 2 }])
    expect(a.state().source?.info.name).toBe('a.mp4')
  })

  it('can render the same project file again after its own change, when that is allowed', async () => {
    const { a, cli } = await withPipe()
    await cli('open', 'a.mp4')
    const file = join(a.root, 'clips', 'p.rulzupscale')
    await cli('save-project', file)
    // What `skin` does in the window.
    a.window.does = async (command, state) => {
      if (command.cmd === 'skin') await a.call('saveProject', { ...a.state().source!.project, skin: { ...a.state().source!.project.skin, on: true } })
      return fakeView(command, state)
    }
    expect((await cli('render', file, '--skin')).code).toBe(0)
    expect((await cli('render', file, '--skin')).rows[0].message).toMatch(/Real skin\. Replace it\? Allow that with replace \(--replace/)
    expect((await cli('render', file, '--skin', '--replace')).code).toBe(0)
  })
})
