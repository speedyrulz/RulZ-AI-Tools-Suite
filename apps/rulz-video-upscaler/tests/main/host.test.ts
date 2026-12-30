import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { EngineHost, type EngineExit, type EngineSpec, type HostDeps } from '../../src/main/engine/host'
import { fakeEngine, later, tempFolder, until } from './helpers'

function make(how: Record<string, unknown> = {}, deps: HostDeps = {}): { host: EngineHost; spec: EngineSpec; exits: EngineExit[] } {
  // First the folder: it is removed last. Windows removes no folder that a running program works in.
  const root = tempFolder()
  const host = new EngineHost({ spawn: fakeEngine(how), ...deps })
  later(() => host.kill())
  const exits: EngineExit[] = []
  host.on('exit', (e) => exits.push(e))
  return { host, exits, spec: { command: 'python', args: ['--work', join(root, 'w')], cwd: root, env: { PATH: process.env.PATH ?? '' } } }
}

describe('the engine process', () => {
  it('starts once for several callers and answers each request by its number', async () => {
    const { host, spec } = make()
    await Promise.all([host.ensure(spec), host.ensure(spec)])
    const texts = ['one', 'Größe 🎬\nnew line', 'x'.repeat(300_000)]
    const answers = await Promise.all(texts.map((text) => host.request('echo', { text })))
    expect(answers.map((a) => (a as { text: string }).text)).toEqual(texts)
    expect(host.log().filter((l) => l === 'WanGP says hello')).toHaveLength(1)
  })

  it("passes on the engine's own sentence, and turns silence into one", async () => {
    const { host, spec } = make()
    await host.ensure(spec)
    await expect(host.request('open', { path: '/broken.mp4' })).rejects.toMatchObject({ kind: 'user', message: 'Could not open broken.mp4.' })
    await expect(host.request('never', {}, 50)).rejects.toThrow(/did not answer in time/)
  })

  it('leaves by itself when its input closes, and starts again', async () => {
    const { host, spec, exits } = make()
    await host.ensure(spec)
    await host.close()
    expect(exits).toEqual([{ wanted: true, code: 0 }])
    expect(host.running).toBe(false)
    await expect(host.request('usage')).rejects.toThrow('The engine is not running.')
    await host.ensure(spec)
    expect(await host.request('usage')).toEqual({ bytes: 12345 })
  })

  it('is ended when it does not leave', async () => {
    const { host, spec, exits } = make({ stay: true }, { closeMs: 50 })
    await host.ensure(spec)
    await host.close()
    expect(exits).toMatchObject([{ wanted: true }])
    expect(host.running).toBe(false)
  })

  it('tells everyone who waits when it ends by itself', async () => {
    const { host, spec, exits } = make()
    await host.ensure(spec)
    const waiting = host.request('never', {}, null)
    waiting.catch(() => undefined)
    void host.request('exit', {}, null).catch(() => undefined)
    await expect(waiting).rejects.toThrow(/stopped unexpectedly/)
    expect(exits).toEqual([{ wanted: false, code: 7 }])
  })

  it('gives up on an engine that never says hello or speaks another protocol', async () => {
    const silent = make({ hello: 'none' }, { helloMs: 100 })
    await expect(silent.host.ensure(silent.spec)).rejects.toThrow(/did not start within 30 seconds/)
    await until(() => !silent.host.running)
    const other = make({ hello: 2 })
    await expect(other.host.ensure(other.spec)).rejects.toThrow(/do not fit together/)
  })

  it('says so when the program cannot be started', async () => {
    const host = new EngineHost()
    const spec = { command: join(tempFolder(), 'no-python.exe'), args: [], cwd: tempFolder(), env: {} }
    await expect(host.ensure(spec)).rejects.toThrow(/could not be started \(ENOENT\)/)
    expect(host.running).toBe(false)
  })

  it('is started anew for other settings, such as another card', async () => {
    const { host, spec, exits } = make()
    await host.ensure(spec)
    const other = { ...spec, env: { ...spec.env, CUDA_VISIBLE_DEVICES: '1' } }
    expect(host.runs(other)).toBe(false)
    await host.ensure(other)
    expect(host.runs(other)).toBe(true)
    expect(exits).toHaveLength(1)
  })

  it('starts nothing any more once the app closes', async () => {
    const { host, spec } = make()
    await host.ensure(spec)
    await host.dispose()
    await expect(host.ensure(spec)).rejects.toThrow('The app is closing.')
  })
})
