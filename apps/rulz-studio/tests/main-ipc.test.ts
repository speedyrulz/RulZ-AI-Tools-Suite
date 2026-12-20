import { describe, expect, it, vi } from 'vitest'
import { createHandlers, registerIpc, type IpcDeps } from '../src/main/ipc'

function makeDeps() {
  const calls: Record<string, unknown[][]> = {}
  const spy = (name: string, ret: unknown = undefined) =>
    vi.fn((...a: unknown[]) => {
      ;(calls[name] ??= []).push(a)
      return ret
    })
  const item = { id: 'j-1', file: 'C:/lib/a.png', server: { id: 'launcher:x', url: 'http://srv' } }
  const deps = {
    servers: { list: spy('s.list', []), config: vi.fn(() => ({ url: 'http://127.0.0.1:1' })), addManual: spy('addManual', []), removeManual: spy('rm', []), setEnabled: spy('en', []) },
    promptHelper: { status: spy('ph.status', Promise.resolve({ state: 'running', models: [], message: '' })), run: spy('ph.run', Promise.resolve({ prompts: ['x'] })), cancel: spy('ph.cancel') },
    scheduler: { submit: spy('submit', { batchId: 'b', jobIds: [] }), submitJobs: spy('submitJobs', { batchId: 'b', jobIds: [] }), cancel: spy('cancel'), status: () => [{ id: 'launcher:x', online: true }], refresh: async () => [] },
    recipes: { list: () => [] },
    models: { list: spy('m.list', []), loras: spy('m.loras', []), check: spy('m.check', []), forgetLoras: () => undefined },
    loras: { setTriggers: spy('triggers', {}) },
    library: {
      get: (id: string) => (id === 'j-1' ? item : null), query: spy('q', { items: [], total: 0 }), setRating: spy('rate'),
      setTags: spy('tags'), trash: spy('trash'), filePath: (id: string) => (id === 'j-1' ? 'C:/lib/a.png' : null), rebuild: spy('rebuild')
    },
    handoff: { openInComfy: spy('openInComfy'), imageGrid: spy('grid') },
    inputs: {
      add: spy('in.add', Promise.resolve({ ref: 'input:x' })),
      addFile: spy('in.addFile', Promise.resolve({ ref: 'input:y' })),
      info: spy('in.info', null),
      libraryChanged: spy('in.changed')
    },
    settings: { get: () => ({ theme: 'dark' }), set: spy('set', {}) },
    version: '0.1.0',
    chooseDirectory: async () => 'D:/new',
    chooseInputFile: async (): Promise<string | null> => 'D:/pics/a.jpg',
    openExternal: spy('open'),
    serverUrls: () => ['http://127.0.0.1:8188'],
    revealFile: spy('reveal'),
    serversChanged: spy('changed')
  }
  return { deps, calls, h: createHandlers(deps as unknown as IpcDeps) }
}

const settings = { recipeId: 'r', recipeVersion: 1, variantId: 'v', values: { prompt: 'cat', seed: 5 }, models: { diffusion: 'a.safetensors' }, loras: [] }
const batch = { settings, count: 4, seedMode: 'random', gpu: 'both' }

describe('ipc validation: prompt helper (M5)', () => {
  const good = { id: 'req-1', action: 'expand', prompt: 'a cat', kind: 'image' }
  it('passes a good request on and refuses bad ones', () => {
    const { h, calls } = makeDeps()
    h['promptHelper.run'](good)
    h['promptHelper.run']({ ...good, action: 'variations', count: 8, style: 'likes sentences', kind: 'video' })
    expect(calls['ph.run']).toHaveLength(2)
    for (const bad of [
      null, 'str', { ...good, action: 'delete' }, { ...good, prompt: '' }, { ...good, prompt: 'x'.repeat(100000) },
      { ...good, id: '' }, { ...good, id: 'a b' }, { ...good, id: '../x' }, { ...good, kind: 'audio' },
      { ...good, action: 'variations' }, { ...good, action: 'variations', count: 1 }, { ...good, action: 'variations', count: 9 },
      { ...good, action: 'variations', count: 2.5 }, { ...good, style: 5 }
    ]) expect(() => h['promptHelper.run'](bad), JSON.stringify(bad)).toThrow()
    expect(calls['ph.run']).toHaveLength(2)
  })
  it('takes only a request id for cancel', () => {
    const { h, calls } = makeDeps()
    h['promptHelper.cancel']('req-1')
    expect(() => h['promptHelper.cancel'](7)).toThrow()
    expect(calls['ph.cancel']).toHaveLength(1)
  })
  it('changes the helper address and model through settings, only with a plain http(s) address', () => {
    const { h, calls } = makeDeps()
    h['settings.set']({ promptHelper: { url: 'http://127.0.0.1:1234/', model: ' m1 ' } })
    expect(calls.set[0][0]).toEqual({ promptHelper: { url: 'http://127.0.0.1:1234', model: 'm1' } })
    for (const url of ['file:///c:/x', 'ftp://h', 'http://user:pw@h:1', 'http://h:1/?q=1', 'javascript:alert(1)', '', 'not a url', 5]) {
      expect(() => h['settings.set']({ promptHelper: { url, model: '' } }), String(url)).toThrow()
    }
    expect(calls.set).toHaveLength(1)
  })
  it('queues a list of 1 to 64 prompts as one batch', () => {
    const { h, calls } = makeDeps()
    const job = { settings }
    h['queue.submitList']({ jobs: [job, job], gpu: 'both' })
    expect(calls.submitJobs).toHaveLength(1)
    for (const bad of [
      { jobs: [], gpu: 'both' }, { jobs: Array(65).fill(job), gpu: 'both' }, { jobs: [job], gpu: 'evil' }, { jobs: [{ settings: { ...settings, models: { diffusion: '../x' } } }], gpu: 'both' }, null
    ]) expect(() => h['queue.submitList'](bad)).toThrow()
    expect(calls.submitJobs).toHaveLength(1)
  })
  it('carries a valid sourceItemId into the batch and refuses a bad one', () => {
    const { h, calls } = makeDeps()
    h['queue.submitList']({ jobs: [{ settings }], gpu: 'both', sourceItemId: 'j-1' })
    expect((calls.submitJobs[0][0] as { sourceItemId?: string }).sourceItemId).toBe('j-1')
    h['queue.submitList']({ jobs: [{ settings }], gpu: 'both' })
    expect('sourceItemId' in (calls.submitJobs[1][0] as object)).toBe(false)
    expect(() => h['queue.submitList']({ jobs: [{ settings }], gpu: 'both', sourceItemId: '../x' })).toThrow()
    expect(() => h['queue.submitList']({ jobs: [{ settings }], gpu: 'both', sourceItemId: 5 })).toThrow()
  })
})

describe('ipc validation', () => {
  it('accepts a good batch and refuses bad ones', () => {
    const { h, calls } = makeDeps()
    h['queue.submit'](batch)
    expect(calls.submit).toHaveLength(1)
    for (const bad of [
      { ...batch, count: 0 }, { ...batch, count: 65 }, { ...batch, count: 1.5 }, { ...batch, seedMode: 'x' },
      { ...batch, gpu: 'evil' }, { ...batch, settings: { ...settings, values: { bogus: 1 } } },
      { ...batch, settings: { ...settings, values: { seed: NaN } } },
      { ...batch, settings: { ...settings, models: { diffusion: '../../etc/passwd' } } },
      { ...batch, settings: { ...settings, models: { diffusion: 'C:/x.safetensors' } } },
      { ...batch, settings: { ...settings, loras: [{ file: 'a', strength: 'high', triggers: [] }] } },
      null, 'str'
    ]) expect(() => h['queue.submit'](bad)).toThrow()
    expect(calls.submit).toHaveLength(1)
  })

  it('passes edit settings and the source picture through, and refuses refs that are not stored pictures', () => {
    const { h, calls } = makeDeps()
    const ref = 'input:' + 'a'.repeat(64)
    const edit = {
      ...batch,
      sourceItemId: 'j-1',
      settings: { ...settings, values: { prompt: 'cat', seed: 5, image: ref, mask: '', denoise: 0.6, maskGrow: 8, maskBlend: 32 } }
    }
    h['queue.submit'](edit)
    const sent = calls.submit[0][0] as { sourceItemId?: string; settings: { values: Record<string, unknown> } }
    expect(sent.sourceItemId).toBe('j-1')
    expect(sent.settings.values).toMatchObject({ image: ref, mask: '', denoise: 0.6, maskGrow: 8, maskBlend: 32 })
    for (const bad of ['C:/x.png', '../a.png', 'input:' + 'A'.repeat(64), 5]) {
      expect(() => h['queue.submit']({ ...edit, settings: { ...edit.settings, values: { image: bad } } })).toThrow()
    }
    expect(() => h['queue.submit']({ ...edit, sourceItemId: '../x' })).toThrow()
    expect(calls.submit).toHaveLength(1)
  })

  it('checks ids, ratings and lists', () => {
    const { h } = makeDeps()
    expect(() => h['queue.cancel']('../x')).toThrow()
    expect(() => h['queue.cancel'](5)).toThrow()
    expect(() => h['library.setRating']('j-1', 6)).toThrow()
    expect(() => h['library.setRating']('j-1', 2.5)).toThrow()
    expect(() => h['library.setTags']('j-1', [1])).toThrow()
    expect(() => h['library.trash']([])).toThrow()
    expect(() => h['library.trash'](['a/b'])).toThrow()
    expect(() => h['library.query']({ limit: 100000 })).toThrow()
    expect(() => h['library.query']({ sort: 'random' })).toThrow()
    expect(() => h['models.list']('../etc')).toThrow()
    expect(() => h['models.list']('loras', 'http://x')).toThrow()
    h['models.list']('loras', 'launcher:x')
    expect(() => h['servers.setEnabled']('manual:http://a', 'yes')).toThrow()
  })

  it('opens only http(s) addresses and only known pictures', async () => {
    const { h, calls } = makeDeps()
    expect(() => h['app.openExternal']('file:///C:/Windows/System32/calc.exe')).toThrow()
    expect(() => h['app.openExternal']('javascript:alert(1)')).toThrow()
    expect(() => h['app.openExternal']('https://example.com')).toThrow()
    expect(() => h['app.openExternal']('https://github.com/speedyrulz-evil/x')).toThrow()
    expect(() => h['app.openExternal']('http://127.0.0.1:8188.evil.example/')).toThrow()
    await h['app.openExternal']('http://127.0.0.1:8188/queue')
    await h['app.openExternal']('https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki')
    expect(calls.open).toHaveLength(2)
    expect(() => h['library.reveal']('nope')).toThrow(/not in the library/)
    h['library.reveal']('j-1')
    expect(calls.reveal[0]).toEqual(['C:/lib/a.png'])
  })

  it('restricts which settings the renderer can change', async () => {
    const { h, calls } = makeDeps()
    for (const bad of [{ clientId: 'x' }, { libraryDir: 'C:/' }, { manualServers: [] }, { theme: 'blue' }, { ramMarginGiB: -1 }, 5]) {
      expect(() => h['settings.set'](bad)).toThrow()
    }
    h['settings.set']({ theme: 'light', ramMarginGiB: 8 })
    expect(calls.set[0]).toEqual([{ theme: 'light', ramMarginGiB: 8 }])
    await h['settings.chooseLibraryDir']()
    expect(calls.set[1]).toEqual([{ libraryDir: 'D:/new' }])
    expect(calls.rebuild).toHaveLength(1)
    expect(calls['in.changed']).toHaveLength(1) // the copy of stored inputs starts when the folder is saved
  })

  it('goes back to the old library folder when the rebuild fails', async () => {
    const { h, deps, calls } = makeDeps()
    deps.library.rebuild = vi.fn().mockRejectedValueOnce(new Error('disk gone')).mockResolvedValue({ items: 0, skipped: [] })
    deps.settings.get = () => ({ libraryDir: 'C:/old' }) as never
    await expect(h['settings.chooseLibraryDir']()).rejects.toThrow(/old one is kept.*disk gone/)
    expect(calls.set).toEqual([[{ libraryDir: 'D:/new' }], [{ libraryDir: 'C:/old' }]])
    expect(deps.library.rebuild).toHaveBeenCalledTimes(2)
  })

  it('opens in ComfyUI on the server that made the picture', async () => {
    const { h, calls } = makeDeps()
    await h['handoff.openInComfy']('j-1')
    expect(calls.openInComfy[0][1]).toBe('http://127.0.0.1:1')
    await expect(h['handoff.openInComfy']('zzz')).rejects.toThrow()
  })

  it('opens ComfyUI on a rental only for a picture of that rental, and never at the address of one that is gone', async () => {
    const { deps, calls } = makeDeps()
    const rentalUrl = 'http://127.0.0.1:50123'
    const status = [{ id: 'rental:rulz-studio-00000001', online: true }]
    const configs: Record<string, { url: string }> = { 'rental:rulz-studio-00000001': { url: rentalUrl } }
    let serverId = 'manual:http://gone:1'
    const d = {
      ...deps,
      library: { ...deps.library, get: () => ({ id: 'j-1', server: { id: serverId, url: 'http://127.0.0.1:9' } }) },
      scheduler: { ...deps.scheduler, status: () => status },
      servers: { ...deps.servers, config: (id: string) => configs[id] }
    }
    const h = createHandlers(d as unknown as IpcDeps)
    await h['handoff.openInComfy']('j-1')
    expect(calls.openInComfy[0][1]).toBe('http://127.0.0.1:9')
    serverId = 'rental:rulz-studio-00000001'
    await h['handoff.openInComfy']('j-1')
    expect(calls.openInComfy[1][1]).toBe(rentalUrl)
    serverId = 'rental:rulz-studio-00000002'
    await expect(h['handoff.openInComfy']('j-1')).rejects.toThrow(/rental that is gone/)
    expect(calls.openInComfy).toHaveLength(2)
  })

  it('checks the input calls', async () => {
    const { h, deps, calls } = makeDeps()
    const bytes = new Uint8Array([1, 2, 3])
    for (const bad of ['mask ', 'other', 5, undefined, null]) expect(() => h['inputs.add'](bytes, bad)).toThrow(/image or mask/)
    for (const bad of ['abc', [1, 2], null, { length: 3 }]) expect(() => h['inputs.add'](bad, 'image')).toThrow(/PNG bytes/)
    expect(calls['in.add']).toBeUndefined()
    await h['inputs.add'](bytes, 'mask')
    expect(calls['in.add'][0]).toEqual([bytes, 'mask'])
    expect(() => h['inputs.info'](5)).toThrow()
    h['inputs.info']('input:../x')
    expect(calls['in.info'][0]).toEqual(['input:../x']) // the store answers null for a bad reference

    await h['inputs.fromItem']('j-1')
    expect(calls['in.addFile'][0]).toEqual(['C:/lib/a.png', 'image'])
    expect(() => h['inputs.fromItem']('zzz')).toThrow(/not in the library/)
    expect(() => h['inputs.fromItem']('../x')).toThrow()

    await h['inputs.pickFile']()
    expect(calls['in.addFile'][1]).toEqual(['D:/pics/a.jpg', 'image'])
    deps.chooseInputFile = async () => null
    expect(await h['inputs.pickFile']()).toBeNull()
    expect(calls['in.addFile']).toHaveLength(2)
  })

  it('registers every handler as studio:<name> and passes the arguments, not the event', async () => {
    const { h } = makeDeps()
    const reg = new Map<string, (e: unknown, ...a: unknown[]) => unknown>()
    let ok = true
    registerIpc({ handle: (c, f) => void reg.set(c, f) }, h, () => ok)
    expect(reg.has('studio:queue.submit')).toBe(true)
    expect(reg.size).toBe(Object.keys(h).length)
    expect(await reg.get('studio:app.version')!({ sender: 1 })).toBe('0.1.0')
    ok = false
    expect(() => reg.get('studio:app.version')!({})).toThrow(/did not come from/)
    const names = [...reg.keys()].map((c) => c.replace('studio:', ''))
    for (const n of ['servers.list', 'recipes.check', 'models.setTriggers', 'queue.clearFinished', 'library.rebuildIndex', 'handoff.targets', 'inputs.fromItem', 'inputs.add', 'inputs.pickFile', 'inputs.info']) {
      expect(names).toContain(n)
    }
  })
})

describe('ipc: video (M4)', () => {
  it('takes the video settings (length, knots, the adapter file in a sub-folder) and the video kind filter', () => {
    const { h, calls } = makeDeps()
    const video = {
      ...batch,
      settings: {
        ...settings,
        values: { prompt: 'a gull', seed: 5, width: 1024, height: 1024, length: 124, knots: '1000, 750, 500, 250, 100, 40, 0', image: 'input:' + 'a'.repeat(64) },
        models: { diffusion: 'minimax_h3_ref2va_pruned_int8_convrot.safetensors', adapter: 'h3video/pika_h3_flex_ref2va_v1_bf16.safetensors' }
      }
    }
    h['queue.submit'](video)
    expect(calls.submit).toHaveLength(1)
    expect(() => h['queue.submit']({ ...video, settings: { ...video.settings, values: { ...video.settings.values, image: 'C:/x.png' } } })).toThrow()
    h['library.query']({ kind: 'video' })
    expect(calls.q[0]).toEqual([{ kind: 'video' }])
    expect(() => h['library.query']({ kind: 'movie' })).toThrow(/Unknown picture kind/)
  })

  it('refuses a video as the source of a stored picture', async () => {
    const { deps, h } = makeDeps()
    ;(deps.library as { filePath: (id: string) => string | null }).filePath = (id) => (id === 'v-1' ? 'C:/lib/clip.mp4' : null)
    await expect(Promise.resolve().then(() => h['inputs.fromItem']('v-1'))).rejects.toThrow(/video cannot be used as a picture/)
  })
})