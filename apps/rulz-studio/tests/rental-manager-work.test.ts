// From a rented computer to one that renders: the setup, its interruptions, model files, the user's LoRAs, the
// connection, and that no key is ever written, shown, logged or sent to the rental.
import { mkdtempSync, readdirSync, readFileSync, rmSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { SshError } from '../src/main/rental/ssh'
import { fileId } from '../src/main/rental/setupScript'
import { FILES, GATED, HF_TOKEN, MINUTE, PLAIN, SECOND, VAST_KEY, World } from './rental-manager-world'

// Hours are played tick by tick.
vi.setConfig({ testTimeout: 120_000 })

let w: World
beforeEach(() => {
  w = new World()
  w.jobs = { open: 1, done: 0, missing: 0 }
})
afterEach(() => w.close())

const idOf = (f: { folder: string; name: string }): string => fileId(f.folder, f.name)
const model = { folder: 'diffusion_models', file: FILES.model.name }

describe('the setup', () => {
  it('installs and downloads at the same time, starts ComfyUI, and is ready once it answers', async () => {
    w.pc.installs = 'running'
    w.pc.downloads = () => 'running'
    w.pc.comfyAnswers = false
    await w.rented()
    await w.run(MINUTE)
    expect(await w.rental()).toMatchObject({ phase: 'installing', step: { bytesTotal: 21e9 } })
    expect(w.pc.links).toHaveLength(1)
    expect([...w.pc.links[0].keys()].sort()).toEqual([idOf(FILES.model), idOf(FILES.vae)].sort())
    expect(w.svc.files(w.id, [model])).toMatchObject({ state: 'wait' })
    expect(w.svc.server()).toBeUndefined()
    w.pc.install = 'done'
    w.pc.finish(FILES.vae)
    await w.run(10 * SECOND)
    expect(await w.rental()).toMatchObject({ phase: 'downloading', step: { text: 'Downloading the models', bytesDone: 1e9 } })
    w.pc.finish(FILES.model)
    await w.run(30 * SECOND)
    expect(await w.rental()).toMatchObject({ phase: 'downloading', step: { text: 'Starting ComfyUI' } })
    expect(w.svc.server()).toBeUndefined()
    w.pc.comfyAnswers = true
    await w.run(30 * SECOND)
    expect(await w.rental()).toMatchObject({ phase: 'ready', connected: true, step: null })
    expect(w.svc.server()).toEqual({ id: w.id, name: 'Rental RTX 5070 Ti', url: 'http://127.0.0.1:50001', source: 'rental', enabled: true, machineId: w.id })
    // 21 GB of models and the install at $0.002 for each GB, and the minutes since the rent.
    expect((await w.rental()).spentDollars).toBeCloseTo(0.062 + (0.3 * 130) / 3600, 2)
  })

  it('goes on where it was after a restart of Studio', async () => {
    w.pc.installs = 'running'
    w.pc.downloads = () => 'running'
    await w.rented()
    await w.run(MINUTE)
    await w.restart(5 * MINUTE)
    await w.run(MINUTE)
    expect((await w.rental()).phase).toBe('installing')
    expect(w.pc.installStarts()).toBe(1)
    expect(w.pc.links).toHaveLength(1)
    w.pc.install = 'done'
    w.pc.finish(FILES.model)
    w.pc.finish(FILES.vae)
    await w.run(MINUTE)
    expect(await w.rental()).toMatchObject({ phase: 'ready', connected: true })
    await w.restart()
    await w.run(MINUTE)
    expect(await w.rental()).toMatchObject({ phase: 'ready', connected: true })
    expect(w.pc.installStarts()).toBe(1)
    expect(w.vast.count('rent')).toBe(1)
  })

  it('stops after a second failed install, can be tried again, and asks after 15 minutes', async () => {
    w.pc.installs = 'failed'
    await w.rented()
    await w.run(MINUTE)
    expect(await w.rental()).toMatchObject({ canRetry: true, step: null, error: expect.stringContaining('Could not create the Python environment') })
    expect(w.pc.installStarts()).toBe(2)
    expect(w.svc.unavailable(w.id)).toMatchObject({ state: 'wait' })
    await w.run(12 * MINUTE)
    expect((await w.rental()).ask).toBeNull()
    // A job still waits for it, but it cannot run, so it does not keep the rental.
    await w.run(4 * MINUTE)
    expect((await w.rental()).ask).toMatchObject({ action: 'destroy' })
    w.pc.installs = 'done'
    expect((await w.svc.retrySetup()).rental).toMatchObject({ canRetry: false, ask: null, error: null })
    await w.run(MINUTE)
    expect((await w.rental()).phase).toBe('ready')
  })

  it('a setup that failed is ended when nobody answers', async () => {
    w.pc.installs = 'failed'
    await w.rented()
    await w.run(50 * MINUTE)
    expect((await w.svc.state()).rental).toBeNull()
    expect(w.vast.count('destroy')).toBe(1)
  })

  it('says so when it takes ten minutes to start, and goes on trying', async () => {
    w.vast.boots = false
    await w.rented()
    await w.run(9 * MINUTE)
    expect((await w.rental()).error).toBeNull()
    await w.run(2 * MINUTE)
    expect(await w.rental()).toMatchObject({ phase: 'starting', error: expect.stringContaining('has been starting this machine for 10 minutes') })
    w.vast.only().status = 'running'
    await w.run(MINUTE)
    expect(await w.rental()).toMatchObject({ phase: 'ready', error: null })
  })

  it('says so when it runs but cannot be reached for ten minutes, counted from when it runs', async () => {
    w.vast.boots = false
    await w.rented()
    await w.run(11 * MINUTE)
    w.vast.only().status = 'running'
    w.pc.sshError = new SshError('unreachable', 'The rental does not answer.')
    await w.run(5 * MINUTE)
    expect((await w.rental()).error).toBeNull()
    await w.run(6 * MINUTE)
    expect(await w.rental()).toMatchObject({ phase: 'starting', error: expect.stringContaining('could not be reached for 10 minutes') })
  })

  it('never takes a changed host key by itself', async () => {
    await w.ready()
    w.pc.sshError = new SshError('hostkey', 'The rental showed another key than before.')
    w.tunnels[0].cut()
    await w.run(6 * MINUTE)
    expect(await w.rental()).toMatchObject({ hostKeyChanged: true, connected: false, error: expect.stringContaining('another key') })
    expect(w.forgotten).toEqual([])
    const n = w.pc.scripts.length
    await w.run(MINUTE)
    expect(w.pc.scripts).toHaveLength(n)
    await w.svc.forgetHostKey()
    expect(w.forgotten).toEqual([9001])
    await w.run(MINUTE)
    expect(await w.rental()).toMatchObject({ hostKeyChanged: false, connected: true, error: null })
  })
})

describe('files behind a licence', () => {
  it('asks Hugging Face on this PC, again after a failed download, and the rental never gets the token', async () => {
    let tries = 0
    w.pc.downloads = (id) => (id === idOf(FILES.gated) && ++tries === 1 ? 'The link has expired.' : 'done')
    await w.ready({ choices: [GATED] })
    // Once before the rent, then once for each download.
    expect(w.hf).toHaveLength(3)
    expect(w.hf.every((r) => r.url.startsWith('https://huggingface.co/') && r.auth === `Bearer ${HF_TOKEN}`)).toBe(true)
    const signed = w.pc.links.map((l) => l.get(idOf(FILES.gated)))
    expect(signed).toEqual(['https://cas-bridge.xethub.hf.co/file?X-Sig=signed2', 'https://cas-bridge.xethub.hf.co/file?X-Sig=signed3'])
    const got = [...w.pc.scripts, ...w.pc.kept, ...w.vast.onstart].join('\n')
    expect(got).not.toContain(HF_TOKEN)
    expect(got).not.toContain(VAST_KEY)
    // (The watchdog of the rental has a key of its own, which vast.ai gave it.)
    expect(w.pc.scripts.filter((s) => s.includes('rz_begin download')).join('\n')).not.toMatch(/Authorization|Bearer/i)
  })

  it('stops with the sentence about the licence when the access is gone by then', async () => {
    w.hfAnswer = (n) => (n === 1 ? { status: 302, location: 'https://cdn-lfs.hf.co/x' } : { status: 403, location: null })
    await w.rented({ choices: [GATED] })
    await w.run(MINUTE)
    expect(await w.rental()).toMatchObject({ canRetry: true, error: expect.stringContaining('accept the licence') })
  })
})

describe('files for a job', () => {
  it('has what was chosen, downloads what the list has, and refuses the rest', async () => {
    await w.ready()
    expect(w.svc.files(w.id, [model, { folder: 'diffusion_models', file: 'a\\model.safetensors' }])).toEqual({ state: 'ready' })
    expect(w.svc.fileSize(w.id, model)).toBe(20e9)
    expect(w.svc.files('rental:rulz-studio-00000009', [model])).toMatchObject({ state: 'refuse' })

    const up = { folder: 'upscale_models', file: FILES.upscaler.name }
    w.pc.downloads = () => 'running'
    expect(w.svc.files(w.id, [up, { folder: 'checkpoints', file: 'own.safetensors' }])).toMatchObject({ state: 'refuse', reason: expect.stringContaining('own.safetensors') })
    await w.run(MINUTE)
    expect(w.pc.links).toHaveLength(1)
    expect(w.svc.files(w.id, [model, up])).toMatchObject({ state: 'wait', reason: expect.stringContaining('up.safetensors') })
    await w.run(MINUTE)
    expect([...w.pc.links[1].keys()]).toEqual([idOf(FILES.upscaler)])
    expect(w.svc.fileSize(w.id, up)).toBeUndefined()
    // The other jobs go on meanwhile.
    expect(w.svc.files(w.id, [model])).toEqual({ state: 'ready' })
    expect(w.svc.unavailable(w.id)).toBeNull()
    w.pc.finish(FILES.upscaler)
    await w.run(MINUTE)
    expect(w.svc.files(w.id, [model, up])).toEqual({ state: 'ready' })
    // Still wanted after a restart.
    await w.restart()
    await w.run(MINUTE)
    expect(w.svc.files(w.id, [up])).toEqual({ state: 'ready' })
  })

  it('refuses a file that does not fit into the limit', async () => {
    await w.ready({ limits: { hours: 2, dollars: 15.9 } })
    w.vast.only().downloadPerGb = 0.5
    await w.run(MINUTE)
    const up = { folder: 'upscale_models', file: FILES.upscaler.name }
    expect(w.svc.files(w.id, [up])).toMatchObject({ state: 'refuse', reason: expect.stringContaining('Raise the limit first') })
  })

  it('refuses a file that does not fit on its disk', async () => {
    await w.ready()
    const up = { folder: 'upscale_models', file: FILES.upscaler.name }
    w.pc.diskFree = 2e9
    await w.run(6 * MINUTE)
    expect(w.svc.files(w.id, [up])).toMatchObject({ state: 'refuse', reason: expect.stringContaining('too small') })
  })

  it('a download that keeps failing lets the job wait with the reason, and is tried again later', async () => {
    await w.ready()
    w.pc.downloads = () => 'The server answered 503.'
    const up = { folder: 'upscale_models', file: FILES.upscaler.name }
    w.svc.files(w.id, [up])
    await w.run(MINUTE)
    expect(w.svc.files(w.id, [up])).toMatchObject({ state: 'wait', reason: expect.stringContaining('503') })
    expect(w.pc.links).toHaveLength(4)
    expect((await w.rental()).phase).toBe('ready')
    w.pc.downloads = () => 'done'
    await w.run(6 * MINUTE)
    expect(w.svc.files(w.id, [up])).toEqual({ state: 'ready' })
  })

  describe('that cannot come', () => {
    const up = { folder: 'upscale_models', file: FILES.upscaler.name }
    const gated = { folder: 'diffusion_models', file: FILES.gated.name }
    const ask = (f = up): ReturnType<typeof w.svc.files> => w.svc.files(w.id, [f])

    it('the job waits for 30 minutes, then is told why, and it goes on once the file is there', async () => {
      await w.ready()
      w.pc.downloads = () => 'The server answered 503.'
      ask()
      await w.run(27 * MINUTE)
      expect(ask()).toMatchObject({ state: 'wait' })
      await w.run(6 * MINUTE)
      expect(ask()).toMatchObject({ state: 'refuse', reason: expect.stringMatching(/^up\.safetensors could not be downloaded to the rental for 30 minutes: The server answered 503\./) })
      // Jobs with other models are not meant.
      expect(ask(model)).toEqual({ state: 'ready' })
      w.pc.downloads = () => 'done'
      await w.run(7 * MINUTE)
      expect(ask()).toEqual({ state: 'ready' })
    })

    it('the same for a download that hangs, also when the connection drops now and then', async () => {
      await w.ready()
      w.pc.downloads = () => 'running'
      ask()
      for (let i = 0; i < 5; i++) {
        await w.run(7 * MINUTE)
        w.pc.sshError = new SshError('unreachable', 'The connection was lost.')
        await w.run(10 * SECOND)
        w.pc.sshError = null
      }
      await w.run(4 * MINUTE)
      expect(ask()).toMatchObject({ state: 'refuse', reason: expect.stringContaining('nothing arrived') })
    })

    it('a model that waits for another download to end is not blamed for it', async () => {
      const timedOut = (): void => {
        w.pc.files.set(idOf(FILES.upscaler), { state: 'failed', bytes: 0, reason: 'The download timed out.' })
        w.pc.downloading = false
      }
      await w.ready()
      w.pc.downloads = () => 'running'
      ask()
      await w.run(MINUTE)
      ask(gated)
      await w.run(40 * MINUTE)
      expect(ask()).toMatchObject({ state: 'refuse' })
      expect(ask(gated)).toMatchObject({ state: 'wait' })
      // Its very first try fails as well: that is no reason to give up on it at once.
      w.hfAnswer = () => ({ status: 503, location: null })
      timedOut()
      await w.run(MINUTE)
      expect(ask(gated)).toMatchObject({ state: 'wait' })
      w.hfAnswer = () => ({ status: 302, location: 'https://cdn-lfs.hf.co/x' })
      timedOut()
      await w.run(24 * MINUTE)
      expect([...w.pc.links.at(-1)!.keys()]).toContain(idOf(FILES.gated))
      expect(ask(gated)).toMatchObject({ state: 'wait' })
      await w.run(10 * MINUTE)
      expect(ask(gated)).toMatchObject({ state: 'refuse' })
      // Studio starts again while that download still hangs: 30 minutes more, no longer.
      await w.restart()
      await w.run(MINUTE)
      expect(ask(gated)).toMatchObject({ state: 'wait' })
      await w.run(35 * MINUTE)
      expect(ask(gated)).toMatchObject({ state: 'refuse' })
    })

    it('a download that gets on is waited for, and time in which nobody looked does not count', async () => {
      await w.ready()
      w.pc.downloads = () => 'running'
      ask()
      for (let i = 1; i <= 50; i++) {
        await w.run(MINUTE)
        w.pc.files.set(idOf(FILES.upscaler), { state: 'running', bytes: FILES.upscaler.size * i * 0.015 })
      }
      expect(ask()).toMatchObject({ state: 'wait' })
      // The PC sleeps.
      w.tick(40 * MINUTE)
      await w.settle()
      await w.run(MINUTE)
      expect(ask()).toMatchObject({ state: 'wait' })
    })

    it('a model without access does not hold up the others', async () => {
      await w.ready()
      w.hfAnswer = () => ({ status: 403, location: null })
      w.pc.downloads = () => 'running'
      ask(gated)
      ask()
      await w.run(MINUTE)
      expect([...w.pc.links.at(-1)!.keys()]).toEqual([idOf(FILES.upscaler)])
      expect(ask(gated)).toMatchObject({ state: 'wait', reason: expect.stringContaining('accept the licence') })
      expect(ask()).toMatchObject({ state: 'wait', reason: expect.stringContaining('Downloading up.safetensors') })
      w.pc.finish(FILES.upscaler)
      await w.run(MINUTE)
      expect(ask()).toEqual({ state: 'ready' })
      await w.run(32 * MINUTE)
      expect(ask(gated)).toMatchObject({ state: 'refuse', reason: expect.stringContaining('accept the licence') })
      w.hfAnswer = () => ({ status: 302, location: 'https://cdn-lfs.hf.co/x' })
      w.pc.downloads = () => 'done'
      await w.run(7 * MINUTE)
      expect(ask(gated)).toEqual({ state: 'ready' })
    })
  })

  it('a model that is fetched again moves the end forward, for the dollars it costs', async () => {
    await w.ready({ limits: { hours: 24, dollars: 8 } })
    w.vast.only().downloadPerGb = 0.05
    await w.run(MINUTE)
    w.pc.downloads = () => 'running'
    await w.svc.addChoices([GATED])
    await w.run(MINUTE)
    const at = (bytes: number): void => void w.pc.files.set(idOf(FILES.gated), { state: 'running', bytes })
    at(FILES.gated.size * 0.9)
    await w.run(MINUTE)
    const before = (await w.rental()).stopsAt!
    // Nothing moves before more of it comes.
    at(0)
    await w.run(MINUTE)
    expect((await w.rental()).stopsAt).toBe(before)
    at(FILES.gated.size * 0.1)
    await w.run(MINUTE)
    const after = (await w.rental()).stopsAt!
    // 7.2 GB at $0.05 are $0.36, at the price of this rental by the hour.
    const perHour = w.vast.only().dollarsPerHour
    expect((before - after) / (60 * MINUTE)).toBeCloseTo(0.36 / perHour, 1)
    expect(w.onDisk().rental?.held).toMatchObject({ stopsAt: after })
  })

  it('a look at the moment a model is put in its place does not count it twice', async () => {
    await w.ready()
    w.pc.downloads = () => 'running'
    await w.svc.addChoices([GATED])
    await w.run(MINUTE)
    const start = w.onDisk().rental!.downBytes as number
    w.pc.files.set(idOf(FILES.gated), { state: 'running', bytes: FILES.gated.size })
    await w.run(MINUTE)
    w.pc.files.set(idOf(FILES.gated), { state: 'running', bytes: 0 })
    await w.run(10 * SECOND)
    w.pc.finish(FILES.gated)
    await w.run(3 * MINUTE)
    expect((w.onDisk().rental!.downBytes as number) - start).toBe(FILES.gated.size)
  })

  it('more models can be added while it is ready', async () => {
    await w.ready()
    const r = (await w.svc.addChoices([GATED, PLAIN])).rental
    expect(r?.choices).toEqual([PLAIN, GATED])
    await w.run(MINUTE)
    expect(w.svc.files(w.id, [{ folder: 'diffusion_models', file: FILES.gated.name }])).toEqual({ state: 'ready' })
  })
})

describe("the user's LoRAs", () => {
  let dir: string
  let path: string
  const lora = { folder: 'loras', file: 'my style\\face.safetensors' }
  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'rulz-lora-'))
    path = join(dir, 'face.safetensors')
    writeFileSync(path, '12345')
    w.localLora = async (f) => (f === lora.file ? path : null)
  })
  afterEach(() => rmSync(dir, { recursive: true, force: true }))
  const ask = async (): Promise<string> => {
    const a = w.svc.files(w.id, [model, lora])
    await w.settle()
    return a.state
  }

  it('are sent once, and again when the file here has changed', async () => {
    await w.ready()
    expect(await ask()).toBe('wait')
    expect(await ask()).toBe('ready')
    expect(w.uploads.map((u) => [u.localPath, u.remotePath])).toEqual([[path, '/workspace/rulz-studio/models/loras/my style/face.safetensors']])
    expect(w.svc.fileSize(w.id, lora)).toBe(5)
    // The same file after a restart is not sent again.
    await w.restart()
    await w.run(MINUTE)
    await ask()
    expect(await ask()).toBe('ready')
    expect(w.uploads).toHaveLength(1)
    // Trained anew, under the same name and with the same size.
    writeFileSync(path, '54321')
    utimesSync(path, new Date(w.t), new Date(w.t))
    await w.run(MINUTE)
    expect(await ask()).toBe('wait')
    expect(await ask()).toBe('ready')
    expect(w.uploads).toHaveLength(2)
  })

  it('show how far the upload is, and a dropped one starts again', async () => {
    await w.ready()
    w.slowUploads = true
    w.upload = (u) => {
      u.onProgress({ stage: 'Uploading', bytesDone: 2, bytesTotal: 5 } as Parameters<typeof u.onProgress>[0])
      return new Promise((_r, no) => u.signal.addEventListener('abort', () => no(new Error('Cancelled.'))))
    }
    await ask()
    await new Promise((r) => setTimeout(r, 100))
    expect(w.svc.files(w.id, [lora])).toMatchObject({ state: 'wait', reason: expect.stringContaining('40 %') })
    expect((await w.rental()).step).toMatchObject({ bytesDone: 2, bytesTotal: 5 })
    w.slowUploads = false
    w.upload = async () => ({ size: 5, sha256: 'c'.repeat(64) })
    await w.svc.stop(true)
    await w.run(MINUTE)
    expect(w.svc.files(w.id, [lora])).toMatchObject({ state: 'refuse' })
    await w.svc.start({ hours: 2, dollars: 5 })
    await w.run(MINUTE)
    await ask()
    expect(await ask()).toBe('ready')
  })

  it('a failed upload waits and says why; one that is not here or has a bad name is refused', async () => {
    await w.ready()
    w.upload = async () => {
      throw new Error(`The connection broke (${HF_TOKEN}).`)
    }
    await ask()
    const a = w.svc.files(w.id, [lora])
    expect(a).toMatchObject({ state: 'wait', reason: expect.stringContaining('The connection broke') })
    expect(JSON.stringify(a)).not.toContain(HF_TOKEN)
    const other = { folder: 'loras', file: 'other.safetensors' }
    w.svc.files(w.id, [other])
    await w.settle()
    expect(w.svc.files(w.id, [other])).toMatchObject({ state: 'refuse', reason: expect.stringContaining('not on this PC') })
    expect(w.svc.files(w.id, [{ folder: 'loras', file: '..\\..\\x' }])).toMatchObject({ state: 'refuse' })
  })

  describe('that cannot be sent', () => {
    type Up = Parameters<World['upload']>[0]
    /** Time passes, and the queue asks at every look, as it does. */
    const play = async (ms: number, each: () => void = () => undefined): Promise<ReturnType<World['svc']['files']>> => {
      let a = w.svc.files(w.id, [lora])
      for (const end = w.t + ms; w.t < end && a.state === 'wait'; ) {
        await w.run(15 * SECOND)
        each()
        a = w.svc.files(w.id, [lora])
      }
      return a
    }
    /** An upload that goes on until it is called off. */
    const hang = (): { now: Up | null; ended: number; fail: (why: string) => void } => {
      const h = { now: null as Up | null, ended: 0, fail: (_why: string): void => undefined }
      w.slowUploads = true
      w.upload = (u) => {
        h.now = u
        return new Promise((_r, no) => {
          h.fail = (why) => no(new Error(why))
          u.signal.addEventListener('abort', () => (h.ended++, no(new Error('Cancelled.'))))
        })
      }
      return h
    }
    const sent = (u: Up | null, bytesDone: number): void => u?.onProgress({ stage: 'Uploading x', bytesDone, bytesTotal: 1000 })

    it('ends the job after 30 minutes with the last reason, and another start of it tries again', async () => {
      await w.ready()
      w.upload = async () => {
        throw new Error('It could not be written on the rental.')
      }
      expect(await play(28 * MINUTE)).toMatchObject({ state: 'wait' })
      const tries = w.uploads.length
      expect(tries).toBeGreaterThan(5)
      expect(await play(5 * MINUTE)).toMatchObject({ state: 'refuse', reason: expect.stringMatching(/^my style\/face\.safetensors could not be sent to the rental for 30 minutes: It could not be written/) })
      w.upload = async () => ({ size: 5, sha256: 'c'.repeat(64) })
      await w.run(2 * MINUTE)
      expect(await play(2 * MINUTE)).toEqual({ state: 'ready' })
    })

    it('calls off an upload that hangs, so that the next LoRA goes out', async () => {
      await w.ready()
      const h = hang()
      const second = { folder: 'loras', file: 'second.safetensors' }
      w.localLora = async () => path
      await play(5 * MINUTE)
      const other = (): string => w.svc.files(w.id, [second]).state
      const a = await play(28 * MINUTE, () => void other())
      expect(a).toMatchObject({ state: 'refuse', reason: expect.stringContaining('nothing of it arrived') })
      expect(h.ended).toBe(1)
      // The one behind it has had no try so far: it is not blamed for the wait.
      await new Promise((r) => setTimeout(r, 50))
      expect(other()).toBe('wait')
      expect(h.now?.remotePath).toContain('second')
    })

    it('waits for a slow one that gets on, also when it began again from nothing, but not for the same bytes again and again', async () => {
      await w.ready()
      const h = hang()
      let n = 0
      await play(MINUTE)
      await new Promise((r) => setTimeout(r, 50))
      expect(await play(50 * MINUTE, () => sent(h.now, (n += 4)))).toMatchObject({ state: 'wait' })
      n = 0
      expect(await play(40 * MINUTE, () => sent(h.now, (n += 4)))).toMatchObject({ state: 'wait' })
      // From here on it never gets beyond where it was.
      const top = n
      for (let i = 0; i < 2; i++) sent(h.now, (n = n ? 0 : top))
      expect(await play(80 * MINUTE, () => sent(h.now, (n = n ? 0 : top)))).toMatchObject({ state: 'refuse' })
    })

    it('one that hangs is called off for those behind it, also when its own job is gone', async () => {
      await w.ready()
      const h = hang()
      const second = { folder: 'loras', file: 'second.safetensors' }
      w.localLora = async () => path
      w.svc.files(w.id, [lora])
      await new Promise((r) => setTimeout(r, 50))
      for (let i = 0; i < 31; i++) {
        w.svc.files(w.id, [second])
        await w.run(MINUTE)
      }
      await new Promise((r) => setTimeout(r, 50))
      expect(h.ended).toBe(1)
      expect(h.now?.remotePath).toContain('second')
    })

    it('another file, or another start of the job, begins with the whole time', async () => {
      await w.ready()
      const h = hang()
      let n = 0
      await play(MINUTE)
      await new Promise((r) => setTimeout(r, 50))
      await play(20 * MINUTE, () => sent(h.now, Math.min(950, (n += 50))))
      // It was trained further, and this try ends because of that.
      h.fail('face.safetensors reads differently each time on this PC, or it changed during the upload.')
      expect(await play(MINUTE)).toMatchObject({ state: 'refuse' })
      const g = hang()
      await w.run(2 * MINUTE)
      n = 0
      await play(MINUTE)
      await new Promise((r) => setTimeout(r, 50))
      expect(await play(50 * MINUTE, () => sent(g.now, (n += 4)))).toMatchObject({ state: 'wait' })
    })

    it('a file that changed between two tries counts from nothing', async () => {
      await w.ready()
      let high = true
      w.upload = async (u) => {
        if (high) sent(u, 20), sent(u, 950)
        throw new Error('The connection broke.')
      }
      await play(MINUTE)
      high = false
      await play(20 * MINUTE)
      writeFileSync(path, '54321')
      utimesSync(path, new Date(w.t), new Date(w.t))
      expect(await play(20 * MINUTE)).toMatchObject({ state: 'wait' })
      expect(await play(15 * MINUTE)).toMatchObject({ state: 'refuse' })
    })

    it('an upload that gets on is not taken for a rental that is away', async () => {
      await w.ready()
      const h = hang()
      let n = 0
      await play(MINUTE)
      await new Promise((r) => setTimeout(r, 50))
      // The line is full: ComfyUI's answers come too late.
      w.pc.comfyAnswers = false
      for (let i = 0; i < 50; i++) {
        await w.run(MINUTE)
        sent(h.now, (n += 15))
      }
      expect(w.svc.unavailable(w.id)).toMatchObject({ state: 'wait' })
      await w.run(38 * MINUTE)
      expect(w.svc.unavailable(w.id)).toMatchObject({ state: 'down' })
    })

    it('time without a connection, asleep, or with no job that wants it does not count', async () => {
      await w.ready()
      w.upload = async () => {
        throw new Error('The connection broke.')
      }
      await play(20 * MINUTE)
      await w.run(40 * MINUTE)
      w.tick(40 * MINUTE)
      await w.settle()
      await w.run(MINUTE)
      w.tunnels[0].cut()
      await w.run(20 * MINUTE)
      w.tunnels[0].back(50099)
      await w.run(MINUTE)
      expect(await play(5 * MINUTE)).toMatchObject({ state: 'wait' })
      expect(await play(10 * MINUTE)).toMatchObject({ state: 'refuse' })
    })
  })

  it('one that is in the list is downloaded, not sent', async () => {
    await w.ready()
    expect(w.svc.files(w.id, [{ folder: 'loras', file: 'video\\listed.safetensors' }])).toMatchObject({ state: 'wait' })
    await w.run(MINUTE)
    expect(w.svc.files(w.id, [{ folder: 'loras', file: 'video\\listed.safetensors' }])).toEqual({ state: 'ready' })
    expect(w.uploads).toHaveLength(0)
  })
})

describe('the connection', () => {
  it('a tunnel that comes back on another port is what the server list gets', async () => {
    await w.ready()
    w.tunnels[0].cut()
    expect((await w.rental()).connected).toBe(false)
    expect(w.svc.unavailable(w.id)).toMatchObject({ state: 'wait' })
    expect(w.svc.files(w.id, [model])).toMatchObject({ state: 'wait' })
    const before = w.seen.length
    w.tunnels[0].back(50099)
    expect(w.seen.length).toBeGreaterThan(before)
    await w.run(10 * SECOND)
    expect(w.svc.server()?.url).toBe('http://127.0.0.1:50099')
    expect(w.svc.unavailable(w.id)).toBeNull()
    // The next start of Studio asks for the same port.
    await w.restart()
    // Nobody is sent to the old address before the new connection stands: the port may be another program's by now.
    expect((await w.rental()).phase).toBe('ready')
    expect(w.svc.server()).toBeUndefined()
    expect(w.svc.unavailable(w.id)).toMatchObject({ state: 'wait' })
    await w.run(MINUTE)
    expect(w.tunnels[1].port).toBe(50099)
    expect(w.svc.server()?.url).toBe('http://127.0.0.1:50099')
  })

  it('ComfyUI that went down is started again', async () => {
    await w.ready()
    w.pc.comfy = 'none'
    await w.run(3 * MINUTE)
    expect(w.pc.comfy).toBe('up')
    expect(await w.rental()).toMatchObject({ connected: true, error: null })
  })

  it('tells the rental that Studio is there', async () => {
    await w.ready()
    const n = w.pc.kept.length
    expect(n).toBeGreaterThan(0)
    await w.run(5 * MINUTE)
    expect(w.pc.kept.length - n).toBeGreaterThanOrEqual(9)
  })
})

it('no key in rental.json, the state, the log or an error, whatever the others answer', async () => {
  const leak = `${VAST_KEY} ${HF_TOKEN}`
  const errors: string[] = []
  const tryIt = async (p: Promise<unknown>): Promise<void> => void (await p.catch((e: Error) => errors.push(e.message)))
  w.vast.offer = { ...w.vast.offer!, geolocation: leak }
  await w.rented({ choices: [GATED] })
  w.vast.only().statusMessage = leak
  w.vast.only().gpuName = `RTX ${leak}`
  w.vast.only().status = 'loading'
  w.pc.downloads = () => `failed ${leak}`
  await w.run(MINUTE)
  w.vast.only().status = 'running'
  await w.run(MINUTE)
  w.pc.sshError = new SshError('auth', `refused ${leak}`)
  await w.run(6 * MINUTE)
  const boom = async (): Promise<never> => {
    throw new Error(`boom ${leak}`)
  }
  Object.assign(w.vast, { showInstance: boom, searchOffers: boom, addSshKey: boom })
  await tryIt(w.svc.destroy(w.vast.only().label, true))
  await tryIt(w.svc.stop(true))
  await tryIt(w.svc.searchOffers({} as never, [PLAIN]))
  await tryIt(w.svc.addSshKey())
  expect(errors).toHaveLength(4)
  const all = [...errors, ...(await w.svc.log()), JSON.stringify(w.seen), JSON.stringify(await w.svc.state()), ...readdirSync(w.dir).map((n) => readFileSync(join(w.dir, n), 'utf8'))].join('\n')
  expect(all).toContain('boom')
  expect(all).not.toContain(VAST_KEY)
  expect(all).not.toContain(HF_TOKEN)
  expect((await w.svc.log()).length).toBeLessThanOrEqual(300)
})

it('closes within three seconds, also while something hangs', async () => {
  await w.ready()
  w.slowUploads = true
  w.vast.showInstance = () => new Promise(() => undefined)
  w.svc.stop(true).catch(() => undefined)
  const from = Date.now()
  await w.svc.dispose()
  expect(Date.now() - from).toBeLessThan(3000)
  expect(w.tunnels[0].stopped).toBe(true)
  expect(w.vast.count('stop')).toBe(0)
})

it('marks machines in the shared lists', async () => {
  await w.svc.machines()
  await w.svc.ignoreMachine({ machineId: 5, reason: 'slow' } as never)
  await w.svc.unignoreMachine(5)
  await w.svc.favoriteMachine({ machineId: 5, reason: '' } as never)
  await w.svc.unfavoriteMachine(5)
  expect(w.machineCalls).toEqual(['read', 'ignore', 'unignore', 'favorite', 'unfavorite'])
})
