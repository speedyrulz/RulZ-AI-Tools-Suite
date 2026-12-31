import { createHash } from 'node:crypto'
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { basename, join } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import type { InstallProgress } from '@shared/types'
import { Installer, readInstalled, stateFile, Stopped, uvProblem, type InstallerDeps } from '../../src/main/wangp/install'
import { Setup, type Pins } from '../../src/main/wangp/pins'
import { Runner, type Run } from '../../src/main/wangp/run'
import { placesFor } from '../../src/main/wangp/steps'
import { CARD, clip, ENGINE_CODE, installInto, pcWith, put, ran, startApp, tempFolder, TRIED, until } from './helpers'

vi.mock('../../src/main/files', async (load) => ({ ...(await load<typeof import('../../src/main/files')>()), freeBytes: async () => 500e9 }))

const ZIPS: Record<string, string> = { uv: 'the zip of uv', wangp: 'the zip of WanGP', ffmpeg: 'the zip of FFmpeg' }

/** The app's own setup folder, made for the small files of these tests. */
function testSetup(folder: string, change: (pins: Pins) => void = () => undefined): Setup {
  cpSync(join(ENGINE_CODE, 'setup'), folder, { recursive: true })
  const pins = JSON.parse(readFileSync(join(folder, 'wangp.json'), 'utf8')) as Pins
  for (const name of ['uv', 'ffmpeg'] as const) Object.assign(pins[name], { bytes: ZIPS[name].length, sha256: createHash('sha256').update(ZIPS[name]).digest('hex') })
  change(pins)
  writeFileSync(join(folder, 'wangp.json'), JSON.stringify(pins))
  return new Setup(folder)
}

interface Bench {
  engineDir: string
  setup: Setup
  /** Everything that was downloaded, unpacked and run, in order. */
  log: string[]
  progress: InstallProgress[]
  lines: string[]
  stop: AbortController
  /** Turns a step into a failure: its name -> what it does instead. An unzip gets its folder. */
  instead: Map<string, (folder?: string) => unknown>
  installer: Installer
  install: (generation?: '20' | '30' | '40' | '50') => ReturnType<Installer['install']>
}

function bench(change?: (pins: Pins) => void): Bench {
  const root = tempFolder()
  const engineDir = join(root, 'engine')
  const setup = testSetup(join(root, 'setup'), change)
  const log: string[] = []
  const instead: Bench['instead'] = new Map()
  const did = async (name: string): Promise<unknown> => (log.push(name), await instead.get(name)?.())

  const run: Run = async (_command, args, { onLine, env }) => {
    const id = args[0] === 'venv' ? 'venv' : args.includes('--index-url') ? 'torch' : args[0] === 'pip' ? basename(args.at(-1)!, '.txt') : 'check'
    const other = await did(id)
    if (other) return other as Awaited<ReturnType<Run>>
    if (id === 'venv') {
      put(placesFor(engineDir, basename(join(args.at(-1)!, '..')), setup.pins.uv.version).python)
    }
    if (id === 'torch') for (const line of ['Downloading torch (1.5GiB)', 'Downloading torchvision (4.0MiB)', ' Downloaded torch', 'Installed 3 packages in 1s']) onLine?.(line)
    if (id === 'check') {
      expect(env).toMatchObject({ CUDA_VISIBLE_DEVICES: '0' })
      return ran(TRIED)
    }
    return ran('')
  }
  const fetcher = (async (url: string, { signal }: { signal: AbortSignal }) => {
    const name = Object.keys(ZIPS).find((n) => setup.pins[n as 'uv' | 'wangp' | 'ffmpeg'].url === url) ?? url
    const other = await did(`get ${name}`)
    if (signal.aborted) throw signal.reason
    return other ?? new Response(ZIPS[name])
  }) as unknown as typeof fetch
  const unzip: InstallerDeps['unzip'] = async (zip, folder, strip) => {
    const name = Object.keys(ZIPS).find((n) => ZIPS[n] === readFileSync(zip, 'utf8'))!
    log.push(`unzip ${name} ${strip}`)
    if (name === 'uv') put(placesFor(engineDir, 'x', setup.pins.uv.version).uv.replace(join(engineDir, 'uv', setup.pins.uv.version), folder))
    if (name === 'ffmpeg') for (const f of ['bin/ffmpeg.exe', 'bin/ffprobe.exe', 'bin/ffplay.exe', 'LICENSE']) put(join(folder, f))
    if (name === 'wangp') for (const f of setup.pins.wangp.files) put(join(folder, f), f === 'wgp.py' ? `WanGP_version = "${setup.pins.wangp.version}"` : '{}')
    instead.get(`unzip ${name}`)?.(folder)
  }
  const installer = new Installer({ setup, run, fetch: fetcher, unzip })
  const b: Bench = {
    engineDir,
    setup,
    log,
    progress: [],
    lines: [],
    stop: new AbortController(),
    instead,
    installer,
    install: (generation = '40') =>
      installer.install({ engineDir, generation, cudaVars: { CUDA_VISIBLE_DEVICES: '0' }, signal: b.stop.signal, onProgress: (p) => b.progress.push(p), onLine: (l) => b.lines.push(l) })
  }
  return b
}

const ALL = ['get uv', 'unzip uv 0', 'get wangp', 'unzip wangp 1', 'get ffmpeg', 'unzip ffmpeg 1', 'venv', 'torch', 'requirements-win', 'kernels-30', 'check']

describe('an install', () => {
  it('goes through its steps in order and says so', async () => {
    const b = bench()
    const { installed, tried } = await b.install()
    expect(b.log).toEqual(ALL)
    expect(tried.device).toBe('NVIDIA GeForce RTX 4090')
    const dir = b.setup.folderFor('40')
    expect(installed).toEqual({ dir, version: '24.11', commit: b.setup.pins.wangp.commit, generation: '40', device: 'NVIDIA GeForce RTX 4090' })
    expect(readInstalled(b.engineDir)).toEqual(installed)
    expect(readdirSync(b.engineDir).sort()).toEqual(['state.json', 'uv', dir].sort())
    expect(readdirSync(join(b.engineDir, dir, 'ffmpeg_bins')).sort()).toEqual(['LICENSE', 'ffmpeg.exe', 'ffplay.exe', 'ffprobe.exe'])
    expect(JSON.parse(readFileSync(join(b.engineDir, dir, 'envs.json'), 'utf8'))).toMatchObject({ active: 'env_uv' })

    const texts = [...new Set(b.progress.map((p) => p.text))]
    expect(texts).toHaveLength(8)
    expect([...new Set(b.progress.map((p) => `${p.step}/${p.steps}`))]).toEqual(['1/8', '2/8', '3/8', '4/8', '5/8', '6/8', '7/8', '8/8'])
    expect(b.progress).toContainEqual({ text: 'Installing PyTorch, about 2 GB', step: 5, steps: 8, done: 1.5 * 1024 ** 3, total: 1.5 * 1024 ** 3 + 4 * 1024 ** 2 })
  })

  it('goes on with what was downloaded', async () => {
    const b = bench()
    b.instead.set('requirements-win', () => ran('error: error sending request for url (https://files.pythonhosted.org/x)', 2))
    await expect(b.install()).rejects.toThrow(/connection was lost.*What was downloaded is kept/)
    expect(readInstalled(b.engineDir)).toBeNull()
    expect(existsSync(join(b.engineDir, b.setup.folderFor('40'), 'env_uv'))).toBe(false)
    expect(readdirSync(b.engineDir).some((f) => f.startsWith('tmp-'))).toBe(false)

    b.log.length = 0
    b.instead.clear()
    await b.install()
    expect(b.log).toEqual(['venv', 'torch', 'requirements-win', 'kernels-30', 'check'])
  })

  it('keeps the version in use until the new one works, then lets the old one go', async () => {
    const b = bench()
    const old = join(b.engineDir, 'wangp-0000000')
    put(join(old, 'wgp.py'))
    const state = { dir: 'wangp-0000000', version: '24.10', commit: 'x', generation: '40', device: 'a card' }
    await stateFile(b.engineDir).write(state)
    b.instead.set('check', () => ran('ImportError: DLL load failed while importing cv2', 1))
    await expect(b.install()).rejects.toThrow(/Visual C\+\+ runtime/)
    expect(readInstalled(b.engineDir)).toEqual(state)
    await b.installer.tidy(b.engineDir)
    expect(existsSync(old)).toBe(true)

    b.instead.clear()
    await b.install()
    expect(readInstalled(b.engineDir)?.version).toBe('24.11')
    mkdirSync(join(b.engineDir, 'tmp-0123abcd'))
    mkdirSync(join(b.engineDir, 'models'))
    await b.installer.tidy(b.engineDir)
    expect(readdirSync(b.engineDir).sort()).toEqual(['models', 'state.json', 'uv', b.setup.folderFor('40')].sort())
  })

  it('that is repaired does not count until it is whole again', async () => {
    const b = bench()
    await b.install()
    b.instead.set('torch', () => ran('error: Failed to install: x\ncause: Access is denied. (os error 5)', 2))
    await expect(b.install()).rejects.toThrow(/virus scanner may be holding it/)
    expect(readInstalled(b.engineDir)).toBeNull()
    b.instead.clear()
    await b.install()
    expect(readInstalled(b.engineDir)).not.toBeNull()
  })

  it('that is repaired stays as it was when WanGP cannot be downloaded again', async () => {
    const b = bench()
    const { installed } = await b.install()
    const root = join(b.engineDir, installed.dir)
    rmSync(join(root, b.setup.pins.wangp.files.find((f) => f !== 'wgp.py')!))
    b.instead.set('get wangp', () => Promise.reject(new TypeError('fetch failed')))
    await expect(b.install()).rejects.toThrow(/connection to codeload.github.com was lost/)
    expect(readInstalled(b.engineDir)).toEqual(installed)
    expect(existsSync(join(root, 'wgp.py')) && existsSync(placesFor(b.engineDir, installed.dir, b.setup.pins.uv.version).python)).toBe(true)
    b.instead.clear()
    await b.install()
    expect(readInstalled(b.engineDir)).toEqual(installed)
  })

  it.each(['get uv', 'get wangp', 'venv', 'torch', 'kernels-30', 'check'])('can be stopped at: %s', async (step) => {
    const b = bench()
    b.instead.set(step, () => b.stop.abort())
    await expect(b.install()).rejects.toThrow(Stopped)
    expect(b.log.at(-1)).toBe(step)
    expect(readInstalled(b.engineDir)).toBeNull()
  })

  it('takes no damaged or wrong download', async () => {
    const wrong = bench()
    wrong.instead.set('get uv', () => new Response('something else'))
    await expect(wrong.install()).rejects.toThrow(/uv is damaged or not the expected file/)
    expect(wrong.log).toEqual(['get uv'])
    expect(existsSync(join(wrong.engineDir, 'uv'))).toBe(false)

    const refused = bench()
    refused.instead.set('get wangp', () => new Response('no', { status: 503 }))
    await expect(refused.install()).rejects.toThrow('WanGP could not be downloaded: codeload.github.com answered 503. Try again later.')

    const other = bench()
    other.instead.set('unzip wangp', (folder) => writeFileSync(join(folder!, 'wgp.py'), 'WanGP_version = "30.0"'))
    await expect(other.install()).rejects.toThrow(/not version 24\.11 or not complete/)

    const offline = bench()
    offline.instead.set('get uv', () => Promise.reject(new TypeError('fetch failed')))
    await expect(offline.install()).rejects.toThrow(/connection to github.com was lost/)
  })

  it('gets the parts for the card, in a folder of its own', async () => {
    const b = bench()
    await b.install('30')
    b.log.length = 0
    await b.install('50')
    expect(b.log).toEqual(['get wangp', 'unzip wangp 1', 'get ffmpeg', 'unzip ffmpeg 1', 'venv', 'torch', 'requirements-win', 'kernels-50', 'check'])
    expect(readInstalled(b.engineDir)?.generation).toBe('50')
  })
})

describe('what uv says', () => {
  it('becomes a sentence', () => {
    const cases: [string, RegExp][] = [
      ['error: Failed to extract\n  cause: There is not enough space on the disk. (os error 112)', /drive with the engine folder is full/],
      ['error: Hash mismatch for `x`', /not the one this version of the app was made for/],
      ['error: Failed to fetch: `https://x`\n  cause: request failed: dns error', /connection was lost/],
      ['error: No solution found', /The installer said: No solution found\.$/]
    ]
    for (const [text, sentence] of cases) expect(uvProblem(ran(text, 2))).toMatch(sentence)
    expect(uvProblem(ran('', null, { timedOut: true }))).toMatch(/took too long/)
    expect(uvProblem(ran('', null, { error: new Error('EPERM') }))).toMatch(/could not be started \(EPERM\)/)
    expect(uvProblem(ran('', 3))).toMatch(/exit code 3\.$/)
  })
})

describe('installing from the engine page', () => {
  it('asks for the license first, then runs in the background and ends in an outcome', async () => {
    const b = bench()
    const a = await startApp({ bare: true, settings: { licences: { ltx: null, wangp: null } }, deps: { run: pcWith(CARD, b.installer['d'].run), fetch: b.installer['d'].fetch, unzip: b.installer['d'].unzip } })
    expect(a.state().engine).toMatchObject({ status: 'missing', updateReady: false })
    expect((await a.call('install')).message).toMatch(/agree to the WanGP license/)
    expect(b.log).toEqual([])
  })

  it('refuses a PC that cannot run it', async () => {
    const none = await startApp({ bare: true, deps: { run: pcWith(null) } })
    expect((await none.call('install')).message).toMatch(/No NVIDIA driver was found/)
    const old = await startApp({ bare: true, deps: { run: pcWith(CARD.replace('591.44', '560.10')) } })
    expect((await old.call('install')).message).toMatch(/driver 560\.10 is too old/)
    expect(old.state().engine.install).toBeNull()
  })

  it('shows what it does, keeps the PC awake and can be cancelled', async () => {
    let started = 0
    const hang = (async (_url: string, { signal }: { signal: AbortSignal }) => {
      started++
      return new Promise((_done, failed) => signal.addEventListener('abort', () => failed(signal.reason)))
    }) as unknown as typeof fetch
    const a = await startApp({ bare: true, deps: { fetch: hang } })
    expect((await a.call('install')).ok).toBe(true)
    await until(() => started)
    expect(a.state().engine).toMatchObject({ status: 'installing', install: { text: 'Downloading the installer', step: 1, steps: 8 } })
    expect(a.app.busy).toBe('install')
    expect((await a.call('install')).message).toMatch(/already being installed/)
    expect((await a.call('pickFolder', 'engine')).message).toMatch(/being installed/)
    expect((await a.call('start')).message).toMatch(/Open one first/)
    await a.call('cancelInstall')
    await until(() => a.state().engine.outcome)
    expect(a.state().engine).toMatchObject({ status: 'missing', install: null, outcome: { ok: false, message: expect.stringMatching(/^Stopped\./) } })
    expect(a.app.busy).toBeNull()
    expect(a.used).toEqual([['keepAwake', 'install true'], ['keepAwake', 'install false']])
  })

  it('starts no engine from the folder that is being repaired', async () => {
    const root = tempFolder()
    installInto(join(root, 'engine'), { device: null })
    put(join(root, 'data', 'settings.json'), JSON.stringify({ licences: { ltx: null, wangp: '2.0' } }))
    const hang = (async (_url: string, { signal }: { signal: AbortSignal }) => new Promise((_done, failed) => signal.addEventListener('abort', () => failed(signal.reason)))) as unknown as typeof fetch
    const a = await startApp({ root, deps: { fetch: hang } })
    expect(a.state().engine.status).toBe('broken')
    expect((await a.call('install')).ok).toBe(true)
    for (const call of [a.call('openDropped', clip(root)), a.call('measureParts')]) expect((await call).message).toMatch(/being installed\. Try again when that is done/)
    expect(a.app.host.running).toBe(false)
    await a.call('cancelInstall')
    await until(() => a.state().engine.outcome)
    expect(a.state().engine).toMatchObject({ status: 'broken', outcome: { ok: false, message: 'Stopped. WanGP 24.11 stays as it was.' } })
  })

  it('says what is wrong with the folder in words', async () => {
    const a = await startApp({ bare: true })
    put(join(a.root, 'engine'), 'a file where the folder should be')
    expect((await a.call('install')).ok).toBe(true)
    await until(() => a.state().engine.outcome)
    expect(a.state().engine.outcome!.message).toMatch(/^The engine could not be installed: /)

    const away = await startApp({ bare: true, deps: { platform: 'win32', folders: { outputDir: 'Z:\\out', engineDir: 'Z:\\RulZ Video Upscaler Engine' } } })
    expect(away.state().engine).toMatchObject({ status: 'broken', problem: 'The drive Z:\\ with the engine folder is not there. Connect it and check again, or choose another engine folder.' })
    expect((await away.call('install')).message).toMatch(/The drive Z:/)
  })

  it('leaves the old version in use when it fails', async () => {
    const root = tempFolder()
    const engineDir = join(root, 'engine')
    const folder = installInto(engineDir, { dir: 'wangp-0000000' })
    cpSync(folder, join(engineDir, 'wangp-0000000'), { recursive: true })
    rmSync(folder, { recursive: true })
    put(join(root, 'data', 'settings.json'), JSON.stringify({ licences: { ltx: null, wangp: '2.0' } }))
    const a = await startApp({ root })
    expect(a.state().engine).toMatchObject({ status: 'ready', updateReady: true })
    expect((await a.call('install')).ok).toBe(true)
    await until(() => a.state().engine.outcome)
    expect(a.state().engine).toMatchObject({ status: 'ready', outcome: { ok: false, message: expect.stringMatching(/connection to github\.com was lost.*WanGP 24\.11 stays in use\.$/) } })
    expect((await a.call('engineLog')).value).toContain('Downloading the installer')
  })
})

/** A zip with stored files, as small as the format allows. */
function zipOf(files: Record<string, string>): Buffer {
  const crc = (data: Buffer): number => {
    let c = ~0
    for (const byte of data) {
      c ^= byte
      for (let i = 0; i < 8; i++) c = (c >>> 1) ^ (c & 1 ? 0xedb88320 : 0)
    }
    return ~c >>> 0
  }
  const parts: Buffer[] = []
  const list: Buffer[] = []
  let at = 0
  for (const [name, text] of Object.entries(files)) {
    const data = Buffer.from(text)
    const facts = Buffer.alloc(26)
    facts.writeUInt16LE(20, 0)
    facts.writeUInt16LE(0x21, 8)
    facts.writeUInt32LE(crc(data), 10)
    facts.writeUInt32LE(data.length, 14)
    facts.writeUInt32LE(data.length, 18)
    facts.writeUInt16LE(name.length, 22)
    const local = Buffer.concat([Buffer.from('PK\x03\x04', 'latin1'), facts, Buffer.from(name), data])
    const tail = Buffer.alloc(14)
    tail.writeUInt32LE(at, 10)
    list.push(Buffer.concat([Buffer.from('PK\x01\x02\x14\x00', 'latin1'), facts, tail, Buffer.from(name)]))
    parts.push(local)
    at += local.length
  }
  const end = Buffer.alloc(22)
  end.write('PK\x05\x06', 'latin1')
  end.writeUInt16LE(list.length, 8)
  end.writeUInt16LE(list.length, 10)
  end.writeUInt32LE(Buffer.concat(list).length, 12)
  end.writeUInt32LE(at, 16)
  return Buffer.concat([...parts, ...list, end])
}

describe.runIf(process.platform === 'win32')('on Windows', () => {
  it("unpacks with Windows' own tar, also in a folder with other letters", async () => {
    const root = join(tempFolder(), 'Vidéo 日本')
    const zip = put(join(root, 'work', 'a.zip'), zipOf({ 'top/one.txt': 'one', 'top/in/two.txt': 'two' }))
    const folder = join(root, 'out')
    mkdirSync(folder)
    const installer = new Installer({ setup: new Setup(join(ENGINE_CODE, 'setup')), run: new Runner().run, fetch })
    await installer['tar'](zip, folder, 1, new AbortController().signal)
    expect(readFileSync(join(folder, 'in', 'two.txt'), 'utf8')).toBe('two')
    expect(readdirSync(folder).sort()).toEqual(['in', 'one.txt'])
  })
})
