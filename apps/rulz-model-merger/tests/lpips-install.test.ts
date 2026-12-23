// The LPIPS install (lpips/lpips.ts) with a fake runner: nothing is installed and no Python is started. Also what the
// scoring script gets to see of the lpips folder (PYTHONPATH, at the end) and the bundled engine folder.
import { EventEmitter } from 'node:events'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, win32 } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/types'
import { buildScoreSpec } from '../src/main/grid/scoreScripts'
import { LpipsService, PIP_TIMEOUT_MS, hostedRunner, lpipsDirOf, lpipsInstalledIn, lpipsStagingOf, withLpipsPath, withoutPipSettings, type LpipsRunner, type RunResult } from '../src/main/lpips/lpips'

let root: string
let dir: string
beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'rulz-lpips-'))
  dir = join(root, 'python-libs', 'lpips')
})
afterEach(() => rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }))

const settings = { ...DEFAULT_SETTINGS.ownServer, comfyDir: 'C:\\Comfy' }
const PYTHON = 'C:\\Comfy\\venv\\Scripts\\python.exe'

interface Call {
  python: string
  args: string[]
  env: NodeJS.ProcessEnv
}

/** A runner that plays the three steps: the check, pip (which makes the package in --target) and the import. */
function fake(over: { missing?: string[]; checkCode?: number | null; pipCode?: number | null; pipMakes?: boolean; importCode?: number | null; pipOutput?: string } = {}): { run: LpipsRunner; calls: Call[] } {
  const calls: Call[] = []
  const run: LpipsRunner = async (python, args, env): Promise<RunResult> => {
    calls.push({ python, args, env })
    if (args[0] === '-c' && args[1].includes('RULZ_MISSING')) {
      return { code: over.checkCode ?? 0, output: (over.missing ?? []).map((m) => `RULZ_MISSING=${m}\n`).join('') }
    }
    if (args[0] === '-m') {
      const target = args[args.indexOf('--target') + 1]
      if (over.pipMakes !== false && (over.pipCode ?? 0) === 0) {
        mkdirSync(join(target, 'lpips'), { recursive: true })
        writeFileSync(join(target, 'lpips', '__init__.py'), '')
      }
      return { code: over.pipCode ?? 0, output: over.pipOutput ?? 'Successfully installed lpips-0.1.4\n' }
    }
    return { code: over.importCode ?? 0, output: over.importCode ? 'ModuleNotFoundError: No module named torchvision\n' : '' }
  }
  return { run, calls }
}

const service = (run: LpipsRunner, over: Partial<ConstructorParameters<typeof LpipsService>[0]> = {}): LpipsService =>
  new LpipsService({ settings: () => settings, dir, helpersDir: 'C:\\h', run, pythonExists: () => true, log: () => undefined, ...over })

describe('where lpips goes', () => {
  it('is a folder of the app under its data folder, never ComfyUI’s', () => {
    expect(lpipsDirOf('C:\\Users\\x\\AppData\\Roaming\\RulZ')).toBe('C:\\Users\\x\\AppData\\Roaming\\RulZ\\python-libs\\lpips')
    expect(lpipsStagingOf('D:\\a\\lpips')).toBe('D:\\a\\lpips.installing')
  })
  it('counts as installed only with the package inside', () => {
    expect(lpipsInstalledIn(dir)).toBe(false)
    mkdirSync(dir, { recursive: true })
    expect(lpipsInstalledIn(dir)).toBe(false)
    mkdirSync(join(dir, 'lpips'))
    writeFileSync(join(dir, 'lpips', '__init__.py'), '')
    expect(lpipsInstalledIn(dir)).toBe(true)
  })
})

describe('install', () => {
  it('checks what LPIPS needs, runs pip into the app’s folder without dependencies and with the network allowed, then checks the import', async () => {
    const f = fake()
    const svc = service(f.run)
    expect(svc.status()).toEqual({ installed: false, busy: false })
    const r = await svc.install()
    expect(r.ok).toBe(true)
    expect(r.message).toContain('233 MB')
    expect(r.message).toContain('first time')
    expect(svc.status()).toEqual({ installed: true, busy: false })
    expect(existsSync(lpipsStagingOf(dir))).toBe(false)

    expect(f.calls.map((c) => c.python)).toEqual([PYTHON, PYTHON, PYTHON])
    expect(f.calls[0].args[1]).toContain("['torchvision','scipy','tqdm']")
    // the check reads only: no pip in it
    expect(f.calls[0].args[1]).not.toContain('pip')
    const pip = f.calls[1]
    expect(pip.args.slice(0, 5)).toEqual(['-m', 'pip', 'install', '--target', lpipsStagingOf(dir)])
    expect(pip.args).toContain('--no-deps')
    expect(pip.args.at(-1)).toBe('lpips')
    expect(pip.args.join(' ')).not.toMatch(/torch|--upgrade|--user/)
    // pip may reach the network here, and only here; nothing sees a GPU
    expect(Object.keys(pip.env).filter((k) => k.toLowerCase() === 'pip_no_index')).toEqual([])
    expect(f.calls[0].env.PIP_NO_INDEX).toBe('1')
    for (const c of f.calls) expect(c.env.CUDA_VISIBLE_DEVICES).toBe('-1')
    // the import is tried with the folder pip built (staging) at the end of PYTHONPATH, before it takes the place of the final one
    expect(f.calls[2].args).toEqual(['-c', 'import lpips'])
    expect(f.calls[2].env.PYTHONPATH?.endsWith(lpipsStagingOf(dir))).toBe(true)
  })

  it('says which of torchvision, scipy and tqdm are missing, and installs nothing', async () => {
    const f = fake({ missing: ['torchvision', 'scipy'] })
    const r = await service(f.run).install()
    expect(r).toMatchObject({ ok: false, missing: ['torchvision', 'scipy'] })
    expect(r.message).toContain('torchvision and scipy are missing from ComfyUI’s Python')
    expect(r.message).toContain('never installs into ComfyUI’s folder')
    expect(f.calls).toHaveLength(1)
    expect(existsSync(dir)).toBe(false)
    expect(existsSync(lpipsStagingOf(dir))).toBe(false)
    const one = await service(fake({ missing: ['tqdm'] }).run).install()
    expect(one.message).toContain('tqdm is missing')
  })

  it('reports a Python that cannot be used for the check', async () => {
    const r = await service(fake({ checkCode: 1 }).run).install()
    expect(r.ok).toBe(false)
    expect(r.message).toContain('could not be used to check')
  })

  it('a failed pip leaves nothing behind and shows its last lines', async () => {
    const f = fake({ pipCode: 1, pipOutput: 'Collecting lpips\nERROR: Could not find a version that satisfies the requirement lpips\n' })
    const r = await service(f.run).install()
    expect(r.ok).toBe(false)
    expect(r.message).toContain('pip could not install LPIPS')
    expect(r.message).toContain('Could not find a version')
    expect(r.output).toContain('Collecting lpips')
    expect(f.calls).toHaveLength(2)
    expect(existsSync(dir)).toBe(false)
    expect(existsSync(lpipsStagingOf(dir))).toBe(false)
  })

  it('pip that exits well but made no package is a failure too', async () => {
    const r = await service(fake({ pipMakes: false }).run).install()
    expect(r.ok).toBe(false)
    expect(r.message).toContain('finished without installing')
  })

  it('a package that does not import is removed again', async () => {
    const r = await service(fake({ importCode: 1 }).run).install()
    expect(r.ok).toBe(false)
    expect(r.message).toContain('removed again')
    expect(r.message).toContain('No module named torchvision')
    expect(existsSync(dir)).toBe(false)
  })

  it('does nothing twice: already installed, installing, scoring, no Python, a folder that is not the app’s own', async () => {
    const f = fake()
    const svc = service(f.run)
    await svc.install()
    const again = await svc.install()
    expect(again).toMatchObject({ ok: true, message: 'LPIPS is already installed.' })
    expect(f.calls).toHaveLength(3)

    let release: () => void = () => undefined
    const gate = new Promise<void>((r) => (release = r))
    const slow = service(async () => {
      await gate
      return { code: 1, output: '' }
    }, { dir: join(root, 'other', 'lpips') })
    const first = slow.install()
    await new Promise((r) => setTimeout(r, 5))
    expect(slow.status().busy).toBe(true)
    expect((await slow.install()).message).toBe('LPIPS is already being installed.')
    release()
    await first
    expect(slow.status().busy).toBe(false)

    const busy = await service(fake().run, { dir: join(root, 'b', 'lpips'), isBusy: () => true }).install()
    expect(busy.message).toContain('Scores are being made')
    const noPython = await service(fake().run, { dir: join(root, 'c', 'lpips'), pythonExists: () => false }).install()
    expect(noPython.message).toContain('ComfyUI’s Python was not found at C:\\Comfy\\venv\\Scripts\\python.exe')
    // a folder that is deleted and replaced is only ever one named lpips
    const wrong = service(fake().run, { dir: join(root, 'important') })
    expect((await wrong.install()).message).toContain('not the app’s own')
    expect(existsSync(root)).toBe(true)
  })
})

describe('what the scoring script gets', () => {
  const o = { jobDir: 'D:\\j', scriptPath: 'D:\\j\\score_images.py', jobPath: 'D:\\j\\job.json' }

  it('PYTHONPATH without the folder: unchanged, and not made up', () => {
    const none = buildScoreSpec(settings, o, { PATH: 'C:\\x' })
    expect(none.env).not.toHaveProperty('PYTHONPATH')
    const kept = buildScoreSpec(settings, o, { PATH: 'C:\\x', PYTHONPATH: 'C:\\mine' })
    expect(kept.env?.PYTHONPATH).toBe('C:\\mine')
    expect(buildScoreSpec(settings, { ...o, lpipsDir: null }, { PYTHONPATH: 'C:\\mine' }).env?.PYTHONPATH).toBe('C:\\mine')
  })

  it('PYTHONPATH with the folder: appended at the end, once, whatever the case of the variable name', () => {
    expect(buildScoreSpec(settings, { ...o, lpipsDir: 'D:\\data\\lpips' }, { PATH: 'C:\\x' }).env?.PYTHONPATH).toBe('D:\\data\\lpips')
    expect(buildScoreSpec(settings, { ...o, lpipsDir: 'D:\\data\\lpips' }, { PythonPath: 'C:\\mine;C:\\more' }).env).toMatchObject({ PYTHONPATH: 'C:\\mine;C:\\more;D:\\data\\lpips' })
    const env = buildScoreSpec(settings, { ...o, lpipsDir: 'D:\\data\\lpips' }, { PythonPath: 'C:\\mine' }).env as NodeJS.ProcessEnv
    expect(Object.keys(env).filter((k) => k.toLowerCase() === 'pythonpath')).toEqual(['PYTHONPATH'])
    expect(withLpipsPath('C:\\mine;d:\\DATA\\lpips', 'D:\\data\\lpips')).toBe('C:\\mine;d:\\DATA\\lpips')
    expect(withLpipsPath(undefined, null)).toBeUndefined()
  })

  it('runs the python of ComfyUI on the CPU, in the job folder, with the job file and the ComfyUI folder', () => {
    const spec = buildScoreSpec(settings, o, {})
    expect(spec).toMatchObject({ python: PYTHON, args: ['D:\\j\\score_images.py', 'D:\\j\\job.json', 'C:\\Comfy'], cwd: 'D:\\j' })
    expect(spec.env).toMatchObject({ CUDA_VISIBLE_DEVICES: '-1', PYTHONDONTWRITEBYTECODE: '1', PIP_NO_INDEX: '1' })
    expect(win32.isAbsolute(spec.python)).toBe(true)
  })
})

describe('review fixes: the check comes before the folder is put in place', () => {
  it('imports from the staging folder first; the final folder does not exist while the check runs, and only then replaces a half-made one', async () => {
    mkdirSync(dir, { recursive: true })
    writeFileSync(join(dir, 'half-made.txt'), 'x')
    const seen: Array<{ dirExists: boolean; stagingHasPackage: boolean; pythonPath: string | undefined }> = []
    const inner = fake()
    const run: LpipsRunner = async (python, args, env, ms, signal) => {
      if (args[0] === '-c' && args[1] === 'import lpips') {
        seen.push({ dirExists: lpipsInstalledIn(dir), stagingHasPackage: lpipsInstalledIn(lpipsStagingOf(dir)), pythonPath: env.PYTHONPATH })
      }
      return inner.run(python, args, env, ms, signal)
    }
    const r = await service(run).install()
    expect(r.ok).toBe(true)
    expect(seen).toEqual([{ dirExists: false, stagingHasPackage: true, pythonPath: expect.stringMatching(/\.installing$/) }])
    expect(lpipsInstalledIn(dir)).toBe(true)
    expect(existsSync(join(dir, 'half-made.txt'))).toBe(false)
    expect(existsSync(lpipsStagingOf(dir))).toBe(false)
  })

  it('a package that does not import never becomes the installed folder, and an earlier half-made folder is left alone', async () => {
    mkdirSync(dir, { recursive: true })
    writeFileSync(join(dir, 'half-made.txt'), 'x')
    const r = await service(fake({ importCode: 1 }).run).install()
    expect(r.ok).toBe(false)
    expect(lpipsInstalledIn(dir)).toBe(false)
    expect(existsSync(join(dir, 'half-made.txt'))).toBe(true)
    expect(existsSync(lpipsStagingOf(dir))).toBe(false)
  })

  it('a crash in the middle of the check (the runner throws) leaves no folder that counts as installed and no staging folder', async () => {
    const inner = fake()
    const run: LpipsRunner = async (python, args, env, ms, signal) => {
      if (args[0] === '-c' && args[1] === 'import lpips') throw new Error('the process host crashed')
      return inner.run(python, args, env, ms, signal)
    }
    const svc = service(run)
    const r = await svc.install()
    expect(r).toMatchObject({ ok: false })
    expect(r.message).toContain('the process host crashed')
    expect(lpipsInstalledIn(dir)).toBe(false)
    expect(existsSync(dir)).toBe(false)
    expect(existsSync(lpipsStagingOf(dir))).toBe(false)
    expect(svc.status()).toEqual({ installed: false, busy: false })
  })
})

describe('review fixes: the environment of the pip call', () => {
  it('withoutPipSettings drops every PIP_* variable (any case) and PYTHONUSERBASE, and nothing else', () => {
    const env = withoutPipSettings({ PIP_TARGET: 'C:\\x', pip_index_url: 'http://evil', Pip_User: '1', PYTHONUSERBASE: 'C:\\u', pythonuserbase: 'C:\\v', PATH: 'C:\\p', PYTHONPATH: 'C:\\q', PIPELINE: 'keep' })
    expect(env).toEqual({ PATH: 'C:\\p', PYTHONPATH: 'C:\\q', PIPELINE: 'keep' })
  })

  it('pip gets none of the inherited PIP_* settings or the user base; the check and the import keep their environment', async () => {
    vi.stubEnv('PIP_TARGET', 'C:\\somewhere-else')
    vi.stubEnv('PIP_USER', '1')
    vi.stubEnv('PIP_INDEX_URL', 'http://example.invalid/simple')
    vi.stubEnv('PYTHONUSERBASE', 'C:\\userbase')
    try {
      const f = fake()
      expect((await service(f.run).install()).ok).toBe(true)
      const pip = f.calls[1].env
      const names = Object.keys(pip).map((k) => k.toUpperCase())
      expect(names.filter((k) => k.startsWith('PIP_') || k === 'PYTHONUSERBASE')).toEqual([])
      expect(pip.CUDA_VISIBLE_DEVICES).toBe('-1')
      expect(pip.PYTHONUTF8).toBe('1')
      // the other two steps are not pip: they get the app's own base environment (PIP_NO_INDEX) as before
      expect(f.calls[0].env.PIP_NO_INDEX).toBe('1')
      expect(f.calls[2].env.PIP_NO_INDEX).toBe('1')
    } finally {
      vi.unstubAllEnvs()
    }
  })
})

describe('review fixes: stopping an install when the app quits', () => {
  /** A runner whose pip call waits until it is stopped, like a real pip being ended through its host. */
  function hanging(): { run: LpipsRunner; calls: string[]; pipStarted: Promise<void>; pipSignal: () => AbortSignal | undefined } {
    const calls: string[] = []
    let signal: AbortSignal | undefined
    let started!: () => void
    const pipStarted = new Promise<void>((r) => (started = r))
    const inner = fake()
    const run: LpipsRunner = async (python, args, env, ms, sig) => {
      if (args[0] !== '-m') {
        calls.push(args[1] === 'import lpips' ? 'import' : 'check')
        return inner.run(python, args, env, ms, sig)
      }
      calls.push('pip')
      // the staging folder pip is working in
      const target = args[args.indexOf('--target') + 1]
      mkdirSync(join(target, 'lpips'), { recursive: true })
      writeFileSync(join(target, 'lpips', '__init__.py'), '')
      signal = sig
      started()
      await new Promise<void>((resolve) => sig?.addEventListener('abort', () => resolve(), { once: true }))
      return { code: null, output: 'stopped' }
    }
    return { run, calls, pipStarted, pipSignal: () => signal }
  }

  it('dispose stops a running install through the runner, removes its staging folder and puts nothing in place', async () => {
    const h = hanging()
    const svc = service(h.run)
    const install = svc.install()
    await h.pipStarted
    expect(svc.status().busy).toBe(true)
    expect(h.pipSignal()?.aborted).toBe(false)
    await svc.dispose()
    expect(h.pipSignal()?.aborted).toBe(true)
    const r = await install
    expect(r.ok).toBe(false)
    expect(r.message).toContain('app is closing')
    expect(h.calls).toEqual(['check', 'pip'])
    expect(existsSync(lpipsStagingOf(dir))).toBe(false)
    expect(existsSync(dir)).toBe(false)
    expect(svc.status()).toEqual({ installed: false, busy: false })
  })

  it('after dispose no install starts, and dispose with nothing running returns at once', async () => {
    const f = fake()
    const svc = service(f.run)
    await svc.dispose()
    const r = await svc.install()
    expect(r).toMatchObject({ ok: false, message: 'The app is closing.' })
    expect(f.calls).toEqual([])
  })

  it('dispose does not wait for ever for a runner that never ends', async () => {
    const svc = service(() => new Promise<RunResult>(() => undefined), { disposeWaitMs: 30 })
    void svc.install()
    await new Promise((r) => setTimeout(r, 5))
    const t = Date.now()
    await svc.dispose()
    expect(Date.now() - t).toBeLessThan(2000)
  })

  it('the quit order in index.ts stops LPIPS together with the other services', () => {
    const src = readFileSync(join(__dirname, '..', 'src', 'main', 'index.ts'), 'utf8')
    const quit = src.slice(src.indexOf("app.on('before-quit'"))
    const all = quit.slice(quit.indexOf('Promise.all(['), quit.indexOf(']', quit.indexOf('Promise.all([')))
    for (const s of ['ownServer', 'quant', 'loraMerge', 'extract', 'combine', 'diff', 'scores', 'lpips']) expect(all).toContain(`${s}.dispose()`)
  })
})

describe('pip is stopped when it takes too long', () => {
  /** A hosted process that never ends by itself: it ends when it is stopped, as a real one does. */
  function stuckHost(): { start: Parameters<typeof hostedRunner>[1]; stops: Array<{ ctrlCTimeoutMs?: number }>; spec: () => { target: string[] } | null } {
    const stops: Array<{ ctrlCTimeoutMs?: number }> = []
    let spec: { target: string[] } | null = null
    const start = ((s: { target: string[] }) => {
      spec = s
      let finish!: (e: { code: number | null }) => void
      const done = new Promise<{ code: number | null }>((r) => (finish = r))
      return Object.assign(new EventEmitter(), {
        started: Promise.resolve({}),
        done,
        stop: async (o: { ctrlCTimeoutMs?: number } = {}) => {
          stops.push(o)
          finish({ code: null })
        }
      })
    }) as unknown as Parameters<typeof hostedRunner>[1]
    return { start, stops, spec: () => spec }
  }

  afterEach(() => vi.useRealTimers())

  it('the limit is 900 seconds', () => {
    expect(PIP_TIMEOUT_MS).toBe(900_000)
  })

  it('the real runner stops the process after the limit, and not before, and says it timed out', async () => {
    vi.useFakeTimers()
    const h = stuckHost()
    const run = hostedRunner('C:\\h', h.start)
    const result = run(PYTHON, ['-m', 'pip', 'install', 'lpips'], {}, PIP_TIMEOUT_MS)
    await vi.advanceTimersByTimeAsync(PIP_TIMEOUT_MS - 1)
    expect(h.stops).toEqual([])
    await vi.advanceTimersByTimeAsync(1)
    expect(h.stops).toHaveLength(1)
    expect(await result).toEqual({ code: null, output: '', timedOut: true })
    expect(h.spec()?.target).toEqual([PYTHON, '-m', 'pip', 'install', 'lpips'])
  })

  it('a process that ends in time is not marked as timed out', async () => {
    vi.useFakeTimers()
    const ended = (() => Object.assign(new EventEmitter(), { started: Promise.resolve({}), done: Promise.resolve({ code: 0 }), stop: async () => undefined })) as unknown as Parameters<typeof hostedRunner>[1]
    const result = await hostedRunner('C:\\h', ended)(PYTHON, ['-c', 'pass'], {}, 1000)
    expect(result).toEqual({ code: 0, output: '' })
  })

  it('an install whose pip ran out of time fails with a clear message, installs nothing and leaves no staging folder', async () => {
    const calls: string[][] = []
    const inner = fake()
    const run: LpipsRunner = async (python, args, env, ms, sig) => {
      calls.push(args)
      if (args[0] === '-m') {
        const target = args[args.indexOf('--target') + 1]
        mkdirSync(join(target, 'lpips'), { recursive: true })
        writeFileSync(join(target, 'lpips', '__init__.py'), '')
        expect(ms).toBe(PIP_TIMEOUT_MS)
        return { code: null, output: 'Collecting lpips\n', timedOut: true }
      }
      return inner.run(python, args, env, ms, sig)
    }
    const svc = service(run)
    const r = await svc.install()
    expect(r.ok).toBe(false)
    expect(r.message).toBe('pip could not install LPIPS: pip was stopped after 15 minutes because it had not finished. Nothing was installed. Check the network connection and press the button again.')
    expect(calls.map((c) => c[0])).toEqual(['-c', '-m'])
    expect(existsSync(lpipsStagingOf(dir))).toBe(false)
    expect(existsSync(dir)).toBe(false)
    expect(svc.status()).toEqual({ installed: false, busy: false })
  })
})

describe('the refusal names what is busy', () => {
  it('scores, a Quantize verification, or the general text when the app does not say', async () => {
    const f = fake()
    const scores = await service(f.run, { isBusy: () => true, busyWhat: () => 'Scores are being made' }).install()
    expect(scores.message).toBe('Scores are being made. Wait for it to finish first.')
    const verify = await service(f.run, { isBusy: () => true, busyWhat: () => 'A Quantize verification is running' }).install()
    expect(verify.message).toBe('A Quantize verification is running. Wait for it to finish first.')
    const general = await service(f.run, { isBusy: () => true }).install()
    expect(general.message).toBe('Scores are being made or a Quantize verification is running. Wait for it to finish first.')
    expect(f.calls).toEqual([])
    expect(existsSync(dir)).toBe(false)
  })

  it('index.ts gives it the scores and the Quantize verification, and not the whole quantizer (its own install would refuse itself)', () => {
    const src = readFileSync(join(__dirname, '..', 'src', 'main', 'index.ts'), 'utf8')
    const at = src.indexOf('lpips = new LpipsService(')
    const block = src.slice(at, src.indexOf('})', at))
    expect(block).toContain('isBusy: () => scores.isBusy() || quant.usesLpipsFolder()')
    expect(block).toContain('A Quantize verification is running')
    expect(block).not.toContain('quant.isBusy()')
  })
})
