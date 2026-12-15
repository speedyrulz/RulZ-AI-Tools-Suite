import { mkdir, mkdtemp, rm, symlink, writeFile, lstat } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { findApp } from '@shared/catalog'
import { GB, type CleanupContext, type Install } from '@shared/maintenance'
import type { AppView, InstalledInfo } from '@shared/types'
import { listCleanup, runCleanup } from '../src/main/cleanup'
import { folderSize, measureAll, measureInstall } from '../src/main/diskUse'
import { checkAll, guard, mapLimit, realDeps, type HealthDeps } from '../src/main/healthCheck'
import { Maintenance } from '../src/main/maintenance'

let root: string
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'rulz-maint-'))
})
afterEach(async () => {
  await rm(root, { recursive: true, force: true })
})

async function file(path: string, bytes: number): Promise<void> {
  await mkdir(join(path, '..'), { recursive: true })
  await writeFile(path, Buffer.alloc(bytes, 1))
}

describe('folderSize', () => {
  it('adds up files in nested folders', async () => {
    await file(join(root, 'a.bin'), 100)
    await file(join(root, 'sub', 'b.bin'), 250)
    await file(join(root, 'sub', 'deeper', 'c.bin'), 1000)
    expect(await folderSize(root)).toBe(1350)
  })

  it('counts a missing folder as nothing', async () => {
    expect(await folderSize(join(root, 'nope'))).toBe(0)
  })

  it('does not follow a junction, also one that points back up the tree', async () => {
    const big = join(root, 'elsewhere')
    await file(join(big, 'huge.bin'), 50_000)
    const tree = join(root, 'tree')
    await file(join(tree, 'small.bin'), 10)
    await symlink(big, join(tree, 'link-to-big'), 'junction')
    await symlink(tree, join(tree, 'link-to-self'), 'junction')
    const link = await lstat(join(tree, 'link-to-big'))
    expect(link.isSymbolicLink()).toBe(true)
    const size = await folderSize(tree)
    // The 10-byte file plus the links themselves, never the 50,000 bytes behind one of them.
    expect(size).toBeGreaterThanOrEqual(10)
    expect(size).toBeLessThan(5_000)
  })

  it('counts a link given as the root as the link only', async () => {
    const big = join(root, 'elsewhere')
    await file(join(big, 'huge.bin'), 50_000)
    const link = join(root, 'link')
    await symlink(big, link, 'junction')
    expect(await folderSize(link)).toBeLessThan(5_000)
  })

  it('reports progress and stops when cancelled', async () => {
    for (let i = 0; i < 30; i++) await file(join(root, `d${i}`, 'f.bin'), 1)
    let seen = 0
    await folderSize(root, { onEntries: (n) => (seen += n) })
    expect(seen).toBe(60)
    const abort = new AbortController()
    abort.abort()
    expect(await folderSize(root, { signal: abort.signal })).toBe(0)
  })

  it('keeps going over a big tree without holding its files (a few thousand files)', async () => {
    for (let d = 0; d < 20; d++) for (let f = 0; f < 150; f++) await file(join(root, `d${d}`, `f${f}`), 2)
    expect(await folderSize(root)).toBe(20 * 150 * 2)
  })
})

describe('measureInstall and measureAll', () => {
  it('splits an install folder into program, environment, models, outputs and other', async () => {
    await file(join(root, 'run.bat'), 10)
    await file(join(root, 'pkg', 'code.py'), 20)
    await file(join(root, '.venv', 'Lib', 'x.py'), 400)
    await file(join(root, 'models', 'w.safetensors'), 8000)
    await file(join(root, 'output', 'a.png'), 300)
    await file(join(root, 'datasets', 'img.png'), 50)
    expect(await measureInstall(root)).toEqual({ program: 30, venv: 400, models: 8000, outputs: 300, other: 50 })
    expect(await measureInstall(join(root, 'nope'))).toBeNull()
  })

  it('measures installs and caches, skips an install whose folder is gone, and gives nothing when cancelled', async () => {
    const app = join(root, 'App')
    await file(join(app, 'a.bin'), 100)
    await file(join(app, 'models', 'm.bin'), 900)
    const hf = join(root, 'hf')
    await file(join(hf, 'blob'), 5000)
    const progress = vi.fn()
    const report = await measureAll(
      [
        { appId: 'a', name: 'App', dir: app },
        { appId: 'gone', name: 'Gone', dir: join(root, 'Gone') }
      ],
      { HF_HOME: hf, TORCH_HOME: join(root, 'no-torch'), LOCALAPPDATA: join(root, 'no-local') },
      join(root, 'home'),
      { onProgress: progress, now: () => 42 }
    )
    expect(report?.measuredAt).toBe(42)
    expect(report?.apps).toEqual([{ appId: 'a', name: 'App', dir: app, total: 1000, program: 100, venv: 0, models: 900, outputs: 0, other: 0 }])
    expect(report?.caches.map((c) => [c.id, c.bytes])).toEqual([
      ['huggingface', 5000],
      ['pip', null],
      ['torch', null]
    ])
    expect(progress).toHaveBeenCalled()
    expect(progress.mock.calls.at(-1)![0].files).toBeGreaterThan(0)

    const abort = new AbortController()
    abort.abort()
    expect(await measureAll([{ appId: 'a', name: 'App', dir: app }], {}, root, { signal: abort.signal })).toBeNull()
  })
})

describe('Clean up on real folders', () => {
  let installs: Install[]
  let busy: Set<string>
  let ctx: CleanupContext
  const pip = () => join(root, 'Local', 'pip', 'Cache')

  beforeEach(async () => {
    busy = new Set()
    installs = [
      { appId: 'a', dir: join(root, 'Apps', 'A'), managed: true },
      { appId: 'b', dir: join(root, 'Apps', 'B'), managed: true }
    ]
    ctx = {
      installs,
      pipCache: pip(),
      busy: (id) => busy.has(id),
      anyBusy: () => busy.size > 0,
      installPresent: (dir) => dir.length > 0
    }
    await file(join(root, 'Apps', 'A', 'keep.txt'), 1)
    await file(join(root, 'Apps', 'A.rulz-old', 'old.bin'), 700)
    await file(join(root, 'Apps', 'A.rulz-new', 'new.bin'), 300)
    await file(join(root, 'Apps', 'B.rulz-new', 'new.bin'), 40)
    await file(join(pip(), 'x', 'wheel.whl'), 2000)
  })

  const env = (): Record<string, string> => ({ LOCALAPPDATA: join(root, 'Local') })

  it('lists the leftovers and the pip cache with their sizes, and nothing else', async () => {
    const list = await listCleanup(ctx, env(), join(root, 'home'), (id) => id.toUpperCase())
    expect(list.map((i) => [i.kind, i.appId, i.bytes])).toEqual([
      ['old', 'a', 700],
      ['new', 'a', 300],
      ['new', 'b', 40],
      ['pip', null, 2000]
    ])
  })

  it('leaves out an app with a job running, and the pip cache while any job runs', async () => {
    busy.add('a')
    const list = await listCleanup(ctx, env(), join(root, 'home'), (id) => id)
    expect(list.map((i) => [i.kind, i.appId])).toEqual([['new', 'b']])
  })

  it('moves what matches to the trash function and reports each', async () => {
    const trash = vi.fn(async (_p: string) => undefined)
    const paths = [join(root, 'Apps', 'A.rulz-old'), join(root, 'Apps', 'B.rulz-new'), pip()]
    const r = await runCleanup(paths, ctx, { trash })
    expect(r.moved).toEqual(paths)
    expect(r.failed).toEqual([])
    expect(trash.mock.calls.map((c) => c[0])).toEqual(paths)
  })

  it('never touches anything else, and says why', async () => {
    const trash = vi.fn(async (_p: string) => undefined)
    const r = await runCleanup([join(root, 'Apps', 'A'), join(root, 'Apps', 'A', 'keep.txt'), join(root, 'Apps', 'A.rulz-old', 'old.bin'), root], ctx, { trash })
    expect(trash).not.toHaveBeenCalled()
    expect(r.moved).toEqual([])
    expect(r.failed).toHaveLength(4)
  })

  it('looks again at the rule just before each move: a job started after the list was made stops it', async () => {
    const trash = vi.fn(async (_p: string) => undefined)
    busy.add('b')
    const r = await runCleanup([join(root, 'Apps', 'A.rulz-new'), join(root, 'Apps', 'B.rulz-new')], ctx, { trash })
    expect(r.moved).toEqual([join(root, 'Apps', 'A.rulz-new')])
    expect(r.failed.map((f) => f.path)).toEqual([join(root, 'Apps', 'B.rulz-new')])
  })

  it('refuses a junction with the right name, and a file with it, and a folder that is gone', async () => {
    const target = join(root, 'precious')
    await file(join(target, 'model.safetensors'), 10)
    await rm(join(root, 'Apps', 'B.rulz-new'), { recursive: true })
    await symlink(target, join(root, 'Apps', 'B.rulz-new'), 'junction')
    await rm(join(root, 'Apps', 'A.rulz-new'), { recursive: true })
    await writeFile(join(root, 'Apps', 'A.rulz-new'), 'x')
    await rm(join(root, 'Apps', 'A.rulz-old'), { recursive: true })
    const trash = vi.fn(async (_p: string) => undefined)
    const paths = [join(root, 'Apps', 'B.rulz-new'), join(root, 'Apps', 'A.rulz-new'), join(root, 'Apps', 'A.rulz-old')]
    const r = await runCleanup(paths, ctx, { trash })
    expect(trash).not.toHaveBeenCalled()
    expect(r.failed.map((f) => f.reason)).toEqual(['It is a link, and links are never moved', 'It is a file, not a folder', 'It is already gone'])
    const list = await listCleanup(ctx, env(), join(root, 'home'), (id) => id)
    expect(list.map((i) => i.path)).toEqual([pip()])
  })

  it('goes on after a failing move and counts each path once', async () => {
    const trash = vi.fn(async (p: string) => {
      if (p.endsWith('A.rulz-old')) throw new Error('in use')
    })
    const r = await runCleanup([join(root, 'Apps', 'A.rulz-old'), join(root, 'Apps', 'A.rulz-old'), join(root, 'Apps', 'A.rulz-new')], ctx, { trash })
    expect(r.failed).toEqual([{ path: join(root, 'Apps', 'A.rulz-old'), reason: 'in use' }])
    expect(r.moved).toEqual([join(root, 'Apps', 'A.rulz-new')])
  })

  it('works through the Maintenance class with the job state of the app manager', async () => {
    const trash = vi.fn(async (_p: string) => undefined)
    const view = (id: string, dir: string): AppView => ({ app: { ...findApp('rulz-trainer')!, id }, installed: { dir, managed: true } }) as unknown as AppView
    const m = new Maintenance({
      userData: join(root, 'ud'),
      views: () => [view('a', join(root, 'Apps', 'A')), view('b', join(root, 'Apps', 'B'))],
      busy: (id) => busy.has(id),
      anyBusy: () => busy.size > 0,
      trash,
      env: env(),
      home: join(root, 'home'),
      emitRow: () => undefined,
      emitProgress: () => undefined
    })
    expect((await m.cleanupList()).map((i) => i.kind)).toEqual(['old', 'new', 'new', 'pip'])
    busy.add('a')
    const r = await m.cleanup([join(root, 'Apps', 'A.rulz-old'), join(root, 'Apps', 'B.rulz-new')])
    // A's job stops A's leftover; B has none, so B's goes.
    expect(r.moved).toEqual([join(root, 'Apps', 'B.rulz-new')])
    expect(r.failed.map((f) => f.path)).toEqual([join(root, 'Apps', 'A.rulz-old')])
    // While any job runs the pip cache is refused as well.
    expect((await m.cleanup([pip()])).failed).toHaveLength(1)
    busy.clear()
    expect((await m.cleanup([pip()])).moved).toEqual([pip()])
  })

  it('keeps the measured sizes between runs, only a whole measurement', async () => {
    const view = { app: findApp('rulz-trainer')!, installed: { dir: join(root, 'Apps', 'A'), managed: true } } as unknown as AppView
    await mkdir(join(root, 'ud'), { recursive: true })
    const m = new Maintenance({
      userData: join(root, 'ud'),
      views: () => [view],
      busy: () => false,
      anyBusy: () => false,
      trash: async () => undefined,
      env: { HF_HOME: join(root, 'x1'), TORCH_HOME: join(root, 'x2'), LOCALAPPDATA: join(root, 'x3') },
      home: root,
      emitRow: () => undefined,
      emitProgress: () => undefined
    })
    expect(await m.cachedDisk()).toBeNull()
    const first = m.measureDisk()
    m.cancelDisk()
    expect(await first).toBeNull()
    expect(await m.cachedDisk()).toBeNull()
    const report = await m.measureDisk()
    expect(report?.apps[0].appId).toBe('rulz-trainer')
    expect((await m.cachedDisk())?.measuredAt).toBe(report?.measuredAt)
  })
})

// ---------- The health check on a fake PC ----------

function installed(over: Partial<InstalledInfo> = {}): InstalledInfo {
  return {
    dir: 'D:\\Apps\\T',
    launchPath: 'D:\\Apps\\T\\run_webui.bat',
    launchArgs: [],
    version: 'v1',
    method: 'git',
    managed: true,
    installedAt: '',
    shortcuts: { desktop: null, startMenu: null },
    components: [],
    needsSetup: false,
    ...over
  }
}

function view(id: string, info: Partial<InstalledInfo> | null, missing = false): AppView {
  return { app: findApp(id)!, installed: info ? installed(info) : null, missing } as unknown as AppView
}

/** A PC with D:\Apps\<name> folders; `files` are the paths that exist. */
function fakePc(over: Partial<HealthDeps> & { files?: string[]; site?: Record<string, string[]>; meta?: Record<string, string> } = {}): HealthDeps & { calls: Record<string, number> } {
  const files = new Set((over.files ?? []).map((f) => f.toLowerCase()))
  const calls: Record<string, number> = { nvidia: 0, wsl: 0, python: 0 }
  const deps: HealthDeps = {
    exists: (p) => files.has(p.toLowerCase()),
    list: async (dir) => over.site?.[dir] ?? null,
    head: async (f) => over.meta?.[f] ?? null,
    python: async () => 'Python 3.12.4 (main)',
    nvidia: async () => 'CUDA Version: 12.9',
    wsl: async () => ['Ubuntu-24.04'],
    free: async () => 200 * GB,
    ...over
  }
  const counted = (name: 'nvidia' | 'wsl' | 'python', fn: (...a: never[]) => Promise<unknown>) => async (...a: never[]) => {
    calls[name]++
    return fn(...a)
  }
  deps.nvidia = counted('nvidia', deps.nvidia) as HealthDeps['nvidia']
  deps.wsl = counted('wsl', deps.wsl) as HealthDeps['wsl']
  deps.python = counted('python', deps.python) as HealthDeps['python']
  return Object.assign(deps, { calls })
}

const SITE = 'D:\\Apps\\T\\venv\\Lib\\site-packages'
const trainerFiles = ['D:\\Apps\\T', 'D:\\Apps\\T\\venv\\Scripts\\python.exe']

describe('checkAll on a fake PC', () => {
  it('passes a healthy app, with each fact in plain words', async () => {
    const pc = fakePc({ files: trainerFiles, site: { [SITE]: ['torch-2.9.0+cu128.dist-info'] }, meta: { [`${SITE}\\torch-2.9.0+cu128.dist-info\\METADATA`]: 'Version: 2.9.0+cu128\n' } })
    const [row] = await checkAll([view('rulz-trainer', {})], pc)
    expect(row.level).toBe('ok')
    expect(row.repair).toBe(false)
    const text = row.items.map((i) => i.text).join('\n')
    expect(text).toContain('Install folder found')
    expect(text).toContain('Setup finished')
    expect(text).toContain('Python 3.12.4 runs in venv')
    expect(text).toContain('PyTorch 2.9.0+cu128 (CUDA 12.8) fits the driver (CUDA 12.9)')
    expect(text).toContain('Free space on D:')
  })

  it('says a missing install folder is a problem and stops there', async () => {
    const [row] = await checkAll([view('rulz-trainer', {})], fakePc())
    expect(row.level).toBe('danger')
    expect(row.items).toHaveLength(1)
    expect(row.repair).toBe(false)
  })

  it('offers Repair for unfinished setup, and not for an app the launcher did not install', async () => {
    const pc = fakePc({ files: trainerFiles })
    const rows = await checkAll([view('rulz-trainer', { needsSetup: true }), view('music-trainer', { needsSetup: true, managed: false })], pc)
    expect(rows[0].items.some((i) => i.level === 'warn' && /Setup is not finished/.test(i.text))).toBe(true)
    expect(rows[0].repair).toBe(true)
    expect(rows[1].repair).toBe(false)
  })

  it('reports missing files as the cards do', async () => {
    const [row] = await checkAll([view('rulz-trainer', {}, true)], fakePc({ files: trainerFiles }))
    expect(row.items.find((i) => i.level === 'danger')?.text).toMatch(/Files missing/)
  })

  it('offers Repair when the environment\'s Python does not run, or the folder is gone', async () => {
    const [bad] = await checkAll([view('rulz-trainer', {})], fakePc({ files: trainerFiles, python: async () => null }))
    expect(bad.level).toBe('danger')
    expect(bad.repair).toBe(true)
    const [gone] = await checkAll([view('rulz-trainer', {})], fakePc({ files: ['D:\\Apps\\T'] }))
    expect(gone.repair).toBe(true)
    expect(gone.items.some((i) => /environment folder.*missing/.test(i.text))).toBe(true)
  })

  it('skips the Python checks for an app without a Windows environment', async () => {
    const pc = fakePc({ files: ['D:\\Apps\\T'] })
    const [row] = await checkAll([view('image-grid', { dir: 'D:\\Apps\\T', launchPath: 'D:\\Apps\\T\\g.exe' })], pc)
    expect(pc.calls.python).toBe(0)
    expect(row.repair).toBe(false)
    expect(row.level).toBe('ok')
  })

  it('names a PyTorch that needs a newer CUDA than the driver', async () => {
    const pc = fakePc({
      files: trainerFiles,
      site: { [SITE]: ['torch-2.10.0+cu130.dist-info'] },
      meta: { [`${SITE}\\torch-2.10.0+cu130.dist-info\\METADATA`]: 'Version: 2.10.0+cu130\n' }
    })
    const [row] = await checkAll([view('rulz-trainer', {})], pc)
    expect(row.level).toBe('danger')
    expect(row.items.find((i) => i.level === 'danger')?.text).toContain('needs CUDA 13.0, but the NVIDIA driver offers only 12.9')
  })

  it('warns about a CPU build or no driver only for apps that need the GPU', async () => {
    const site = { [SITE]: ['torch-2.9.0+cpu.dist-info'] }
    const meta = { [`${SITE}\\torch-2.9.0+cpu.dist-info\\METADATA`]: 'Version: 2.9.0+cpu\n' }
    const [heavy] = await checkAll([view('rulz-trainer', {})], fakePc({ files: trainerFiles, site, meta }))
    expect(heavy.items.find((i) => /CPU build/.test(i.text))?.level).toBe('warn')
    const light = findApp('model-library')!
    expect(light.gpuHeavy).toBeFalsy()
    const lightSite = 'D:\\Apps\\L\\.venv\\Lib\\site-packages'
    const [other] = await checkAll(
      [view('model-library', { dir: 'D:\\Apps\\L', launchPath: 'D:\\Apps\\L\\start-windows.bat' })],
      fakePc({
        files: ['D:\\Apps\\L', 'D:\\Apps\\L\\.venv\\Scripts\\python.exe'],
        site: { [lightSite]: ['torch-2.9.0+cpu.dist-info'] },
        meta: { [`${lightSite}\\torch-2.9.0+cpu.dist-info\\METADATA`]: 'Version: 2.9.0+cpu\n' }
      })
    )
    expect(other.items.find((i) => /CPU build/.test(i.text))?.level).toBe('ok')

    const cuda = { [SITE]: ['torch-2.9.0+cu128.dist-info'] }
    const cudaMeta = { [`${SITE}\\torch-2.9.0+cu128.dist-info\\METADATA`]: 'Version: 2.9.0+cu128\n' }
    const [noDriver] = await checkAll([view('rulz-trainer', {})], fakePc({ files: trainerFiles, site: cuda, meta: cudaMeta, nvidia: async () => null }))
    expect(noDriver.items.find((i) => /No NVIDIA driver found/.test(i.text))?.level).toBe('warn')
  })

  it('finds the onnxruntime clash on a real folder of dist-info names', async () => {
    const site = join(root, 'venv', 'Lib', 'site-packages')
    await mkdir(join(site, 'onnxruntime-1.20.1.dist-info'), { recursive: true })
    await mkdir(join(site, 'onnxruntime_gpu-1.20.1.dist-info'), { recursive: true })
    await mkdir(join(root, 'venv', 'Scripts'), { recursive: true })
    await writeFile(join(root, 'venv', 'Scripts', 'python.exe'), '')
    const real = realDeps()
    const pc = fakePc({ list: real.list, exists: real.exists })
    const [row] = await checkAll([view('rulz-trainer', { dir: root, launchPath: join(root, 'run_webui.bat') })], pc)
    expect(row.items.find((i) => /onnxruntime/.test(i.text))?.level).toBe('danger')
    expect(row.items.find((i) => /onnxruntime/.test(i.text))?.text).toContain('Uninstall onnxruntime and keep onnxruntime-gpu')
  })

  it('checks WSL once for the apps that run in it', async () => {
    const files = ['D:\\Apps\\C', 'D:\\Apps\\C\\RulZ ComfyUI Launcher.exe']
    const a = view('comfyui-launcher', { dir: 'D:\\Apps\\C', launchPath: 'D:\\Apps\\C\\x.exe', managed: false })
    const b = view('model-merger', { dir: 'D:\\Apps\\C', launchPath: 'D:\\Apps\\C\\x.exe', managed: false })
    const ok = fakePc({ files })
    const rows = await checkAll([a, b], ok)
    expect(ok.calls.wsl).toBe(1)
    expect(rows.every((r) => r.items.some((i) => i.level === 'ok' && /WSL distro Ubuntu-24.04 found/.test(i.text)))).toBe(true)
    const other = await checkAll([a], fakePc({ files, wsl: async () => ['Debian'] }))
    expect(other[0].items.find((i) => /WSL/.test(i.text))?.level).toBe('warn')
    const none = await checkAll([a], fakePc({ files, wsl: async () => [] }))
    expect(none[0].items.find((i) => /WSL/.test(i.text))?.level).toBe('danger')
    const unreachable = await checkAll([a], fakePc({ files, wsl: async () => null }))
    expect(unreachable[0].items.find((i) => /WSL/.test(i.text))?.level).toBe('warn')
  })

  it('asks nvidia-smi once however many apps use PyTorch', async () => {
    const meta = { [`${SITE}\\torch-2.9.0+cu128.dist-info\\METADATA`]: 'Version: 2.9.0+cu128\n' }
    const pc = fakePc({ files: trainerFiles, site: { [SITE]: ['torch-2.9.0+cu128.dist-info'] }, meta })
    await checkAll([view('rulz-trainer', {}), view('rulz-trainer', {}), view('rulz-trainer', {})], pc)
    expect(pc.calls.nvidia).toBe(1)
  })

  it('rates free space', async () => {
    const lowest = async (free: number) => (await checkAll([view('image-grid', { dir: 'D:\\G', launchPath: 'D:\\G\\g.exe' })], fakePc({ files: ['D:\\G'], free: async () => free })))[0]
    expect((await lowest(30 * GB)).level).toBe('ok')
    expect((await lowest(10 * GB)).level).toBe('warn')
    expect((await lowest(2 * GB)).level).toBe('danger')
    const unknown = (await checkAll([view('image-grid', { dir: 'D:\\G', launchPath: 'D:\\G\\g.exe' })], fakePc({ files: ['D:\\G'], free: async () => null })))[0]
    expect(unknown.items.at(-1)?.level).toBe('warn')
  })

  it('runs at most three apps at once and one failing app never stops the others', async () => {
    let now = 0
    let most = 0
    const pc = fakePc({
      files: ['D:\\G'],
      free: async () => {
        now++
        most = Math.max(most, now)
        await new Promise((r) => setTimeout(r, 10))
        now--
        return 100 * GB
      }
    })
    const bad = view('rulz-studio', { dir: 'D:\\Boom', launchPath: 'x' })
    const original = pc.exists
    pc.exists = (p) => {
      if (p.startsWith('D:\\Boom')) throw new Error('disk on fire')
      return original(p)
    }
    const good = (id: string) => view(id, { dir: 'D:\\G', launchPath: 'D:\\G\\g.exe' })
    const seen: string[] = []
    const rows = await checkAll([good('image-grid'), good('image-organizer'), bad, good('image-tournament'), good('clip-extractor'), good('coding-agent')], pc, (r) => seen.push(r.appId))
    expect(most).toBeLessThanOrEqual(3)
    expect(most).toBeGreaterThan(1)
    expect(rows).toHaveLength(6)
    expect(rows[2].items[0].text).toMatch(/The check failed: disk on fire/)
    expect(rows.filter((r) => r.level === 'ok')).toHaveLength(5)
    expect(seen).toHaveLength(6)
  })

  it('skips apps that are not installed', async () => {
    expect(await checkAll([view('rulz-trainer', null)], fakePc())).toEqual([])
  })
})

describe('guard and mapLimit', () => {
  it('gives the fallback for a step that hangs or fails', async () => {
    expect(await guard(() => new Promise<string>(() => undefined), 'late', 20)).toBe('late')
    expect(await guard(async () => Promise.reject(new Error('x')), 'failed', 20)).toBe('failed')
    expect(await guard(async () => 'fine', 'late', 20)).toBe('fine')
  })

  it('keeps to its limit', async () => {
    let now = 0
    let most = 0
    await mapLimit([1, 2, 3, 4, 5, 6, 7], 2, async () => {
      now++
      most = Math.max(most, now)
      await new Promise((r) => setTimeout(r, 5))
      now--
    })
    expect(most).toBe(2)
  })
})
