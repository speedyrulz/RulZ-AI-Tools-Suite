// The Windows helpers in src/main/win: environment, paths, retry on lock, free space, folder walk, process facts.
import { spawn, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { homedir, tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { staleMismatch } from '../src/main/server/serverRecord'
import { pythonEnv, PYTHON_BASE_ENV } from '../src/main/win/env'
import { comparablePath, expandHome, isFullWindowsPath, isInsideOrSame, isWslPath, joinInside, namePartProblem, relativeNameParts, samePath } from '../src/main/win/paths'
import { startHostedProcess, type HostedProcess } from '../src/main/win/processHost'
import { parseProcessQuery, processQueryScript, queryProcess, splitCommandLine } from '../src/main/win/processInfo'
import { isLockError, retryOnLock, unlinkWithRetry, writeFileAtomic } from '../src/main/win/retry'
import { freeMemoryBytes, freeSpaceBytes, totalMemoryBytes } from '../src/main/win/system'
import { walkFiles } from '../src/main/win/walk'

const isWin = process.platform === 'win32'
const err = (code: string): NodeJS.ErrnoException => Object.assign(new Error(code), { code })

let dir: string
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-win-'))
})
afterEach(() => rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }))

describe('pythonEnv', () => {
  it('adds the base variables, drops __PYVENV_LAUNCHER__ and matches names without case', () => {
    const env = pythonEnv({ CUDA_VISIBLE_DEVICES: '-1', PATH: 'C:\\x' }, { Path: 'C:\\old', __pyvenv_launcher__: 'C:\\v\\python.exe', PYTHONUTF8: '0', Keep: 'y' })
    for (const [k, v] of Object.entries(PYTHON_BASE_ENV)) expect(env[k]).toBe(v)
    expect(env.CUDA_VISIBLE_DEVICES).toBe('-1')
    expect(env.PATH).toBe('C:\\x')
    expect('Path' in env).toBe(false)
    expect(Object.keys(env).some((k) => k.toLowerCase() === '__pyvenv_launcher__')).toBe(false)
    expect(env.Keep).toBe('y')
  })
  it('an undefined value removes a variable', () => {
    expect('CUDA_VISIBLE_DEVICES' in pythonEnv({ CUDA_VISIBLE_DEVICES: undefined }, { cuda_visible_devices: '0' })).toBe(false)
    expect(Object.keys(pythonEnv({ CUDA_VISIBLE_DEVICES: undefined }, { cuda_visible_devices: '0' })).some((k) => /cuda_visible/i.test(k))).toBe(false)
  })
})

describe('Windows paths', () => {
  it('expands a leading ~ only', () => {
    expect(expandHome('~', 'C:\\Users\\me')).toBe('C:\\Users\\me')
    expect(expandHome('~\\a', 'C:\\Users\\me')).toBe('C:\\Users\\me\\a')
    expect(expandHome('~/a/b', 'C:\\Users\\me')).toBe('C:\\Users\\me\\a\\b')
    expect(expandHome('~a')).toBe('~a')
    expect(expandHome('C:\\~\\a')).toBe('C:\\~\\a')
    expect(expandHome('~')).toBe(homedir())
  })
  it('knows full Windows paths and WSL paths', () => {
    for (const p of ['C:\\a', 'c:/a', 'D:\\', '\\\\server\\share\\x', '//server/share']) expect(isFullWindowsPath(p)).toBe(true)
    for (const p of ['a', 'C:a', '\\a', '/home/x', '~/x', '\\\\?\\', '']) expect(isFullWindowsPath(p)).toBe(false)
    expect(isWslPath('\\\\wsl.localhost\\Ubuntu\\home')).toBe(true)
    expect(isWslPath('//wsl$/Ubuntu')).toBe(true)
    expect(isWslPath('\\\\nas\\wsl')).toBe(false)
  })
  it('refuses names Windows cannot use', () => {
    expect(namePartProblem('model.safetensors')).toBeNull()
    expect(namePartProblem('a:b')).toMatch(/character/)
    expect(namePartProblem('a?')).toMatch(/character/)
    expect(namePartProblem('tab\there')).toMatch(/character/)
    expect(namePartProblem('end.')).toMatch(/dot or a space/)
    expect(namePartProblem('end ')).toMatch(/dot or a space/)
    for (const r of ['CON', 'nul.txt', 'com1', 'LPT9.safetensors', 'conin$', 'COM\u00b9']) expect(namePartProblem(r)).toMatch(/reserves/)
    expect(namePartProblem('console')).toBeNull()
    expect(namePartProblem('..')).not.toBeNull()
  })
  it('splits relative names and refuses absolute ones and ..', () => {
    expect(relativeNameParts('sub/a.safetensors')).toEqual(['sub', 'a.safetensors'])
    expect(relativeNameParts('sub\\x\\a.safetensors')).toEqual(['sub', 'x', 'a.safetensors'])
    for (const bad of ['', '../a', 'a/../b', 'C:a', 'C:\\a', '\\a', '/a', 'a/./b']) expect(() => relativeNameParts(bad)).toThrow()
    expect(() => relativeNameParts('a/aux')).toThrow(/reserves/)
    expect(joinInside('C:\\m', 'loras/x.safetensors')).toBe('C:\\m\\loras\\x.safetensors')
    expect(relativeNameParts('a//b')).toEqual(['a', 'b'])
  })
  it('compares paths the Windows way', () => {
    expect(samePath('C:\\A\\b\\', 'c:/a/B')).toBe(true)
    expect(samePath('C:\\a\\b', 'C:\\a\\b-backup')).toBe(false)
    expect(comparablePath('C:\\')).toBe('c:\\')
    expect(isInsideOrSame('C:\\ai\\ComfyUI\\x', 'C:\\ai\\ComfyUI')).toBe(true)
    expect(isInsideOrSame('C:\\ai\\ComfyUI', 'c:/ai/comfyui/')).toBe(true)
    expect(isInsideOrSame('C:\\ai\\ComfyUI-2', 'C:\\ai\\ComfyUI')).toBe(false)
    expect(isInsideOrSame('D:\\x', 'D:\\')).toBe(true)
  })
})

describe('retry on lock', () => {
  const noWait = { sleep: async () => undefined }
  it('tries again while the error is a lock, and only then', async () => {
    let n = 0
    expect(
      await retryOnLock(async () => {
        if (++n < 3) throw err('EBUSY')
        return 'ok'
      }, noWait)
    ).toBe('ok')
    expect(n).toBe(3)
    n = 0
    await expect(
      retryOnLock(async () => {
        n++
        throw err('ENOENT')
      }, noWait)
    ).rejects.toThrow('ENOENT')
    expect(n).toBe(1)
    n = 0
    await expect(
      retryOnLock(async () => {
        n++
        throw err('EPERM')
      }, { ...noWait, attempts: 4 })
    ).rejects.toThrow('EPERM')
    expect(n).toBe(4)
    expect(isLockError(err('EACCES'))).toBe(true)
    expect(isLockError(new Error('x'))).toBe(false)
  })
  it('waits about 3 s in all by default (10 tries, 300 ms apart)', async () => {
    const waits: number[] = []
    await expect(retryOnLock(async () => Promise.reject(err('EBUSY')), { sleep: async (ms) => void waits.push(ms) })).rejects.toThrow()
    expect(waits).toEqual(Array(9).fill(300))
  })
  it('deletes a file, and a missing one counts as deleted', async () => {
    const f = join(dir, 'a.txt')
    writeFileSync(f, 'x')
    await unlinkWithRetry(f)
    expect(existsSync(f)).toBe(false)
    await unlinkWithRetry(f)
  })
  it('writes atomically and leaves no temp file', async () => {
    const f = join(dir, 'sub', 's.json')
    await writeFileAtomic(f, 'one')
    await writeFileAtomic(f, 'two \u00e9')
    expect(readFileSync(f, 'utf8')).toBe('two \u00e9')
    expect(readdirSync(join(dir, 'sub'))).toEqual(['s.json'])
  })
  it('removes the temp file when the write fails', async () => {
    const blocker = join(dir, 'blocker')
    writeFileSync(blocker, 'x')
    await expect(writeFileAtomic(join(blocker, 's.json'), 'x')).rejects.toThrow()
    expect(readdirSync(dir)).toEqual(['blocker'])
  })
})

describe('free space and memory', () => {
  it('measures a folder that does not exist yet at its nearest parent', async () => {
    const free = await freeSpaceBytes(join(dir, 'not', 'yet'))
    expect(free).toBeGreaterThan(0)
    expect(freeMemoryBytes()).toBeGreaterThan(0)
    expect(totalMemoryBytes()).toBeGreaterThanOrEqual(freeMemoryBytes())
  })
})

describe('walkFiles', () => {
  it('lists every file once, follows a junction and never loops on one that points back up', async () => {
    mkdirSync(join(dir, 'root', 'b'), { recursive: true })
    mkdirSync(join(dir, 'other'), { recursive: true })
    writeFileSync(join(dir, 'root', 'A.safetensors'), 'aa')
    writeFileSync(join(dir, 'root', 'b', 'c.safetensors'), 'c')
    writeFileSync(join(dir, 'other', 'o.safetensors'), 'o')
    symlinkSync(join(dir, 'root'), join(dir, 'root', 'b', 'loop'), 'junction')
    symlinkSync(join(dir, 'other'), join(dir, 'root', 'linked'), 'junction')
    const files = await walkFiles(join(dir, 'root'))
    expect(files.map((f) => f.rel)).toEqual(['A.safetensors', 'b\\c.safetensors', 'linked\\o.safetensors'])
    expect(files[0].sizeBytes).toBe(2)
    expect(await walkFiles(join(dir, 'missing'))).toEqual([])
  })
  it('keeps only what include allows, and stops at maxFiles and maxDepth', async () => {
    mkdirSync(join(dir, 'r', 'd1', 'd2'), { recursive: true })
    writeFileSync(join(dir, 'r', 'x.txt'), '')
    writeFileSync(join(dir, 'r', 'y.safetensors'), '')
    writeFileSync(join(dir, 'r', 'd1', 'd2', 'deep.safetensors'), '')
    expect((await walkFiles(join(dir, 'r'), { include: (_r, n) => n.endsWith('.safetensors') })).map((f) => f.name)).toEqual(['deep.safetensors', 'y.safetensors'])
    expect(await walkFiles(join(dir, 'r'), { maxFiles: 1 })).toHaveLength(1)
    expect((await walkFiles(join(dir, 'r'), { maxDepth: 1 })).map((f) => f.name)).toEqual(['x.txt', 'y.safetensors'])
  })
})

describe('process facts', () => {
  it('builds the query for one pid and refuses a bad one', () => {
    expect(processQueryScript(42)).toContain("'ProcessId = 42'")
    expect(processQueryScript(42)).toContain("ToUniversalTime().ToString('o')")
    expect(() => processQueryScript(0)).toThrow()
  })
  it('reads the answer: found, none, or unknown (never "none" for a failure)', async () => {
    expect(parseProcessQuery('{"pid":5,"created":"2026-12-21T10:00:00.0000000Z","cmd":"python main.py"}')).toEqual({
      status: 'found',
      info: { pid: 5, creationDate: '2026-12-21T10:00:00.0000000Z', commandLine: 'python main.py' }
    })
    expect(parseProcessQuery('{"pid":5,"created":"x","cmd":null}')).toMatchObject({ status: 'found', info: { commandLine: null } })
    expect(parseProcessQuery('  \r\n')).toEqual({ status: 'none' })
    expect(parseProcessQuery('Get-CimInstance : Access denied')).toMatchObject({ status: 'unknown' })
    expect(await queryProcess(5, async () => ({ code: 1, stdout: '', stderr: 'boom' }))).toEqual({ status: 'unknown', error: 'boom' })
    expect(await queryProcess(5, async () => ({ code: null, stdout: '', stderr: '' }))).toMatchObject({ status: 'unknown' })
  })
  it.runIf(isWin)('reads a command line with accents from the real PowerShell', async () => {
    const folder = 'C:\\Users\\Jörg Müller é\\comfy'
    const child = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 60000)', folder], { windowsHide: true, stdio: 'ignore' })
    try {
      const q = await queryProcess(child.pid!)
      expect(q.status).toBe('found')
      if (q.status === 'found') expect(splitCommandLine(q.info.commandLine ?? '')).toContain(folder)
    } finally {
      child.kill()
    }
  }, 40_000)
  it('splits a command line the way Windows programs do', () => {
    expect(splitCommandLine('"C:\\Program Files\\py.exe" main.py --base-directory "C:\\b\\comfy" --port 8288')).toEqual([
      'C:\\Program Files\\py.exe',
      'main.py',
      '--base-directory',
      'C:\\b\\comfy',
      '--port',
      '8288'
    ])
    expect(splitCommandLine('a "b c" d')).toEqual(['a', 'b c', 'd'])
    expect(splitCommandLine('"a\\\\" b')).toEqual(['a\\', 'b'])
    expect(splitCommandLine('a\\"b c')).toEqual(['a"b', 'c'])
    expect(splitCommandLine('C:\\x\\y "" z')).toEqual(['C:\\x\\y', '', 'z'])
    expect(splitCommandLine('  a\t b  ')).toEqual(['a', 'b'])
  })
})

const python = process.env.RULZ_TEST_PYTHON || 'python'
const pythonWorks = isWin && spawnSync(python, ['-c', 'print(1)'], { windowsHide: true }).status === 0

describe.runIf(pythonWorks)('process facts from Windows (real)', () => {
  let h: HostedProcess | null = null
  afterEach(async () => {
    if (h && !h.hasExited()) {
      h.closeStdin()
      await h.done
    }
    h = null
  })

  it('reads this process, and reports a pid nobody has as none', async () => {
    const me = await queryProcess(process.pid)
    expect(me.status).toBe('found')
    if (me.status === 'found') {
      expect(me.info.pid).toBe(process.pid)
      expect(me.info.creationDate).toMatch(/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{7}Z$/)
      expect(me.info.commandLine?.toLowerCase()).toContain('node')
      const again = await queryProcess(process.pid)
      expect(again).toEqual(me)
    }
    expect(await queryProcess(2_147_483_000)).toEqual({ status: 'none' })
  }, 60_000)

  it('a fake ComfyUI (main.py) started through the host matches its record; one changed field does not', async () => {
    const fake = join(dir, 'ComfyUI')
    mkdirSync(fake)
    writeFileSync(join(fake, 'main.py'), 'import time\nprint("up", flush=True)\nwhile True: time.sleep(0.1)\n')
    const base = join(dir, 'rulz base', 'comfy')
    h = startHostedProcess({
      python,
      helpersDir: fileURLToPath(new URL('../engine/win', import.meta.url)),
      target: [python, join(fake, 'main.py'), '--base-directory', base, '--port', '8299'],
      env: pythonEnv({ CUDA_VISIBLE_DEVICES: '-1' })
    })
    const info = await h.started
    const q = await queryProcess(info.realPid)
    expect(q.status).toBe('found')
    if (q.status !== 'found') return
    const rec = { pid: info.realPid, creationDate: q.info.creationDate, port: 8299, baseDir: base }
    expect(staleMismatch(rec, base, q.info)).toBeNull()
    expect(staleMismatch({ ...rec, port: 8298 }, base, q.info)).toContain('port')
    expect(staleMismatch(rec, `${base}-backup`, q.info)).not.toBeNull()
    expect(staleMismatch({ ...rec, creationDate: '2000-01-01T00:00:00.0000000Z' }, base, q.info)).toContain('another program')
  }, 60_000)
})
