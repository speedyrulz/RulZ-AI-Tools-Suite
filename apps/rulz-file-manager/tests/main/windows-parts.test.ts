// What Windows' own programs answer: clipboard, hidden files, drives, Recycle Bin settings. The clipboard is always a fake;
// the hidden files and the limits are also read for real (both only read).
import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import { join, win32 } from 'node:path'
import { describe, expect, it } from 'vitest'
import { createFileClipboard, modeOfEffect, parseClipboard } from '../../src/main/clipboard'
import { createDrives, parseDrives } from '../../src/main/drives'
import { createHiddenNames, parseHidden } from '../../src/main/hidden'
import { createRecycleLimits, limitFrom } from '../../src/main/recycleLimits'
import { cleanEnv, createPowerShell, powershellArgs, runProgram, system32, type RunOptions } from '../../src/main/systemPrograms'
import { failure, World } from './helpers'

const onWindows = process.platform === 'win32'

describe('system programs', () => {
  it('start by absolute path, with the paths in stdin and not in the command line', async () => {
    const calls: { file: string; args: string[]; options: RunOptions }[] = []
    const ps = createPowerShell(
      async (file, args, options) => {
        calls.push({ file, args, options })
        return { code: 0, stdout: Buffer.from('{"done":true}\n'), timedOut: false }
      },
      { SystemRoot: 'C:\\Windows' }
    )
    await createFileClipboard(ps).write({ mode: 'move', paths: ['C:\\Zażółć "x" $(calc).txt'] })
    expect(calls[0].file).toBe('C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe')
    expect(calls[0].args).toContain('-STA')
    expect(calls[0].args.join(' ')).not.toContain('calc')
    expect(Buffer.from(calls[0].args.at(-1)!, 'base64').toString('utf16le')).not.toContain('calc')
    expect(JSON.parse(calls[0].options.stdin!)).toEqual({ paths: ['C:\\Zażółć "x" $(calc).txt'], effect: 2 })
  })

  it('do not take over settings that change what they do', () => {
    expect(cleanEnv({ DirCmd: '/s', PSModulePath: 'x', Path: 'p' })).toEqual({ Path: 'p' })
    expect(system32({ SystemRoot: 'evil' })).toBe('C:\\Windows\\System32')
  })

  it.runIf(onWindows)('stop at the time limit and never throw', async () => {
    const cmd = win32.join(system32(), 'cmd.exe')
    const slow = await runProgram(cmd, ['/d', '/c', 'echo first& ping -n 20 127.0.0.1 >nul'], { timeoutMs: 700 })
    expect(slow.timedOut).toBe(true)
    expect(slow.stdout.toString()).toContain('first')
    expect((await runProgram('C:\\none\\none.exe', [], { timeoutMs: 1000 })).code).toBeNull()
  })

  it.runIf(onWindows)('carry names of every language both ways', async () => {
    const text = 'Zażółć 日本語 🎵 é \' " $x `n.txt'
    const r = await createPowerShell()('Write-Answer @{ back = $given.text; one = [string[]]@("x") }', { text }, 30_000)
    expect(r).toEqual({ ok: true, lines: [{ back: text, one: ['x'] }] })
    expect(powershellArgs('x').join(' ').length).toBeLessThan(8000)
  })
})

describe('clipboard', () => {
  const read = (answer: unknown): ReturnType<typeof parseClipboard> => parseClipboard(answer)

  it('is a move only when the effect says so clearly (rule 12)', () => {
    expect(modeOfEffect(2)).toBe('move')
    for (const other of [undefined, null, 0, 1, 3, 4, 5, '2', 2.5, Number.NaN]) expect(modeOfEffect(other)).toBe('copy')
  })

  it('reads names of every language, and nothing where there are no files', () => {
    const paths = ['C:\\Zażółć 日本語 🎵.txt', '\\\\server\\share\\é']
    expect(read({ paths, effect: 2, own: true })).toEqual({ mode: 'move', paths })
    expect(read({ paths, effect: null })).toEqual({ mode: 'copy', paths })
    expect(read({ paths: null, effect: null })).toBeNull()
    expect(read({ paths: ['relative', 5], effect: 2 })).toBeNull()
    expect(() => read('nonsense')).toThrow('could not be read')
  })

  it('refuses a path that .NET may have cut', () => {
    const long = `C:\\${'x'.repeat(256)}`
    expect(() => read({ paths: ['C:\\a', long], effect: 2, own: false })).toThrow('too long')
    expect(read({ paths: [long], effect: 5, own: true })?.paths).toEqual([long])
  })

  it('fails with a sentence when Windows does not answer', async () => {
    const broken = createFileClipboard(async () => ({ ok: false, lines: [] }))
    await expect(broken.read()).rejects.toThrow('could not be read')
    await expect(broken.write({ mode: 'copy', paths: ['C:\\a'] })).rejects.toThrow('could not be put')
  })
})

describe('hidden files', () => {
  it('reads cmd output in UTF-16', () => {
    expect([...parseHidden(Buffer.from('a & b.txt\r\n日本 é.txt\r\n', 'utf16le'))]).toEqual(['a & b.txt', '日本 é.txt'])
    expect(parseHidden(Buffer.alloc(0)).size).toBe(0)
  })

  it('shows everything when there is no answer, and never asks for a network folder', async () => {
    let calls = 0
    const none = createHiddenNames(async () => {
      calls++
      return { code: null, stdout: Buffer.from('half', 'utf16le'), timedOut: true }
    })
    expect((await none('C:\\x')).size).toBe(0)
    expect((await none('\\\\server\\share\\')).size).toBe(0)
    expect(calls).toBe(1)
  })

  it.runIf(onWindows)('finds them for real, in a folder with an awkward name', async () => {
    const w = new World()
    const dir = join(w.c, 'Zażółć 日本 & %TEMP% (1)')
    for (const n of ['日本 é.txt', 'a & b.txt', 'seen.txt']) w.write(join(dir, n))
    for (const n of ['日本 é.txt', 'a & b.txt']) execFileSync(win32.join(system32(), 'attrib.exe'), ['+h', join(dir, n)])
    expect([...(await createHiddenNames()(dir))].sort()).toEqual(['a & b.txt', '日本 é.txt'])
    expect((await createHiddenNames()(w.d)).size).toBe(0)
  })
})

describe('drives', () => {
  it('keeps a drive that is not ready, and uses plain words', async () => {
    const lines = [
      { path: 'C:\\', type: 'Fixed' },
      { path: 'Z:\\', type: 'Network' },
      { path: 'E:\\', type: 'CDRom' },
      { path: 'C:\\', type: 'Fixed', label: 'Fast', total: 100, free: 40 },
      'nonsense',
      { path: 'nonsense' }
    ]
    expect(parseDrives(lines)).toEqual([
      { path: 'C:\\', label: 'Fast', kind: 'fixed', total: 100, free: 40 },
      { path: 'E:\\', label: 'CD drive', kind: 'cd', total: null, free: null },
      { path: 'Z:\\', label: 'Network drive', kind: 'network', total: null, free: null }
    ])
    let calls = 0
    const drives = createDrives(async () => {
      calls++
      return { ok: false, lines } // stopped by the time limit: what came is used
    })
    const [a, b] = await Promise.all([drives(), drives()])
    expect(a).toHaveLength(3)
    expect(b).toBe(a)
    expect(calls).toBe(1)
  })
})

describe('the Recycle Bin settings of a drive (rule 1)', () => {
  const MB = 1024 * 1024
  const answer = (change: object = {}): object => ({
    type: 'Fixed',
    total: 1e12,
    volume: '{b9aa7b44-e680-4732-832a-9f798524d5d1}',
    stored: true,
    max: 5000,
    nuke: 0,
    policies: [{ off: null, percent: null }],
    ...change
  })

  it('takes the stored limit, or 4% of a fixed drive', () => {
    expect(limitFrom(answer())).toEqual({ ok: true, bytes: 5000 * MB })
    expect(limitFrom(answer({ max: -1 }))).toEqual({ ok: true, bytes: 0xffffffff * MB })
    expect(limitFrom(answer({ stored: false }))).toEqual({ ok: true, bytes: 4e10 })
    expect(limitFrom(answer({ max: null }))).toEqual({ ok: true, bytes: 4e10 })
    expect(limitFrom(answer({ policies: [{ percent: 1 }, { percent: null }], stored: false }))).toEqual({ ok: true, bytes: 1e10 })
    expect(limitFrom(answer({ max: 0 }))).toEqual({ ok: true, bytes: 0 })
  })

  it('refuses when the setting is on, and whenever something is not known', () => {
    const bad: [object | string | null, string][] = [
      [answer({ nuke: 1 }), 'delete files at once'],
      [answer({ nuke: 'x' }), 'could not be read'],
      [answer({ max: '5000' }), 'could not be read'],
      [answer({ policies: [{ off: null }, { off: 1 }] }), 'policy'],
      [answer({ policies: undefined }), 'could not be read'],
      [answer({ volume: null }), 'which drive'],
      [answer({ type: 'Removable' }), 'no Recycle Bin'],
      [answer({ type: 'Network' }), 'no Recycle Bin'],
      [answer({ total: null }), 'could not be read'],
      [answer({ stored: undefined }), 'could not be read'],
      [null, 'could not be read'],
      ['', 'could not be read']
    ]
    for (const [a, why] of bad) {
      const r = limitFrom(a)
      expect(r.ok, JSON.stringify(a)).toBe(false)
      expect(r.ok || r.reason).toContain(why)
    }
  })

  it('asks for the drive behind a junction, keeps the answer only for seconds, and refuses mounted folders', async () => {
    const w = new World()
    fs.symlinkSync(w.d, join(w.c, 'way'), 'junction')
    const roots: unknown[] = []
    let clock = 0
    const limits = createRecycleLimits({
      fs: { ...w.real, realpath: async (p) => (p === 'X:\\way' ? 'C:\\Windows' : w.real.realpath(p)) },
      powershell: async (_script, input) => {
        roots.push(input)
        return { ok: true, lines: [answer()] }
      },
      now: () => clock
    })
    expect((await limits(join(w.c, 'way', 'a'))).ok).toBe(true)
    expect((await limits('X:\\way\\file')).ok).toBe(true)
    const drive = win32.parse(w.root).root
    expect(roots[0]).toEqual({ root: drive })
    const before = roots.length
    clock = 4999
    await limits(join(w.c, 'a'))
    expect(roots).toHaveLength(before)
    clock = 10_000
    await limits(join(w.c, 'a'))
    expect(roots).toHaveLength(before + 1)

    const mounted = createRecycleLimits({
      fs: {
        ...w.real,
        lstat: async (p) => {
          const st = await w.real.lstat(p)
          if (p === w.d) st.dev += 1n
          return st
        }
      },
      powershell: async () => ({ ok: true, lines: [answer()] })
    })
    expect(await mounted(join(w.d, 'a'))).toMatchObject({ ok: false, reason: expect.stringContaining('mounted') })
  })

  it('refuses when Windows does not answer, and network folders without asking', async () => {
    const w = new World()
    const broken = createRecycleLimits({ fs: w.real, powershell: async () => ({ ok: false, lines: [answer()] }) })
    expect((await broken(join(w.c, 'a'))).ok).toBe(false)
    const never = createRecycleLimits({ fs: { ...w.real, realpath: async () => '\\\\server\\share\\x' }, powershell: async () => Promise.reject(failure('EIO')) })
    expect((await never('\\\\server\\share\\a')).ok).toBe(false)
    expect((await never('Z:\\a')).ok).toBe(false)
    const lost = createRecycleLimits({ fs: { ...w.real, realpath: async () => Promise.reject(failure('ENOENT')) }, powershell: async () => ({ ok: true, lines: [answer()] }) })
    expect((await lost(join(w.c, 'a'))).ok).toBe(false)
  })

  it.runIf(onWindows)('answers for the drive of the temporary folder', async () => {
    const w = new World()
    const r = await createRecycleLimits({ fs: w.real, powershell: createPowerShell() })(join(w.c, 'a'))
    if (r.ok) expect(r.bytes).toBeGreaterThan(0)
    else expect(r.reason).toMatch(/nothing was deleted/i)
  })
})
