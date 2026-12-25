// The RE calculator (resources/calc_mcp.py) over its real stdin and stdout: what it works out, and its limits on time and memory.
import { spawn } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { beforeAll, describe, expect, it } from 'vitest'
import { findPython, type PythonCommand } from '../src/main/re/python'

const script = join(__dirname, '..', 'resources', 'calc_mcp.py')
let python: PythonCommand | null = null
beforeAll(async () => {
  python = await findPython()
}, 30_000)

interface Answer { text: string; isError: boolean }

/** Runs each piece of code in one calculator process, as the app starts it, and gives the answers in order. */
function calc(codes: string[], before: string[] = ['-I'], env: NodeJS.ProcessEnv = process.env): Promise<Answer[]> {
  return new Promise((resolve, reject) => {
    const p = spawn(python!.command, [...python!.args, ...before, script], { windowsHide: true, env })
    let out = ''
    let err = ''
    p.stdout.on('data', (d) => (out += d))
    p.stderr.on('data', (d) => (err += d))
    p.on('error', reject)
    p.on('close', () => {
      const answers = out.trim().split(/\r?\n/).filter(Boolean).map((l) => (JSON.parse(l) as { result: { content: { text: string }[]; isError: boolean } }).result)
      if (answers.length !== codes.length) return reject(new Error(`The calculator stopped: ${err}`))
      resolve(answers.map((r) => ({ text: r.content[0].text, isError: r.isError })))
    })
    p.stdin.on('error', () => undefined)
    // JSON.stringify leaves letters such as é as they are, like the app does.
    p.stdin.end(codes.map((code, id) => `${JSON.stringify({ jsonrpc: '2.0', id, method: 'tools/call', params: { name: 'calc', arguments: { code } } })}\n`).join(''))
  })
}
const values = async (codes: string[]): Promise<string[]> => (await calc(codes)).map((a) => a.text)

describe('the RE calculator', () => {
  it('works out what it is for', async (ctx) => {
    if (!python) return ctx.skip()
    expect(
      await values([
        '1+1',
        "h = 0x12345678\nfor c in 'name':\n    h = rotl32(u32((h ^ ord(c)) * 0x01000193), 5)\nhex32(h)",
        '[a * b for a in range(4) if a % 2 for b in [a, 10]]',
        'x = [1, 2, 3, 4]\nx[1:3]',
        "f'{255:08b} {1.5:.2f} {\"a\"!r:>5} {3:{2 + 2}}|{7}'",
        "bytes([65, 66]) + bytes(2) + bytes.fromhex('4344')",
        "b = bytearray(3)\nb.append(5)\nb",
        "bytes('é', 'utf-8')"
      ])
    ).toEqual(['2 (0x2)', expect.stringMatching(/^'[0-9A-F]{8}'$/), '[1, 10, 9, 30]', '[2, 3]', `"11111111 1.50   'a'    3|7"`, "b'AB\\x00\\x00CD'", "bytearray(b'\\x00\\x00\\x00\\x05')", "b'\\xc3\\xa9'"])
  }, 30_000)

  it('stops a list comprehension that would run for hours, and goes on answering', async (ctx) => {
    if (!python) return ctx.skip()
    const t = Date.now()
    const [nested, inBody, after] = await calc([
      'sum([1 for a in range(200000) for b in range(200000)])',
      'def f(n):\n    return [a for a in range(n) for b in range(n)]\nx = f(100000)\nlen(x)',
      '1+1'
    ])
    for (const r of [nested, inBody]) expect(r).toEqual({ isError: true, text: 'CalcError: stopped after 5000000 rounds of list comprehensions' })
    expect(after.text).toBe('2 (0x2)')
    expect(Date.now() - t).toBeLessThan(60_000)
  }, 90_000)

  it('still tries a million values in one', async (ctx) => {
    if (!python) return ctx.skip()
    expect(await values(['[a * 1000 + b for a in range(1000) for b in range(1000) if u32((a * 1000 + b) * 0x01000193) == 0x9D1D4A5D or a * b == 998001]'])).toEqual([expect.stringMatching(/999999\]$/)])
  }, 60_000)

  it('refuses format widths and byte counts that would fill the memory', async (ctx) => {
    if (!python) return ctx.skip()
    const codes = ['len(f"{1:{1<<31}}")', 'len(f"{1:2147483648}")', 'len(f"{1.5:.{1<<31}f}")', 'len(bytes(1<<31))', 'len(bytearray(1<<31))']
    for (const [i, r] of (await calc(codes)).entries()) expect(r, codes[i]).toEqual({ isError: true, text: expect.stringContaining('too large') })
    expect(await values(['len(f"{1:1000}")', 'len(bytes(1000000))'])).toEqual(['1000 (0x3E8)', '1000000 (0xF4240)'])
  }, 30_000)

  it('reads and writes UTF-8 whatever the code page of the system is', async (ctx) => {
    if (!python) return ctx.skip()
    // -I would ignore PYTHONIOENCODING, which stands for the Windows code page here.
    const answers = await calc(['# “key”\n1+1', "ord('é')", "'日本'"], [], { ...process.env, PYTHONIOENCODING: 'cp1252' })
    expect(answers.map((a) => a.text)).toEqual(['2 (0x2)', '233 (0xE9)', "'日本'"])
  }, 30_000)

  it('gives what the RE training kit expects of its own calculator', async (ctx) => {
    if (!python) return ctx.skip()
    const shared = JSON.parse(readFileSync(join(__dirname, 'shared', 're-cases.json'), 'utf8')) as { calc: { code: string; result?: string; error?: true }[] }
    expect(shared.calc.length).toBeGreaterThan(80)
    const answers = await calc(shared.calc.map((c) => c.code))
    for (const [i, c] of shared.calc.entries()) {
      if (c.error) expect(answers[i].isError, c.code).toBe(true)
      else expect(answers[i], c.code).toEqual({ text: c.result, isError: false })
    }
  }, 60_000)

  it('refuses, and quickly, what one call into Python would never finish', async (ctx) => {
    if (!python) return ctx.skip()
    // x and y hold 2^100 items each, though only 100 lists.
    const deep = 'x = [1]\ny = [1]\nfor i in range(100):\n    x = [x, x]\n    y = [y, y]\n'
    const long = "a = 'a' * 1000000\n"
    const cases: [string, string][] = [
      ['x = 9\nx **= 30000000', 'use pow(a, b)'],
      ['pow(9, 30000000)', 'too large'],
      ['b = (1 << 50000) - 1\npow(3, b, b)', 'at most 4096 bits'],
      ['pow(3, 5, 1 << 4096)', 'at most 4096 bits'],
      ['x = 1\nfor i in range(100000):\n    x = x << 1000000', 'too large'],
      ["int('9' * 1000000)", 'at most 4300 digits'],
      ['str(1 << 1000000)', 'more than 4300 digits'],
      ['f"{1 << 1000000}"', 'more than 4300 digits'],
      ['print([1 << 100000])', 'more than 4300 digits'],
      ['1 << 100000', 'more than 4300 digits'],
      ['[1 << 14000] * 1000000', 'too large'],
      [`${deep}x`, 'too large'],
      [`${deep}f"{x}"`, 'too large'],
      [`${deep}'%s' % x`, 'too large'],
      [`${deep}join([x])`, 'too large'],
      [`${deep}x == y`, 'too large'],
      [`${deep}y in [x]`, 'too large'],
      [`${deep}[x].index(y)`, 'too large'],
      [`${deep}sorted([x, y])`, 'too large'],
      [`${deep}max(x, y)`, 'too large'],
      // Fast to look at once, but not a million times.
      ['x = [[1] * 1000000] * 6\nsorted([x] * 1000000)', 'too large to sort'],
      ['x = [[1] * 1000000] * 6\njoin([x] * 1000000)', 'too large to write out'],
      ['f"{1 << 1000000:d}"', 'more than 4300 digits'],
      ["'%d' % (1 << 1000000)", 'more than 4300 digits'],
      ["x = [['a' * 20000 + str(i)] for i in range(5000)]\nlen(sorted(x * 2))", 'too large to sort'],
      ['sum([1 << 999999] * 1000000)', 'too large'],
      ["a = 'a' * 999999\n(a + 'b',) * 1000000 == (a + 'c',) * 1000000", 'too large'],
      [`${long}a.startswith((a[1:] + 'b',) * 1000000)`, 'too large'],
      [`${long}a.replace('a', a)`, 'too large'],
      [`${long}a.join(a)`, 'too large'],
      [`${long}join(a, a)`, 'too large'],
      [`${long}a.strip('b' * 999999 + 'a')`, 'at most 10000'],
      ["('é' * 1000000).encode('punycode')", 'not allowed'],
      ["bytes('é' * 1000000, 'IDNA')", 'not allowed'],
      ["'%2147483647d' % 1", 'width too large'],
      ["'%999999d' * 1000 % 1", 'width too large'],
      ["'%*d' % (2147483647, 1)", 'not allowed'],
      ["'%(' * 500000 % 1", 'not allowed'],
      ['any(0 for a in range(200000) for b in range(200000))', 'stopped after 5000000 rounds'],
      ["for i in range(200000):\n    print('a' * 1000000)", 'output too large']
    ]
    const t = Date.now()
    const answers = await calc(cases.map((c) => c[0]))
    for (const [i, [code, reason]] of cases.entries()) expect(answers[i], code).toEqual({ isError: true, text: expect.stringContaining(reason) })
    expect(Date.now() - t).toBeLessThan(100_000)
  }, 120_000)

  it('ends what reads the list it is adding to', async (ctx) => {
    if (!python) return ctx.skip()
    expect(await values(['l = [1]\nl.extend(zip(l))\nl', 'l = [1]\nl += enumerate(l)\nl', 'l = [1, 2]\nl.extend(x for x in l)\nl'])).toEqual(['[1, (1,)]', '[1, (0, 1)]', '[1, 2, 1, 2]'])
  }, 30_000)

  it('stops at its memory limit and goes on answering', async (ctx) => {
    if (!python || process.platform === 'darwin') return ctx.skip() // macOS has no such limit
    const [full, after] = await calc(['l = []\nfor i in range(20000):\n    l.append(bytes(1000000))\nlen(l)', '1+1'])
    expect(full).toEqual({ isError: true, text: expect.stringContaining('1024 MB') })
    expect(after.text).toBe('2 (0x2)')
  }, 60_000)

  it('shows every digit of a number wider than 64 bits in hex', async (ctx) => {
    if (!python) return ctx.skip()
    expect(await values(['1 << 68', 'pow(2, 65) + 10', '-1', '-(1 << 63)', '-(1 << 64) - 1'])).toEqual([
      '295147905179352825856 (0x100000000000000000)',
      '36893488147419103242 (0x2000000000000000A)',
      '-1 (0xFFFFFFFFFFFFFFFF)',
      '-9223372036854775808 (0x8000000000000000)',
      '-18446744073709551617 (-0x10000000000000001)'
    ])
  }, 30_000)

  it('refuses a list that holds itself, and goes on answering', async (ctx) => {
    if (!python) return ctx.skip()
    const uses = ['x', 'x in x', 'sorted(x)', 'x == [x]', 'join(x)', "'%s' % x"]
    const answers = await calc([...uses.map((u) => `x = []\nx.append(x)\n${u}`), 'x = [[1]]\nfor i in range(900):\n    x = [x]\nx == [2]', '1+1'])
    for (const [i, u] of uses.entries()) expect(answers[i], u).toEqual({ isError: true, text: expect.stringContaining('holds itself') })
    expect(answers.slice(-2).map((a) => a.text)).toEqual(['False', '2 (0x2)'])
  }, 60_000)

  it("gives a call's memory back before the next one", async (ctx) => {
    if (!python || process.platform === 'darwin') return ctx.skip()
    const fill = 'l = [bytes(1000000) for i in range(600)]\n'
    const answers = await calc([`def f():\n    return 1\n${fill}f()`, `${fill}l.append(l)\n1`, `${fill}len(l)`])
    expect(answers.map((a) => a.text)).toEqual(['1 (0x1)', '1 (0x1)', '600 (0x258)'])
  }, 60_000)

  it('stops a long row of slow steps without a loop', async (ctx) => {
    if (!python) return ctx.skip()
    const patched = ['-c', "import sys; s = open(sys.argv[1], encoding='utf-8').read().replace('MAX_SECONDS = 60', 'MAX_SECONDS = 1'); exec(compile(s, 'calc', 'exec'), {'__name__': '__main__'})"]
    const big = 'a = (1 << 999000) - 1\nb = (1 << 500000) - 1\n'
    const t = Date.now()
    const answers = await calc([`${big}${'c = a % b\n'.repeat(2000)}`, `${big}[${'a % b,'.repeat(2000)}]\n1`, '1+1'], patched)
    expect(answers.map((a) => a.text)).toEqual(['CalcError: stopped after 1 seconds', 'CalcError: stopped after 1 seconds', '2 (0x2)'])
    expect(Date.now() - t).toBeLessThan(30_000)
  }, 60_000)

  it('still does all of this just below the limits', async (ctx) => {
    if (!python) return ctx.skip()
    const cases: [string, string][] = [
      ['len(sorted(a * 7919 % 1000003 for a in range(1000) for b in range(1000)))', '1000000 (0xF4240)'],
      ['x = [0] * 1000000\nx == [0] * 1000000 and 1 not in x', 'True'],
      ['len(sum([[1, 2]] * 500000, []))', '1000000 (0xF4240)'],
      ['sum([(1,), (2, 3)], ())', '(1, 2, 3)'],
      ['max((a * b) & 0xFFFFFFFFFFFFFFFF for a in range(1000) for b in range(1000))', '998001 (0xF3A71)'],
      ["int('f' * 5000, 16) & 255", '255 (0xFF)'],
      ['hex(1 << 100000)[:3]', "'0x1'"],
      ['len(f"{1 << 100000:x}")', '25001 (0x61A9)'],
      ['((1 << 999999) - 1) // ((1 << 499999) + 12345) % 2 < 2', 'True'],
      ['len(str([1] * 100000))', '300000 (0x493E0)'],
      ["'100%% %5.1f|%x|%s' % (2.25, 255, [1])", "'100%   2.2|ff|[1]'"],
      ["'a-b'.replace('-', '+', 1).split('+')", "['a', 'b']"],
      ["1 in zip([1]) or (1,) in zip([1])", 'True'],
      ["len('%x' % (1 << 100000))", '25001 (0x61A9)'],
      ["x = 'ab'\nw = 5\nf'{x!r:>{w}}|{255:#06x}|{2.5:.2f}|{7:03d}|{x:<{w}}|'", "\" 'ab'|0x00ff|2.50|007|ab   |\""],
      ["str(b'ab', 'ascii') + 'é'.encode('latin-1').hex()", "'abe9'"]
    ]
    const answers = await calc(cases.map((c) => c[0]))
    for (const [i, [code, text]] of cases.entries()) expect(answers[i], code).toEqual({ isError: false, text })
  }, 60_000)

  it('changes items and shared lists in place, working out the index once', async (ctx) => {
    if (!python) return ctx.skip()
    expect(
      await values([
        "h = [0] * 3\nfor c in 'abca':\n    h[ord(c) - 97] += 1\nh",
        'x = [1, 2, 3]\ni = [0, 1]\nx[i.pop()] *= 5\nx, i',
        'x = [1, 2, 3]\nx[0:1] += [7, 8]\nx',
        'x = [[1, 2], 3]\nx[0][1] <<= 4\nx',
        'a = [1]\nb = a\nb += [2]\na',
        'def f(k):\n    t = [k, 1]\n    t[0] += 0 if k == 0 else f(k - 1)\n    return t[0]\nf(4)'
      ])
    ).toEqual(['[2, 1, 1]', '([1, 10, 3], [0])', '[1, 7, 8, 2, 3]', '[[1, 32], 3]', '[1, 2]', '10 (0xA)'])
  }, 30_000)

  it('gives a generator only to functions that use it up, and takes no other keyword than reverse', async (ctx) => {
    if (!python) return ctx.skip()
    const generators = ['g = (x for x in [1])\ng', 'print(x for x in [1])', 'def sum(g):\n    return g\nsum(x for x in [1])', 'min(5, (x for x in [1]))', '[(x for x in [1])]']
    const keywords = ["'a b'.split(maxsplit=0)", 'sorted([1], **[])', "f\"{'a b'.split(maxsplit=0)}\""]
    const answers = await calc([...generators, ...keywords])
    for (const [i, code] of generators.entries()) expect(answers[i], code).toEqual({ isError: true, text: expect.stringContaining('a generator (x for ...) is only allowed directly inside') })
    for (const [i, code] of keywords.entries()) expect(answers[generators.length + i], code).toEqual({ isError: true, text: expect.stringContaining('keyword arguments are not allowed') })
  }, 30_000)
})
