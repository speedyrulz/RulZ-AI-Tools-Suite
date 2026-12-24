// The RE calculator (resources/calc_mcp.py) over its real stdin and stdout: what it works out, and its limits on time and memory.
import { spawn } from 'node:child_process'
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
})
