// How practice answers are read and graded, against tests/shared/re-cases.json: a byte-for-byte copy of the file the RE
// training kit tests itself with, so the two can't grade differently. Its calculator cases are in calc-mcp.test.ts.
import { existsSync, readFileSync } from 'node:fs'
import { chmod, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { DEFAULT_RE_SETTINGS, extractAnswer } from '../src/shared/re'
import { checkAnswer, parseConfigAnswer, parseEnvAnswer, parseHexAnswer, type KitTask, type TaskCheck } from '../src/main/re/practice'
import { scrub } from '../src/main/re/traces'

interface Cases {
  version: number
  answer_lines: { text: string; answer: string | null }[]
  keyword: { check: TaskCheck; answer: string; passed: boolean }[]
  config: { answer: string; parsed: [string, string] | null }[]
  env: { answer: string; parsed: [string, string] | null }[]
  hex: { answer: string; hex: string | null }[]
  scrub: { text: string; result: string }[]
}
const file = join(__dirname, 'shared', 're-cases.json')
const cases = JSON.parse(readFileSync(file, 'utf8')) as Cases

const task = (check: TaskCheck): KitTask => ({ id: 't', family: 'f', tier: 'easy', binary: 't.exe', prompt: '', answer: '', check })

describe('the cases shared with the RE training kit', () => {
  it('is the file as the kit has it: LF and ASCII', () => {
    const raw = readFileSync(file, 'latin1')
    expect(raw).toMatch(/^[\n\x20-\x7e]+\}\n$/)
    expect(cases.version).toBe(1)
  })

  it('reads the ANSWER line', () => {
    expect(cases.answer_lines.length).toBeGreaterThan(20)
    for (const c of cases.answer_lines) expect(extractAnswer(c.text), c.text).toBe(c.answer)
  })

  it('grades names', async () => {
    expect(cases.keyword.length).toBeGreaterThan(20)
    for (const c of cases.keyword) expect(await checkAnswer(task(c.check), c.answer, 'does-not-exist'), JSON.stringify(c)).toBe(c.passed)
  })

  it('takes config, env and file answers apart', () => {
    for (const c of cases.config) {
      const p = parseConfigAnswer(c.answer)
      expect(p && [p.file, p.setting], c.answer).toEqual(c.parsed)
    }
    for (const c of cases.env) {
      const p = parseEnvAnswer(c.answer)
      expect(p && [p.name, p.value], c.answer).toEqual(c.parsed)
    }
    for (const c of cases.hex) expect(parseHexAnswer(c.answer)?.toString('hex') ?? null, c.answer).toBe(c.hex)
  })

  it('replaces email addresses', () => {
    for (const c of cases.scrub) expect(scrub(c.text)).toBe(c.result)
  })
})

describe('what the shared cases cannot show', () => {
  it('ends lines and trims where Python does', () => {
    // Python's "." and "$" know only \n as the end of a line, and \x1c is white space there but \ufeff is not.
    expect(extractAnswer('ANSWER: a\u2028b')).toBe('a\u2028b')
    expect(extractAnswer('x\u2028ANSWER: a')).toBeNull()
    expect(extractAnswer('ANSWER: a\x1c')).toBe('a')
    expect(extractAnswer('ANSWER: a\ufeff')).toBe('a\ufeff')
    expect(extractAnswer(undefined as unknown as string)).toBeNull()
  })

  it('lets a word alias add a right answer, but never past a rejected name', async () => {
    const check = { type: 'keyword' as const, accept: 'runlength', reject: ['base64'] }
    const passes = (c: TaskCheck, a: string): Promise<boolean> => checkAnswer(task(c), a, 'does-not-exist')
    expect(await passes(check, 'RLE')).toBe(false)
    expect(await passes({ ...check, word_aliases: ['RLE'] }, 'RLE')).toBe(true)
    expect(await passes({ ...check, word_aliases: ['RLE'] }, 'RLE and Base64')).toBe(false)
    expect(await passes({ ...check, word_aliases: [''] }, 'Caesar letter')).toBe(false)
  })

  // On Windows a script can't stand in for the task's program; there the tests above cover the parts.
  it.skipIf(process.platform === 'win32').each([
    ['config', '**a.ini**; `mode_x` = "on"', "if (require('fs').readFileSync('a.ini', 'utf8') === 'mode_x=on\\n') console.log('right')"],
    ['env', '`RZ_X` = **b791**', "if (process.env.RZ_X === 'b791') console.log('right')"]
  ] as const)('gives the program a %s answer without the marks', async (type, answer, script) => {
    const dir = await mkdtemp(join(tmpdir(), 'rulz-cases-'))
    try {
      const exe = join(dir, 'target')
      await writeFile(exe, `#!${process.execPath}\n${script}\n`)
      await chmod(exe, 0o755)
      const t = task({ type, expect_stdout: 'right', expect_code: 0 })
      expect(await checkAnswer(t, answer, exe)).toBe(true)
      expect(await checkAnswer(t, answer.replace(/on|b791/, 'off'), exe)).toBe(false)
    } finally {
      await rm(dir, { recursive: true, force: true })
    }
  })
})

/** null when both files hold the same cases, a message when one is newer. The same version with other cases is an error. */
function compareCopies(own: string, kit: string): string | null {
  const lf = (s: string): string => s.replaceAll('\r\n', '\n')
  if (lf(own) === lf(kit)) return null
  const [a, b] = [own, kit].map((s) => (JSON.parse(s) as { version: number }).version)
  if (a !== b) return `The kit's shared cases are version ${b}, this app's copy is version ${a}. Copy the newer file over the older one.`
  throw new Error(`Both copies of the shared cases say version ${a}, but they differ. Raise the version with every change.`)
}

describe('the copy in the kit', () => {
  it('compares versions before it compares cases', () => {
    const of = (version: number, x: string): string => JSON.stringify({ version, x })
    expect(compareCopies(of(1, 'a'), of(1, 'a'))).toBeNull()
    expect(compareCopies('{"version": 1}\n', '{"version": 1}\r\n')).toBeNull()
    expect(compareCopies(of(1, 'a'), of(2, 'b'))).toContain('version 2')
    expect(() => compareCopies(of(1, 'a'), of(1, 'b'))).toThrow('they differ')
  })

  // The kit is private, so CI has no copy of it. RULZ_RE_KIT names a kit in another folder than the app's default.
  it('has the same cases', (ctx) => {
    const kit = join(process.env.RULZ_RE_KIT || DEFAULT_RE_SETTINGS.kitDir, 'tests', 'shared', 're-cases.json')
    if (process.env.CI || !existsSync(kit)) return ctx.skip()
    const message = compareCopies(readFileSync(file, 'utf8'), readFileSync(kit, 'utf8'))
    if (message) {
      console.warn(message)
      ctx.skip(message)
    }
  })
})
