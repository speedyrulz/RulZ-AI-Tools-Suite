import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import { ending, finishedItems, jobOk, KINDS, readLine, requestOk, resultOk } from '@shared/flow/contract'

interface Cases {
  requests: { verb: string; ok: boolean; why: string; request: unknown }[]
  lines: { ok: boolean; why: string; line: string }[]
  results: { ok: boolean; why: string; result: unknown }[]
  /** `request`: of the one it was started with, what says whether a rental may be held. */
  jobs: { ok: boolean; why: string; job: unknown; request?: { kind: string; where: Record<string, unknown> } }[]
  items: { kind: string; work: string; lines: string[]; finished: string[] | null; files?: Record<string, string | null>; why: string }[]
  endings: { verb: string; exit: number; last: string | null; result: boolean; means: string; why: string }[]
}
const cases = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/job-contract.json'), 'utf8')) as Cases
const doc = readFileSync(resolve(__dirname, '../docs/job-contract.md'), 'utf8')

// The cases every app tests its own job command against (docs/job-contract.md).
describe('job contract', () => {
  it.each(cases.requests)('request, $verb, $ok: $why', (c) => expect(requestOk(c.verb, c.request)).toBe(c.ok))
  it.each(cases.lines)('line, $ok: $why', (c) => expect(readLine(c.line) !== null).toBe(c.ok))
  it.each(cases.results)('result, $ok: $why', (c) => expect(resultOk(c.result)).toBe(c.ok))
  it.each(cases.jobs)('job, $ok: $why', (c) => expect(jobOk(c.job, c.request)).toBe(c.ok))
  it.each(cases.items)('items: $why', (c) => {
    const found = finishedItems(c.kind, c.work, c.lines)
    expect(found && found.map((i) => i.id)).toEqual(c.finished)
    // (the line that counts, where a case says which file each id has)
    if (c.files) expect(Object.fromEntries((found ?? []).map((i) => [i.id, i.file ?? null]))).toEqual(c.files)
  })
  it.each(cases.endings)('ending, $means: $why', (c) => expect(ending(c.verb, c.exit, c.last, c.result)).toBe(c.means))

  it('has a good request and a good result for every kind', () => {
    const kinds = (list: unknown[]): string[] => [...new Set(list.map((x) => (x as { kind: string }).kind))].sort()
    expect(kinds(cases.requests.filter((c) => c.ok).map((c) => c.request))).toEqual([...KINDS].sort())
    expect(kinds(cases.results.filter((c) => c.ok).map((c) => c.result))).toEqual([...KINDS].sort())
  })

  it('takes a held rental only from a step whose approval says so', () => {
    const held = cases.jobs.filter((c) => c.ok && JSON.stringify(c.job).includes('"held":true'))
    expect(held.length).toBeGreaterThan(1)
    for (const c of held) expect(jobOk(c.job), c.why).toBe(false)
  })

  it('refuses a line that is longer than the limit', () => {
    const line = (n: number): string => `@rulz-job {"event":"note","level":"info","message":"a","more":"${'x'.repeat(n)}"}`
    expect(readLine(line(1000))).not.toBeNull()
    expect(readLine(line(70_000))).toBeNull()
  })

  it('accepts the examples in the document', () => {
    const examples = [...doc.matchAll(/```json\r?\n([\s\S]*?)```/g)].map((m) => JSON.parse(m[1].replaceAll('<64 hex>', 'ab'.repeat(32))) as Record<string, unknown>)
    const request = examples.find((e) => 'settings' in e)
    expect(requestOk('run', request)).toBe(true)
    expect(resultOk(examples.find((e) => 'items' in e))).toBe(true)
    expect(jobOk(examples.find((e) => 'programs' in e))).toBe(true)
    const rented = examples.find((e) => e.place === 'vast')
    const train = cases.requests.find((c) => c.ok && (c.request as { kind: string }).kind === 'train')
    expect(requestOk('run', { ...(train?.request as object), where: rented })).toBe(true)
    const held = examples.find((e) => e.held)
    const job = { ...examples.find((e) => 'programs' in e), state: 'ended', rentals: [held] }
    expect(jobOk(job, { kind: 'train', where: rented! })).toBe(true)
  })
})
