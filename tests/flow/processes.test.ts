import { describe, expect, it } from 'vitest'
import type { JobFile } from '@shared/flow/contract'
import type { ActItem } from '@shared/running'
import { endTree, familyOf, findRoot, parseList, planEnd, type Proc, type Root } from '../../src/runner/processes'

const T0 = Date.parse('2026-12-20T10:00:00.000Z')
/** A program that started `s` seconds after T0. */
const proc = (pid: number, ppid: number, s: number, more: Partial<Proc> = {}): Proc => ({
  pid, ppid, path: `D:\\x\\p${pid}.exe`, created: new Date(T0 + s * 1000).toISOString().replace('Z', '0000Z'), marked: false, ...more
})
const root = (p: Proc, more: Partial<Root> = {}): Root => {
  const at = Date.parse(p.created)
  return { pid: p.pid, startedAt: at, startedBy: at, program: p.path, endedAt: null, own: true, ...more }
}
const job = (...ps: Proc[]): JobFile['programs'] => ps.map((p) => ({ pid: p.pid, startedAt: Date.parse(p.created) + 900, exe: 'x.exe' }))
const ended = (...a: Parameters<typeof planEnd>): number[] => planEnd(...a).end.map((p) => p.pid).sort((x, y) => x - y)

describe('which programs of a command are ended', () => {
  const other = proc(9, 1, 0)
  const starter = proc(10, 1, 1, { marked: true })
  const python = proc(11, 10, 1, { marked: true })
  const helper = proc(12, 11, 2)
  const deeper = proc(13, 12, 3)
  const all = [other, starter, python, helper, deeper]

  it('the command, its real Python and all they started, and nobody else', () => {
    expect(ended(all, [root(starter)], [])).toEqual([10, 11, 12, 13])
  })

  it('spares a long job, all below it and all between it and the command', () => {
    const between = proc(20, 11, 4)
    const long = proc(21, 20, 4)
    const worker = proc(22, 21, 5)
    const deep = proc(23, 22, 6)
    const list = [...all, between, long, worker, deep]
    expect(ended(list, [root(starter)], job(long))).toEqual([10, 11, 12, 13])
    // also a job right below the command, and one that is seen before its parents are
    expect(ended([...list].reverse(), [root(starter)], job(between))).toEqual([10, 11, 12, 13])
    // the job has ended, and left a worker: still part of the job
    expect(ended(list.filter((p) => p !== long), [root(starter)], job(long))).not.toContain(22)
  })

  it('spares a named program even when it looks like the command itself', () => {
    expect(ended(all, [root(starter)], job(python))).toEqual([10])
  })

  it('does not spare a new program that has the id of an old one of the job', () => {
    const later = { pid: 12, startedAt: T0 - 3_600_000, exe: 'x.exe' }
    expect(ended(all, [root(starter)], [later])).toContain(12)
  })

  it('does not follow an id that was given to another program', () => {
    // 12 says its parent is 11, but is older than it
    expect(ended([other, starter, python, proc(12, 11, -50)], [root(starter)], [])).toEqual([10, 11])
    // the command itself is gone and its id is another's
    const stranger = proc(10, 1, 500)
    expect(ended([stranger, proc(14, 10, 501)], [root(starter)], [])).toEqual([])
    expect(ended([stranger, proc(14, 10, 501)], [root(starter, { endedAt: T0 + 100_000 })], [])).toEqual([])
  })

  it('finds what an ended program left only within its life', () => {
    const left = proc(30, 10, 5)
    expect(ended([left], [root(starter)], [])).toEqual([])
    expect(ended([left], [root(starter, { endedAt: T0 + 10_000 })], [])).toEqual([30])
    expect(ended([left], [root(starter, { endedAt: T0 + 4000 })], [])).toEqual([])
  })

  it('leaves conhost.exe to end by itself', () => {
    expect(ended([...all, proc(15, 10, 1, { path: 'C:\\Windows\\System32\\conhost.exe' })], [root(starter)], [])).toEqual([10, 11, 12, 13])
  })

  it('is unsure about a program that Windows says nothing about', () => {
    expect(planEnd([...all, proc(15, 11, 4, { path: '' })], [root(starter)], []).unsure).toBe(true)
    expect(planEnd([...all, proc(15, 11, 4, { created: '' })], [root(starter)], []).unsure).toBe(true)
    expect(planEnd([...all, proc(15, 1, 4, { path: '', created: '' })], [root(starter)], []).unsure).toBe(false)
  })

  it('knows a program by its id, start time and file together', () => {
    expect(findRoot(all, root(starter))).toBe(starter)
    expect(findRoot(all, root(starter, { program: 'D:/X/P10.EXE' }))).toBe(starter)
    expect(findRoot(all, root(starter, { program: 'D:\\x\\other.exe' }))).toBeNull()
    expect(findRoot(all, root(starter, { startedAt: T0 + 2500, startedBy: T0 + 2600 }))).toBeNull()
    expect(findRoot(all, root(starter, { startedAt: T0 + 1900, startedBy: T0 + 1950 }))).toBe(starter)
  })

  it('remembers the family of a command', () => {
    expect(familyOf(all, root(starter)).map((r) => [r.pid, r.own])).toEqual([[11, true], [12, false], [13, false]])
  })
})

describe('ending them', () => {
  const starter = proc(10, 1, 1, { marked: true })
  const child = proc(11, 10, 2)
  function pc(list: () => Proc[] | null, act: (items: ActItem[]) => void = () => undefined): Parameters<typeof endTree>[3] & { asked: ActItem[][] } {
    const asked: ActItem[][] = []
    return {
      asked,
      list: () => Promise.resolve(list()),
      act: (items) => {
        asked.push(items)
        act(items)
        return Promise.resolve(items.map((i) => ({ pid: i.pid, status: 'done' as const })))
      },
      sleep: () => Promise.resolve(),
      now: () => T0 + 60_000
    }
  }

  it('ends each by its id, file and start time, and looks again until nothing is left', async () => {
    let all = [starter, child]
    // the child starts one more just before it ends
    const t = pc(() => all, () => (all = all.includes(child) ? [proc(12, 11, 30)] : []))
    expect(await endTree([root(starter)], [], () => 'none', t)).toBe(true)
    expect(t.asked[0]).toEqual([starter, child].map((p) => ({ pid: p.pid, path: p.path, created: p.created, mode: 'kill' })))
    expect(t.asked[1].map((i) => i.pid)).toEqual([12])
  })

  it('ends nothing without a listing or with an unreadable job.json', async () => {
    const blind = pc(() => null)
    expect(await endTree([root(starter)], [], () => 'none', blind)).toBe(false)
    const damaged = pc(() => [starter, child])
    expect(await endTree([root(starter)], [], () => 'damaged', damaged)).toBe(false)
    expect([blind.asked, damaged.asked]).toEqual([[], []])
  })

  it('says so when one does not end', async () => {
    expect(await endTree([root(starter)], [], () => 'none', pc(() => [starter]))).toBe(false)
  })
})

describe('the listing', () => {
  it('reads what the script prints, and nothing when a line is broken or there is none', () => {
    const line = '{"p":10,"q":1,"x":"C:\\\\a b\\\\p.exe","m":1,"d":"2026-12-20T10:00:00.0000000Z"}'
    expect(parseList(`\r\n${line}\r\n`)).toEqual([{ pid: 10, ppid: 1, path: 'C:\\a b\\p.exe', created: '2026-12-20T10:00:00.0000000Z', marked: true }])
    expect(parseList(`${line}\n{"p":`)).toBeNull()
    expect(parseList('')).toBeNull()
    expect(parseList(null)).toBeNull()
  })
})
