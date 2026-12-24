import { describe, expect, it } from 'vitest'
import type { JobFile } from '@shared/flow/contract'
import type { ActItem } from '@shared/running'
import { aliveOf, endTree, familyOf, findRoot, parseList, planEnd, remainsOf, type Proc, type Root } from '../../src/runner/processes'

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

  it('is unsure about one whose start time in job.json is a little off, and ends nothing then', () => {
    const off = (ms: number): JobFile['programs'] => [{ pid: 12, startedAt: T0 + 2000 + ms, exe: 'x.exe' }]
    for (const ms of [1500, -1500, 59_000]) {
      const plan = planEnd(all, [root(starter)], off(ms))
      expect([plan.unsure, plan.end.some((p) => p.pid === 12)], String(ms)).toEqual([true, false])
    }
    expect(planEnd(all, [root(starter)], off(900)).unsure).toBe(false)
    expect(ended(all, [root(starter)], off(61_000))).toContain(12)
    // (the same id elsewhere on the PC is no doubt about this command)
    expect(planEnd([...all, proc(40, 1, 9)], [root(starter)], [{ pid: 40, startedAt: T0 + 12_000, exe: 'x.exe' }])).toMatchObject({ unsure: false })
  })

  it('believes a saved command only with its command line and a short start', () => {
    const pids = (list: Proc[], ...saved: Root[]): number[] => aliveOf(list, saved).map((r) => r.pid)
    expect(pids(all, root(starter))).toEqual([10, 11, 12, 13])
    const strange = all.map((p) => ({ ...p, marked: false }))
    expect(pids(strange, root(starter))).toEqual([])
    expect(pids(all, root(starter, { startedAt: T0 - 60_000 }))).toEqual([])
    expect(pids(all, root(starter, { startedBy: T0 }))).toEqual([])
    // a helper has no command line to know it by: only when it hangs from the command
    expect(pids([helper, deeper], root(starter, { endedAt: T0 + 9000 }), root(helper, { own: false }))).toEqual([])
    // the real Python alone still is the command
    expect(pids([python, helper], root(starter), root(python))).toEqual([11, 12])
  })

  it('tells what may still run of a saved command, and when nothing does', () => {
    const saved = [root(starter, { endedAt: T0 + 9000 }), root(helper, { own: false, endedAt: T0 + 9000 })]
    expect(remainsOf([other, helper], saved, [])).toEqual({ over: false, names: ['p12.exe, process 12'] })
    expect(remainsOf([other, helper], saved, job(helper))).toEqual({ over: true, names: [] })
    expect(remainsOf([other], saved, [])).toEqual({ over: true, names: [] })
    // after a restart of the PC the ids are others'
    expect(remainsOf([proc(10, 1, 90_000), proc(12, 1, 90_000)], saved, [])).toEqual({ over: true, names: [] })
    // not the command's command line, so not the command, whatever the file says
    expect(remainsOf([{ ...starter, marked: false }], [root(starter)], [])).toEqual({ over: true, names: [] })
    expect(remainsOf([{ ...starter, marked: false, path: '' }], [root(starter)], []).over).toBe(false)
    // Windows does not say its command line: it may be the command
    expect(remainsOf([{ ...starter, marked: false, silent: true }], [root(starter)], [])).toEqual({ over: false, names: ['p10.exe, process 10'] })
    // nor when it started: it may still be the command, but is not certain enough to be ended
    const blank = { ...starter, created: '' }
    expect(remainsOf([blank], [root(starter)], [])).toEqual({ over: false, names: ['p10.exe, process 10'] })
    expect(aliveOf([blank], [root(starter)])).toEqual([])
    // the command line of this step, though nobody wrote it down
    expect(remainsOf([proc(70, 1, 5, { marked: true })], saved, [])).toEqual({ over: false, names: ['p70.exe, process 70'] })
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
    const { clean, known } = await endTree([root(starter)], [], () => 'none', t)
    expect(clean).toBe(true)
    expect(known.map((r) => [r.pid, r.own, r.endedAt])).toEqual([[10, true, T0 + 60_000], [11, false, T0 + 60_000], [12, false, T0 + 60_000]])
    expect(t.asked[0]).toEqual([starter, child].map((p) => ({ pid: p.pid, path: p.path, created: p.created, mode: 'kill' })))
    expect(t.asked[1].map((i) => i.pid)).toEqual([12])
  })

  it('ends nothing without a listing or with an unreadable job.json', async () => {
    const blind = pc(() => null)
    expect(await endTree([root(starter)], [], () => 'none', blind)).toMatchObject({ clean: false })
    const damaged = pc(() => [starter, child])
    expect(await endTree([root(starter)], [], () => 'damaged', damaged)).toMatchObject({ clean: false })
    expect([blind.asked, damaged.asked]).toEqual([[], []])
  })

  it('does not take a program for gone because Windows does not say when it started', async () => {
    const blank = (p: Proc): Proc => ({ ...p, created: '' })
    const noPath = (p: Proc): Proc => ({ ...p, created: '', path: '', silent: true, marked: false })
    for (const hide of [blank, noPath]) {
      // the command itself, from the start
      const first = pc(() => [hide(starter), child])
      expect(await endTree([root(starter)], [], () => 'none', first)).toMatchObject({ clean: false })
      expect(first.asked).toEqual([])
      // one that was asked to end, and one that such a program left
      for (const rest of [[child], [proc(12, 11, 30)]]) {
        let all = [starter, child]
        const stays = pc(() => all, () => (all = rest.map(hide)))
        expect(await endTree([root(starter)], [], () => 'none', stays)).toMatchObject({ clean: false })
        expect(stays.asked).toHaveLength(1)
      }
      // it was only ending: gone at the next look
      let looks = 0
      const t = pc(() => [[starter, child], [hide(child)], [proc(9, 1, 0)]][Math.min(looks++, 2)])
      expect(await endTree([root(starter)], [], () => 'none', t)).toMatchObject({ clean: true })
      expect(looks).toBe(3)
    }
  })

  it('is not held up by another program without a start time', async () => {
    const others = [proc(10, 1, 0, { created: '', path: 'D:\\x\\other.exe' }), proc(50, 1, 0, { created: '', path: '' })]
    expect(await endTree([root(starter, { endedAt: T0 + 9000 })], [], () => 'none', pc(() => others))).toMatchObject({ clean: true })
  })

  it('says so when one does not end', async () => {
    expect(await endTree([root(starter)], [], () => 'none', pc(() => [starter]))).toMatchObject({ clean: false, known: [{ pid: 10 }] })
  })
})

describe('the listing', () => {
  it('reads what the script prints, and nothing when a line is broken or there is none', () => {
    const line = '{"p":10,"q":1,"x":"C:\\\\a b\\\\p.exe","m":1,"d":"2026-12-20T10:00:00.0000000Z"}'
    expect(parseList(`\r\n${line}\r\n`)).toEqual([{ pid: 10, ppid: 1, path: 'C:\\a b\\p.exe', created: '2026-12-20T10:00:00.0000000Z', marked: true }])
    expect(parseList(line.replace('"m":1', '"m":-1'))).toMatchObject([{ marked: false, silent: true }])
    expect(parseList(`${line}\n{"p":`)).toBeNull()
    expect(parseList('')).toBeNull()
    expect(parseList(null)).toBeNull()
  })
})
