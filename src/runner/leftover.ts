import type { JobFile } from '@shared/flow/contract'
import type { CommandId } from '@shared/flow/run'
import { aliveOf, endTree, remainingProcs, rootOf, stillListed, type EndTools, type Proc, type Root } from './processes'

/** Not less than this is waited for a program that is only named, never ended. */
const NAMED_MS = 60_000

export interface LeftoverTools extends EndTools {
  /** Waits, and looks for requests meanwhile. */
  idle(ms: number): Promise<void>
}

/** `procs`: what may still run. `known`: the programs to look for next time, when they are others than before. */
export type Leftover = { over: true } | { over: false; procs: Proc[]; known?: Root[] }

/**
 * As endLeftover, for a command that may have been started by a runner that was ended before it could save which program it
 * is: it is known by its command line, which holds all the marks, and by the programs in its job.json. Those are waited for,
 * and never ended.
 */
export async function endUnnamed(marks: string[], job: () => JobFile | 'none' | 'damaged', ms: number, t: LeftoverTools): Promise<Leftover> {
  const from = t.now()
  for (;;) {
    const all = await t.list(marks)
    const marked = all?.filter((p) => p.marked) ?? []
    if (marked.length) {
      const left = marked.filter((p) => p.created).map((p) => rootOf(p, true))
      const r = await endLeftover({ pid: 0, startedAt: 0, startedBy: 0, program: '', left }, marks, job, ms, t)
      if (!r.over) return r
      // (one that Windows lists without its start time cannot be told from another, so it is only waited for)
      if (t.now() - from >= ms && (await t.list(marks))?.some((p) => p.marked) !== false) return { over: false, procs: marked }
      await t.idle(5000)
      continue
    }
    const j = job()
    const named = typeof j === 'object' && all ? all.filter((p) => !p.marked && j.programs.some((x) => stillListed([p], { pid: x.pid, program: x.exe, startedAt: x.startedAt }))) : []
    if (all && !named.length) return { over: true }
    if (t.now() - from >= ms) return { over: false, procs: named }
    await t.idle(5000)
  }
}

/**
 * The command of a runner that is gone, or one that would not end for certain, gets a moment to end by itself, then its
 * tree is ended.
 */
export async function endLeftover(id: CommandId, marks: string[], job: () => JobFile | 'none' | 'damaged', ms: number, t: LeftoverTools): Promise<Leftover> {
  const saved: Root[] = id.left ?? [{ pid: id.pid, startedAt: id.startedAt, startedBy: id.startedBy, program: id.program, endedAt: null, own: true }]
  const rest = (all: Proc[], roots: Root[]): ReturnType<typeof remainingProcs> => {
    const j = job()
    return remainingProcs(all, roots, typeof j === 'object' ? j.programs : [])
  }
  const from = t.now()
  /** The command and its family, as this runner saw them run. Only these are ended. */
  let seen: Root[] = []
  for (;;) {
    const all = await t.list(marks)
    const now = t.now()
    const alive = all ? aliveOf(all, saved) : []
    const gone = seen.filter((r) => !alive.some((a) => a.pid === r.pid))
    if (!all) {
      if (now - from >= ms) return { over: false, procs: [] }
    } else if (alive.length ? now - from >= ms : gone.length) {
      const roots = [...alive, ...gone.map((r) => (r.own ? { ...r, endedAt: now } : r))]
      const { known } = await endTree(roots, marks, job, t)
      const kept = [...saved.filter((r) => !known.some((k) => k.pid === r.pid)), ...known]
      const after = await t.list(marks)
      const left = after && rest(after, kept)
      return left?.over ? { over: true } : { over: false, procs: left?.procs ?? [], known: kept }
    } else if (!alive.length) {
      const left = rest(all, saved)
      if (left.over) return { over: true }
      if (now - from >= NAMED_MS) return { over: false, procs: left.procs }
    }
    seen = [...alive, ...gone]
    await t.idle(5000)
  }
}
