import { sameFile, type ActItem, type ActOutcome } from '@shared/running'
import type { CommandId, Left } from '@shared/flow/run'
import type { JobFile } from '@shared/flow/contract'
import { powershell } from '../main/process'

// Ending what a job command left running. `taskkill /t` would take a long job along, which must live on: it is listed in
// the step's job.json. So the tree is worked out here, and each program is ended by its id, start time and file together.

export interface Proc {
  pid: number
  ppid: number
  /** The program file; empty when Windows does not say. */
  path: string
  /** When it started (UTC, ISO text with fixed length); empty when Windows does not say. */
  created: string
  /** Its command line holds all the marks that were asked for. */
  marked: boolean
  /** Windows does not say its command line, so it cannot be told whether it holds the marks. */
  silent?: boolean
}

/** Every program of this PC. The marks come as JSON in RULZ_MARKS, never in the script's text. */
const LIST_SCRIPT =
  "$ErrorActionPreference = 'Stop'; try { " +
  '$marks = @(($env:RULZ_MARKS | ConvertFrom-Json).marks); ' +
  "$rows = @(Get-CimInstance -ErrorAction Stop -Query 'SELECT ProcessId,ParentProcessId,ExecutablePath,CommandLine,CreationDate FROM Win32_Process'); " +
  'foreach ($r in $rows) { $c = [string]$r.CommandLine; $m = [int]($marks.Count -gt 0); ' +
  'foreach ($k in $marks) { if ($c.IndexOf([string]$k, [StringComparison]::OrdinalIgnoreCase) -lt 0) { $m = 0 } }; if (-not $c) { $m = -1 }; ' +
  'ConvertTo-Json -Compress @{ p = [int64]$r.ProcessId; q = [int64]$r.ParentProcessId; x = [string]$r.ExecutablePath; m = $m; ' +
  "d = $(if ($r.CreationDate) { $r.CreationDate.ToUniversalTime().ToString('o') } else { '' }) } }" +
  ' } catch { [Console]::Error.WriteLine($_.Exception.Message); exit 1 }'

export function parseList(out: string | null): Proc[] | null {
  const list: Proc[] = []
  for (const line of out?.split(/\r?\n/) ?? []) {
    if (!line.startsWith('{')) continue
    try {
      const o = JSON.parse(line) as Record<string, unknown>
      if (typeof o.p !== 'number' || typeof o.q !== 'number') return null
      list.push({ pid: o.p, ppid: o.q, path: String(o.x ?? ''), created: String(o.d ?? ''), marked: o.m === 1, ...(o.m === -1 ? { silent: true } : {}) })
    } catch {
      return null
    }
  }
  // (an empty list is a listing that failed: at least the runner itself is there)
  return list.length ? list : null
}

/** All programs of this PC; null when they cannot be listed. */
export async function listAll(marks: string[]): Promise<Proc[] | null> {
  if (process.platform !== 'win32') return null
  return parseList(await powershell(LIST_SCRIPT, 60_000, { RULZ_MARKS: JSON.stringify({ marks }) }))
}

/** A program whose tree is to be ended. */
export type Root = Left

/** How far the clock of the launcher's program and the start time Windows keeps may be apart. */
const CLOCK_MS = 1000
/** The same for a start time in job.json: Python and Windows round differently. */
const JOB_MS = 1000
/** A start time in job.json that is this far off may be one an app took a little late, so the program may be the one it means. */
const JOB_DOUBT_MS = 60_000
/** The call that starts a program is over long before this. A saved command with more between its two times is not believed. */
const START_MS = 10_000

const at = (p: Proc): number => Date.parse(p.created)
export const rootOf = (p: Proc, own: boolean): Root => ({ pid: p.pid, startedAt: at(p), startedBy: at(p), program: p.path, endedAt: null, own })
const after = (child: Proc, parent: Proc): boolean => child.created >= parent.created

/**
 * The program a root names, when it still runs. One whose start time Windows does not say (it may be just ending) comes
 * back too, unless its file is another's: it may be the one, so it must not count as gone. It is not certain enough to be
 * ended: who uses this looks at `created`.
 */
export function findRoot(all: Proc[], r: Omit<CommandId, 'left'>): Proc | null {
  const p = all.find((x) => x.pid === r.pid)
  if (!p || (p.created && (at(p) < r.startedAt - CLOCK_MS || at(p) > r.startedBy + CLOCK_MS))) return null
  return p.path === '' || sameFile(p.path, r.program) ? p : null
}

/** The own programs of a command that runs, and what it started: to be found again once it is gone. */
export function familyOf(all: Proc[], command: CommandId): Root[] {
  const { members, own } = membersOf(all, [{ ...command, endedAt: null, own: true }])
  return [...members.values()].filter((p) => p.pid !== command.pid).map((p) => rootOf(p, own.has(p.pid)))
}

/**
 * The programs of a saved command that run now, with all they started. The run folder may come from elsewhere, so its
 * word is not enough to end a program: it must have the command line of this very step, or hang from one that has.
 */
export function aliveOf(all: Proc[], saved: Root[]): Root[] {
  const found = saved.flatMap((r) => {
    const p = r.own && r.startedBy >= r.startedAt && r.startedBy - r.startedAt <= START_MS ? findRoot(all, r) : null
    return p?.marked && p.created ? [rootOf(p, true)] : []
  })
  const { members, own } = membersOf(all, found)
  return [...members.values()].map((p) => rootOf(p, own.has(p.pid)))
}

/**
 * What may still run of a saved command, whether or not it can be ended: `over` when there is nothing. A program that
 * the command started has no command line to know it by, so without the command it is only reported, never ended.
 */
export function remainsOf(all: Proc[], saved: Root[], programs: JobFile['programs']): { over: boolean; names: string[] } {
  const { over, procs } = remainingProcs(all, saved, programs)
  return { over, names: procs.map((p) => `${fileName(p.path) || 'a program'}, process ${p.pid}`) }
}

/** The file name of a program's path, such as "python.exe"; empty when Windows does not say. */
export const fileName = (path: string): string => path.split(/[\\/]/).pop() ?? ''

/**
 * Whether a program saved as what may still run (`unsure` of a step) is in the list: the same process id, and its start
 * time and its file name where they are known. Never the id alone: when neither is known, it does not count.
 */
export function stillListed(all: Proc[], p: { pid: number; program: string; startedAt: number | null }): boolean {
  return all.some((x) => {
    if (x.pid !== p.pid) return false
    const name = x.path !== '' && p.program !== ''
    const time = x.created !== '' && p.startedAt !== null
    if (!name && !time) return false
    if (name && fileName(x.path).toLowerCase() !== fileName(p.program).toLowerCase()) return false
    return !time || Math.abs(at(x) - p.startedAt!) <= CLOCK_MS
  })
}

/** What `remainsOf` names, as the programs themselves. */
export function remainingProcs(all: Proc[], saved: Root[], programs: JobFile['programs']): { over: boolean; procs: Proc[] } {
  // (Windows tells its command line, and that is not the command's: another program)
  const told = saved.filter((r) => {
    const p = r.own ? findRoot(all, r) : null
    return !p || p.marked || p.silent || p.path === ''
  })
  const { end, unsure } = planEnd(all, told, programs)
  const more = all.filter((p) => p.marked && !end.includes(p) && !programs.some((j) => j.pid === p.pid))
  const procs = [...end, ...more]
  return { over: !unsure && !procs.length, procs }
}

function membersOf(all: Proc[], roots: Root[]): { members: Map<number, Proc>; own: Set<number>; unsure: boolean } {
  const byPid = new Map(all.map((p) => [p.pid, p]))
  const members = new Map<number, Proc>()
  const own = new Set<number>()
  const gone: Root[] = []
  let unsure = false
  for (const r of roots) {
    const p = findRoot(all, r)
    if (!p) gone.push(r)
    else {
      members.set(p.pid, p)
      if (r.own) own.add(p.pid)
    }
  }
  // The python.exe of a Python environment is only a starter. The real one behind it has the same arguments, and is as
  // much the command as the starter. Only right below it: anything deeper was started by the command.
  const starters = new Set(own)
  for (let grew = true; grew; ) {
    grew = false
    for (const p of all) {
      if (members.has(p.pid)) continue
      const parent = byPid.get(p.ppid)
      const mine = parent !== undefined && members.has(parent.pid)
      if (mine && (!p.created || !parent.created)) {
        unsure = true
        continue
      }
      // (left by one that has ended, or by who has its id now: without a start time nobody can tell)
      if (!p.created && gone.some((r) => r.pid === p.ppid && r.endedAt !== null)) {
        unsure = true
        continue
      }
      const left = (r: Root): boolean =>
        r.pid === p.ppid && r.endedAt !== null && at(p) >= r.startedAt && at(p) <= r.endedAt && !(parent && after(p, parent))
      if (!(mine && after(p, parent)) && !gone.some(left)) continue
      members.set(p.pid, p)
      if (mine && p.marked && starters.has(parent.pid)) own.add(p.pid)
      grew = true
    }
  }
  return { members, own, unsure }
}

export interface Plan {
  /** To be ended, the starting ones first. */
  end: Proc[]
  /** Something of the tree cannot be told for certain, so it cannot be ended either. */
  unsure: boolean
}

/**
 * Which programs of a command's tree are ended. Spared are the programs of job.json, everything they started, and
 * everything between them and the command: a starter there would take the real program behind it along.
 */
export function planEnd(all: Proc[], roots: Root[], programs: JobFile['programs']): Plan {
  const { members, own, unsure } = membersOf(all, roots)
  const byPid = new Map(all.map((p) => [p.pid, p]))
  const named = (p: Proc): boolean => programs.some((j) => j.pid === p.pid && (!p.created || Math.abs(at(p) - j.startedAt) <= JOB_MS))
  // (a program of job.json that has ended: what it started still belongs to the job, unless its id is another's now that
  // can have started it)
  const orphan = (p: Proc): boolean => {
    const parent = byPid.get(p.ppid)
    if (parent && (named(parent) || (p.created && parent.created && after(p, parent)))) return false
    return programs.some((j) => j.pid === p.ppid && (!p.created || at(p) >= j.startedAt - JOB_MS))
  }
  const spared = new Set(all.filter((p) => named(p) || orphan(p)).map((p) => p.pid))
  for (const pid of [...spared]) {
    const seen = new Set([pid])
    for (let up = byPid.get(byPid.get(pid)!.ppid); up && members.has(up.pid) && !own.has(up.pid) && !seen.has(up.pid); up = byPid.get(up.ppid)) {
      seen.add(up.pid)
      spared.add(up.pid)
    }
  }
  const below = new Set([...spared].filter((pid) => named(byPid.get(pid)!) || orphan(byPid.get(pid)!)))
  for (let grew = true; grew; ) {
    grew = false
    for (const p of all) {
      const parent = byPid.get(p.ppid)
      if (below.has(p.pid) || !parent || !below.has(parent.pid) || (p.created && parent.created && !after(p, parent))) continue
      below.add(p.pid)
      spared.add(p.pid)
      grew = true
    }
  }
  // (conhost.exe goes by itself with the last program of its console, and would take such programs along)
  const mine = [...members.values()].filter((p) => !spared.has(p.pid) && !/\\conhost\.exe$/i.test(p.path))
  const doubt = (p: Proc): boolean => programs.some((j) => j.pid === p.pid && Math.abs(at(p) - j.startedAt) < JOB_DOUBT_MS)
  const end = mine.filter((p) => !doubt(p))
  return { end, unsure: unsure || end.length < mine.length || end.some((p) => !p.path || !p.created) }
}

export interface EndTools {
  list(marks: string[]): Promise<Proc[] | null>
  act(items: ActItem[]): Promise<ActOutcome[] | null>
  sleep(ms: number): Promise<void>
  now(): number
}

const ROUNDS = 10

/**
 * Ends what is left of a command. `clean` when nothing of it runs any more, besides what is spared. Not when that is not
 * certain: the programs cannot be listed, job.json cannot be read (then nothing is ended), or one would not end. `known`:
 * the roots and what was found of them, to look again later.
 */
export async function endTree(
  roots: Root[], marks: string[], job: () => JobFile | 'none' | 'damaged', t: EndTools
): Promise<{ clean: boolean; known: Root[] }> {
  const known = roots.map((r) => ({ ...r }))
  for (let round = 0; round < ROUNDS; round++) {
    if (round) await t.sleep(500)
    const all = await t.list(marks)
    if (!all) continue
    const j = job()
    if (j === 'damaged') return { clean: false, known }
    const { end, unsure } = planEnd(all, known, j === 'none' ? [] : j.programs)
    // (a program that is just ending has no file for a moment)
    if (unsure) continue
    if (!end.length) return { clean: true, known }
    await t.act(end.map((p) => ({ pid: p.pid, path: p.path, created: p.created, mode: 'kill' })))
    // What one of them starts before it ends is found through it in the next round.
    for (const p of end) if (!known.some((r) => r.pid === p.pid)) known.push(rootOf(p, false))
    for (const r of known) if (end.some((p) => p.pid === r.pid)) r.endedAt = t.now()
  }
  return { clean: false, known }
}
