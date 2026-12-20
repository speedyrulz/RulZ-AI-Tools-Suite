import { sameFile, type ActItem, type ActOutcome } from '@shared/running'
import type { CommandId } from '@shared/flow/run'
import type { JobFile } from '@shared/flow/contract'
import { actOnProcesses, powershell } from '../main/process'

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
}

/** Every program of this PC. The marks come as JSON in RULZ_MARKS, never in the script's text. */
const LIST_SCRIPT =
  "$ErrorActionPreference = 'Stop'; try { " +
  '$marks = @(($env:RULZ_MARKS | ConvertFrom-Json).marks); ' +
  "$rows = @(Get-CimInstance -ErrorAction Stop -Query 'SELECT ProcessId,ParentProcessId,ExecutablePath,CommandLine,CreationDate FROM Win32_Process'); " +
  'foreach ($r in $rows) { $c = [string]$r.CommandLine; $m = [int]($marks.Count -gt 0); ' +
  'foreach ($k in $marks) { if ($c.IndexOf([string]$k, [StringComparison]::OrdinalIgnoreCase) -lt 0) { $m = 0 } }; ' +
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
      list.push({ pid: o.p, ppid: o.q, path: String(o.x ?? ''), created: String(o.d ?? ''), marked: o.m === 1 })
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
export interface Root extends CommandId {
  /** When it was seen to have ended. Only with this do programs count that it left behind: its id may be another's by now. */
  endedAt: number | null
  /** It is the command itself, not something the command started. */
  own: boolean
}

/** How far the clock of the launcher's program and the start time Windows keeps may be apart. */
const CLOCK_MS = 1000
/** The same for a start time in job.json: Python and Windows round differently. */
const JOB_MS = 1000

const at = (p: Proc): number => Date.parse(p.created)
const after = (child: Proc, parent: Proc): boolean => child.created >= parent.created

/** The program a root names, when it still runs. */
export function findRoot(all: Proc[], r: CommandId): Proc | null {
  const p = all.find((x) => x.pid === r.pid)
  if (!p || !p.created || at(p) < r.startedAt - CLOCK_MS || at(p) > r.startedBy + CLOCK_MS) return null
  return p.path === '' || sameFile(p.path, r.program) ? p : null
}

/** The own programs of a command that runs, and what it started: to be found again once it is gone. */
export function familyOf(all: Proc[], command: CommandId): Root[] {
  const { members, own } = membersOf(all, [{ ...command, endedAt: null, own: true }])
  return [...members.values()]
    .filter((p) => p.pid !== command.pid)
    .map((p) => ({ pid: p.pid, startedAt: at(p), startedBy: at(p), program: p.path, endedAt: null, own: own.has(p.pid) }))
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
      const left = (r: Root): boolean =>
        r.pid === p.ppid && r.endedAt !== null && p.created !== '' && at(p) >= r.startedAt && at(p) <= r.endedAt && !(parent && after(p, parent))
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
  const end = [...members.values()].filter((p) => !spared.has(p.pid) && !/\\conhost\.exe$/i.test(p.path))
  return { end, unsure: unsure || end.some((p) => !p.path || !p.created) }
}

export interface EndTools {
  list(marks: string[]): Promise<Proc[] | null>
  act(items: ActItem[]): Promise<ActOutcome[] | null>
  sleep(ms: number): Promise<void>
  now(): number
}

export const realEndTools = { list: listAll, act: actOnProcesses }

const ROUNDS = 10

/**
 * Ends what is left of a command. True when nothing of it runs any more, besides what is spared. False when that is not
 * certain: the programs cannot be listed, job.json cannot be read (then nothing is ended), or one would not end.
 */
export async function endTree(roots: Root[], marks: string[], job: () => JobFile | 'none' | 'damaged', t: EndTools): Promise<boolean> {
  const known = [...roots]
  for (let round = 0; round < ROUNDS; round++) {
    if (round) await t.sleep(500)
    const all = await t.list(marks)
    if (!all) continue
    const j = job()
    if (j === 'damaged') return false
    const { end, unsure } = planEnd(all, known, j === 'none' ? [] : j.programs)
    // (a program that is just ending has no file for a moment)
    if (unsure) continue
    if (!end.length) return true
    await t.act(end.map((p) => ({ pid: p.pid, path: p.path, created: p.created, mode: 'kill' })))
    // What one of them starts before it ends is found through it in the next round.
    for (const p of end) if (!known.some((r) => r.pid === p.pid)) known.push({ pid: p.pid, startedAt: at(p), startedBy: at(p), program: p.path, endedAt: null, own: false })
    for (const r of known) if (end.some((p) => p.pid === r.pid)) r.endedAt = t.now()
  }
  return false
}
