// The snapshots of workflows: <libraryDir>/Workflows/<sha256>.json. A snapshot is the job a workflow makes plus its form
// fields, and it never changes: its name is the sha256 of its own text, so a job that names it always gets the same one,
// whatever happens to the workflow in ComfyUI afterwards.
import { createHash, randomUUID } from 'node:crypto'
import { constants, copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import type { ApiGraph, NodeInputRef } from '@shared/types'
import { WORKFLOW_ID_RE, type WorkflowField } from '@shared/workflows'
import { setAside } from '../likeness/files'
import { SAVE_NODES } from './convert/known'
import { PREFIX_INPUT, type Saver } from './savers'

export interface Snapshot {
  version: 1
  name: string
  /** Path in the server's workflows folder. */
  path: string
  /** Which workflows folder it came from (see formKey in forms.ts): a hash, so no address or path is kept here. */
  origin: string
  comfyVersion: string
  /** The job: dynamic text as typed, the file name starts of Studio's savers empty. */
  graph: ApiGraph
  fields: WorkflowField[]
  /** Inputs whose text goes through ComfyUI's `{a|b}` rule, which Studio applies per job. */
  dynamic: NodeInputRef[]
  outputs: Saver[]
  notes: string[]
}

/** JSON with every object's keys sorted, so the same content always gives the same text. */
export function canonicalJson(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map((v) => canonicalJson(v === undefined ? null : v)).join(',')}]`
  if (typeof value === 'object' && value !== null) {
    const entries = Object.entries(value)
      .filter(([, v]) => v !== undefined)
      .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${canonicalJson(v)}`).join(',')}}`
  }
  return JSON.stringify(value)
}

export const sha256 = (text: string): string => createHash('sha256').update(text, 'utf8').digest('hex')

/**
 * What "changed in ComfyUI" looks at: the node classes and their inputs, the fields and the outputs. Not the titles,
 * versions, name and path, and not what changes by itself: the values of seeds that ComfyUI steps after each run, and
 * the file names of the other save nodes (they can hold today's date).
 */
export function compareKey(s: Snapshot): string {
  const seeds = new Set(s.fields.filter((f) => f.seedMode !== undefined).flatMap((f) => f.targets.map((t) => JSON.stringify([t.node, t.input]))))
  const graph = Object.fromEntries(
    Object.entries(s.graph).map(([id, n]) => [
      id,
      {
        class_type: n.class_type,
        inputs: Object.fromEntries(
          Object.entries(n.inputs).map(([name, v]) => [
            name,
            seeds.has(JSON.stringify([id, name])) || (name === PREFIX_INPUT && SAVE_NODES.has(n.class_type)) ? null : v
          ])
        )
      }
    ])
  )
  return sha256(canonicalJson({ graph, fields: s.fields.map((f) => [f.id, f.kind]), outputs: s.outputs.map((o) => [o.node, o.kind]) }))
}

export interface SnapshotStore {
  /** Writes the snapshot (unless it is there already) and returns its id. */
  write(s: Snapshot): string
  /** Throws one plain sentence when the file is missing, damaged or not what its name says. */
  read(id: string): Snapshot
  has(id: string): boolean
  /** The library folder was changed: brings the snapshots of the old one along, for the jobs still waiting in the queue.
   *  What cannot be copied is left out; its job then says that its form is gone. */
  bringFrom(oldLibraryDir: string): void
}

const MISSING = "The form of this workflow is gone from RulZ Render's library folder (Workflows)."
const DAMAGED = "The form of this workflow in RulZ Render's library folder (Workflows) is damaged, so it cannot be used."
const CACHE_MAX = 32

export function createSnapshotStore(deps: { libraryDir: () => string }): SnapshotStore {
  const dir = (): string => join(deps.libraryDir(), 'Workflows')
  /** By file path: a changed library folder looks in the new one. A snapshot never changes, so a read is kept. */
  const cache = new Map<string, Snapshot>()

  function remember(file: string, s: Snapshot): void {
    cache.delete(file)
    cache.set(file, s)
    if (cache.size > CACHE_MAX) cache.delete(cache.keys().next().value as string)
  }

  function load(id: string): Snapshot {
    if (!WORKFLOW_ID_RE.test(id)) throw new Error('That is not the id of a workflow form.')
    const file = join(dir(), `${id}.json`)
    const hit = cache.get(file)
    if (hit && existsSync(file)) {
      remember(file, hit)
      return hit
    }
    let text: string
    try {
      text = readFileSync(file, 'utf8')
    } catch (e) {
      if ((e as { code?: string }).code === 'ENOENT') throw new Error(MISSING)
      throw new Error("The form of this workflow could not be read from RulZ Render's library folder.")
    }
    if (sha256(text) !== id) throw new Error(DAMAGED)
    // the sha was right, so this is a file Studio wrote; only its version can be unknown
    const s = JSON.parse(text) as Snapshot
    if (s.version !== 1) throw new Error('The form of this workflow was made by a newer RulZ Render.')
    remember(file, s)
    return s
  }

  return {
    write(s) {
      const text = canonicalJson(s)
      const id = sha256(text)
      const file = join(dir(), `${id}.json`)
      if (existsSync(file)) {
        let have: string | undefined
        try {
          have = readFileSync(file, 'utf8')
        } catch {
          return id // it is there and only cannot be read right now; it is never written over
        }
        if (have === text) return id
        setAside(file) // damaged: kept under another name, and the right content takes its place
        cache.delete(file)
      }
      mkdirSync(dir(), { recursive: true })
      const tmp = join(dir(), `${id}.${randomUUID().slice(0, 8)}.tmp`)
      for (let attempt = 0; ; attempt++) {
        try {
          writeFileSync(tmp, text)
          renameSync(tmp, file)
          break
        } catch (e) {
          rmSync(tmp, { force: true })
          // Windows can refuse a rename for a moment while a virus scanner holds the file
          if (attempt >= 2) throw new Error(`The form could not be saved in RulZ Render's library folder (${(e as { code?: string }).code ?? 'write error'}).`)
        }
      }
      return id
    },
    read: load,
    has(id) {
      try {
        load(id)
        return true
      } catch {
        return false
      }
    },
    bringFrom(oldLibraryDir) {
      const from = join(oldLibraryDir, 'Workflows')
      if (from === dir()) return
      try {
        const names = readdirSync(from).filter((n) => n.endsWith('.json') && WORKFLOW_ID_RE.test(n.slice(0, -5)))
        if (names.length > 0) mkdirSync(dir(), { recursive: true })
        for (const n of names) {
          try {
            copyFileSync(join(from, n), join(dir(), n), constants.COPYFILE_EXCL)
          } catch {
            /* there already, or not readable */
          }
        }
      } catch {
        /* no forms in the old folder */
      }
    }
  }
}
