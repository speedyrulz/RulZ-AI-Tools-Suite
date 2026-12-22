// What the user did with each workflow's form: names, order and hiding of fields, the snapshot it opens with, and the
// values it was last run with. <appDataDir>/workflow-forms.json, written like the looks (temp file + rename; a damaged
// file is kept aside). A run's values were checked for keys before they get here.
import { join } from 'node:path'
import type { SeedMode, ServerConfig } from '@shared/types'
import {
  EMPTY_WORKFLOW_LAYOUT,
  WORKFLOW_COUNT_MAX,
  WORKFLOW_ID_RE,
  WORKFLOW_LABEL_MAX,
  WORKFLOW_TEXT_MAX,
  type WorkflowField,
  type WorkflowLayout
} from '@shared/workflows'
import { copyAside, readJsonFile, setAside, writeJsonFile } from '../likeness/files'
import { rootKeyOf } from '../integrations/wslFiles'
import { hostKey } from '../scheduler/util'
import { isRecord } from '../validate'
import { holdsKey, looksLikeKey } from './keys'
import { sha256 } from './store'
import type { SeedModes, Values } from './values'

export interface LastRun {
  values: Values
  seedModes: SeedModes
  count: number
}

export interface FormRecord {
  layout: WorkflowLayout
  /** The snapshot the form opens with. */
  snapshot?: string
  last?: LastRun
}

/** The workflows folder a server reads: two servers of one ComfyUI install share it. A hash, as it goes into the
 *  snapshots and those carry no address or path. */
export function workflowsFolderOf(c: Pick<ServerConfig, 'url' | 'wslDistro' | 'wslComfyRoot' | 'comfyRoot'>): string {
  // a Windows folder: one install whatever its address, as for a WSL folder (case and slashes of the path do not matter)
  if (c.comfyRoot) return sha256(JSON.stringify(['win', rootKeyOf(c)])).slice(0, 16)
  const root = c.wslComfyRoot?.replace(/\/+$/, '')
  return sha256(JSON.stringify(root ? [hostKey(c.url, c.wslDistro), c.wslDistro ?? '', root] : [c.url])).slice(0, 16)
}

export const formKey = (origin: string, path: string): string => `${origin}|${path}`

/** No form has more fields than this, so a stored list longer than it is not one of Studio's. */
const FIELDS_MAX = 5000

/** A layout made fit for use: entries of fields that do not exist are dropped, names trimmed, repeats left out. Throws
 *  when a name looks like a key. `fields` undefined: any id is kept (a stored layout, whose form is not at hand). */
export function cleanLayout(v: unknown, fields: WorkflowField[] | undefined): WorkflowLayout {
  const layout: WorkflowLayout = structuredClone(EMPTY_WORKFLOW_LAYOUT)
  if (!isRecord(v)) return layout
  const ids = fields && new Set(fields.map((f) => f.id))
  const known = (id: unknown): id is string => typeof id === 'string' && id.length <= 1000 && (ids ? ids.has(id) : true)
  const idList = (x: unknown): string[] => [...new Set((Array.isArray(x) ? x.slice(0, FIELDS_MAX) : []).filter(known))]
  const labels = new Map<string, string>()
  for (const [id, label] of isRecord(v.labels) ? Object.entries(v.labels).slice(0, FIELDS_MAX) : []) {
    if (!known(id) || typeof label !== 'string') continue
    const text = label.replace(/\s+/g, ' ').trim().slice(0, WORKFLOW_LABEL_MAX).trim()
    if (looksLikeKey(label)) throw new Error('One of the names looks like an API key. RulZ Render never stores keys: remove it.')
    if (text) labels.set(id, text)
  }
  layout.labels = Object.fromEntries(labels)
  layout.hidden = idList(v.hidden)
  const place = new Map<string, 'main' | 'more'>()
  for (const [id, p] of isRecord(v.place) ? Object.entries(v.place).slice(0, FIELDS_MAX) : []) if (known(id) && (p === 'main' || p === 'more')) place.set(id, p)
  layout.place = Object.fromEntries(place)
  layout.order = idList(v.order)
  return layout
}

/** A saved arrangement in the workflow's record. The form can be of an older version ("Use these settings" of an old
 *  picture), so what is stored for fields it does not have stays; an empty one is "put everything back" and clears all. */
export function mergeLayout(stored: WorkflowLayout, next: WorkflowLayout, fields: WorkflowField[]): WorkflowLayout {
  if (Object.keys(next.labels).length + next.hidden.length + Object.keys(next.place).length + next.order.length === 0) return next
  const ids = new Set(fields.map((f) => f.id))
  const others = <T>(r: Record<string, T>): [string, T][] => Object.entries(r).filter(([id]) => !ids.has(id))
  return {
    labels: Object.fromEntries([...Object.entries(next.labels), ...others(stored.labels)]),
    hidden: [...next.hidden, ...stored.hidden.filter((id) => !ids.has(id))],
    place: Object.fromEntries([...Object.entries(next.place), ...others(stored.place)]),
    order: [...next.order, ...stored.order.filter((id) => !ids.has(id))]
  }
}

const isSeedMode = (m: unknown): m is SeedMode => m === 'random' || m === 'fixed' || m === 'increment'

function readLast(v: unknown): LastRun | undefined {
  if (!isRecord(v) || !isRecord(v.values) || !isRecord(v.seedModes)) return undefined
  const values = Object.entries(v.values).filter(
    ([, x]) => typeof x === 'boolean' || (typeof x === 'number' && Number.isFinite(x)) || (typeof x === 'string' && x.length <= WORKFLOW_TEXT_MAX * 10 && !holdsKey(x))
  )
  const count = typeof v.count === 'number' && Number.isInteger(v.count) ? Math.min(WORKFLOW_COUNT_MAX, Math.max(1, v.count)) : 1
  return {
    values: Object.fromEntries(values) as Values,
    seedModes: Object.fromEntries(Object.entries(v.seedModes).filter(([, m]) => isSeedMode(m))) as SeedModes,
    count
  }
}

function readRecord(v: unknown): FormRecord | undefined {
  if (!isRecord(v)) return undefined
  let layout: WorkflowLayout
  try {
    layout = cleanLayout(v.layout, undefined)
  } catch {
    return undefined
  }
  const last = readLast(v.last)
  return {
    layout,
    ...(typeof v.snapshot === 'string' && WORKFLOW_ID_RE.test(v.snapshot) ? { snapshot: v.snapshot } : {}),
    ...(last ? { last } : {})
  }
}

export interface FormStore {
  get(key: string): FormRecord
  /** Changes one record and writes the file. When that fails nothing changes and it throws. */
  update(key: string, change: (r: FormRecord) => FormRecord): FormRecord
}

export function createFormStore(appDataDir: string): FormStore {
  const file = join(appDataDir, 'workflow-forms.json')
  let forms = new Map<string, FormRecord>()
  /** An entry could not be read and the file could not be copied aside: nothing may be written over it yet. */
  let unsafe = false

  const raw = readJsonFile(file)
  if (raw !== undefined) {
    if (isRecord(raw) && isRecord(raw.forms)) {
      let bad = false
      for (const [key, v] of Object.entries(raw.forms)) {
        const r = readRecord(v)
        if (r) forms.set(key, r)
        else bad = true
      }
      if (bad && !copyAside(file)) unsafe = true
    } else setAside(file)
  }

  return {
    get: (key) => structuredClone(forms.get(key) ?? { layout: EMPTY_WORKFLOW_LAYOUT }),
    update(key, change) {
      const next = change(structuredClone(forms.get(key) ?? { layout: EMPTY_WORKFLOW_LAYOUT }))
      const all = new Map(forms).set(key, next)
      if (unsafe && !copyAside(file)) throw new Error('The file of the workflow forms (workflow-forms.json) is damaged and could not be kept safe, so nothing was saved.')
      unsafe = false
      writeJsonFile(file, { version: 1, forms: Object.fromEntries(all) })
      forms = all
      return structuredClone(next)
    }
  }
}
