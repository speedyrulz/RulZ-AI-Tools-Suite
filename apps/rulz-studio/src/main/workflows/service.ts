// window.studio.workflows in the main process: lists and opens the workflows saved on a server, keeps their snapshots
// and forms, and queues runs. Also what the queue asks about a workflow job (jobs.ts).
import type { InputRef, JobSettings } from '@shared/types'
import {
  WORKFLOW_ID_RE,
  type WorkflowField,
  type WorkflowForm,
  type WorkflowLayout,
  type WorkflowListEntry,
  type WorkflowOpenResult,
  type WorkflowsApi
} from '@shared/workflows'
import { isWorkflowPath } from '../comfy/parse'
import type { InputStore, ServerHandle } from '../contracts'
import { isRentalServerId } from '../rental/contract'
import { parseGpu } from '../validate'
import { parseDefinitions, type NodeDefinitions } from './convert'
import { choicesOf } from './fields'
import { cleanLayout, formKey, mergeLayout, workflowsFolderOf, type FormStore, type LastRun } from './forms'
import { findKeys } from './keys'
import { missingNodes } from './needs'
import { openWorkflow } from './open'
import { WORKFLOW_NOT_RENTED } from './runner'
import { compareKey, type Snapshot, type SnapshotStore } from './store'
import { checkCount, checkSeedModes, checkValues, expandRun, requestParts, valueProblem } from './values'

export interface WorkflowServiceDeps {
  /** The enabled servers. */
  servers: () => ServerHandle[]
  /** Whether the queue's last look at a server found it running. */
  isOnline: (serverId: string) => boolean
  store: SnapshotStore
  forms: FormStore
  inputs?: InputStore
  submit: (req: { jobs: JobSettings[]; gpu: string }) => { batchId: string; jobIds: string[] }
  random?: () => number
}

const nameOf = (path: string): string => (path.split('/').pop() ?? path).replace(/\.json$/i, '')
const FORM_GONE = 'That is not the id of a workflow form.'

export function createWorkflowService(d: WorkflowServiceDeps): WorkflowsApi {
  const random = d.random ?? Math.random
  /** The definitions parsed from a server's answer; the answer is one object until it is asked for again. */
  const parsed = new WeakMap<object, NodeDefinitions>()

  function defsOf(info: Record<string, unknown>): NodeDefinitions {
    let defs = parsed.get(info)
    if (!defs) parsed.set(info, (defs = parseDefinitions(info)))
    return defs
  }

  /** The servers a workflow can be opened on and run on: never a rented card. */
  const own = (): ServerHandle[] => d.servers().filter((h) => h.config.source !== 'rental')

  function server(id: unknown): ServerHandle {
    if (isRentalServerId(id)) throw new Error(WORKFLOW_NOT_RENTED)
    const h = typeof id === 'string' ? own().find((s) => s.config.id === id) : undefined
    if (!h) throw new Error('That server is not in the list, or it is switched off.')
    return h
  }

  /** What a server offers right now: new files and nodes are in it, so it is asked again when a form opens. */
  async function freshInfo(h: ServerHandle): Promise<Record<string, unknown>> {
    h.client.refresh()
    return h.client.objectInfo()
  }

  const online = (): ServerHandle[] => own().filter((h) => d.isOnline(h.config.id))

  function choices(s: Snapshot, defs: NodeDefinitions): WorkflowForm['choices'] {
    const out = new Map<string, (string | number)[]>()
    const kept: (string | number)[][] = []
    for (const f of s.fields) {
      if (f.kind !== 'choice' && f.kind !== 'image') continue
      const list = choicesOf(f, s.graph, defs)
      // sixteen picture inputs of one node list the same thousands of files: one list is sent to the window for all
      const same = kept.find((k) => k.length === list.length && k.every((v, i) => v === list[i]))
      if (!same) kept.push(list)
      out.set(f.id, same ?? list)
    }
    return Object.fromEntries(out)
  }

  async function serverFit(s: Snapshot): Promise<WorkflowForm['servers']> {
    const all = await Promise.all(
      online().map(async (h) => {
        try {
          const missing = missingNodes(s.graph, await h.client.objectInfo())
          return { id: h.config.id, ok: missing.length === 0, missingNodes: missing }
        } catch {
          return undefined // it went away meanwhile: the form says nothing about it
        }
      })
    )
    return all.filter((x) => x !== undefined)
  }

  async function formOf(id: string, s: Snapshot, defs: NodeDefinitions | undefined): Promise<WorkflowForm> {
    return {
      id,
      name: s.name,
      path: s.path,
      fields: structuredClone(s.fields),
      choices: defs ? choices(s, defs) : {},
      outputs: s.outputs.map((o) => ({ kind: o.kind, title: o.title })),
      notes: [...s.notes],
      servers: await serverFit(s)
    }
  }

  /** The last run's values that still fit the form. A choice the server no longer has stays, for the user to see. */
  function lastFor(s: Snapshot, last: LastRun | undefined): LastRun | undefined {
    if (!last) return undefined
    const fits = (f: WorkflowField): boolean =>
      f.kind !== 'readonly' && Object.hasOwn(last.values, f.id) && valueProblem(f, last.values[f.id], undefined, () => true) === undefined
    const modes = s.fields.filter((f) => f.seedMode !== undefined && Object.hasOwn(last.seedModes, f.id))
    return {
      values: Object.fromEntries(s.fields.filter(fits).map((f) => [f.id, last.values[f.id]])),
      seedModes: Object.fromEntries(modes.map((f) => [f.id, last.seedModes[f.id]])),
      count: last.count
    }
  }

  /** The layout for a form: entries of fields it does not have stay in the file, for when they come back. */
  const layoutFor = (s: Snapshot, layout: WorkflowLayout): WorkflowLayout => cleanLayout(layout, s.fields)

  function stored(id: string | undefined): Snapshot | undefined {
    if (id === undefined) return undefined
    try {
      const s = d.store.read(id)
      // rules for keys may have grown since it was made
      return findKeys(s.graph).length === 0 ? s : undefined
    } catch {
      return undefined
    }
  }

  return {
    async list(serverId): Promise<WorkflowListEntry[]> {
      const h = server(serverId)
      if (!h.client.listWorkflows) throw new Error('This server cannot list its workflows.')
      const files = await h.client.listWorkflows()
      return files
        .map((f) => ({ path: f.path, name: nameOf(f.path), ...(f.modified !== undefined ? { modified: f.modified } : {}) }))
        .sort((a, b) => a.path.localeCompare(b.path, undefined, { sensitivity: 'base', numeric: true }))
    },

    async open(serverId, path, update = false): Promise<WorkflowOpenResult> {
      const h = server(serverId)
      if (!isWorkflowPath(path) || !/\.json$/i.test(path)) throw new Error('That is not a file in the workflows folder.')
      if (!h.client.readWorkflow) throw new Error('This server cannot read its workflows.')
      const [json, info] = await Promise.all([h.client.readWorkflow(path), freshInfo(h)])
      if (json === null) throw new Error('That workflow is no longer on the server.')
      const stats = await h.client.systemStats().catch(() => undefined)
      const defs = defsOf(info)
      const origin = workflowsFolderOf(h.config)
      const now = openWorkflow(json, defs, { name: nameOf(path), path, origin, comfyVersion: stats?.comfyVersion ?? '' })
      if (!now.ok) return now

      const key = formKey(origin, path)
      const rec = d.forms.get(key)
      const old = update === true ? undefined : stored(rec.snapshot)
      if (old && rec.snapshot) {
        const last = lastFor(old, rec.last)
        return {
          ok: true,
          form: await formOf(rec.snapshot, old, defs),
          layout: layoutFor(old, rec.layout),
          ...(last ? { last } : {}),
          changed: compareKey(old) !== compareKey(now.snapshot)
        }
      }
      const id = d.store.write(now.snapshot)
      d.forms.update(key, (r) => ({ ...r, snapshot: id }))
      const last = lastFor(now.snapshot, rec.last)
      return {
        ok: true,
        form: await formOf(id, now.snapshot, defs),
        layout: layoutFor(now.snapshot, rec.layout),
        ...(last ? { last } : {}),
        changed: false
      }
    },

    async openSnapshot(snapshot, serverId) {
      if (typeof snapshot !== 'string' || !WORKFLOW_ID_RE.test(snapshot)) throw new Error(FORM_GONE)
      const s = d.store.read(snapshot)
      const h = serverId !== undefined ? server(serverId) : online()[0]
      let defs: NodeDefinitions | undefined
      try {
        defs = h && defsOf(await freshInfo(h))
      } catch {
        defs = undefined // the form still opens; its choices come once a server answers
      }
      const rec = d.forms.get(formKey(s.origin, s.path))
      return { ok: true, form: await formOf(snapshot, s, defs), layout: layoutFor(s, rec.layout), changed: false }
    },

    async saveLayout(snapshot, layout) {
      if (typeof snapshot !== 'string' || !WORKFLOW_ID_RE.test(snapshot)) throw new Error(FORM_GONE)
      const s = d.store.read(snapshot)
      const clean = cleanLayout(layout, s.fields)
      d.forms.update(formKey(s.origin, s.path), (r) => ({ ...r, layout: mergeLayout(r.layout, clean, s.fields) }))
      return clean
    },

    async run(req) {
      const parts = requestParts(req)
      if (!WORKFLOW_ID_RE.test(parts.snapshot)) throw new Error(FORM_GONE)
      const gpu = parseGpu(parts.gpu)
      const count = checkCount(parts.count)
      const s = d.store.read(parts.snapshot)
      if (findKeys(s.graph).length > 0) throw new Error('This workflow holds an API key or a password. Remove it in ComfyUI, save the workflow and open it again.')

      // the choices of every server the job may go to; with none to ask, the server itself decides when the job gets there
      const from = gpu === 'both' ? online() : [server(gpu)].filter((h) => d.isOnline(h.config.id))
      const infos = (await Promise.all(from.map((h) => h.client.objectInfo().catch(() => undefined)))).filter((x) => x !== undefined)
      const defs = infos.filter((i) => missingNodes(s.graph, i).length === 0).map(defsOf)
      const choicesFor = (f: WorkflowField): (string | number)[] | undefined =>
        defs.length === 0 || (f.kind !== 'choice' && f.kind !== 'image') ? undefined : defs.flatMap((x) => choicesOf(f, s.graph, x))
      const hasInput = (ref: InputRef): boolean => !!d.inputs?.info(ref)

      const values = checkValues(s, parts.values, choicesFor, hasInput)
      const seedModes = checkSeedModes(s, parts.seedModes)
      const sent = d.submit({ jobs: expandRun(s, parts.snapshot, values, seedModes, count, random), gpu })
      try {
        d.forms.update(formKey(s.origin, s.path), (r) => ({ ...r, last: { values, seedModes, count } }))
      } catch (e) {
        // the pictures are queued: only the form will not remember these values
        console.warn(`RulZ Studio: the values of a workflow form could not be saved: ${(e as { code?: string }).code ?? 'write error'}`)
      }
      return sent
    }
  }
}
