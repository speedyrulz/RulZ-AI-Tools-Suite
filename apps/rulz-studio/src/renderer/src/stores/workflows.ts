import type { WindowItem } from '@shared/ipc'
import type { GpuChoice, SeedMode } from '@shared/types'
import {
  type WorkflowForm,
  type WorkflowLayout,
  type WorkflowListEntry,
  type WorkflowOpenResult,
  type WorkflowValue
} from '@shared/workflows'
import { create } from 'zustand'
import { api } from '../lib/api'
import { errorMessage, notifyError, notifyInfo } from '../lib/notify'
import {
  buildRunRequest,
  carryValues,
  clampRuns,
  diffFields,
  effectiveWorkflowGpu,
  emptyLayout,
  fieldLabel,
  isSeedField,
  moveField,
  okServerIds,
  renameField,
  rollSeedOf,
  rollSeeds,
  seedsAfterBatch,
  setHidden,
  setPlace,
  startValues,
  updateNoteText,
  workflowsApi,
  type SeedState
} from '../lib/workflows'
import { useApp } from './app'
import { selectOnlineIds, useServers } from './servers'

type OpenOk = Extract<WorkflowOpenResult, { ok: true }>

export interface ListState {
  status: 'idle' | 'loading' | 'ready' | 'error'
  entries: WorkflowListEntry[]
  /** One plain sentence, when status is 'error'. */
  error: string
  /** The server the entries are from. */
  serverId: string
}

export interface OpenedWorkflow {
  /** The server whose lists the choices came from ('' when a picture opened it and none was named). */
  serverId: string
  form: WorkflowForm
  layout: WorkflowLayout
  /** What the main process holds: the layout shown goes back to it when a save fails. */
  stored: WorkflowLayout
  /** The workflow was changed in ComfyUI since this form was made. */
  changed: boolean
}

export interface RefusedWorkflow {
  path: string
  name: string
  reason: Extract<WorkflowOpenResult, { ok: false }>['reason']
  problems: string[]
}

interface WorkflowsState {
  serverId: string
  search: string
  list: ListState
  /** The path of the workflow being opened (the row shows a spinner). */
  opening: string | null
  open: OpenedWorkflow | null
  refused: RefusedWorkflow | null
  values: Record<string, WorkflowValue>
  seeds: Record<string, SeedState>
  count: number
  gpu: GpuChoice
  arranging: boolean
  /** Field ids whose picture is no longer in Studio's own copies. */
  missingInputs: Record<string, true>
  /** What "Update the form" changed, as one sentence. */
  updateNote: string | null
  /** Set when the arrangement could not be saved. */
  layoutNote: string | null
  updating: boolean
  submitting: boolean
  batchId: string | null
  /** Pictures that arrived (newest first); the page picks those of its batch. */
  recent: WindowItem[]

  /** Keeps the chosen server among the online ones, and lists its workflows when that changed. */
  syncServer: (onlineIds: string[]) => void
  setServer: (id: string) => void
  setSearch: (text: string) => void
  loadList: () => Promise<void>
  openWorkflow: (path: string) => Promise<void>
  /** "Use these settings" on a picture a workflow made. false when it could not be opened (the reason is shown as a notice). */
  openFromItem: (item: WindowItem) => Promise<boolean>
  update: () => Promise<void>
  back: () => void
  setValue: (id: string, value: WorkflowValue) => void
  setSeed: (id: string, seed: number) => void
  setSeedMode: (id: string, mode: SeedMode) => void
  rollSeed: (id: string) => void
  setCount: (n: number) => void
  setGpu: (gpu: GpuChoice) => void
  setArranging: (on: boolean) => void
  rename: (id: string, text: string) => void
  hide: (id: string, hide: boolean) => void
  place: (id: string, to: 'main' | 'more') => void
  move: (id: string, siblings: string[], delta: -1 | 1) => void
  resetLayout: () => void
  generate: () => Promise<boolean>
  onLibraryAdded: (items: WindowItem[]) => void
}

// A slow answer that arrives after another choice was made must not replace it.
let listTicket = 0
let openTicket = 0
let saveTicket = 0
let inputTicket = 0

const NO_LIST: ListState = { status: 'idle', entries: [], error: '', serverId: '' }

export const useWorkflows = create<WorkflowsState>()((set, get) => {
  /** Puts an opened form in place with the values it starts from (what was last run, or what the workflow has). */
  const place = (
    res: OpenOk,
    serverId: string,
    keep?: { start: { values: Record<string, WorkflowValue>; seeds: Record<string, SeedState> }; count: number; gpu?: GpuChoice }
  ): void => {
    const start = keep?.start ?? startValues(res.form, res.last)
    // the preview shows the batch of the workflow on the page: another workflow starts with none
    const sameWorkflow = get().open?.form.path === res.form.path
    set({
      ...(sameWorkflow ? {} : { batchId: null }),
      open: { serverId, form: res.form, layout: res.layout, stored: res.layout, changed: res.changed },
      refused: null,
      values: start.values,
      seeds: start.seeds,
      count: keep ? keep.count : clampRuns(res.last?.count ?? 1),
      ...(keep?.gpu ? { gpu: keep.gpu } : {}),
      arranging: false,
      layoutNote: null,
      updateNote: null,
      missingInputs: {}
    })
    void checkInputs()
  }

  /** A picture a saved run used may be gone from Studio's own copies: say so next to the field, before the run fails. */
  const checkInputs = async (): Promise<void> => {
    const o = get().open
    if (!o) return
    const ticket = ++inputTicket
    const missing: Record<string, true> = {}
    for (const f of o.form.fields) {
      const v = get().values[f.id]
      if (f.kind !== 'image' || typeof v !== 'string' || !v.startsWith('input:')) continue
      try {
        if ((await api().inputs.info(v)) === null) missing[f.id] = true
      } catch {
        // an unreadable store counts as present: the run says what is wrong
      }
    }
    if (ticket === inputTicket && get().open?.form.id === o.form.id) set({ missingInputs: missing })
  }

  const applyLayout = async (next: WorkflowLayout): Promise<void> => {
    const o = get().open
    if (!o) return
    const ticket = ++saveTicket
    set({ open: { ...o, layout: next }, layoutNote: null })
    try {
      const saved = await workflowsApi().saveLayout(o.form.id, next)
      snapshotForms.clear() // the Gallery shows the names the user gives
      const cur = get().open
      if (!cur || cur.form.id !== o.form.id) return
      // Every confirmed save is what is stored; only the newest one decides what is shown.
      set({ open: { ...cur, stored: saved, layout: ticket === saveTicket ? saved : cur.layout } })
    } catch (e) {
      const cur = get().open
      if (!cur || cur.form.id !== o.form.id || ticket !== saveTicket) return
      set({
        open: { ...cur, layout: cur.stored },
        layoutNote: `Your change to the arrangement was not saved: ${errorMessage(e)} The form shows what is stored.`
      })
    }
  }

  const layoutOf = (): { o: OpenedWorkflow; layout: WorkflowLayout } | null => {
    const o = get().open
    return o ? { o, layout: o.layout } : null
  }

  return {
    serverId: '',
    search: '',
    list: { ...NO_LIST },
    opening: null,
    open: null,
    refused: null,
    values: {},
    seeds: {},
    count: 1,
    gpu: 'both',
    arranging: false,
    missingInputs: {},
    updateNote: null,
    layoutNote: null,
    updating: false,
    submitting: false,
    batchId: null,
    recent: [],

    syncServer: (onlineIds) => {
      const s = get()
      if (s.serverId && onlineIds.includes(s.serverId)) {
        // The same server: list it when nothing was asked yet, or its last answer was an error (it may be up now).
        if (s.list.serverId !== s.serverId || s.list.status === 'idle') void get().loadList()
        return
      }
      const next = onlineIds[0] ?? ''
      listTicket++
      set({ serverId: next, list: { ...NO_LIST } })
      if (next) void get().loadList()
    },

    setServer: (id) => {
      if (id === get().serverId) return
      listTicket++
      set({ serverId: id, list: { ...NO_LIST } })
      void get().loadList()
    },

    setSearch: (search) => set({ search }),

    loadList: async () => {
      const serverId = get().serverId
      if (!serverId) {
        set({ list: { ...NO_LIST } })
        return
      }
      const ticket = ++listTicket
      set((s) => ({ list: { status: 'loading', entries: s.list.serverId === serverId ? s.list.entries : [], error: '', serverId } }))
      try {
        const entries = await workflowsApi().list(serverId)
        if (ticket !== listTicket) return
        set({ list: { status: 'ready', entries, error: '', serverId } })
      } catch (e) {
        if (ticket !== listTicket) return
        set({ list: { status: 'error', entries: [], error: errorMessage(e), serverId } })
      }
    },

    openWorkflow: async (path) => {
      const serverId = get().serverId
      if (!serverId) return
      const ticket = ++openTicket
      // an update still under way lost its turn: its answer is ignored, so it must not leave the button off
      set({ opening: path, refused: null, updating: false })
      let res: WorkflowOpenResult
      try {
        res = await workflowsApi().open(serverId, path)
      } catch (e) {
        if (ticket !== openTicket) return
        set({ opening: null })
        notifyError(e)
        return
      }
      if (ticket !== openTicket) return
      set({ opening: null })
      if (!res.ok) {
        const name = get().list.entries.find((x) => x.path === path)?.name ?? path
        set({ refused: { path, name, reason: res.reason, problems: res.problems }, open: null })
        return
      }
      place(res, serverId)
    },

    openFromItem: async (item) => {
      const saved = item.settings.workflow
      if (!saved) return false
      const online = selectOnlineIds(useServers.getState())
      const serverId = online.includes(item.server.id) ? item.server.id : undefined
      const ticket = ++openTicket
      set({ updating: false })
      let res: OpenOk
      try {
        res = await workflowsApi().openSnapshot(saved.snapshot, serverId)
      } catch (e) {
        if (ticket === openTicket) notifyError(e)
        return false
      }
      if (ticket !== openTicket) return false
      // The picture's values over the form's own: a field the workflow no longer has is dropped, one it gained keeps its value.
      const start = startValues(res.form)
      for (const f of res.form.fields) {
        const v = saved.values[f.id]
        if (v === undefined) continue
        if (isSeedField(f)) start.seeds[f.id] = { seed: typeof v === 'number' ? v : start.seeds[f.id].seed, mode: 'fixed' }
        else start.values[f.id] = v
      }
      const gpu = serverId && okServerIds(res.form, online).includes(serverId) ? serverId : 'both'
      set({ opening: null })
      place({ ...res, changed: false }, serverId ?? get().serverId, { start, count: 1, gpu })
      useApp.getState().setPage('workflows')
      return true
    },

    update: async () => {
      const o = get().open
      if (!o || get().updating) return
      const ticket = ++openTicket
      set({ updating: true })
      let res: WorkflowOpenResult
      try {
        res = await workflowsApi().open(o.serverId, o.form.path, true)
      } catch (e) {
        if (ticket === openTicket) {
          set({ updating: false })
          notifyError(e)
        }
        return
      }
      if (ticket !== openTicket) return
      set({ updating: false })
      if (!res.ok) {
        set({ refused: { path: o.form.path, name: o.form.name, reason: res.reason, problems: res.problems }, open: null })
        return
      }
      const s = get()
      const carry = carryValues(o.form, res.form, s.values, s.seeds)
      const diff = diffFields(o.form, res.form, (f) => fieldLabel(f, res.layout))
      place({ ...res, changed: false }, o.serverId, { start: carry, count: s.count })
      set({ updateNote: updateNoteText(diff) })
    },

    back: () => {
      openTicket++
      inputTicket++
      set({ open: null, refused: null, opening: null, arranging: false, updating: false })
    },

    setValue: (id, value) => {
      set((s) => ({ values: { ...s.values, [id]: value }, missingInputs: s.missingInputs[id] ? omit(s.missingInputs, id) : s.missingInputs }))
    },
    setSeed: (id, seed) => set((s) => (s.seeds[id] ? { seeds: { ...s.seeds, [id]: { ...s.seeds[id], seed } } } : {})),
    setSeedMode: (id, mode) => set((s) => (s.seeds[id] ? { seeds: { ...s.seeds, [id]: { ...s.seeds[id], mode } } } : {})),
    rollSeed: (id) =>
      set((s) => {
        const f = s.open?.form.fields.find((x) => x.id === id)
        return f && s.seeds[id] ? { seeds: { ...s.seeds, [id]: { ...s.seeds[id], seed: rollSeedOf(f) } } } : {}
      }),
    setCount: (n) => set({ count: clampRuns(n) }),
    setGpu: (gpu) => set({ gpu }),
    setArranging: (arranging) => set({ arranging }),

    rename: (id, text) => {
      const l = layoutOf()
      const field = l?.o.form.fields.find((f) => f.id === id)
      if (l && field) void applyLayout(renameField(l.layout, field, text))
    },
    hide: (id, hide) => {
      const l = layoutOf()
      if (l) void applyLayout(setHidden(l.layout, id, hide))
    },
    place: (id, to) => {
      const l = layoutOf()
      const field = l?.o.form.fields.find((f) => f.id === id)
      if (l && field) void applyLayout(setPlace(l.layout, field, to))
    },
    move: (id, siblings, delta) => {
      const l = layoutOf()
      if (!l) return
      const next = moveField(l.layout, l.o.form.fields, siblings, id, delta)
      if (next !== l.layout) void applyLayout(next)
    },
    resetLayout: () => {
      if (get().open) void applyLayout(emptyLayout())
    },

    generate: async () => {
      const s = get()
      // One batch per press: a second press while one is being sent does nothing.
      if (s.submitting || !s.open) return false
      set({ submitting: true })
      try {
        const o = s.open
        const online = selectOnlineIds(useServers.getState())
        const ok = okServerIds(o.form, online)
        if (ok.length === 0) {
          notifyError(new Error('No server that is running has every node this workflow needs. See the list under the button.'))
          return false
        }
        const gpu = effectiveWorkflowGpu(s.gpu, ok)
        const seeds = rollSeeds(o.form.fields, s.seeds)
        const req = buildRunRequest(o.form, s.values, seeds, s.count, gpu)
        const res = await workflowsApi().run(req)
        const cur = get()
        const same = cur.open?.form.id === o.form.id
        set({ batchId: res.batchId, ...(same ? { seeds: seedsAfterBatch(o.form.fields, seeds, req.count) } : {}) })
        notifyInfo(`Queued ${res.jobIds.length} ${res.jobIds.length === 1 ? 'run' : 'runs'}. They are in the Queue.`)
        return true
      } catch (e) {
        notifyError(e)
        return false
      } finally {
        set({ submitting: false })
      }
    },

    onLibraryAdded: (items) => set((s) => ({ recent: [...items, ...s.recent].slice(0, 400) }))
  }
})

function omit<T>(obj: Record<string, T>, key: string): Record<string, T> {
  const { [key]: _gone, ...rest } = obj
  return rest
}

// ---------------------------------------------------------------------------------------------
// The form behind a picture, for the Gallery's settings list
// ---------------------------------------------------------------------------------------------
const snapshotForms = new Map<string, Promise<{ form: WorkflowForm; layout: WorkflowLayout } | null>>()

/** The form a workflow picture was made with, once per workflow; null when it cannot be had (no notice: the list falls back). */
export function snapshotForm(snapshot: string): Promise<{ form: WorkflowForm; layout: WorkflowLayout } | null> {
  let p = snapshotForms.get(snapshot)
  if (!p) {
    p = workflowsApi()
      .openSnapshot(snapshot)
      .then((r) => ({ form: r.form, layout: r.layout }))
      .catch(() => null)
      .then((v) => {
        // A missing answer may be a server that was down: ask again next time.
        if (!v) snapshotForms.delete(snapshot)
        return v
      })
    snapshotForms.set(snapshot, p)
  }
  return p
}

/** For tests. */
export function resetWorkflowsModule(): void {
  listTicket++
  openTicket++
  saveTicket++
  inputTicket++
  snapshotForms.clear()
}
