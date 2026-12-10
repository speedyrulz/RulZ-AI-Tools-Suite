// The guided:* channels, for the window and the phone (contract: src/shared/guided.ts, GuidedIpcInvoke; design:
// docs/guided-writing-design.md, sections 5 to 7). Like adventure/ipc.ts, a handler gets the caller's owner id first
// ('window' or 'phone:<clientId>'), then the channel's arguments; the arguments are checked here. The phone dispatcher
// (phone/registry.ts) has already checked that a phone holds the folder of every folder-first channel; guided:abort and
// guided:dismiss name a job, and GuidedRuns checks the job's folder for a phone. No Electron imports.
import { isAbsolute, resolve } from 'node:path'
import { parseEntry } from '@shared/frontMatter'
import {
  GUIDED_OVERVIEW_ID,
  GUIDED_STALE_MESSAGE,
  isGuidedTemplateId,
  type GuidedDocRef,
  type GuidedGetResult,
  type GuidedIpcInvoke,
  type GuidedSaveDocRequest,
  type GuidedSaveDocResult,
  type GuidedSaveTarget,
  type GuidedSetup,
  type GuidedStory,
  type GuidedTemplateId,
  type GuidedValues
} from '@shared/guided'
import { findEntryByRequest, planEntrySave, planStyleSave } from '@shared/guidedDocs'
import { bodyToForm, cleanValue, templateOf, templateOfFileText, templateOfKind } from '@shared/guidedTemplates'
import type { NovelProject, NovelProjectState, NovelSaveRequest, NovelSaveResult, NovelTextFile, ProjectPatch } from '@shared/novel'
import { slugify } from '@shared/novelOutline'
import { ProjectConflictError, runAs, WINDOW_OWNER } from '../novel/store'
import type { GuidedRuns } from './runs'
import { bibleFileTexts, checkSetupPatch, GuidedStaleError, NOT_GUIDED_MESSAGE, type GuidedStore } from './store'

export type GuidedHandler = (ownerId: string, ...args: unknown[]) => Promise<unknown>

/**
 * The origin a window's guided save is announced with. Not WINDOW_OWNER: the window's own Writing saves come back in
 * their reply and are not announced to it, but a guided save is made in main, so the Writing view must hear about the
 * file, the new entry and project.json like a save from another screen.
 */
export const GUIDED_WINDOW_ORIGIN = 'guided:window'

/** The slice of NovelStore the guided channels use (all public methods, called one after another). */
export interface GuidedNovel {
  projectState(folder: string): Promise<NovelProjectState>
  readFile(folder: string, rel: string): Promise<NovelTextFile>
  saveFile(req: NovelSaveRequest): Promise<NovelSaveResult>
  projectPatch(folder: string, patch: ProjectPatch, expect?: Partial<Record<'title' | 'povTense', string>>): Promise<NovelProject>
}

export interface GuidedHandlerDeps {
  novel: GuidedNovel
  store: GuidedStore
  runs: GuidedRuns
}

const MAX_NAME = 200
const MAX_VALUE = 50_000
const MAX_FIELDS = 40
const MAX_TITLE = 300
const MAX_POV = 500
/** New entries: how many "-2", "-3" ... names are tried when the file name is taken. */
const MAX_SLUG_TRIES = 50

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const errText = (e: unknown): string => (e instanceof Error ? e.message : String(e))
const keyOf = (folder: string): string => (process.platform === 'win32' ? resolve(folder).toLowerCase() : resolve(folder))

function folderArg(v: unknown): string {
  if (typeof v !== 'string' || !isAbsolute(v)) throw new Error('The project folder must be a full path.')
  return v
}

function valuesArg(raw: unknown, what: string): GuidedValues {
  if (raw === undefined || raw === null) return {}
  if (!isRecord(raw)) throw new Error(`${what} must be a list of fields.`)
  const entries = Object.entries(raw)
  if (entries.length > MAX_FIELDS) throw new Error(`${what} has too many fields.`)
  const out: GuidedValues = {}
  for (const [k, v] of entries) {
    if (typeof v !== 'string') throw new Error(`${what}: the field "${k}" is not text.`)
    if (v.length > MAX_VALUE) throw new Error(`${what}: the field "${k}" is too long.`)
    out[k] = v
  }
  return out
}

function entryIdArg(v: unknown): string {
  if (typeof v !== 'string' || !v || v.length > 200 || !/^[^/\\:*?"<>|]+$/.test(v) || v === '.' || v === '..') throw new Error('That entry id is not valid.')
  return v
}

function targetArg(raw: unknown): GuidedSaveTarget {
  if (!isRecord(raw)) throw new Error('The save does not say what to save.')
  if (raw.kind === 'style') return { kind: 'style' }
  if (raw.kind === 'entry') {
    if (raw.template !== undefined && raw.template !== null && !isGuidedTemplateId(raw.template)) throw new Error('That wizard is not known.')
    const template = isGuidedTemplateId(raw.template) ? raw.template : undefined
    if (template === 'style') throw new Error('The writing style is not a story bible entry.')
    return { kind: 'entry', id: entryIdArg(raw.id), ...(template ? { template } : {}) }
  }
  if (raw.kind === 'new') {
    if (!isGuidedTemplateId(raw.template) || raw.template === 'style') throw new Error('That wizard is not known.')
    if (typeof raw.requestId !== 'string' || !/^[A-Za-z0-9_.-]{6,100}$/.test(raw.requestId)) throw new Error('The new entry has no valid request id.')
    return { kind: 'new', template: raw.template, requestId: raw.requestId }
  }
  throw new Error('The save does not say what to save.')
}

/** A request from a client, checked (shapes, sizes, which keys go with which wizard). */
export function checkSaveDocRequest(raw: unknown): GuidedSaveDocRequest {
  if (!isRecord(raw)) throw new Error('The save request is missing.')
  const target = targetArg(raw.target)
  const req: GuidedSaveDocRequest = {
    folder: folderArg(raw.folder),
    target,
    before: valuesArg(raw.before, 'The saved form'),
    values: valuesArg(raw.values, 'The form'),
    baseHash: typeof raw.baseHash === 'string' ? raw.baseHash : ''
  }
  if (raw.baseHash !== undefined && typeof raw.baseHash !== 'string') throw new Error('The save does not say which version of the file it is based on.')
  if (raw.rev !== undefined && raw.rev !== null) {
    if (typeof raw.rev !== 'number' || !Number.isInteger(raw.rev)) throw new Error('The guided story version is not a number.')
    req.rev = raw.rev
  }
  if (raw.name !== undefined && raw.name !== null) {
    if (typeof raw.name !== 'string' || raw.name.length > MAX_NAME) throw new Error('The name must be text of at most 200 characters.')
    req.name = raw.name
  }
  const isOverview = (target.kind === 'entry' && (target.id === GUIDED_OVERVIEW_ID || target.template === 'overview')) || (target.kind === 'new' && target.template === 'overview')
  if (raw.projectPatch !== undefined && raw.projectPatch !== null) {
    if (!isRecord(raw.projectPatch)) throw new Error('The project settings must be a list of keys.')
    const p: { title?: string; povTense?: string } = {}
    for (const [k, v] of Object.entries(raw.projectPatch)) {
      if (v === undefined) continue
      if (k === 'title') {
        if (!isOverview) throw new Error('Only the story overview sets the title.')
        if (typeof v !== 'string' || !v.trim() || v.length > MAX_TITLE) throw new Error('The title cannot be empty.')
        p.title = v
      } else if (k === 'povTense') {
        if (!isOverview && target.kind !== 'style') throw new Error('Only the story overview and the writing style set the point of view and tense.')
        if (typeof v !== 'string' || v.length > MAX_POV || /[\r\n]/.test(v)) throw new Error('The point of view and tense must be one line.')
        p.povTense = v
      } else throw new Error(`"${k}" cannot be set from a wizard.`)
    }
    if (Object.keys(p).length > 0) req.projectPatch = p
  }
  if (raw.setupPatch !== undefined && raw.setupPatch !== null) {
    if (!isOverview) throw new Error('Only the story overview sets the story length and planning style.')
    const s = checkSetupPatch(raw.setupPatch)
    if (s.continuityModelId !== undefined) throw new Error('The continuity model is set in the story settings, not in the overview.')
    const patch: GuidedSaveDocRequest['setupPatch'] = {}
    if (s.length !== undefined) patch.length = s.length
    if (s.planning !== undefined) patch.planning = s.planning
    if (Object.keys(patch).length > 0) {
      if (req.rev === undefined) throw new Error('The save does not say which version of the guided story it is based on.')
      req.setupPatch = patch
    }
  }
  return req
}

/** A scene has text: from then on the planning style is fixed (section 4). */
function sceneWritten(st: NovelProjectState): boolean {
  return Object.values(st.words).some((n) => n > 0)
}

const PLANNING_FIXED = 'The planning style can only be changed before the first scene is written.'

/** The wizard an existing entry is saved in; throws when it cannot tell or the request names another one. */
function templateForEntry(id: string, fileText: string, kind: NovelProjectState['bible'][number]['kind'], asked: GuidedTemplateId | undefined): GuidedTemplateId {
  const key = templateOfFileText(fileText)
  if (id === GUIDED_OVERVIEW_ID) {
    if (asked && asked !== 'overview') throw new Error('The story overview is saved in the Story overview wizard.')
    return 'overview'
  }
  if (key === 'style' || asked === 'overview' || key === 'overview') throw new Error('Only the entry story-overview is the story overview.')
  if (key) {
    if (asked && asked !== key) throw new Error(`This entry belongs to the ${templateOf(key).label} wizard.`)
    return key
  }
  const t = asked ?? templateOfKind(kind)
  if (!t) throw new Error('Choose a wizard for this entry first (World and rules, Groups or Important items).')
  return t
}

type Prepared =
  | { kind: 'conflict'; result: GuidedSaveDocResult }
  | {
      kind: 'write'
      /** style.md, an existing entry or a reused new entry: one path. A new entry: the text, and its id is chosen while writing. */
      rel: string | null
      entryId: string | null
      text: string
      baseHash: string
      /** The file's text as it is on disk now ('' for a new file), for a conflict found after the plan. */
      diskText: string
      /** New entry: the name its id is made from. */
      slugFrom?: string
    }

/** One handler per channel (the window and the phone use the same). */
export function guidedHandlers(d: GuidedHandlerDeps): Record<keyof GuidedIpcInvoke, GuidedHandler> {
  const { novel, store, runs } = d
  /**
   * One queue per project for everything that writes guided.json or, from a wizard, project.json (start, setSetup,
   * saveDoc): a retry that races the first call cannot make "name-2", and a setSetup cannot land between saveDoc's rev
   * check and its writes. (The Editor's own novel:projectPatch is not on it; saveDoc's compare-and-set covers it.)
   */
  const saving = new Map<string, Promise<unknown>>()
  const serial = <T>(folder: string, fn: () => Promise<T>): Promise<T> => {
    const key = keyOf(folder)
    const next = (saving.get(key) ?? Promise.resolve()).catch(() => undefined).then(fn)
    saving.set(key, next)
    const cleanup = (): void => {
      if (saving.get(key) === next) saving.delete(key)
    }
    next.then(cleanup, cleanup)
    return next
  }
  /** A phone's id, or undefined for the window (GuidedRuns checks a phone's hold on the job's folder). */
  const asker = (owner: string): string | undefined => (owner === WINDOW_OWNER ? undefined : owner)
  const origin = (owner: string): string => (owner === WINDOW_OWNER ? GUIDED_WINDOW_ORIGIN : owner)

  const writable = async (folder: string): Promise<NovelProjectState> => {
    const st = await novel.projectState(folder)
    if (st.blocked) throw new Error(`${st.blocked} The project is read-only until that file is fixed.`)
    return st
  }

  const get = async (folder: string): Promise<GuidedGetResult> => {
    const st = await novel.projectState(folder)
    const g = await store.read(st.folder)
    const docs: GuidedDocRef[] = []
    for (const f of await bibleFileTexts(st.folder, st.bible.map((e) => e.id))) {
      const template = templateOfFileText(f.text)
      if (template) docs.push({ entryId: f.id, template })
    }
    return { story: g.story, damaged: g.damaged, docs }
  }

  /** All checks, before anything is written. */
  const prepare = async (req: GuidedSaveDocRequest, st: NovelProjectState): Promise<Prepared> => {
    const folder = st.folder
    const { target } = req
    if (target.kind === 'style') {
      const file = await novel.readFile(folder, 'style.md')
      if (file.readOnly) throw new Error('style.md is not valid UTF-8, so it is shown read-only and was not saved.')
      if (file.hash !== req.baseHash) return { kind: 'conflict', result: { ok: false, reason: 'conflict', cause: 'file', entryId: null, diskHash: file.hash, diskText: file.text } }
      const plan = planStyleSave(file.text, req.before, req.values)
      if ('refused' in plan) throw new Error(plan.refused)
      return { kind: 'write', rel: 'style.md', entryId: null, text: plan.text, baseHash: file.hash, diskText: file.text }
    }
    if (target.kind === 'entry') {
      const entry = st.bible.find((e) => e.id === target.id)
      if (!entry) throw new Error('That entry is not in the story bible any more.')
      const rel = `bible/${entry.id}.md`
      const file = await novel.readFile(folder, rel)
      if (file.readOnly) throw new Error('This entry is not valid UTF-8, so it is shown read-only and was not saved.')
      if (file.hash !== req.baseHash) return { kind: 'conflict', result: { ok: false, reason: 'conflict', cause: 'file', entryId: entry.id, diskHash: file.hash, diskText: file.text } }
      const template = templateForEntry(entry.id, file.text, entry.kind, target.template)
      const plan = planEntrySave({ originalFileText: file.text, template, before: req.before, values: req.values, name: req.name ?? '' })
      if ('refused' in plan) throw new Error(plan.refused)
      return { kind: 'write', rel, entryId: entry.id, text: plan.text, baseHash: file.hash, diskText: file.text }
    }
    // ---- a new entry: the whole file this request writes
    if (req.baseHash !== '') throw new Error('A new entry has no file to be based on.')
    const name = (req.name ?? '').trim() || (target.template === 'overview' ? 'Story overview' : '')
    const plan = planEntrySave({ originalFileText: null, template: target.template, before: req.before, values: req.values, name, requestId: target.requestId })
    if ('refused' in plan) throw new Error(plan.refused)
    // An earlier try of this request made the entry already (its reply was lost). It is reused only while it is still
    // exactly what that try wrote; an entry edited since keeps its edits: the save is done when it already holds this
    // request's values, else it is a conflict. The retry never writes its old values over newer ones.
    const texts = await bibleFileTexts(folder, st.bible.map((e) => e.id))
    const found = findEntryByRequest(texts, target.requestId)
    if (found) {
      const rel = `bible/${found}.md`
      const file = await novel.readFile(folder, rel)
      if (file.readOnly) throw new Error('This entry is not valid UTF-8, so it is shown read-only and was not saved.')
      // saveFile writes nothing when the text is the disk's: the save goes on with project.json and guided.json.
      const unchanged: Prepared = { kind: 'write', rel, entryId: found, text: file.text, baseHash: file.hash, diskText: file.text }
      if (file.text === plan.text) return unchanged
      const now = bodyToForm(parseEntry(found, file.text).body, target.template).values
      // The name counts too: an entry renamed since (or a request naming it otherwise) is a conflict, not done.
      const holds = parseEntry(found, file.text).name.trim() === name && templateOfFileText(file.text) === target.template && templateOf(target.template).fields.every((f) => req.values[f.id] === undefined || cleanValue(req.values[f.id]) === cleanValue(now[f.id] ?? ''))
      if (holds) return unchanged
      return { kind: 'conflict', result: { ok: false, reason: 'conflict', cause: 'file', entryId: found, diskHash: file.hash, diskText: file.text } }
    }
    if (target.template === 'overview') {
      // The overview's id is fixed; an overview made elsewhere meanwhile is a conflict, not a second overview.
      const existing = st.bible.find((e) => e.id === GUIDED_OVERVIEW_ID)
      if (existing) {
        const file = await novel.readFile(folder, `bible/${GUIDED_OVERVIEW_ID}.md`)
        return { kind: 'conflict', result: { ok: false, reason: 'conflict', cause: 'file', entryId: GUIDED_OVERVIEW_ID, diskHash: file.hash, diskText: file.text } }
      }
      return { kind: 'write', rel: `bible/${GUIDED_OVERVIEW_ID}.md`, entryId: GUIDED_OVERVIEW_ID, text: plan.text, baseHash: '', diskText: '' }
    }
    return { kind: 'write', rel: null, entryId: null, text: plan.text, baseHash: '', diskText: '', slugFrom: name }
  }

  /** Writes the Markdown file: one conflict-checked saveFile. A new entry's id is the first free one of its name. */
  const writeFile = async (folder: string, p: Extract<Prepared, { kind: 'write' }>, st: NovelProjectState): Promise<{ result: NovelSaveResult; entryId: string | null }> => {
    if (p.rel !== null) return { result: await novel.saveFile({ folder, path: p.rel, text: p.text, baseHash: p.baseHash }), entryId: p.entryId }
    const base = slugify(p.slugFrom ?? '')
    const taken = new Set(st.bible.map((e) => e.id.toLowerCase()))
    taken.add(GUIDED_OVERVIEW_ID)
    let n = 1
    for (let tries = 0; tries < MAX_SLUG_TRIES; tries++) {
      let id = n === 1 ? base : `${base}-${n}`
      while (taken.has(id.toLowerCase())) id = `${base}-${++n}`
      const result = await novel.saveFile({ folder, path: `bible/${id}.md`, text: p.text, baseHash: '' })
      // A file of that name appeared meanwhile (not in the bible list yet): take the next name.
      if (!result.ok && result.reason === 'conflict') {
        taken.add(id.toLowerCase())
        continue
      }
      return { result, entryId: id }
    }
    return { result: { ok: false, reason: 'error', error: 'No free file name was found for the new entry.' }, entryId: null }
  }

  const saveDoc = async (owner: string, raw: unknown): Promise<GuidedSaveDocResult> => {
    const req = checkSaveDocRequest(raw)
    return serial(req.folder, () =>
      runAs(origin(owner), async (): Promise<GuidedSaveDocResult> => {
        // ---- every check first
        let st: NovelProjectState
        try {
          st = await writable(req.folder)
        } catch (e) {
          return { ok: false, reason: 'error', error: errText(e) }
        }
        const folder = st.folder
        let story: GuidedStory | null = null
        if (req.setupPatch) {
          const g = await store.read(folder)
          if (g.damaged) return { ok: false, reason: 'error', error: `${g.damaged} Nothing was saved.` }
          if (!g.story) return { ok: false, reason: 'error', error: NOT_GUIDED_MESSAGE }
          if (g.story.rev !== req.rev) return { ok: false, reason: 'stale', message: GUIDED_STALE_MESSAGE }
          if (req.setupPatch.planning !== undefined && req.setupPatch.planning !== g.story.setup.planning && sceneWritten(st)) {
            return { ok: false, reason: 'error', error: PLANNING_FIXED }
          }
          story = g.story
        }
        let prepared: Prepared
        try {
          prepared = await prepare(req, st)
        } catch (e) {
          return { ok: false, reason: 'error', error: errText(e) }
        }
        if (prepared.kind === 'conflict') return prepared.result
        // project.json keys are compare-and-set: a key this save changes must still hold the value the form was based
        // on (`before.title`, `before.povTense`), else another screen changed it and the save is a conflict.
        const pp = req.projectPatch ?? {}
        const patch: ProjectPatch = {}
        const expect: Partial<Record<'title' | 'povTense', string>> = {}
        for (const key of ['title', 'povTense'] as const) {
          const wanted = pp[key]
          if (wanted === undefined) continue
          const next = key === 'title' ? wanted.trim() : wanted
          const current = st.project[key]
          if (next === current) continue
          const based = req.before[key]
          if (based === undefined) {
            return { ok: false, reason: 'error', error: `The save does not say which ${key === 'title' ? 'title' : 'point of view and tense'} it was based on.` }
          }
          if ((key === 'title' ? based.trim() : based) !== current) {
            return { ok: false, reason: 'conflict', cause: 'project', entryId: prepared.baseHash === '' ? null : prepared.entryId, diskHash: prepared.baseHash, diskText: prepared.diskText }
          }
          patch[key] = next
          expect[key] = current
        }

        // ---- then the writes: the file, project.json, guided.json
        let written: { result: NovelSaveResult; entryId: string | null }
        try {
          written = await writeFile(folder, prepared, st)
        } catch (e) {
          return { ok: false, reason: 'error', error: errText(e) }
        }
        const r = written.result
        if (!r.ok) {
          if (r.reason === 'conflict') return { ok: false, reason: 'conflict', cause: 'file', entryId: written.entryId, diskHash: r.diskHash, diskText: r.diskText }
          if (r.reason === 'blocked') return { ok: false, reason: 'error', error: 'The project is read-only, so nothing was saved.' }
          if (r.reason === 'readOnly') return { ok: false, reason: 'error', error: 'The file is not valid UTF-8, so it was not saved.' }
          return { ok: false, reason: 'error', error: 'error' in r ? r.error : 'The file was not saved.' }
        }
        const hash = r.hash
        const entryId = written.entryId
        const left = (what: ('project' | 'setup')[], error: string): GuidedSaveDocResult => ({ ok: false, reason: 'error', error, hash, entryId, notSaved: what })

        if (Object.keys(patch).length > 0) {
          try {
            // The same check again inside project.json's own exclusive section: an Editor or phone change that landed
            // while the file was written is not overwritten.
            await novel.projectPatch(folder, patch, expect)
          } catch (e) {
            if (e instanceof ProjectConflictError) {
              return left(req.setupPatch ? ['project', 'setup'] : ['project'], `The file was saved, but the project settings were not: ${e.message} Reload them and save again.`)
            }
            return left(req.setupPatch ? ['project', 'setup'] : ['project'], `The file was saved, but the project settings were not: ${errText(e)}`)
          }
        }
        let rev: number | null = null
        if (req.setupPatch && story) {
          try {
            const next = await store.setSetup(folder, req.rev, req.setupPatch, (now, p) => {
              if (p.planning !== undefined && p.planning !== now.setup.planning && sceneWritten(st)) throw new Error(PLANNING_FIXED)
            })
            rev = next.rev
          } catch (e) {
            const msg = e instanceof GuidedStaleError ? GUIDED_STALE_MESSAGE : errText(e)
            return left(['setup'], `The file was saved, but the story length and planning style were not: ${msg}`)
          }
        }
        return { ok: true, hash, entryId, rev }
      })
    )
  }

  return {
    'guided:get': async (_owner, folder) => get(folderArg(folder)),
    // start, setSetup and saveDoc share one queue per project: none lands between another's checks and its writes.
    'guided:start': async (owner, folder, setup) =>
      serial(folderArg(folder), async () => {
        const st = await writable(folderArg(folder))
        return runAs(origin(owner), () => store.start(st.folder, (setup ?? {}) as Partial<GuidedSetup>))
      }),
    'guided:setSetup': async (owner, folder, rev, patch) =>
      serial(folderArg(folder), async () => {
        const st = await writable(folderArg(folder))
        return runAs(origin(owner), () =>
          store.setSetup(st.folder, rev, patch, (now, p) => {
            if (p.planning !== undefined && p.planning !== now.setup.planning && sceneWritten(st)) throw new Error(PLANNING_FIXED)
          })
        )
      }),
    'guided:saveDoc': async (owner, req) => saveDoc(owner, req),
    'guided:assist': async (_owner, req) => {
      // The project must be open (for a phone the dispatcher checked it is open on that phone).
      if (isRecord(req) && typeof req.folder === 'string' && isAbsolute(req.folder)) await novel.projectState(req.folder)
      return runs.assist(req)
    },
    'guided:jobs': async (_owner, folder) => runs.list(folderArg(folder)),
    'guided:abort': async (owner, jobId) => void runs.abort(jobId, asker(owner)),
    'guided:dismiss': async (owner, jobId) => void runs.dismiss(jobId, asker(owner))
  }
}
