// 0.56.0: recording of guided writing for training data (docs/guided-writing-design.md 12.8, 12.13). The request
// lines at a job's end (window jobs only), the outcome of a selected-part change at decideChange, and the enabled
// GuidedRecorder: step 6 of an approval (outcomes, finals and the choice line) built from a training.json entry.
//
// Lock order (12.8): NovelStore.record is only ever called between steps, never inside GuidedStore.scene (withScene)
// or any store step. A scene step here only reads or writes training.json (and reads the index and version files).
// Recording never fails a guided action: every read and write is caught, and NovelStore.record returns false.
import { resolve } from 'node:path'
import { validGuidedId, type GuidedEarlierApproval, type GuidedSceneIndex, type GuidedVersionMeta } from '@shared/guidedScene'
import type { NovelAction, RecordAlt, RecordFinish, RecordLine, RecordMessage, RecordRegion, RecordRequestLine } from '@shared/novel'
import type { SamplingParams } from '@shared/types'
import { readVersionFile, type GuidedStore, type SceneTx } from './store'
import { emptyTrainingFile, type GuidedRecorder, type GuidedRecordTry, type GuidedTrainingApproval, type GuidedTrainingFile } from './trainingEntries'

// ---------------------------------------------------------------------------------------------
// training.json: the request ids (12.8 "training.json", 12.13 A). Format stays 1; unknown keys are kept.
// ---------------------------------------------------------------------------------------------

/**
 * One recorded request of a scene, by its record id (16 hex). A draft request names its version (and its beat); a
 * selected-part change request names its change, and the version and region once the change is decided.
 *
 * state: 'pending' = the id is allocated (in the step that lists the version or stores the change) and its line is
 * not yet confirmed; 'written' = NovelStore.record took the line; 'lost' = it refused the line (Recording off, I/O),
 * so the request counts as never recorded.
 */
export interface TrainingRequest {
  versionId: string | null
  changeId: string | null
  /** Beat index (0-based) of a beat-by-beat draft; null for a whole draft and for a change. */
  beat: number | null
  /** Where the request's generated text sits in its version's text; null when it could not be placed. */
  region: RecordRegion | null
  state: 'pending' | 'written' | 'lost'
  /** A change request once decided: its outcome, kept so a replay can append it again (first outcome wins). */
  outcome?: { kind: 'accepted' | 'rejected'; region: RecordRegion | null; replaced: string } | null
  outcomeState?: 'pending' | 'written' | 'lost'
}

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const RID = /^[0-9a-f]{16}$/
const isIndex = (v: unknown): v is number => typeof v === 'number' && Number.isInteger(v) && v >= 0

function cleanRegion(v: unknown): RecordRegion | null {
  if (!isObj(v) || !isIndex(v.start) || !isIndex(v.end) || v.end < v.start) return null
  return { start: v.start, end: v.end }
}

/** The request map of a training file; entries that are not valid are left out (and kept on disk until rewritten). */
export function requestsOf(file: GuidedTrainingFile | null): Record<string, TrainingRequest> {
  const raw = file?.requests
  const out: Record<string, TrainingRequest> = {}
  if (!isObj(raw)) return out
  for (const [id, r] of Object.entries(raw)) {
    if (!RID.test(id) || !isObj(r)) continue
    const state = r.state
    if (state !== 'pending' && state !== 'written' && state !== 'lost') continue
    const versionId = r.versionId === null || r.versionId === undefined ? null : validGuidedId('v', r.versionId) ? (r.versionId as string) : undefined
    const changeId = r.changeId === null || r.changeId === undefined ? null : validGuidedId('x', r.changeId) ? (r.changeId as string) : undefined
    if (versionId === undefined || changeId === undefined) continue
    const beat = isIndex(r.beat) ? r.beat : null
    const req: TrainingRequest = { versionId, changeId, beat, region: cleanRegion(r.region), state }
    if (isObj(r.outcome) && (r.outcome.kind === 'accepted' || r.outcome.kind === 'rejected') && typeof r.outcome.replaced === 'string') {
      req.outcome = { kind: r.outcome.kind, region: cleanRegion(r.outcome.region), replaced: r.outcome.replaced }
      const os = r.outcomeState
      req.outcomeState = os === 'written' || os === 'lost' ? os : 'pending'
    }
    out[id] = req
  }
  return out
}

/** The file with these requests changed (the others, and every unknown key, kept as they are). */
function withRequests(file: GuidedTrainingFile, changes: Record<string, TrainingRequest>): GuidedTrainingFile {
  const raw = isObj(file.requests) ? (file.requests as Record<string, unknown>) : {}
  return { ...file, requests: { ...raw, ...changes } }
}

/** A new record id: 16 lowercase hex characters. */
export function newRecordId(): string {
  const bytes = globalThis.crypto.getRandomValues(new Uint8Array(8))
  return [...bytes].map((b) => b.toString(16).padStart(2, '0')).join('')
}

// ---------------------------------------------------------------------------------------------
// Pure parts: regions, finals, the approved line and the lines of an approval
// ---------------------------------------------------------------------------------------------

/**
 * Stage 4's final rule (writing-mode-design.md, "Recording"): the later document must start with accepted[0:start]
 * and end with accepted[end:]; then the region's text is what lies between. null when it cannot be told.
 */
export function locateFinal(accepted: string, region: RecordRegion, later: string): string | null {
  const head = accepted.slice(0, region.start)
  const tail = accepted.slice(region.end)
  if (later.length < head.length + tail.length) return null
  if (!later.startsWith(head) || !later.endsWith(tail)) return null
  return later.slice(head.length, later.length - tail.length)
}

/**
 * Where each part's text sits in the stored version text, in order (12.13: measured against the text actually kept).
 * A part that cannot be found exactly (cut by the size limit, or a stopped draft's text from the stream) gets null.
 */
export function placeParts(kept: string, parts: string[]): (RecordRegion | null)[] {
  let from = 0
  return parts.map((g) => {
    if (!g) return null
    const at = kept.indexOf(g, from)
    if (at < 0 || kept.slice(at, at + g.length) !== g) return null
    from = at + g.length
    return { start: at, end: at + g.length }
  })
}

/**
 * The approved version's line (12.8): the version and its parents back to the root. 12.13 D: a version taken from the
 * scene file (`from: 'file'`, no parent) that was made after the approval this one replaced (Update continuity, or
 * Reopen after an Editor edit) continues on the line of that earlier approval's version. The hop is keyed on the
 * approval being walked (`earlier[].supersededBy`), so an older entry replayed later walks the same line.
 */
export function approvedLine(index: Pick<GuidedSceneIndex, 'versions' | 'earlier'>, versionId: string, approvalId: string): string[] {
  const metas = new Map<string, GuidedVersionMeta>(index.versions.map((v) => [v.id, v]))
  const earlier: GuidedEarlierApproval[] = index.earlier ?? []
  const line: string[] = []
  const seen = new Set<string>()
  let cur: string | null = versionId
  let ap = approvalId
  while (cur !== null && !seen.has(cur)) {
    seen.add(cur)
    line.push(cur)
    const m = metas.get(cur)
    if (!m) break
    if (m.parent) {
      cur = m.parent
      continue
    }
    if (m.from !== 'file') break
    const before = earlier.find((e) => e.supersededBy === ap)
    if (!before || !(Date.parse(m.at) >= Date.parse(before.at))) break
    cur = before.versionId
    ap = before.id
  }
  return line
}

export interface ApprovalInput {
  sceneId: string
  approvalId: string
  entry: Pick<GuidedTrainingApproval, 'choiceId' | 'at' | 'versionId'>
  index: Pick<GuidedSceneIndex, 'versions' | 'earlier'>
  requests: Record<string, TrainingRequest>
  /** A version's text (LF), or null when it cannot be read. */
  text: (versionId: string) => string | null
}

/** The lines of one approval (12.8), or 'retry' when a request on the line is allocated but not confirmed (12.13 A). */
export function approvalLines(i: ApprovalInput): RecordLine[] | 'retry' {
  const at = i.entry.at
  const line = approvedLine(i.index, i.entry.versionId, i.approvalId)
  const onLine = new Set(line)
  const approvedText = i.text(i.entry.versionId)
  const out: RecordLine[] = []
  const finals: RecordLine[] = []
  const entries = Object.entries(i.requests)
  // Every request of the line: the root draft's (one per beat) and the part changes decided into a version on it.
  const mine = entries.filter(([, r]) => r.versionId !== null && onLine.has(r.versionId) && (r.changeId === null || r.outcome?.kind === 'accepted'))
  if (mine.some(([, r]) => r.state === 'pending')) return 'retry'
  const final = (id: string, r: TrainingRequest): void => {
    const doc = r.versionId ? i.text(r.versionId) : null
    const text = doc !== null && approvedText !== null && r.region ? locateFinal(doc, r.region, approvedText) : null
    finals.push({ format: 1, type: 'final', id, at, text, reason: text === null ? 'outside' : 'action' })
  }
  for (const [id, r] of mine) {
    if (r.state !== 'written') continue
    if (r.changeId === null) {
      // A root draft request on the line: accepted, alt 0 (12.8). Never 'rejected' for the others (first outcome wins).
      out.push({ format: 1, type: 'outcome', id, at, kind: 'accepted', alt: 0, region: r.region, replaced: '' })
    } else if (r.outcome && r.outcomeState !== 'written' && r.outcomeState !== 'lost') {
      // A part change whose decide-time outcome was not confirmed: the same outcome again (the first one wins).
      out.push({ format: 1, type: 'outcome', id, at, kind: r.outcome.kind, alt: 0, region: r.outcome.region, replaced: r.outcome.replaced })
    }
    final(id, r)
  }
  // The choice (12.8): the walked root, and every draft or again version of the scene that the approval replaced:
  // drafted before it, not on its line, with a confirmed request. 12.13 A: a rejected version whose ids are not
  // confirmed is left out (it is not waited for).
  const root = line[line.length - 1]
  const rejected: string[] = []
  const approvedAt = Date.parse(at)
  for (const v of i.index.versions) {
    if (onLine.has(v.id) || (v.from !== 'draft' && v.from !== 'again')) continue
    if (!(Date.parse(v.at) <= approvedAt)) continue
    if (entries.some(([, r]) => r.versionId === v.id && r.changeId === null && r.state === 'written')) rejected.push(v.id)
  }
  out.push(...finals)
  out.push({ format: 1, type: 'choice', id: i.entry.choiceId, at, sceneId: i.sceneId, approvalId: i.approvalId, chosenVersionId: root, rejectedVersionIds: rejected })
  return out
}

// ---------------------------------------------------------------------------------------------
// What a job hands over: the requests it sent and what came back
// ---------------------------------------------------------------------------------------------

/** One request a draft or change job sent (12.8 "The lines"). */
export interface SentRequest {
  action: NovelAction
  messages: RecordMessage[]
  sampling: SamplingParams
  adapters: { name: string; scale: number }[]
  seed: number
  modelId: string
  /** The request's own text as it went into the version (a beat's text, the whole draft, the new part). */
  generated: string
  finish: RecordFinish
  /** Beat index (0-based) of a beat-by-beat draft; null otherwise. */
  beat: number | null
  at: string
  chapterId: string | null
}

/** The finish of a reply (12.8): 'length' for a cut reply, 'stopped' on Stop, 'error' on an error, else 'stop'. */
export function finishOf(res: { stopped: boolean; error: string | null; stopReason?: string }): RecordFinish {
  if (res.stopped) return 'stopped'
  if (res.error) return 'error'
  if (res.stopReason === 'length') return 'length'
  return 'stop'
}

function requestLine(id: string, s: SentRequest, app: string, guided: NonNullable<RecordRequestLine['guided']>): RecordRequestLine {
  const alt: RecordAlt = { index: 0, seed: s.seed, generated: s.generated, finish: s.finish }
  return {
    format: 1,
    type: 'request',
    id,
    at: s.at,
    app,
    action: s.action,
    variant: 'guided',
    sceneId: guided.sceneId,
    chapterId: s.chapterId,
    model: { id: s.modelId, name: s.modelId },
    sampling: { ...s.sampling, seed: s.seed },
    adapters: s.adapters.map((a) => ({ name: a.name, scale: a.scale })),
    messages: s.messages.map((m) => ({ role: m.role, content: typeof m.content === 'string' ? m.content : JSON.stringify(m.content) })),
    alts: [alt],
    guided
  }
}

/** Lines a job step allocated: appended after the step, then confirmed in a step of their own. */
export interface Allocated {
  folder: string
  sceneId: string
  lines: { id: string; line: RecordLine }[]
}

// ---------------------------------------------------------------------------------------------
// The recorder
// ---------------------------------------------------------------------------------------------

/** How often a mark step is tried before its ids are left pending (then swept to lost when no job is live). */
export const MARK_TRIES = 3

export interface GuidedTrainingDeps {
  store: GuidedStore
  /** NovelStore.record: checks the Recording switch and validates the line; false when it was not written. */
  record(folder: string, line: RecordLine): Promise<boolean>
  /** NovelStore.recordingState (memory only). */
  recordingState(folder: string): 'on' | 'off' | 'unavailable'
  /** The app version every request line carries. */
  appVersion(): string
  /**
   * Whether a job of the scene is live in this app run (the scene jobs' registry). While one is, its request ids may
   * still be appended and confirmed, so pending ids are never swept (12.13 A). Missing = treated as live (no sweep).
   */
  live?(folder: string, sceneId: string): boolean
}

/**
 * The enabled GuidedRecorder (12.8 step 6) and the job-end hooks. One per app run, shared by the scene loop
 * (approvals, decideChange) and the scene jobs (request lines).
 */
export class GuidedTraining implements GuidedRecorder {
  readonly enabled = true
  private warned = false

  constructor(private readonly d: GuidedTrainingDeps) {}

  /** Whether lines are to be allocated now: Recording 'on' (never inside a step; memory only). */
  on(folder: string): boolean {
    try {
      return this.d.recordingState(folder) === 'on'
    } catch {
      return false
    }
  }

  private warn(what: string, e: unknown): void {
    if (this.warned) return
    this.warned = true
    console.warn(`Guided: recording for training data: ${what}:`, e)
  }

  // ---- the draft's end and the change's end (sceneRuns.ts), inside the job's own store step

  /**
   * In the draft's end step, after the version is listed (and renamed): the ids of its requests go into
   * training.json (12.13 A). Returns the lines to append after the step, or null (nothing recorded). Never throws.
   */
  async allocateDraft(tx: SceneTx, a: { versionId: string; planId: string; kept: string; sent: SentRequest[] }): Promise<Allocated | null> {
    try {
      if (a.sent.length === 0) return null
      const t = await tx.readTraining()
      if (t.damaged) return null
      const file = t.file ?? emptyTrainingFile(tx.sceneId)
      const regions = placeParts(a.kept, a.sent.map((s) => s.generated))
      const app = this.app()
      const add: Record<string, TrainingRequest> = {}
      const lines: Allocated['lines'] = []
      a.sent.forEach((s, k) => {
        const id = newRecordId()
        add[id] = { versionId: a.versionId, changeId: null, beat: s.beat, region: regions[k], state: 'pending' }
        lines.push({ id, line: requestLine(id, s, app, { sceneId: tx.sceneId, versionId: a.versionId, planId: a.planId, beat: s.beat, changeId: null }) })
      })
      await tx.writeTraining(withRequests(file, add))
      return { folder: tx.root, sceneId: tx.sceneId, lines }
    } catch (e) {
      this.warn('a draft could not be linked', e)
      return null
    }
  }

  /** In the change job's store step (a selected-part change only): its id into training.json. Never throws. */
  async allocateChange(tx: SceneTx, a: { changeId: string; sent: SentRequest }): Promise<Allocated | null> {
    try {
      const t = await tx.readTraining()
      if (t.damaged) return null
      const file = t.file ?? emptyTrainingFile(tx.sceneId)
      const id = newRecordId()
      await tx.writeTraining(withRequests(file, { [id]: { versionId: null, changeId: a.changeId, beat: null, region: null, state: 'pending' } }))
      return { folder: tx.root, sceneId: tx.sceneId, lines: [{ id, line: requestLine(id, a.sent, this.app(), { sceneId: tx.sceneId, versionId: null, planId: null, beat: null, changeId: a.changeId }) }] }
    } catch (e) {
      this.warn('a change could not be linked', e)
      return null
    }
  }

  /**
   * After the job's step (between steps, the job still live): the lines are appended, then one step marks each
   * request written or lost. A crash between leaves it pending: never done (12.13 A). Never throws.
   */
  async appendAllocated(al: Allocated | null): Promise<void> {
    if (!al || al.lines.length === 0) return
    const results: Record<string, boolean> = {}
    for (const { id, line } of al.lines) {
      try {
        results[id] = await this.d.record(al.folder, line)
      } catch {
        results[id] = false
      }
    }
    await this.mark(al.folder, al.sceneId, (reqs) => {
      const out: Record<string, TrainingRequest> = {}
      for (const [id, ok] of Object.entries(results)) {
        const r = reqs[id]
        if (r && r.state === 'pending') out[id] = { ...r, state: ok ? 'written' : 'lost' }
      }
      return out
    })
  }

  /**
   * One step that changes request entries. A failed step is tried again (MARK_TRIES in all): a line that was appended
   * but never marked would stay pending and be swept to lost later (12.13 A).
   */
  private async mark(folder: string, sceneId: string, fn: (reqs: Record<string, TrainingRequest>) => Record<string, TrainingRequest>): Promise<void> {
    for (let k = 1; ; k++) {
      try {
        await this.d.store.scene(folder, sceneId, async (tx) => {
          const t = await tx.readTraining()
          if (!t.file) return
          const changes = fn(requestsOf(t.file))
          if (Object.keys(changes).length) await tx.writeTraining(withRequests(t.file, changes))
        })
        return
      } catch (e) {
        if (k >= MARK_TRIES) {
          this.warn('a request could not be marked', e)
          return
        }
        await new Promise((r) => setTimeout(r, 25 * k))
      }
    }
  }

  // ---- decideChange (scenes.ts): the outcome of a selected-part change (12.8 table)

  /**
   * Inside decideChange's step: the change's request (if it was recorded) gets the version it became and its
   * outcome. The link is written whatever the Recording switch says (training.json is not the records file); only the
   * outcome line depends on it (afterDecided). Returns what to append after the step, or null. Never throws.
   */
  async decided(tx: SceneTx, c: { changeId: string; kind: 'whole' | 'part'; versionId: string | null; region: RecordRegion | null; replaced: string }): Promise<{ folder: string; sceneId: string; id: string } | null> {
    try {
      if (c.kind !== 'part') return null
      const t = await tx.readTraining()
      if (!t.file) return null
      const reqs = requestsOf(t.file)
      const hit = Object.entries(reqs).find(([, r]) => r.changeId === c.changeId)
      if (!hit) return null
      const [id, r] = hit
      if (r.state === 'lost') return null
      const accepted = c.versionId !== null
      const next: TrainingRequest = {
        ...r,
        versionId: c.versionId,
        region: accepted ? c.region : null,
        outcome: { kind: accepted ? 'accepted' : 'rejected', region: accepted ? c.region : null, replaced: c.replaced },
        outcomeState: 'pending'
      }
      await tx.writeTraining(withRequests(t.file, { [id]: next }))
      return { folder: tx.root, sceneId: tx.sceneId, id }
    } catch (e) {
      this.warn('a decided change could not be linked', e)
      return null
    }
  }

  /**
   * After decideChange's step: its outcome line, then the mark. Recording off (at decide time, or turned off before
   * the append): the outcome is lost. Any other failure (I/O, closing) leaves it unconfirmed, so a later approval of
   * a line holding it writes it again (approvalLines). Never throws.
   */
  async afterDecided(d: { folder: string; sceneId: string; id: string } | null): Promise<void> {
    if (!d) return
    let reqs: Record<string, TrainingRequest>
    try {
      reqs = await this.d.store.scene(d.folder, d.sceneId, async (tx) => requestsOf((await tx.readTraining()).file))
    } catch {
      return
    }
    const r = reqs[d.id]
    if (!r?.outcome || r.outcomeState !== 'pending') return
    const at = new Date().toISOString()
    const o = r.outcome
    // Only an explicit 'off' loses the outcome; 'unavailable' (or a failed read) leaves it for the approval to write.
    let state: 'on' | 'off' | 'unavailable'
    try {
      state = this.d.recordingState(d.folder)
    } catch {
      state = 'unavailable'
    }
    let result: 'written' | 'lost' | 'pending' = state === 'off' ? 'lost' : 'pending'
    if (state === 'on') {
      let ok = false
      try {
        ok = await this.d.record(d.folder, o.kind === 'accepted' ? { format: 1, type: 'outcome', id: d.id, at, kind: 'accepted', alt: 0, region: o.region, replaced: o.replaced } : { format: 1, type: 'outcome', id: d.id, at, kind: 'rejected', alt: null, region: null })
      } catch {
        ok = false
      }
      result = ok ? 'written' : this.offOrRetry(d.folder) === 'off' ? 'lost' : 'pending'
    }
    if (result === 'pending') return
    await this.mark(d.folder, d.sceneId, (now) => {
      const cur = now[d.id]
      return cur && cur.outcomeState === 'pending' ? { [d.id]: { ...cur, outcomeState: result } } : {}
    })
  }

  // ---- step 6 (12.8): the enabled recorder

  async writeApproval(req: { folder: string; sceneId: string; approvalId: string; entry: GuidedTrainingApproval }): Promise<GuidedRecordTry> {
    const { folder, sceneId, approvalId, entry } = req
    let lines: RecordLine[] | 'retry' | 'wait'
    try {
      lines = await this.d.store.scene(folder, sceneId, async (tx): Promise<RecordLine[] | 'retry' | 'wait'> => {
        const disk = await tx.read()
        const t = await tx.readTraining()
        if (!disk.index || disk.damaged || t.damaged) return 'retry'
        let requests = requestsOf(t.file)
        // 12.13 A, the sweep: with no job of the scene live in this run, a pending id can never be confirmed any more
        // (its job crashed between the append and the confirm, or the app was restarted), so it becomes lost: never
        // recorded. A live job's ids are left alone; the approval then waits for them (retry).
        const stale = Object.entries(requests).filter(([, r]) => r.state === 'pending')
        const sweep = this.sweepable(folder, sceneId)
        if (stale.length && t.file && sweep) {
          const lost: Record<string, TrainingRequest> = {}
          for (const [id, r] of stale) lost[id] = { ...r, state: 'lost' }
          await tx.writeTraining(withRequests(t.file, lost))
          requests = { ...requests, ...lost }
        }
        // The texts the lines need: the approved version, and each version a request on the line names.
        const texts = new Map<string, string | null>()
        const want = new Set<string>([entry.versionId, ...Object.values(requests).flatMap((r) => (r.versionId ? [r.versionId] : []))])
        for (const id of want) {
          const v = await readVersionFile(tx.root, sceneId, id)
          texts.set(id, v && !v.part ? v.text : null)
        }
        const built = approvalLines({ sceneId, approvalId, entry, index: disk.index, requests, text: (id) => texts.get(id) ?? null })
        // A request on the line not yet confirmed while a job of the scene is live: not yet, not a failure (no try).
        return built === 'retry' && !sweep ? 'wait' : built
      })
    } catch (e) {
      this.warn('an approval could not be read', e)
      return 'retry'
    }
    if (lines === 'retry' || lines === 'wait') return lines
    for (const line of lines) {
      let ok = false
      try {
        ok = await this.d.record(resolve(folder), line)
      } catch {
        ok = false
      }
      if (!ok) return this.offOrRetry(folder)
    }
    return 'done'
  }

  /** True when no job of the scene is live in this app run (a pending id then belongs to a dead job). */
  private sweepable(folder: string, sceneId: string): boolean {
    try {
      return this.d.live ? !this.d.live(folder, sceneId) : false
    } catch {
      return false
    }
  }

  /** An append returned false (12.8): 'off' when the author turned Recording off, else retry (I/O, closing). */
  private offOrRetry(folder: string): GuidedRecordTry {
    try {
      return this.d.recordingState(folder) === 'off' ? 'off' : 'retry'
    } catch {
      return 'retry'
    }
  }

  private app(): string {
    try {
      return this.d.appVersion() || 'unknown'
    } catch {
      return 'unknown'
    }
  }
}
