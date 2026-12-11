// S4 engine phase 1: the recording parts that sit inside the approval write sequence (docs/guided-writing-design.md
// 12.4, 12.8). training.json keeps, per approval, the recording decision copied from `approving.record` (write 1b)
// and the state of its lines. The lines themselves are written by a GuidedRecorder (phase 2); phase 1 ships one that
// is not enabled, so no `record` is written and no entry ever exists.
//
// Pure helpers only: the reads and writes go through SceneTx (store.ts), the recorder is called between steps.
import { serializeSceneJson, validGuidedId, type GuidedApproving } from '@shared/guidedScene'

export const GUIDED_TRAINING_FORMAT = 1

/** One approval's recording entry (12.8). */
export interface GuidedTrainingApproval {
  /** Copied from approving.record: every replay writes the same lines, with this choice id and time. */
  choiceId: string
  at: string
  /** The approved version, so the lines can be built after a later approval replaced this one. */
  versionId: string
  /** 'off' = the switch was turned off before the lines were written; final, like 'done' and 'failed'. */
  state: 'pending' | 'done' | 'off' | 'failed'
  tries: number
}

/** training.json (scene folder, its own rev). Phase 2 adds the request ids per version; unknown keys are kept. */
export interface GuidedTrainingFile {
  format: number
  rev: number
  sceneId: string
  approvals: Record<string, GuidedTrainingApproval>
  [unknownKey: string]: unknown
}

/**
 * What the recorder answers for one try of an approval's lines (12.8 step 6). 0.56.0: 'wait' = not yet (a live job of
 * the scene may still confirm a request on the line); it spends no try, except on a supersede try (as 'retry').
 */
export type GuidedRecordTry = 'done' | 'off' | 'retry' | 'wait'

/**
 * Step 6 and every try of a pending entry call this one interface (12.11). `enabled: false` (the phase 1 shipping
 * state): scenes.ts treats Recording as off for guided approvals: no `record`, no entry, nothing tried.
 */
export interface GuidedRecorder {
  readonly enabled: boolean
  writeApproval(req: { folder: string; sceneId: string; approvalId: string; entry: GuidedTrainingApproval }): Promise<GuidedRecordTry>
}

/** The phase 1 recorder: not enabled. */
export const DISABLED_RECORDER: GuidedRecorder = {
  enabled: false,
  writeApproval: async () => 'retry'
}

/** Tries of a pending entry before it becomes failed (12.8). */
export const GUIDED_RECORD_TRIES = 3

export const GUIDED_RECORD_FAILED_WARNING = 'Training data for this approval could not be saved.'

export function emptyTrainingFile(sceneId: string): GuidedTrainingFile {
  return { format: GUIDED_TRAINING_FORMAT, rev: 0, sceneId, approvals: {} }
}

const STATES = ['pending', 'done', 'off', 'failed'] as const

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)

/** training.json as text: the file, or why it is damaged (a newer format counts as damaged: never rewritten). */
export function parseTrainingFile(text: string, sceneId: string): { file: GuidedTrainingFile } | { damaged: string } {
  let raw: unknown
  try {
    raw = JSON.parse(text)
  } catch {
    return { damaged: 'training.json is not valid JSON.' }
  }
  if (!isRecord(raw)) return { damaged: 'training.json is not an object.' }
  if (typeof raw.format !== 'number' || !Number.isInteger(raw.format) || raw.format < 1) return { damaged: 'training.json has no format.' }
  if (raw.format > GUIDED_TRAINING_FORMAT) return { damaged: 'training.json was saved by a newer RulZ LLM Suite.' }
  if (typeof raw.rev !== 'number' || !Number.isInteger(raw.rev) || raw.rev < 0) return { damaged: 'training.json has no rev.' }
  if (raw.sceneId !== sceneId) return { damaged: 'training.json belongs to another scene.' }
  const approvals = raw.approvals === undefined ? {} : raw.approvals
  if (!isRecord(approvals)) return { damaged: 'training.json has no approval list.' }
  for (const [id, e] of Object.entries(approvals)) {
    if (!validGuidedId('a', id) || !isRecord(e)) return { damaged: 'training.json has an approval that is not valid.' }
    if (typeof e.choiceId !== 'string' || !/^[0-9a-f]{16}$/.test(e.choiceId)) return { damaged: 'training.json has an approval that is not valid.' }
    if (typeof e.at !== 'string' || !validGuidedId('v', e.versionId)) return { damaged: 'training.json has an approval that is not valid.' }
    if (!(STATES as readonly unknown[]).includes(e.state) || typeof e.tries !== 'number' || !Number.isInteger(e.tries) || e.tries < 0) {
      return { damaged: 'training.json has an approval that is not valid.' }
    }
  }
  return { file: { ...(raw as GuidedTrainingFile), approvals: approvals as Record<string, GuidedTrainingApproval> } }
}

export function serializeTrainingFile(file: GuidedTrainingFile): string {
  return serializeSceneJson(file)
}

/** A new `approving.record` (12.8): a choice line id (16 hex) and the time every line of this approval carries. */
export function newApprovalRecord(at: string): { choiceId: string; at: string } {
  const bytes = globalThis.crypto.getRandomValues(new Uint8Array(8))
  return { choiceId: [...bytes].map((b) => b.toString(16).padStart(2, '0')).join(''), at }
}

/**
 * Write 1b (12.4): the entry of an approval with a `record`, or null when nothing is to be written (no record, or an
 * entry with that choiceId exists already, so a replay writes it once).
 */
export function entryFor1b(file: GuidedTrainingFile | null, a: Pick<GuidedApproving, 'approvalId' | 'versionId' | 'record'>, sceneId: string): GuidedTrainingFile | null {
  const rec = a.record
  if (!rec) return null
  const f = file ?? emptyTrainingFile(sceneId)
  if (Object.values(f.approvals).some((e) => e.choiceId === rec.choiceId)) return null
  return { ...f, approvals: { ...f.approvals, [a.approvalId]: { choiceId: rec.choiceId, at: rec.at, versionId: a.versionId, state: 'pending', tries: 0 } } }
}

/** The approval ids an index names (12.8 "Replay"): approved, reopened and every earlier approval. */
export function namedApprovals(ix: { approved: { id: string } | null; reopened?: { approval: { id: string } } | null; earlier?: { id: string }[] }): Set<string> {
  const out = new Set<string>()
  if (ix.approved) out.add(ix.approved.id)
  if (ix.reopened) out.add(ix.reopened.approval.id)
  for (const e of ix.earlier ?? []) out.add(e.id)
  return out
}

/**
 * What one try changes on an entry (12.8): done and off are final; retry adds a try, and the entry becomes failed after
 * GUIDED_RECORD_TRIES tries, or at once when `supersede` (the try before a Reopen, Update continuity or Approve after
 * Reopen). `warn` is set when it became failed.
 */
export function applyRecordTry(entry: GuidedTrainingApproval, result: GuidedRecordTry, supersede: boolean): { entry: GuidedTrainingApproval; warn: boolean } {
  if (result === 'done') return { entry: { ...entry, state: 'done' }, warn: false }
  if (result === 'off') return { entry: { ...entry, state: 'off' }, warn: false }
  if (result === 'wait' && !supersede) return { entry, warn: false }
  const tries = entry.tries + 1
  if (supersede || tries >= GUIDED_RECORD_TRIES) return { entry: { ...entry, state: 'failed', tries }, warn: true }
  return { entry: { ...entry, tries }, warn: false }
}
