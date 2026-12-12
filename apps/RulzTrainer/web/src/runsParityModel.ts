// Parity release 4.105.0, slices C and D: the calls and words of Queue again on the Fleet and of Import old runs
// (docs/new-ui-contract.md, "Parity: Queue again on the Fleet and Import old runs").
import { ApiError, getJson, sendJson } from './api'
import type { KeyHolder } from './remoteModel'

const API = '/api/v1/runs'

/** The reason a write that is only from this PC gives to another device (the same words as gpusModel's LOCAL_REASON). */
export const LOCAL_ONLY_TEXT = 'Only from a browser on this PC.'

export interface AgainTargets {
  /** A Fleet with instances is here (the classic dialog's This PC / Fleet choice). */
  fleet: boolean
  /** This browser is on this PC (planning and queuing on the Fleet are only from there). */
  local: boolean
}

export interface AgainUpload {
  path: string
  size: number
  kind: string
}

export interface AgainRefusal {
  id: string | null
  message: string
}

export interface AgainPlanRun {
  id: string | null
  name: string
  job: string
  uploads: AgainUpload[]
  upload_text: string
}

export interface AgainPlan {
  /** null: nothing can be queued (every run was refused). */
  plan: string | null
  uploads_hash: string | null
  runs: AgainPlanRun[]
  refused: AgainRefusal[]
  upload_bytes: number
  upload_text: string
  needs_confirm: boolean
}

export interface AgainFleetResult {
  queued: number
  refused: AgainRefusal[]
  message: string
}

export const againCalls = {
  targets: (): Promise<AgainTargets> => getJson<AgainTargets>(`${API}/queue-again/targets`),
  plan: (ids: string[], seeds: string, experiment: string): Promise<AgainPlan> =>
    sendJson<AgainPlan>('POST', `${API}/queue-again/plan`, { ids, seeds, experiment }),
  /** Queues exactly the plan; with files of this PC to upload the confirm and the plan's hash go with it. */
  commit: (keys: KeyHolder, plan: AgainPlan): Promise<AgainFleetResult> =>
    keys.run((start_key) =>
      sendJson<AgainFleetResult>('POST', `${API}/queue-again/fleet`, plan.needs_confirm
        ? { plan: plan.plan, uploads_hash: plan.uploads_hash, confirm_uploads: true, start_key }
        : { plan: plan.plan, start_key }))
}

/** Every file of the plan, each path once (two runs may name the same dataset). */
export function distinctUploads(plan: AgainPlan): AgainUpload[] {
  const seen = new Set<string>()
  const out: AgainUpload[] = []
  for (const r of plan.runs) {
    for (const u of r.uploads) {
      if (!seen.has(u.path)) {
        seen.add(u.path)
        out.push(u)
      }
    }
  }
  return out
}

/** The words for a commit that failed: where to go on (plan again) or what to press. */
export function commitFailure(e: unknown): { text: string; replan: boolean; uncertain: boolean } {
  if (!(e instanceof ApiError)) {
    return {
      text: 'No answer came, so the queuing may have gone through. Press the button again to send the same plan safely, or close this and look at the Fleet queue.',
      replan: false, uncertain: true
    }
  }
  if (e.code === 'plan_gone') return { text: 'That plan has expired or was already used. Plan again.', replan: true, uncertain: false }
  if (e.code === 'plan_changed') return { text: `${e.message} Nothing was queued.`, replan: true, uncertain: false }
  return { text: e.message, replan: false, uncertain: false }
}

// ---------------------------------------------------------------- Import old runs

export interface ImportJob {
  /** null for `busy`: the start-up import is going (nothing of ours to follow). */
  id: string | null
  state: 'running' | 'done' | 'failed' | 'busy'
  message: string
  result: { local: number; fleet: number } | null
}

export const importCalls = {
  start: (): Promise<{ job: ImportJob }> => sendJson<{ job: ImportJob }>('POST', `${API}/import-old`),
  jobs: (): Promise<{ busy: boolean; jobs: ImportJob[] }> => getJson(`${API}/import-old/jobs`),
  job: (id: string): Promise<{ job: ImportJob }> => getJson(`${API}/import-old/jobs/${encodeURIComponent(id)}`)
}

/** Looks at an import job until it ends: its job (done or failed), or null when it could not be followed. */
export async function followImport(
  job: ImportJob,
  sleep: (ms: number) => Promise<void> = (ms) => new Promise((r) => setTimeout(r, ms)),
  tries = 600
): Promise<ImportJob | null> {
  let now = job
  for (let i = 0; i < tries && now.state === 'running' && now.id; i++) {
    await sleep(1500)
    try {
      now = (await importCalls.job(now.id)).job
    } catch (e) {
      if (e instanceof ApiError && e.status === 404) return null
      // a lost answer: look again
    }
  }
  return now.state === 'running' ? null : now
}
