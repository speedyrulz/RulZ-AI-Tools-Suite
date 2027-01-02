// Which server gets the next job: pure, so the rules can be tested without any server.
import { isRtx50 } from '@shared/video'

export interface PickCandidate {
  id: string
  name: string
  /** Position in the configured server list. */
  order: number
  online: boolean
  /** Feed rule: this server already has a Studio job waiting in its queue. */
  feedBusy: boolean
  /** Studio's record says this server still holds the job's models. */
  holds: boolean
  ramFreeGiB?: number
  vramFreeMiB?: number
  /** A rented computer: its RAM is its own, not this PC's WSL. */
  rental?: boolean
  /** Total RAM (WSL's, on this PC) other Studio loads on the same machine are still taking (they have not finished loading). */
  reservedGiB: number
  /** RAM this job's models need when they are not held; when held, what its LoRA files need (0 without LoRAs). */
  ramNeedGiB: number
  gpuName?: string
  /** Studio jobs queued or running here. */
  studioJobs: number
  /** Measured seconds per job for this recipe and variant here. */
  secondsPerJob?: number
  /** A reason outside these rules why the server cannot take the job now (workflow jobs: a missing node, or a job on
   *  its machine that must run alone). */
  blockedBy?: string
}

export interface PickRequest {
  vramNeedMiB: number
  ramMarginGiB: number
  prefersNvfp4: boolean
  /** M4: a hard rule (the variant's nvfp4 text encoder runs only on an RTX 50 card): any other card is never picked. */
  requiresRtx50?: boolean
}

export type PickResult = { id: string } | { reason: string }

const gib = (n: number): string => n.toFixed(1)

/** Why a candidate cannot take the job right now, or undefined when it can. */
export function blocker(c: PickCandidate, req: PickRequest): string | undefined {
  if (!c.online) return `${c.name} is offline`
  if (req.requiresRtx50 && !isRtx50(c.gpuName)) return `${c.name} is not an RTX 50 card${c.gpuName ? ` (${c.gpuName})` : ''}, and this needs one`
  if (c.blockedBy) return c.blockedBy
  if (c.feedBusy) return `${c.name} busy`
  // held models load nothing big; LoRA files still do, so they keep the RAM rule (not the VRAM one)
  if (c.holds && c.ramNeedGiB <= 0) return undefined
  if (c.ramFreeGiB === undefined) return `${c.name} RAM free is unknown`
  const need = c.ramNeedGiB + req.ramMarginGiB
  const have = c.ramFreeGiB - c.reservedGiB
  if (have < need) {
    if (c.rental) return `this needs ${gib(need)} GiB of free RAM on ${c.name}, which has ${gib(Math.max(0, have))}`
    return `${c.name} needs ${gib(need)} GiB free RAM, has ${gib(Math.max(0, have))}`
  }
  // Free VRAM is not a rule: ComfyUI's dynamic VRAM keeps the last models on the card and frees them only when the
  // next job asks, and /system_stats cannot tell that cache apart from another program's VRAM. A VRAM gate would
  // therefore wait forever after any earlier job (seen live on 2026-12-10). RAM is the safety rule; VRAM is shown only.
  return undefined
}

/** Order: holds the models, then (nvfp4 jobs) an RTX 50 card, then faster measured, then fewer jobs, then config order. */
export function compareCandidates(req: PickRequest): (a: PickCandidate, b: PickCandidate) => number {
  return (a, b) => {
    if (a.holds !== b.holds) return a.holds ? -1 : 1
    if (req.prefersNvfp4) {
      const ar = isRtx50(a.gpuName)
      const br = isRtx50(b.gpuName)
      if (ar !== br) return ar ? -1 : 1
    }
    // a server with no measurement yet counts as fastest, so it gets measured
    const as = a.secondsPerJob ?? 0
    const bs = b.secondsPerJob ?? 0
    if (as !== bs) return as - bs
    if (a.studioJobs !== b.studioJobs) return a.studioJobs - b.studioJobs
    return a.order - b.order
  }
}

export function pickServer(cands: PickCandidate[], req: PickRequest): PickResult {
  if (cands.length === 0) return { reason: 'No servers are enabled' }
  const ok = cands.filter((c) => blocker(c, req) === undefined)
  if (ok.length > 0) return { id: [...ok].sort(compareCandidates(req))[0].id }
  if (cands.length === 1 && !cands[0].online) return { reason: `${cands[0].name} is offline` }
  // one reason can be about several servers
  const parts = [...new Set(cands.map((c) => blocker(c, req) as string))]
  return { reason: `Waiting: ${parts.join(', ')}` }
}
