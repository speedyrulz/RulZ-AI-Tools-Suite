// Pure helpers for "Use both cards" on the Sweep page (no React, no IPC): the check's key, the ticks, the reasons that turn Start
// off, the request part, the texts, and the labels that say which card made what.
import type { GridCard, GridJob, GridRequest, GridRowKind, GridTwoGpuCheck, GridTwoGpuIssue, GridTwoGpuState, GridTwoGpus } from '@shared/grid'
import { GRID_MEMORY_CODE, gridCardOfPage, gridPageCount, gridRowKind, gridRowParts } from '@shared/grid'
import type { PureARender } from '@shared/scores'

export const TWO_GPUS_KEY = 'rulz-merger.grid.twoGpus'
export const TWO_REFERENCES_KEY = 'rulz-merger.grid.twoGpuReferences'

/** A remembered yes/no of the page (the sweep form's own choices live in memory; these two survive a restart). */
export function recallFlag(key: string, fallback: boolean): boolean {
  try {
    const v = localStorage.getItem(key)
    return v === '1' ? true : v === '0' ? false : fallback
  } catch {
    return fallback
  }
}

export function rememberFlag(key: string, value: boolean): void {
  try {
    localStorage.setItem(key, value ? '1' : '0')
  } catch {
    /* storage may be unavailable */
  }
}

/** "NVIDIA GeForce RTX 4060 Ti (GPU 0)": the index is always there, two identical cards share a name. */
export function cardText(c: GridCard): string {
  return `${c.name} (GPU ${c.index})`
}

/** A card as a short label under a row, a page or an image: "RTX 4060 Ti, GPU 0". */
export function cardLabel(c: GridCard | null | undefined): string | null {
  if (!c) return null
  return `${c.name.replace(/^NVIDIA\s+/i, '').replace(/^GeForce\s+/i, '')}, GPU ${c.index}`
}

// ---- the check ----

/** What the check depends on, as one string: a change of it makes the last answer old. The pages are counted from the prompts
 *  or seeds that count; the files are the ones the second server would load. */
export function twoGpuKey(req: Pick<GridRequest, 'recipe' | 'axis' | 'prompts' | 'seeds' | 'rowKind'>, secondIndex: number | null): string {
  const r = req.recipe
  return JSON.stringify([
    gridPageCount(req as GridRequest),
    r.kind,
    r.mode,
    r.a,
    r.b,
    r.c,
    r.loras.map((l) => l.name),
    req.axis.kind,
    req.axis.models ?? [],
    secondIndex,
    ...(req.axis.loraFiles ? [req.axis.loraFiles] : [])
  ])
}

/** The ticks are tied to the card and the exact message: a tick never carries over to another card or a changed warning. The
 *  memory warning is tied to what the models need instead: its message names the free memory, which changes all the time, so
 *  its tick would be gone at the check right before the start. */
export function issueKey(second: GridCard | null, i: Pick<GridTwoGpuIssue, 'code' | 'message'>, needBytes: number | null = null): string {
  return `${second ? second.index : '-'}|${i.code}|${i.code === GRID_MEMORY_CODE && needBytes !== null ? needBytes : i.message}`
}

export function confirmIssues(check: GridTwoGpuCheck | null): GridTwoGpuIssue[] {
  return check ? check.issues.filter((i) => i.level === 'confirm') : []
}

/** The ticks that still apply to a new answer. */
export function keepTwoTicks(ticks: string[], check: GridTwoGpuCheck | null): string[] {
  if (!check) return []
  const now = new Set(confirmIssues(check).map((i) => issueKey(check.second, i, check.memory.needBytes)))
  return ticks.filter((t) => now.has(t))
}

/** Adds or removes one tick (a copy). Two warnings can share a code (two other servers on the card): the message tells them
 *  apart; without one, the first warning with the code is meant. */
export function setTick(ticks: string[], check: GridTwoGpuCheck | null, code: string, on: boolean, message?: string): string[] {
  const issue = confirmIssues(check).find((i) => i.code === code && (message === undefined || i.message === message))
  if (!check || !issue) return ticks
  const key = issueKey(check.second, issue, check.memory.needBytes)
  const rest = ticks.filter((t) => t !== key)
  return on ? [...rest, key] : rest
}

export function isTicked(ticks: string[], check: GridTwoGpuCheck, issue: GridTwoGpuIssue): boolean {
  return ticks.includes(issueKey(check.second, issue, check.memory.needBytes))
}

/** The confirm issues that have no tick yet. */
export function unticked(check: GridTwoGpuCheck | null, ticks: string[]): GridTwoGpuIssue[] {
  return check ? confirmIssues(check).filter((i) => !isTicked(ticks, check, i)) : []
}

/** The codes of the ticked confirm issues, for twoGpus.confirmed. */
export function confirmedCodes(check: GridTwoGpuCheck | null, ticks: string[]): string[] {
  return check ? [...new Set(confirmIssues(check).filter((i) => isTicked(ticks, check, i)).map((i) => i.code))] : []
}

/** The state of the option as the store holds it. */
export interface TwoGpuSlice {
  twoGpus?: boolean
  twoCheck?: GridTwoGpuCheck | null
  /** The key the check (or its error) was made for. */
  twoCheckedKey?: string | null
  twoCheckError?: string | null
  twoTicks?: string[]
  twoState?: GridTwoGpuState | null
}

/** Why a sweep on two cards cannot start or be queued now, or null (also null while the option is off). `nowKey` is the key of
 *  the form as it is now. */
export function twoGpuReason(f: TwoGpuSlice, nowKey: string): string | null {
  if (!f.twoGpus) return null
  if (f.twoCheckedKey !== nowKey) return 'Checking the two cards.'
  if (f.twoCheckError) return `The two cards could not be checked: ${f.twoCheckError}`
  const c = f.twoCheck ?? null
  if (!c) return 'Checking the two cards.'
  if (!c.possible) return c.reason ?? 'This sweep cannot use both cards.'
  const open = unticked(c, f.twoTicks ?? [])
  if (open.length > 0) return open.length === 1 ? 'Tick the warning under Use both cards first.' : 'Tick each warning under Use both cards first.'
  return null
}

/** Why no sweep can start while the second server is being checked, started or stopped, or null. */
export function twoGpuBusyReason(state: GridTwoGpuState | null | undefined): string | null {
  if (!state) return null
  if (state.phase === 'stopping') return 'The second server is still stopping. A new sweep can start when it is gone.'
  return 'A sweep on two cards is starting.'
}

/** The part of a request for two cards, copied from the check, or null when the check does not allow one. */
export function buildTwoGpus(check: GridTwoGpuCheck | null, ticks: string[], references: boolean, modelFile: boolean): GridTwoGpus | null {
  if (!check || !check.possible || !check.first || !check.second) return null
  return {
    first: { index: check.first.index, name: check.first.name },
    second: { index: check.second.index, name: check.second.name },
    confirmed: confirmedCodes(check, ticks),
    references: references && !modelFile
  }
}

// ---- texts ----

/** "prompts 1 and 3", "prompt 2", "seeds 5, 9 and 12". */
export function pageListText(kind: GridRowKind, pages: number[], seeds: number[]): string {
  if (pages.length === 0) return 'nothing'
  const names = pages.map((p) => (kind === 'seeds' ? String(seeds[p] ?? p + 1) : String(p + 1)))
  const noun = kind === 'seeds' ? 'seed' : 'prompt'
  const list = names.length === 1 ? names[0] : `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`
  return `${noun}${names.length === 1 ? '' : 's'} ${list}`
}

const GIB = 1024 ** 3
const gib = (n: number): string => `${(n / GIB).toFixed(1)} GiB`

/** What the second server may need and what is free, in words; null when neither is known. */
export function memoryText(m: GridTwoGpuCheck['memory']): string | null {
  if (m.needBytes === null && m.freeBytes === null) return null
  const need = m.needBytes === null ? 'The second server needs memory for its model files.' : `The second server may need about ${gib(m.needBytes)} of memory.`
  const free = m.freeBytes === null ? '' : ` ${gib(m.freeBytes)} is free now.`
  return `${need}${free}`
}

export const TWO_GPUS_TITLE = 'Use both cards'

export const TWO_GPUS_HELP =
  'Renders the sweep on two graphics cards at the same time. Each prompt or seed is made whole on one card, so the images of a row always come from the same card and the comparison stays fair.'

export const TWO_GPUS_NEEDS =
  'It needs the own server on a card, a second NVIDIA card and at least 2 prompts or seeds. With one prompt or seed, turn it off and the sweep runs on one card.'

export const TWO_GPUS_LIFETIME = 'The app starts a second server of its own on the other card when the sweep starts, and stops it when the sweep ends.'

export const TWO_GPUS_TIME = 'Both cards build every merge, so the time you save is less than half.'

export const TWO_REFERENCES_LABEL = 'Also make Model A alone (one extra image per prompt or seed)'

export const TWO_REFERENCES_HINT = 'Each image is made on the card of its prompt or seed, so scores compare like with like. It cannot be added later for a two-card sweep.'

/** The summary of the split, when the check knows it. */
export function splitText(check: GridTwoGpuCheck, kind: GridRowKind, seeds: number[]): string | null {
  if (!check.first || !check.second || (check.pages.first.length === 0 && check.pages.second.length === 0)) return null
  return `${cardText(check.first)} makes ${pageListText(kind, check.pages.first, seeds)}. ${cardText(check.second)} makes ${pageListText(kind, check.pages.second, seeds)}.`
}

/** Images on the busiest card: the Y rows and columns of its pages, plus one Model A alone image per page when asked for. */
export function parallelImages(columns: number, down: number, pages: { first: number[]; second: number[] }, references: boolean): number {
  const most = Math.max(pages.first.length, pages.second.length)
  return columns * down * most + (references ? most : 0)
}

// ---- the running sweep ----

/** The card that made (or makes) a row; null on one card. */
export function rowCard(job: Pick<GridJob, 'lanes' | 'request'>, row: number): GridCard | null {
  if (!job.lanes) return null
  return gridCardOfPage(job, gridRowParts(job.request, row).page)
}

/** "Card: RTX 4060 Ti, GPU 0" for a row, or null on one card. */
export function rowCardText(job: Pick<GridJob, 'lanes' | 'request'>, row: number): string | null {
  const label = cardLabel(rowCard(job, row))
  return label ? `Card: ${label}` : null
}

/** "Card: ..." for a page. */
export function pageCardText(job: Pick<GridJob, 'lanes'>, page: number): string | null {
  const label = cardLabel(gridCardOfPage(job, page))
  return label ? `Card: ${label}` : null
}

/** The lane of a page (its progress and state), or undefined on one card. */
export function laneOfPage(job: Pick<GridJob, 'lanes'>, page: number): NonNullable<GridJob['lanes']>[number] | undefined {
  return job.lanes?.find((l) => l.pages.includes(page))
}

/** The running-cell progress of a row: its lane's on two cards, else the job's. */
export function progressOfRow(job: GridJob, row: number): GridJob['progress'] {
  const lane = laneOfPage(job, gridRowParts(job.request, row).page)
  return lane ? lane.progress : job.progress
}

/** What one lane does, in a sentence for the user. */
export function laneText(job: GridJob, laneIndex: number): string {
  const lane = job.lanes?.[laneIndex]
  if (!lane) return ''
  const kind = gridRowKind(job.request)
  const seeds = job.request.seeds ?? []
  const what = pageListText(kind, lane.pages, seeds)
  const mine = job.cells.filter((c) => lane.pages.includes(gridRowParts(job.request, c.row).page))
  const done = mine.filter((c) => c.status === 'done').length
  const state =
    lane.status === 'running'
      ? lane.phase === 'references'
        ? 'making Model A alone'
        : 'working'
      : lane.status === 'done'
        ? 'finished'
        : lane.status === 'cancelled'
          ? 'stopped'
          : 'failed'
  return `${cardText(lane.card)}: ${what}, ${done} of ${mine.length} images, ${state}.`
}

/** The card that made Model A alone for a page, or null (kept images of a one-card sweep, or not known). */
export function referenceCard(render: PureARender | null | undefined, page: number): GridCard | null {
  return render?.cards?.[page] ?? null
}

/** A sentence about the cards of the Model A alone images, or null. */
export function referenceCardsText(render: PureARender | null | undefined): string | null {
  if (!render?.cards || render.cards.length === 0) return null
  return `Each Model A alone image was made on the card of its page: ${render.cards.map((c, p) => `page ${p + 1} on ${cardLabel(c)}`).join('; ')}.`
}

/** What the History and queue lines add about the cards, or ''. */
export function twoGpuSummary(req: Pick<GridRequest, 'twoGpus'> | undefined): string {
  const t = req?.twoGpus
  if (!t || !t.first || !t.second) return ''
  return ` On two cards (${cardLabel(t.first)} and ${cardLabel(t.second)})${t.references ? ', with Model A alone' : ''}.`
}
