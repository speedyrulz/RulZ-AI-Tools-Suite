// The rules of a sweep on two cards that need no server: what a request must say, which files count for memory, what the two
// servers must both have, and which saved records are sound.
import { gridPageCount, type GridCard, type GridJob, type GridRequest } from '@shared/grid'
import { comboOptions } from '../comfy/parse'
import type { SecondServerFiles } from '../server/secondServer'

const isRec = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === 'object' && !Array.isArray(v)
const recOf = (v: unknown): Record<string, unknown> => (isRec(v) ? v : {})

export const ONE_PAGE = 'Each prompt or seed is rendered whole on one card, so two cards need at least 2 prompts or 2 seeds.'

function isCard(v: unknown): v is GridCard {
  return isRec(v) && typeof v.index === 'number' && Number.isInteger(v.index) && v.index >= 0 && typeof v.name === 'string' && v.name.trim() !== ''
}

export const sameCard = (a: GridCard, b: GridCard): boolean => a.index === b.index && a.name.trim().toLowerCase() === b.name.trim().toLowerCase()

/** Problems with the two-card part of a request (empty when fine). */
export function twoGpuProblems(req: GridRequest): string[] {
  const t: unknown = req.twoGpus
  if (!isRec(t) || !isCard(t.first) || !isCard(t.second) || !Array.isArray(t.confirmed) || !t.confirmed.every((c) => typeof c === 'string') || typeof t.references !== 'boolean') {
    return ['The choice of the two cards is not valid.']
  }
  if (t.first.index === t.second.index) return ['The two cards must be different.']
  return pageCountOf(req) < 2 ? [ONE_PAGE] : []
}

/** Pages of a request that may be unfinished (the page asks while the user still fills it in). */
export function pageCountOf(req: unknown): number {
  const r = recOf(req)
  if (!Array.isArray(r.prompts)) return 0
  const n = gridPageCount(r as unknown as GridRequest)
  return Number.isInteger(n) ? n : 0
}

/** The files the second server loads: the models the merge reads (or every file of a Model file sweep) and the LoRAs. The slot
 *  of a sweep over LoRA files stands for those files, not for the one the merge has there. */
export function filesOf(req: unknown): SecondServerFiles {
  const r = recOf(req)
  const axis = recOf(r.axis)
  const name = (v: unknown): v is string => typeof v === 'string' && v.trim() !== ''
  if (axis.kind === 'modelFile') {
    return { models: (Array.isArray(axis.models) ? axis.models : []).filter(name).map((n) => ({ kind: 'diffusion' as const, name: n })), loras: [] }
  }
  const recipe = recOf(r.recipe)
  const kind = recipe.kind === 'checkpoint' ? ('checkpoint' as const) : ('diffusion' as const)
  const used = [recipe.a, ...(recipe.mode === 'bake' ? [] : [recipe.b]), ...(recipe.mode === 'addDifference' ? [recipe.c] : [])]
  const loraFile = axis.kind === 'loraFile'
  const loras = (Array.isArray(recipe.loras) ? recipe.loras : []).filter((_, i) => !(loraFile && i === axis.loraIndex)).map((l) => recOf(l).name)
  return {
    models: used.filter(name).map((n) => ({ kind, name: n })),
    loras: loras.filter(name),
    ...(loraFile ? { oneLoraOf: (Array.isArray(axis.loraFiles) ? axis.loraFiles : []).filter(name) } : {})
  }
}

/** Every LoRA file a sweep reads. */
export const loraNamesOf = (files: SecondServerFiles): string[] => [...files.loras, ...(files.oneLoraOf ?? [])]

/** A combo input's list in /object_info, or null when that input has none. Slashes are compared alike. */
function listOf(info: Record<string, unknown>, classType: string, input: string): Set<string> | null {
  const inputs = recOf(recOf(info[classType]).input)
  const spec = recOf(inputs.required)[input] ?? recOf(inputs.optional)[input]
  const names = comboOptions(spec)
  return names.length ? new Set(names.map((n) => n.replace(/\\/g, '/'))) : null
}

/**
 * What the first server has and the second one lacks, of all this sweep uses: node types (of the workflow and of the prompts
 * built from it) and the choices of list inputs, which include every model file. Null when nothing is missing.
 */
export function serverDifference(first: Record<string, unknown>, second: Record<string, unknown>, template: Record<string, unknown>, prompts: Array<Record<string, unknown>>): string | null {
  const has = (info: Record<string, unknown>, c: string): boolean => Object.prototype.hasOwnProperty.call(info, c)
  const classOf = (n: unknown): string | null => {
    const c = recOf(n).class_type
    return typeof c === 'string' ? c : null
  }
  const nodes = new Set<string>()
  const files = new Set<string>()
  // A node of the workflow that both lack may be one the sweep leaves out, so only a difference counts there.
  for (const n of Object.values(template)) {
    const c = classOf(n)
    if (c && has(first, c) && !has(second, c)) nodes.add(c)
  }
  for (const p of prompts) {
    for (const n of Object.values(p)) {
      const c = classOf(n)
      if (!c) continue
      if (!has(second, c)) {
        nodes.add(c)
        continue
      }
      for (const [input, v] of Object.entries(recOf(recOf(n).inputs))) {
        if (typeof v !== 'string') continue
        const key = v.replace(/\\/g, '/')
        if (listOf(first, c, input)?.has(key) && !listOf(second, c, input)?.has(key)) files.add(v)
      }
    }
  }
  if (nodes.size) return `The second server has no ${[...nodes].join(', ')} node, which this sweep needs. Look at its log to see why it was not loaded.`
  if (files.size) {
    return `The app's own server lists ${[...files].map((f) => `"${f}"`).join(', ')}, but the second server does not, so the sweep cannot run on both cards.`
  }
  return null
}

/** Whether a saved record is a sound sweep on two cards: two different cards that share out every page, each page once. */
export function twoCardRecordReadable(request: Record<string, unknown>, job: GridJob): boolean {
  const t = recOf(request.twoGpus)
  const lanes: unknown = job.lanes
  if (!isCard(t.first) || !isCard(t.second) || t.first.index === t.second.index) return false
  if (!Array.isArray(lanes) || lanes.length !== 2) return false
  const cards = [t.first, t.second]
  const seen = new Set<number>()
  let total = 0
  for (const [i, l] of lanes.entries()) {
    if (!isRec(l) || !isCard(l.card) || !sameCard(l.card, cards[i]) || typeof l.status !== 'string' || !Array.isArray(l.pages) || l.pages.length === 0) return false
    for (const p of l.pages as unknown[]) {
      if (typeof p !== 'number') return false
      seen.add(p)
      total++
    }
  }
  const pages = pageCountOf(request)
  return total === pages && seen.size === pages && [...seen].every((p) => Number.isInteger(p) && p >= 0 && p < pages)
}
