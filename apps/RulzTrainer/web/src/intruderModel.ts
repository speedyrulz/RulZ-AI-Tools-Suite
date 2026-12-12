// Intruder reduction on Compare's Test LoRAs (parity release, slice A), as plain functions (tested): the server's
// answers, the run and file picked first, and the hand-off that fills the tester's form with the original and the new
// files (the classic it_apply_prefill). docs/new-ui-contract.md, "Parity release: Intruder reduction".
import type { Group, Kind, OptFile, PanelState, PickRow, PromptRow, TestOptions } from './testsModel'
import { KINDS, PC } from './testsModel'

export interface ItFile { key: string; label: string; name: string }
export interface ItRunOption { key: string; label: string; files: ItFile[] }
export interface ItDevice { id: string; label: string; busy: string | null }
export interface ItRun {
  id: string
  state: string
  word: string
  progress: number
  line: string
  eta: string
  active: boolean
  can_stop: boolean
  error: string | null
  done: string[]
  can_test: boolean
  file: string | null
  lambdas: number[]
  device: string | null
}
export interface ItState {
  available: boolean
  local: boolean
  target: string
  explain: string
  remote_hint: string
  defaults: { lambdas: string; top_k: string; threshold: string; lowrank: boolean; device: string }
  runs: ItRunOption[]
  devices: ItDevice[]
  live: string | null
  run: ItRun | null
}
export interface Handoff {
  error: string | null
  option: string | null
  picks: { key: string; label: string }[]
  strengths: string
  prompts: { text: string; kind: string }[]
}

export const BASE = '/api/v1/intruders'
/** The classic it_apply_prefill's refusal when Run on is an instance. */
export const PC_FIRST = 'Set Run on to This PC first: these files are on this PC.'
/** The classic it_prefill's refusal when a new file is not listed. */
export const NOT_LISTED = 'The new files are not in the run\'s folder, so the tester cannot list them.'
/** The classic hand-off's note, with the new panel's button name. */
export const FILLED = 'The tester\'s form is filled: the original and the new files at strength 1.0, a face and a body prompt. Press Start when ready.'
/** The hand-off's read of the tester's options failed: nothing was filled in (the error follows). */
export const HAND_READ_FAILED = 'The new files could not be listed, so the form was not filled in:'
/** Run on changed while the hand-off waited for the options. */
export const HAND_TARGET_CHANGED = 'Run on changed before the new files were listed, so the form was not filled in. Press Test in LoRA tester again.'
export const NOT_HERE ='Intruder reduction is not available here.'

export function stateUrl(target: string, run: string | null): string {
  const q = [`target=${encodeURIComponent(target)}`]
  if (run) q.push(`reduction=${encodeURIComponent(run)}`)
  return `${BASE}?${q.join('&')}`
}

/** "run:abc::a.safetensors" -> "run:abc" (the run option a file key belongs to). */
export function optionOf(key: string): string {
  const at = key.lastIndexOf('::')
  return at < 0 ? key : key.slice(0, at)
}

/** The run and file the form starts with: the first of the tester's picked files (`keys`, in order) that the section lists, else nothing. */
export function firstPick(runs: ItRunOption[], keys: string[]): { run: string; file: string } {
  for (const k of keys) {
    const r = runs.find((x) => x.key === optionOf(k))
    if (r && r.files.some((f) => f.key === k)) return { run: r.key, file: k }
  }
  return { run: '', file: '' }
}

/** The file of a run kept when the run list changes: the same one while it is there, else the run's first. */
export function keepFile(runs: ItRunOption[], run: string, file: string): string {
  const r = runs.find((x) => x.key === run)
  if (!r) return ''
  return r.files.some((f) => f.key === file) ? file : (r.files[0]?.key ?? '')
}

export const pct = (run: ItRun | null): number => Math.round(Math.max(0, Math.min(1, run?.progress ?? 0)) * 100)

/** Whether the panel asks again soon: a run going (the classic 2 s timer) or the section open. */
export const pollMs = (open: boolean, run: ItRun | null): number | null => (run?.active ? 2000 : open ? 5000 : null)

/** The start body (the fields as typed: the server checks them in the classic words). */
export function startBody(f: { target: string; file: string; lambdas: string; top_k: string; threshold: string; lowrank: boolean; device: string }): Record<string, unknown> {
  return { confirm: true, target: f.target, file: f.file, lambdas: f.lambdas, top_k: f.top_k, threshold: f.threshold, lowrank: f.lowrank, device: f.device || 'cpu' }
}

/** Fill the tester's form with a hand-off (the classic it_apply_prefill): the picks are replaced by the original and the new
 * files, the soups and ticks cleared, the prompts replaced, the strengths "1.0". The files must be in the options just read
 * (a Compare run's group, else the run added from "another run"). A refusal text instead when Run on is not This PC, the
 * server named one, or a file is not listed. */
export function applyHandoff(s: PanelState, o: TestOptions, h: Handoff): { state: PanelState } | { refusal: string } {
  if (h.error) return { refusal: h.error }
  if (s.target !== PC || o.target !== PC) return { refusal: PC_FIRST }
  if (h.picks.length < 2) return { refusal: NOT_LISTED }
  const usable = (files: OptFile[] | null | undefined, key: string) => !!files?.some((f) => f.key === key && !f.unavailable)
  let extras = s.extras.filter((g) => !g.loading)
  let uid = s.uid
  const rows: PickRow[] = []
  for (const p of h.picks) {
    let group = o.runs.find((r) => r.ok && usable(r.files, p.key))?.id
    if (!group) group = extras.find((g) => g.ok && usable(g.files, p.key))?.id
    if (!group) {
      const other = o.others.find((x) => x.key === optionOf(p.key) && !x.reason && usable(x.files, p.key))
      if (other) {
        const g: Group = { id: other.key, label: other.label, slot: null, ok: true, reason: null, files: other.files ?? [], extra: true, job: other.job }
        extras = [...extras, g]
        group = g.id
      }
    }
    if (!group) return { refusal: NOT_LISTED }
    if (rows.some((r) => r.key === p.key)) continue
    rows.push({ uid: uid++, group, key: p.key })
  }
  const prompts: PromptRow[] = h.prompts.map((p) => ({ uid: uid++, text: p.text, kind: (KINDS as string[]).includes(p.kind) ? (p.kind as Kind) : 'both' }))
  return { state: { ...s, rows, extras, soups: [], ticks: [], prompts, strengths: h.strengths || '1.0', uid } }
}
