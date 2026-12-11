// Guided writing 0.59.0, desktop: the pure rules behind the Act guide and Canon rules screens (editor rows, what is valid,
// what changed on another screen, the Plan chapters dialog with a guide, the chapter menu's Act choice). No IPC and no
// React, so the stores and the tests share them. Design: docs/guided-writing-design.md, section 14.
import type { NovelOutline } from '@shared/novel'
import {
  GUIDED_ACT_LIMITS,
  GUIDED_ACT_RENAME_SWAP_MESSAGE,
  GUIDED_STALE_CHECK_MESSAGE,
  canonRulesFromText,
  canonRulesOf,
  canonRulesProblem,
  canonRulesText,
  guidedActSumMessage,
  type GuidedActGuide,
  type GuidedActProposal,
  type GuidedActSplit,
  type GuidedActsApplyRequest,
  type GuidedPlanFile,
  type GuidedSetup
} from '@shared/guided'
import {
  actGroups,
  actGuideOf,
  actGuideProblem,
  actIndexOf,
  actRenameClash,
  actRenames,
  actsCanonHash,
  authorPlanCheck,
  cleanActGuide,
  matchActCounts,
  sameActGuide,
  storySize,
  storyCheckStale,
  type AuthorPlanCheck,
  type GuidedActGroup
} from '@shared/guidedPlan'

/**
 * Whether a checklist row is the open one. `current` is the template of the open list or wizard (null when neither is
 * open). An item with no template (Canon rules, Act guide, Chapter guide, Write) is never open just because `current` is
 * null too: that was the 0.59.0 bug where both new items looked current whenever no list or wizard was open.
 */
export function itemIsActive(item: { id: string; template: string | null }, paneKind: string | null, current: string | null): boolean {
  if (item.id === 'chapterGuide') return paneKind === 'chapters'
  if (item.id === 'canonRules') return paneKind === 'canon'
  if (item.id === 'actGuide') return paneKind === 'acts'
  if (item.id === 'write') return paneKind === 'ready' || paneKind === 'write' || paneKind === 'scene'
  return item.template !== null && current === item.template
}

// ---------------------------------------------------------------------------------------------
// Canon rules: one text area, one rule per line
// ---------------------------------------------------------------------------------------------

export const CANON_HINT = 'One rule per line. Guided planning and writing will be asked to follow every rule.'
export const CANON_PLACEHOLDER = 'Magic always costs blood.'
export const CANON_CHANGED_ELSEWHERE = 'The canon rules were changed on another screen. Your text is kept; press Use these to take theirs instead.'

/** What the author typed in the Canon rules text area, and the saved rules it started from (to notice a change elsewhere). */
export interface CanonDraft {
  text: string
  base: string[]
}

export const sameRules = (a: readonly string[], b: readonly string[]): boolean => a.length === b.length && a.every((r, i) => r === b[i])

export interface CanonView {
  text: string
  rules: string[]
  /** The sentence under the field (Save is off while it shows), else null. */
  problem: string | null
  /** The rules differ from the saved ones: Save is offered. */
  dirty: boolean
  /** Typed text, and the saved rules are not the ones it started from. */
  changedElsewhere: boolean
}

/** What the pane shows: the typed draft if there is one, else the saved rules. */
export function canonView(draft: CanonDraft | null, setup: Pick<GuidedSetup, 'canonRules'> | null | undefined): CanonView {
  const saved = canonRulesOf(setup)
  const text = draft ? draft.text : canonRulesText(saved)
  const rules = canonRulesFromText(text)
  const dirty = !sameRules(rules, saved)
  return { text, rules, problem: canonRulesProblem(rules), dirty, changedElsewhere: !!draft && dirty && !sameRules(draft.base, saved) }
}

/** The setup patch Save sends: the rules, or null to remove them (no rules = no key). */
export function canonPatch(rules: readonly string[]): { canonRules: string[] | null } {
  return { canonRules: rules.length > 0 ? [...rules] : null }
}

// ---------------------------------------------------------------------------------------------
// The act editor (a suggestion's, and the accepted guide's)
// ---------------------------------------------------------------------------------------------

export const ACT_TEXT = {
  emptyGuide: "Optional. Plan the story's major acts before planning chapters.",
  suggest: 'Suggest acts',
  suggested: 'Suggested acts',
  none: 'No act suggestion yet.',
  accept: 'Accept',
  redo: 'Redo with a note',
  redoQuestion: 'What should change?',
  discard: 'Discard',
  actName: 'Act name',
  whatHappens: 'What happens',
  perAct: 'Chapters per act',
  chapters: 'Chapters',
  model: 'Let the model decide',
  modelHint: "The model divides the story's chapters among the acts.",
  author: 'Set the counts myself',
  authorHint: "Counts include chapters you already have and must add up to the story's chapter count.",
  remove: 'Remove the act guide',
  other: 'Other chapters',
  actMenu: 'Act…',
  matchCounts: 'Match the counts to the chapters',
  redoNeedsNote: 'Say what should change about the acts.'
} as const

export const useSumText = (sum: number): string => `Use ${sum} chapters`
export const haveOfCountText = (have: number, count: number): string => `${have} of ${count} chapters`

export interface ActRow {
  /** React key; not stored. An act that exists keeps its id as its key (so a re-read editor has the same keys); an added one gets a new one. */
  key: string
  /** The act's id, or "" for an act the author added. */
  id: string
  name: string
  summary: string
  /** Typed count (author split); never clamped. */
  chapters: string
}

export interface ActEditor {
  split: GuidedActSplit
  rows: ActRow[]
}

let rowSeq = 0
const newRowKey = (): string => `row-${++rowSeq}`

/** The accepted guide as editor rows. */
export function editorOfGuide(guide: GuidedActGuide): ActEditor {
  return {
    split: guide.split,
    rows: guide.list.map((a) => ({ key: a.id, id: a.id, name: a.name, summary: a.summary, chapters: guide.split === 'author' && a.chapters !== null ? String(a.chapters) : '' }))
  }
}

/** A suggestion as editor rows: the split of the accepted guide if there is one, else the model decides. */
export function editorOfProposal(p: GuidedActProposal, current: GuidedActGuide | null): ActEditor {
  const split = current?.split ?? 'model'
  return { split, rows: p.acts.map((a) => ({ key: a.id, id: a.id, name: a.name, summary: a.summary, chapters: '' })) }
}

export function addAct(e: ActEditor): ActEditor {
  if (e.rows.length >= GUIDED_ACT_LIMITS.acts) return e
  return { ...e, rows: [...e.rows, { key: newRowKey(), id: '', name: '', summary: '', chapters: '' }] }
}

export function removeAct(e: ActEditor, key: string): ActEditor {
  return e.rows.some((r) => r.key === key) ? { ...e, rows: e.rows.filter((r) => r.key !== key) } : e
}

export function moveAct(e: ActEditor, key: string, dir: -1 | 1): ActEditor {
  const i = e.rows.findIndex((r) => r.key === key)
  const to = i + dir
  if (i < 0 || to < 0 || to >= e.rows.length) return e
  const rows = [...e.rows]
  ;[rows[i], rows[to]] = [rows[to], rows[i]]
  return { ...e, rows }
}

export function editAct(e: ActEditor, key: string, patch: Partial<Pick<ActRow, 'name' | 'summary' | 'chapters'>>): ActEditor {
  return { ...e, rows: e.rows.map((r) => (r.key === key ? { ...r, ...patch } : r)) }
}

/**
 * Picks the split. Switching to "Set the counts myself" with no count typed yet starts from an even spread of the story's
 * chapters (at least 1 each), so the author changes numbers instead of typing every one.
 */
export function setSplit(e: ActEditor, split: GuidedActSplit, storyChapters: number): ActEditor {
  if (split === e.split) return e
  if (split === 'author' && e.rows.length > 0 && e.rows.every((r) => r.chapters.trim() === '')) {
    const n = e.rows.length
    const each = Math.max(1, Math.floor(storyChapters / n))
    const extra = Math.max(0, storyChapters - each * n)
    return { split, rows: e.rows.map((r, i) => ({ ...r, chapters: String(Math.min(GUIDED_ACT_LIMITS.chapters, each + (i < extra ? 1 : 0))) })) }
  }
  return { ...e, split }
}

/** The whole number a count field means, or null (never clamped). */
export function countOfText(text: string): number | null {
  const t = text.trim()
  return /^\d+$/.test(t) ? Number(t) : null
}

/** The guide the editor describes (names and summaries trimmed); an unreadable count is null so the validator names it. */
export function guideOfEditor(e: ActEditor): GuidedActGuide {
  return cleanActGuide({
    split: e.split,
    list: e.rows.map((r) => ({ id: r.id, name: r.name, summary: r.summary, chapters: e.split === 'author' ? countOfText(r.chapters) : null }))
  })
}

export interface EditorCheck {
  /** actGuideProblem's sentence (shown under the list; Accept and Save are off while it shows), else null. */
  problem: string | null
  /** author split: the counts added up (an unreadable count counts 0). */
  sum: number | null
  /** author split: guidedActSumMessage(n) when the counts do not add up to the story's chapters (a hint, not a block). */
  sumMessage: string | null
}

/** What is wrong with the editor, as the stored guide's own rules say it. `storyChapters` = the story's chapter count. */
export function editorCheck(e: ActEditor, storyChapters: number): EditorCheck {
  const guide = guideOfEditor(e)
  const problem = actGuideProblem(guide, { newIds: true })
  if (e.split !== 'author') return { problem, sum: null, sumMessage: null }
  const sum = e.rows.reduce((t, r) => t + (countOfText(r.chapters) ?? 0), 0)
  return { problem, sum, sumMessage: sum === storyChapters ? null : guidedActSumMessage(storyChapters) }
}

/** The sentence that keeps Save off for the accepted guide: a limit, or a rename to another renamed act's old name. */
export function guideSaveProblem(basis: GuidedActGuide | null, e: ActEditor): string | null {
  const problem = actGuideProblem(guideOfEditor(e), { newIds: true })
  if (problem) return problem
  return actRenameClash(actRenames(basis, guideOfEditor(e))) ? GUIDED_ACT_RENAME_SWAP_MESSAGE : null
}

/** The editor holds exactly this guide (ids, order, texts, split and counts). */
export function editorMatchesGuide(e: ActEditor, guide: GuidedActGuide | null): boolean {
  if (!guide) return false
  if (e.split !== guide.split || e.rows.length !== guide.list.length) return false
  return e.rows.every((r, i) => {
    const a = guide.list[i]
    return r.id === a.id && r.name.trim() === a.name && r.summary.trim() === a.summary && (guide.split !== 'author' || r.chapters.trim() === String(a.chapters))
  })
}

/** Two editors say the same (row keys are not compared). */
export function sameEditor(a: ActEditor, b: ActEditor): boolean {
  if (a.split !== b.split || a.rows.length !== b.rows.length) return false
  return a.rows.every((r, i) => r.id === b.rows[i].id && r.name === b.rows[i].name && r.summary === b.rows[i].summary && (a.split !== 'author' || r.chapters === b.rows[i].chapters))
}

/** `guided:applyProposal` for an act suggestion: the edited guide (an added act has id ""). */
export function actsApplyRequest(folder: string, proposalId: string, e: ActEditor): GuidedActsApplyRequest {
  return { folder, proposalId, kind: 'acts', guide: guideOfEditor(e) }
}

// ---------------------------------------------------------------------------------------------
// What the Act guide pane shows
// ---------------------------------------------------------------------------------------------

/** An edit of the suggestion, kept for the proposal it was made on. */
export interface ProposalDraft {
  proposalId: string
  editor: ActEditor
}

/** An edit of the accepted guide; `basis` is the guide it was opened from (sent to guided:saveActGuide). */
export interface GuideDraft {
  basis: GuidedActGuide
  editor: ActEditor
}

export interface SuggestionView {
  proposal: GuidedActProposal
  editor: ActEditor
  edited: boolean
}

export function suggestionView(plan: GuidedPlanFile | null | undefined, draft: ProposalDraft | null, proposal: GuidedActProposal | null): SuggestionView | null {
  if (!proposal) return null
  const original = editorOfProposal(proposal, actGuideOf(plan))
  const editor = draft && draft.proposalId === proposal.id ? draft.editor : original
  return { proposal, editor, edited: !sameEditor(editor, original) }
}

export interface GuideView {
  guide: GuidedActGuide
  editor: ActEditor
  /** The guide the editor started from: what Save and Remove send as `basis`. The stored guide itself when nothing is typed. */
  basis: GuidedActGuide
  /** Typed changes that were not saved. */
  dirty: boolean
  /** The stored guide is no longer the one the typed changes started from. */
  changedElsewhere: boolean
}

export const GUIDE_CHANGED_ELSEWHERE = 'The act guide was changed on another screen. Load the latest guide to keep working, or your changes will not save.'

export function guideView(plan: GuidedPlanFile | null | undefined, draft: GuideDraft | null): GuideView | null {
  const guide = actGuideOf(plan)
  if (!guide) return null
  // A draft with nothing changed follows the stored guide (it is ignored, and its old basis is never sent).
  if (!draft || editorMatchesGuide(draft.editor, draft.basis)) return { guide, editor: editorOfGuide(guide), basis: guide, dirty: false, changedElsewhere: false }
  return { guide, editor: draft.editor, basis: draft.basis, dirty: true, changedElsewhere: !sameActGuide(draft.basis, guide) }
}

/**
 * "Use my edits on the latest guide": a per-field merge of the typed editor (against the guide it started from, `draft.basis`)
 * onto the stored guide. A field the author did not touch follows the latest guide; a typed field is kept. An act removed
 * elsewhere is dropped when untouched, else kept as a new act (id ""); an act added elsewhere is inserted after the nearest
 * earlier act of the latest guide; an act the author deleted stays deleted. The basis becomes the latest guide; nothing is sent.
 */
export function rebaseGuideDraft(draft: GuideDraft, guide: GuidedActGuide): GuideDraft {
  const base = editorOfGuide(draft.basis)
  const latest = editorOfGuide(guide)
  const baseRows = new Map(base.rows.map((r) => [r.id, r]))
  const latestRows = new Map(latest.rows.map((r) => [r.id, r]))
  const typed = draft.editor
  const rows: ActRow[] = []
  for (const r of typed.rows) {
    const b = baseRows.get(r.id)
    const l = latestRows.get(r.id)
    if (r.id === '' || !b) {
      rows.push(r.id !== '' && !l ? { ...r, id: '', key: newRowKey() } : r)
    } else if (l) {
      rows.push({ ...r, name: r.name === b.name ? l.name : r.name, summary: r.summary === b.summary ? l.summary : r.summary, chapters: r.chapters === b.chapters ? l.chapters : r.chapters })
    } else if (r.name !== b.name || r.summary !== b.summary || r.chapters !== b.chapters) {
      rows.push({ ...r, id: '', key: newRowKey() })
    }
  }
  const kept = new Set(rows.map((r) => r.id))
  for (let i = 0; i < latest.rows.length; i++) {
    const l = latest.rows[i]
    if (baseRows.has(l.id) || kept.has(l.id)) continue
    let at = 0
    for (let j = i - 1; j >= 0; j--) {
      const k = rows.findIndex((r) => r.id === latest.rows[j].id)
      if (k >= 0) {
        at = k + 1
        break
      }
    }
    rows.splice(at, 0, l)
    kept.add(l.id)
  }
  return { basis: guide, editor: { split: typed.split === draft.basis.split ? guide.split : typed.split, rows } }
}

/** The leave guard's names for typed act and canon changes that were not saved. */
export function unsavedActsCanonLabels(args: { canon: CanonView | null; guide: GuideView | null; suggestion: SuggestionView | null }): string[] {
  const out: string[] = []
  if (args.canon?.dirty) out.push('Canon rules')
  if (args.guide?.dirty) out.push('Act guide')
  if (args.suggestion?.edited) out.push('Suggested acts')
  return out
}

/** Redo's note: required, up to the planning note limit. */
export function redoNoteProblem(note: string, limit: number): string | null {
  if (note.trim() === '') return ACT_TEXT.redoNeedsNote
  return note.length > limit ? `The note is longer than ${limit.toLocaleString('en-US')} characters.` : null
}

// ---------------------------------------------------------------------------------------------
// Chapter guide: groups under act headings
// ---------------------------------------------------------------------------------------------

export interface ActHeading {
  group: GuidedActGroup
  title: string
  summary: string | null
  /** "{have} of {count} chapters", author split only. */
  count: string | null
}

export function actHeadings(guide: GuidedActGuide, outline: NovelOutline, words: Record<string, number>, started?: ReadonlySet<string>): { headings: ActHeading[]; outOfOrder: boolean } {
  const { groups, outOfOrder } = actGroups(guide, outline, words, started)
  return {
    outOfOrder,
    headings: groups.map((g) => ({
      group: g,
      title: g.act ? g.act.name : ACT_TEXT.other,
      summary: g.act ? g.act.summary : null,
      count: g.act && guide.split === 'author' && g.act.chapters !== null ? haveOfCountText(g.have, g.act.chapters) : null
    }))
  }
}

/** The chapter menu's Act choice: the guide's act names, and the one the chapter's label names now ("" = none). */
export function actChoices(guide: GuidedActGuide, label: string): { names: string[]; current: string; unmatched: string | null } {
  const i = actIndexOf(guide, label)
  return { names: guide.list.map((a) => a.name), current: i >= 0 ? guide.list[i].name : '', unmatched: i < 0 && label.trim() !== '' ? label.trim() : null }
}

/** The dialog's first choice for a chapter whose label names no act: keep the label as it is. */
export const KEEP_LABEL = '\u0000keep'

/** The label to save for a pick in the Act dialog, or null when the pick leaves the chapter as it is. "No act" clears a stray label. */
export function actPickLabel(pick: string, choices: { current: string; unmatched: string | null }): string | null {
  if (pick === KEEP_LABEL) return null
  if (pick === choices.current && choices.unmatched === null) return null
  return pick
}

/** The scene ids the engine counts as started (a version, a submitted round or an approval; a damaged scene too). */
export function startedSceneIds(list: { scenes: Record<string, { started?: boolean; damaged?: string | null }> } | null | undefined): Set<string> {
  const out = new Set<string>()
  for (const [id, s] of Object.entries(list?.scenes ?? {})) if (s.started === true || (s.damaged !== null && s.damaged !== undefined)) out.add(id)
  return out
}

// ---------------------------------------------------------------------------------------------
// Plan chapters with a guide
// ---------------------------------------------------------------------------------------------

export type PlanActsInfo =
  | { mode: 'none' }
  | { mode: 'model'; guide: GuidedActGuide }
  | { mode: 'author'; guide: GuidedActGuide; check: AuthorPlanCheck; storyChapters: number; have: number[] }

export const MODEL_SPLITS_TEXT = 'The model splits the new chapters over the acts.'

/** What the Plan chapters dialog says about the act guide. Without one (or a damaged one): nothing changes. */
export function planActsInfo(
  plan: GuidedPlanFile | null | undefined,
  setup: GuidedSetup | null | undefined,
  outline: NovelOutline | null | undefined,
  words: Record<string, number> | null | undefined,
  started?: ReadonlySet<string>
): PlanActsInfo {
  const guide = actGuideOf(plan)
  if (!guide || !setup || !outline || !words) return { mode: 'none' }
  if (guide.split === 'model') return { mode: 'model', guide }
  const storyChapters = storySize(setup).chapters
  const check = authorPlanCheck(guide, outline, words, storyChapters, started)
  const have = actGroups(guide, outline, words, started).groups.filter((g) => g.act).map((g) => g.have)
  return { mode: 'author', guide, check, storyChapters, have }
}

/** The fix the dialog offers for a refused author plan: "Use {sum} chapters" (the sum is a valid story size) or "Match the counts to the chapters". */
export function planFixOf(check: AuthorPlanCheck): { kind: 'useSum'; sum: number; label: string } | { kind: 'match'; label: string } | null {
  if (check.ok) return null
  if (check.problem === 'overfull') return { kind: 'match', label: ACT_TEXT.matchCounts }
  if (check.problem === 'sum' && check.sum >= 1 && check.sum <= 100) return { kind: 'useSum', sum: check.sum, label: useSumText(check.sum) }
  return null
}

/** "Match the counts to the chapters": the guide to save, with the basis to send. */
export function matchRequestGuide(guide: GuidedActGuide, outline: NovelOutline, words: Record<string, number>, started?: ReadonlySet<string>): GuidedActGuide {
  return matchActCounts(guide, outline, words, started)
}

// ---------------------------------------------------------------------------------------------
// Story check
// ---------------------------------------------------------------------------------------------

/** GUIDED_STALE_CHECK_MESSAGE when the saved Story check was made with another act guide or other rules, else null. */
export function staleCheckMessage(check: { basis?: string } | null | undefined, plan: GuidedPlanFile | null | undefined, setup: Pick<GuidedSetup, 'canonRules'> | null | undefined): string | null {
  if (!check) return null
  return storyCheckStale(check, actGuideOf(plan), canonRulesOf(setup)) ? GUIDED_STALE_CHECK_MESSAGE : null
}

/** What the check's basis would be now (for tests and comparisons). */
export const currentCheckBasis = (plan: GuidedPlanFile | null | undefined, setup: Pick<GuidedSetup, 'canonRules'> | null | undefined): string | undefined => actsCanonHash(actGuideOf(plan), canonRulesOf(setup))
