import { CLEAR_LEAD, counted, MAX_REFERENCES, verdict, type ColumnScore, type LikenessResult, type Person, type PictureScore, type ScorerState } from '@shared/likeness'
import type { TestRun } from '@shared/types'
import { splitFile } from './format'

// Text and small rules of the likeness scores on the Test page and on the grid picture. The rules that decide the
// answer are in src/shared/likeness.ts (verdict); this turns them into sentences.

/** A score as shown: one decimal, '-' when it could not be measured. */
export function fmtScore(n: number | null | undefined): string {
  return n === null || n === undefined || !Number.isFinite(n) ? '-' : n.toFixed(1)
}

/** A score without the decimal, for the small line under a picture. */
function fmtWhole(n: number | null): string {
  return n === null || !Number.isFinite(n) ? '-' : String(Math.round(n))
}

function colName(run: TestRun, i: number): string {
  return run.cols[i] ?? `column ${i + 1}`
}

export interface AnswerText {
  /** The answer in one line. */
  line: string
  /** Set when the averages differ clearly and it is still too close: why that is. */
  why: string | null
  /** Set when the body scores were left out: that, why, and what helps. */
  facesOnly: string | null
  /** Set when too few pictures were compared. */
  weak: string | null
  /** Set when the second face scorer ranks another column first. */
  warning: string | null
}

/** "a", "a and b", "a, b and c", "a, b, c and 2 more": at most three names. */
export function nameList(names: string[]): string {
  if (names.length <= 1) return names[0] ?? ''
  if (names.length === 2) return `${names[0]} and ${names[1]}`
  if (names.length === 3) return `${names[0]}, ${names[1]} and ${names[2]}`
  return `${names.slice(0, 3).join(', ')} and ${names.length - 3} more`
}

const FACES_ONLY_NOTE =
  'Only the faces count here: the body scores are near 0 in every column with the LoRA. The pictures probably differ from the body photos in clothing or framing. Body photos that look more like the pictures make the body count again.'

/** The answer of a scored test, as sentences. */
export function answerText(run: TestRun, r: LikenessResult): AnswerText {
  const v = verdict(run, r)
  let line: string
  if (v.kind === 'best') line = `Best: ${colName(run, v.columns[0])}, by ${fmtScore(v.lead)} points`
  else if (v.kind === 'tie') line = `Too close to call: ${nameList(v.columns.map((c) => colName(run, c)))}`
  else line = v.columns.length === 1 ? 'Only one column could be scored' : 'No picture could be scored'
  return {
    line,
    why:
      v.kind === 'tie' && v.lead !== null && v.lead >= CLEAR_LEAD
        ? `${colName(run, v.columns[0])} has the better average, but it does not win most of the direct comparisons (same prompt and seed).`
        : null,
    facesOnly: counted(run, r).facesOnly ? FACES_ONLY_NOTE : null,
    weak: v.kind !== 'none' && v.weak ? 'Weak result: too few pictures to rely on.' : null,
    warning:
      v.disagrees !== null
        ? `The second face scorer prefers ${colName(run, v.disagrees)}. The LoRA may only please the first one: look at the pictures yourself.`
        : null
  }
}

/** The answer as one line for the header band of the grid picture. */
export function answerHeaderLine(run: TestRun, r: LikenessResult): string {
  const a = answerText(run, r)
  const parts = [a.line]
  if (a.facesOnly) parts.push('Faces only')
  return a.weak ? `${parts.join('. ')}. ${a.weak}` : parts.join('. ')
}

export const OVERCOOK_NOTE = 'A high score can also come from an overcooked LoRA. Your own eye decides.'

export function zeroPointText(r: LikenessResult): string {
  return r.zeroPoint === 'baseline' ? "0 is this test's own pictures without the LoRA" : "0 is the Trainer's usual stranger"
}

export function referencesText(r: LikenessResult, person: Person): string {
  const f = r.references
  const parts = [`Compared with ${person.name}: ${f.faceUsed} of ${f.faceFound} face photos`]
  if (f.bodyFound > 0) parts.push(`${f.bodyUsed} of ${f.bodyFound} body photos`)
  return `${parts.join(', ')}.`
}

export interface TableRow {
  key: string
  label: string
  values: string[]
}

/** The score table: one row per measure, one value per column. */
export function scoreRows(run: TestRun, scored: LikenessResult): TableRow[] {
  const { result: r, facesOnly } = counted(run, scored)
  const cols: ColumnScore[] = r.columns
  const rows: TableRow[] = [
    { key: 'overall', label: facesOnly ? 'Overall (faces only)' : 'Overall', values: cols.map((c) => fmtScore(c.overall)) },
    { key: 'face', label: 'Face', values: cols.map((c) => fmtScore(c.face)) }
  ]
  if (r.secondFace) rows.push({ key: 'second', label: 'Second face', values: cols.map((c) => fmtScore(c.secondFace)) })
  rows.push(
    { key: 'body', label: facesOnly ? 'Body (not counted)' : 'Body', values: cols.map((c) => fmtScore(c.body)) },
    { key: 'faces', label: 'Faces', values: cols.map((c) => `${c.withFace}/${c.pictures}`) },
    { key: 'range', label: 'Range', values: cols.map((c) => (c.min === null || c.max === null ? '-' : `${fmtScore(c.min)} to ${fmtScore(c.max)}`)) }
  )
  return rows
}

/** Longest first: what to write under a picture, so the caller can take the first that fits. */
export function scoreLineOptions(s: PictureScore | null, secondFace: boolean): string[] {
  if (!s) return []
  const noFace = s.face === null && s.faceNote === 'no face'
  const lead = noFace ? 'no face' : fmtWhole(s.overall)
  const face = secondFace ? `${fmtWhole(s.face)} / ${fmtWhole(s.secondFace)}` : fmtWhole(s.face)
  const out: string[] = []
  if (noFace) {
    if (s.body !== null) out.push(`${lead}  body ${fmtWhole(s.body)}`)
    out.push(lead)
    return out
  }
  const withBody = s.body !== null ? `  body ${fmtWhole(s.body)}` : ''
  // one decimal under the picture is kept for the overall: the cell says what the table says
  const overall = s.overall === null ? '-' : s.overall.toFixed(1)
  out.push(`${overall}  face ${face}${withBody}`)
  if (withBody) out.push(`${overall}  face ${face}`)
  if (secondFace) out.push(`${overall}  face ${fmtWhole(s.face)}`)
  out.push(overall)
  return out
}

/** The average under a column label, longest first. */
export function columnAverageOptions(c: ColumnScore | undefined): string[] {
  if (!c || c.overall === null) return c ? ['no score'] : []
  return [`average ${c.overall.toFixed(1)}`, `avg ${c.overall.toFixed(1)}`, c.overall.toFixed(1)]
}

/** Whether a scored grid can use these scores (they must fit the test). */
export function scoresFit(run: TestRun, r: LikenessResult | null | undefined): r is LikenessResult {
  return !!r && r.cells.length === run.cells.length && r.columns.length === run.cols.length
}

export type BlockerInput = { on: boolean; person: Person | null }

/** The sentence that stops Run test because of the likeness switch, or null. */
export function likenessBlocker(input: BlockerInput): string | null {
  if (input.on && !input.person) return 'Choose who to compare with, or switch off Score likeness.'
  return null
}

/** What the card says about the scorer, apart from the switch. */
export interface ScorerView {
  /** The switch can be turned on. */
  canScore: boolean
  /** A sentence under the switch (the reason, or what is missing), or null. */
  note: string | null
  /** A Download button with this label, or null. */
  download: string | null
  /** The second face scorer is missing (scoring still works with one). */
  secondMissing: boolean
}

export function scorerView(s: ScorerState | null): ScorerView {
  if (!s) return { canScore: false, note: 'Checking the scoring tools', download: null, secondMissing: false }
  if (s.state === 'unavailable') return { canScore: false, note: s.reason.endsWith('.') ? s.reason : `${s.reason}.`, download: null, secondMissing: false }
  if (s.state === 'needs-models') {
    return {
      canScore: false,
      note: 'The scoring models are not downloaded yet.',
      download: `Download (${Math.max(1, Math.round(s.missingMB))} MB)`,
      secondMissing: false
    }
  }
  return {
    canScore: true,
    note: s.secondFace ? null : 'The second face scorer is not downloaded. Scoring still works with one.',
    download: s.secondFace ? null : `Download (${Math.max(1, Math.round(s.missingMB))} MB)`,
    secondMissing: !s.secondFace
  }
}

export const REFERENCE_HELP = `8 to 20 clear photos work best. Body scores need photos from the head to at least mid-thigh, in clothing like the test pictures'. From a folder with more than ${MAX_REFERENCES} photos, ${MAX_REFERENCES} evenly spread ones are used. The photos stay where they are: only their paths are remembered.`

/** Why a person cannot be saved, or null. */
export function personProblem(name: string, photos: string[], bodyPhotos: string[]): string | null {
  const n = name.trim()
  if (n.length < 1) return 'Give the person a name.'
  if (n.length > 60) return 'The name can have at most 60 characters.'
  if (photos.length < 1) return 'Add at least one picture or folder of photos.'
  if (photos.length > 100) return 'At most 100 pictures or folders.'
  if (bodyPhotos.length > 100) return 'At most 100 body pictures or folders.'
  return null
}

/** File name of a path, for the list; the full path goes in the title. */
export function pathName(p: string): string {
  const name = splitFile(p.replace(/[\\/]+$/, '')).name
  return name || p
}

/** Adds paths without repeating one. */
export function addPaths(list: string[], added: string[]): string[] {
  const out = [...list]
  for (const p of added) if (!out.includes(p)) out.push(p)
  return out
}
