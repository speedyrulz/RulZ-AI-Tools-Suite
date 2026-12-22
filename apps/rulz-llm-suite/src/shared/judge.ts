// Judge model (0.76.0): a model of your choice reads two answers to the same task and says which is better, for the chat
// compare and the writing benchmark. Its verdicts are kept beside your votes, never in place of them, and get their own
// scoreboard. Types and pure logic shared by main (which runs the judge) and the renderer (which keeps the verdicts).
import type { WireMessage } from './types'

/** A verdict in candidate terms: 'a' = the candidate set up as a won. */
export type JudgeWinner = 'a' | 'b' | 'tie'

export interface JudgeVerdict {
  winner: JudgeWinner
  /** The judge's reason, in a sentence or two (cut to JUDGE_REASON_MAX). */
  reason: string
  /** The judge model's name. */
  model: string
  /** ISO time the verdict came; judge scoreboards count verdicts in this order. */
  at: string
  /**
   * Judged in both orders: true when the judge picked the same side both times. False: it changed its mind when the order
   * was swapped, and the verdict is a tie. Absent: judged once.
   */
  consistent?: boolean
}

export const JUDGE_REASON_MAX = 600
export const JUDGE_CRITERIA_MAX = 2000
export const JUDGE_MAX_ITEMS = 2000

export const DEFAULT_JUDGE_CRITERIA =
  'Which response does the task better? Judge accuracy, helpfulness and how well it follows the instructions; for writing, also prose quality, voice and vividness. Length is not quality.'

/** One pair to judge: the task and the two answers, in candidate order. `key` is the turn id (compare) or pair id (benchmark). */
export interface JudgeItem {
  key: string
  task: string
  a: string
  b: string
}

export type JudgeSource = 'compare' | 'wbench'

export interface JudgeJob {
  source: JudgeSource
  /** The compare session id or the benchmark run id. */
  sourceId: string
  modelId: string
  criteria: string
  /** Ask twice with the answers swapped; a judge that changes its mind gives a tie. Doubles the time. */
  bothOrders: boolean
  items: JudgeItem[]
}

export interface JudgeProgress {
  jobId: string
  source: JudgeSource
  sourceId: string
  done: number
  total: number
  /** What it is doing or waiting for; null when nothing to say. */
  note: string | null
  /** Set when the job has ended: 'done', 'stopped' or the error that ended it. */
  ended?: 'done' | 'stopped' | { error: string }
}

export interface JudgeVerdictEvent {
  jobId: string
  source: JudgeSource
  sourceId: string
  key: string
  verdict: JudgeVerdict
}

export interface JudgeIpcInvoke {
  /** Starts judging; returns the job id. One job per source id at a time. */
  'judge:start': (job: JudgeJob) => string
  'judge:stop': (jobId: string) => void
  /** The jobs running now (a window opened later picks them up). */
  'judge:active': () => JudgeProgress[]
}

export interface JudgeIpcEvents {
  'judge:progress': JudgeProgress
  'judge:verdict': JudgeVerdictEvent
}

/** Cuts a long answer for the judge: the start and the end, with a note in between. */
export function clipForJudge(text: string, max = 12000): string {
  if (text.length <= max) return text
  const half = Math.floor((max - 40) / 2)
  return `${text.slice(0, half)}\n\n[... ${(text.length - 2 * half).toLocaleString()} characters left out ...]\n\n${text.slice(-half)}`
}

/** The messages that ask the judge for a verdict. `first`/`second` are the answers in the order shown. */
export function judgeMessages(task: string, first: string, second: string, criteria: string): WireMessage[] {
  const system =
    'You are a fair, strict judge comparing two responses to the same task. Read both fully. Do not let their order or length sway you. ' +
    'Answer with JSON only, no other text: {"reason": "<one or two sentences>", "winner": "1" | "2" | "tie"}.'
  const user =
    `${criteria.trim() || DEFAULT_JUDGE_CRITERIA}\n\n` +
    `<task>\n${clipForJudge(task, 8000)}\n</task>\n\n<response_1>\n${clipForJudge(first)}\n</response_1>\n\n<response_2>\n${clipForJudge(second)}\n</response_2>`
  return [
    { role: 'system', content: system },
    { role: 'user', content: user }
  ]
}

/** Thinking a model wrote inline, taken off so only the answer is read. */
function stripThinking(text: string): string {
  return text.replace(/<think>[\s\S]*?<\/think>/g, '').replace(/^[\s\S]*<\/think>/, '').trim()
}

/** The JSON object that starts at `start`, as text: braces inside its strings do not count. Null when it never closes. */
function objectAt(text: string, start: number): string | null {
  let depth = 0
  let quoted = false
  for (let i = start; i < text.length; i++) {
    const c = text[i]
    if (quoted) {
      if (c === '\\') i++
      else if (c === '"') quoted = false
    } else if (c === '"') quoted = true
    else if (c === '{') depth++
    else if (c === '}' && --depth === 0) return text.slice(start, i + 1)
  }
  return null
}

/** The judge's answer read: which shown response won ('1', '2' or 'tie') and why. Null when it gave no verdict. */
export function parseJudgeAnswer(raw: string): { pick: '1' | '2' | 'tie'; reason: string } | null {
  const text = stripThinking(raw)
  const norm = (v: unknown): '1' | '2' | 'tie' | null => {
    const s = String(v ?? '').trim().toLowerCase().replace(/^response[\s_]*/, '')
    return s === '1' || s === 'a' || s === 'first' ? '1' : s === '2' || s === 'b' || s === 'second' ? '2' : s === 'tie' || s === 'draw' || s === 'equal' ? 'tie' : null
  }
  const cut = (r: string): string => r.replace(/\s+/g, ' ').trim().slice(0, JUDGE_REASON_MAX)
  // The last JSON object in the text that has a winner.
  for (let at = text.lastIndexOf('{'); at >= 0; at = at > 0 ? text.lastIndexOf('{', at - 1) : -1) {
    const o = objectAt(text, at)
    if (!o) continue
    try {
      const j = JSON.parse(o) as { winner?: unknown; reason?: unknown }
      const pick = norm(j.winner)
      if (pick) return { pick, reason: cut(typeof j.reason === 'string' ? j.reason : '') }
    } catch {
      // not JSON: try the next one
    }
  }
  // No whole JSON: a "winner" field with a verdict first, then the first sentence that names the winner.
  const fields = [...text.matchAll(/"winner"\s*:\s*"([^"]*)"/gi)].reverse()
  const named = [...text.matchAll(/winner\W{0,4}(?:is\s+)?(?:a\s+(?=tie\b|draw\b))?(?:response[\s_]*)?(1|2|tie|draw|a|b)\b/gi)]
  for (const m of [...fields, ...named]) {
    // "The winner is a close call": an article, not response A. No article stands before "because" and the like.
    const after = text.slice(m.index + m[0].length)
    if (/winner\W+(?:is\s+)?a$/.test(m[0]) && !/[:=]/.test(m[0]) && /^\s+(?!(?:because|since|as|due|by|over|and|but|thanks)(?![\w-]))\w/i.test(after)) continue
    const pick = norm(m[1])
    if (pick) return { pick, reason: cut(text.replace(m[0], '')) }
  }
  return null
}

/** The shown pick in candidate terms: `swapped` = candidate b was shown first. */
export function winnerOf(pick: '1' | '2' | 'tie', swapped: boolean): JudgeWinner {
  if (pick === 'tie') return 'tie'
  return (pick === '1') !== swapped ? 'a' : 'b'
}

/** Two verdicts of the same pair (one in each order) as one: the same winner both times, else a tie. */
export function combineOrders(first: { winner: JudgeWinner; reason: string }, second: { winner: JudgeWinner; reason: string }): { winner: JudgeWinner; reason: string; consistent: boolean } {
  if (first.winner === second.winner) return { winner: first.winner, reason: first.reason, consistent: true }
  return { winner: 'tie', reason: `Changed its mind when the order was swapped. First: ${first.reason || first.winner}`.slice(0, JUDGE_REASON_MAX), consistent: false }
}

/** A stored verdict checked; null when it is not one (it is then dropped, never the whole file). */
export function cleanVerdict(v: unknown): JudgeVerdict | null {
  if (!v || typeof v !== 'object' || Array.isArray(v)) return null
  const o = v as Record<string, unknown>
  if (o.winner !== 'a' && o.winner !== 'b' && o.winner !== 'tie') return null
  if (typeof o.reason !== 'string' || typeof o.model !== 'string' || typeof o.at !== 'string') return null
  return { winner: o.winner, reason: o.reason.slice(0, JUDGE_REASON_MAX), model: o.model, at: o.at, ...(typeof o.consistent === 'boolean' ? { consistent: o.consistent } : {}) }
}

/** How often the judge agreed with you, over the pairs both of you decided (a skip is left out). */
export function agreement(pairs: { vote: string | null; judge?: JudgeVerdict | null }[]): { both: number; agree: number } {
  let both = 0
  let agree = 0
  for (const p of pairs) {
    if (!p.judge || !p.vote || p.vote === 'skip') continue
    both++
    if (p.vote === p.judge.winner) agree++
  }
  return { both, agree }
}

/** A job checked and cut to the limits. */
export function cleanJob(raw: unknown): JudgeJob {
  const j = (raw ?? {}) as Partial<JudgeJob>
  if (j.source !== 'compare' && j.source !== 'wbench') throw new Error('That judge job is not valid.')
  if (typeof j.sourceId !== 'string' || !/^[A-Za-z0-9_-]{1,64}$/.test(j.sourceId)) throw new Error('That judge job is not valid.')
  if (typeof j.modelId !== 'string' || !j.modelId) throw new Error('Pick a judge model.')
  if (!Array.isArray(j.items) || !j.items.length) throw new Error('There is nothing to judge yet.')
  if (j.items.length > JUDGE_MAX_ITEMS) throw new Error(`At most ${JUDGE_MAX_ITEMS.toLocaleString()} pairs per job.`)
  const items: JudgeItem[] = j.items.map((i) => {
    if (!i || typeof i.key !== 'string' || typeof i.task !== 'string' || typeof i.a !== 'string' || typeof i.b !== 'string') throw new Error('That judge job is not valid.')
    return { key: i.key, task: i.task, a: i.a, b: i.b }
  })
  return {
    source: j.source,
    sourceId: j.sourceId,
    modelId: j.modelId,
    criteria: typeof j.criteria === 'string' ? j.criteria.slice(0, JUDGE_CRITERIA_MAX) : '',
    bothOrders: j.bothOrders === true,
    items
  }
}
