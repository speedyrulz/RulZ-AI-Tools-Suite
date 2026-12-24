import { TOKEN_PROBS_MAX, type ChatMessage, type TokenAlt, type TokenProb } from '@shared/types'

/** The text the tokens spell. */
export function joinTokens(tokens: readonly TokenProb[]): string {
  let s = ''
  for (const t of tokens) s += t.t
  return s
}

/**
 * A reply's probabilities after a request that wrote `add` into it. A continued reply (its text ends with the old tokens
 * followed by the new ones) keeps both; anything else keeps the new ones only.
 */
export function mergeTokenProbs(content: string, old: readonly TokenProb[] | undefined, add: readonly TokenProb[] | undefined): TokenProb[] | undefined {
  if (!add?.length) return old?.length && content.endsWith(joinTokens(old)) ? [...old] : undefined
  if (old?.length && content.endsWith(joinTokens(old) + joinTokens(add))) return [...old, ...add].slice(0, TOKEN_PROBS_MAX)
  return [...add]
}

/**
 * Where in `content` the tokens start: the text before them is the part of the reply they do not cover (null when the
 * reply's text does not end with them, as after an edit).
 */
export function tokensStart(content: string, tokens: readonly TokenProb[]): number | null {
  const text = joinTokens(tokens)
  return content.endsWith(text) ? content.length - text.length : null
}

/** The reply's text up to token `index`, then `alt` in its place: what a continuation from that pick starts with. */
export function textWithPick(content: string, tokens: readonly TokenProb[], index: number, alt: string): string | null {
  const start = tokensStart(content, tokens)
  if (start === null || index < 0 || index >= tokens.length) return null
  return content.slice(0, start) + joinTokens(tokens.slice(0, index)) + alt
}

/** The message as it is when the model picks `alt` at token `index`: what a "continue from here" branch starts from. */
export function messageWithPick(m: ChatMessage, index: number, alt: TokenAlt): ChatMessage | null {
  const tokens = m.tokenProbs
  if (!tokens) return null
  const content = textWithPick(m.content, tokens, index, alt.t)
  if (content === null) return null
  const picked = tokens[index]
  const others = [{ t: picked.t, p: picked.p }, ...(picked.alts ?? []).filter((a) => a.t !== alt.t)].sort((a, b) => b.p - a.p)
  const { originalContent: _o, originalIncomplete: _c, rating: _r, stats: _s, error: _e, interrupted: _i, ...rest } = m
  return { ...rest, content, tokenProbs: [...tokens.slice(0, index), { t: alt.t, p: alt.p, alts: others }] }
}

/** Probability bands, likeliest first, for colouring: 0 sure (90 %+), 1 likely (50 %+), 2 unsure (20 %+), 3 a long shot. */
export function probBand(p: number): 0 | 1 | 2 | 3 {
  return p >= 0.9 ? 0 : p >= 0.5 ? 1 : p >= 0.2 ? 2 : 3
}

/** A probability as a short percent ("99.5 %", "42 %", "<0.1 %"). */
export function formatProb(p: number): string {
  const pct = p * 100
  if (pct > 0 && pct < 0.1) return '<0.1 %'
  return `${pct >= 99 && pct < 100 ? pct.toFixed(1) : pct < 10 ? pct.toFixed(1) : Math.round(pct)} %`
}

/** How a token reads in a list: whitespace made visible. */
export function showToken(t: string): string {
  return t.replace(/\n/g, '⏎').replace(/\t/g, '⇥').replace(/^ | $/g, '·') || '∅'
}

/** A reply's token stats: how many tokens were below 50 % and the average probability. */
export function probSummary(tokens: readonly TokenProb[]): { unsure: number; mean: number } {
  if (!tokens.length) return { unsure: 0, mean: 0 }
  let sum = 0
  let unsure = 0
  for (const t of tokens) {
    sum += t.p
    if (t.p < 0.5) unsure++
  }
  return { unsure, mean: sum / tokens.length }
}
