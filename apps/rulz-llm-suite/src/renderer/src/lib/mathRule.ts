// When a single $ opens a formula. remark-math takes any two dollars in a paragraph, so "costs $20 and that one $100" and
// "$HOME and then $PATH" became formulas and lost their dollars. This is pandoc's rule, with room for "$ x^2 $".
import type { Processor } from 'unified'

const DOLLAR = 36

/** Whether `$body$` followed by the character `next` ('' at the end) is a formula, and not two amounts or shell variables. */
export function isInlineMath(body: string, next: string): boolean {
  // The second dollar starts an amount or a name of its own: "$5-$10", "$HOME/$USER".
  if (/[\dA-Z_]/.test(next)) return false
  // "$n$th" is a formula, "$from/$to" is not.
  if (/[a-z]/.test(next) && !/[\w)}\]]$/.test(body)) return false
  if (!/^\s|\s$/.test(body)) return body !== ''
  // Spaces inside the dollars: only what is clearly LaTeX, so "it costs 5 $ or 6 $" stays text.
  return !/[a-z]/.test(next) && (/[\\^_={}]/.test(body) || /^\s*[A-Za-z]\s*$/.test(body))
}

type State = (code: number | null) => State | undefined
interface Effects {
  enter: (type: string) => unknown
  exit: (type: string) => unknown
  consume: (code: number | null) => undefined
  check: (construct: { tokenize: Tokenize; partial: boolean }, ok: State, nok: State) => State
}
type Tokenize = (this: unknown, effects: Effects, ok: State, nok: State) => State

/** Looks ahead from an opening dollar to the one that would close it. Two or more dollars in a row are not its business. */
const lookAhead: Tokenize = (effects, ok, nok) => {
  let body = ''
  let run = 0
  const open: State = (code) => {
    if (code === DOLLAR && ++run) {
      effects.consume(code)
      return open
    }
    if (run === 1) return inside(code)
    effects.exit('mathRule')
    return ok(code)
  }
  const inside: State = (code) => {
    if (code === null) return nok(code)
    if (code === DOLLAR) {
      run = 0
      return close(code)
    }
    // Line ends, tabs and the spaces after a tab are negative codes.
    body += code < 0 ? ' ' : String.fromCodePoint(code)
    effects.consume(code)
    return inside
  }
  const close: State = (code) => {
    if (code === DOLLAR) {
      run++
      effects.consume(code)
      return close
    }
    if (run !== 1) {
      body += '$'.repeat(run)
      return inside(code)
    }
    effects.exit('mathRule')
    return isInlineMath(body, code === null || code < 0 ? '' : String.fromCodePoint(code)) ? ok(code) : nok(code)
  }
  return (code) => {
    effects.enter('mathRule')
    return open(code)
  }
}

/** Goes right after remark-math in the plugin list: a dollar this rule refuses stays a plain character. */
export function remarkMathRule(this: Processor): void {
  const extensions = (this.data() as { micromarkExtensions?: { text?: Record<number, unknown> }[] }).micromarkExtensions ?? []
  for (const e of extensions) {
    const math = e.text?.[DOLLAR] as { name?: string; tokenize: Tokenize } | undefined
    if (math?.name !== 'mathText') continue
    const tokenize: Tokenize = function (effects, ok, nok) {
      return effects.check({ tokenize: lookAhead, partial: true }, math.tokenize.call(this, effects, ok, nok), nok)
    }
    e.text![DOLLAR] = { ...math, tokenize }
  }
}
