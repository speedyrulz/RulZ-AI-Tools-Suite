// The same as lib/nesting.ts in the desktop app's window. Change both.

/** Lists, quotes, bold and italics inside each other beyond this are shown as plain text: drawing them freezes or blanks the app. */
export const MAX_NESTING = 100

/** Whether something in the text is nested more than MAX_NESTING deep. A looping model writes such text. */
export function nestsTooDeep(text: string): boolean {
  return blocksTooDeep(text) || spanDepth(text) > MAX_NESTING
}

/** Whether one line opens more than MAX_NESTING lists or quotes inside each other ("- - - -" or ">>>>"). */
function blocksTooDeep(text: string): boolean {
  const start = /[ \t]*/y
  const marker = /(?:>|[-*+](?=[ \t\r\n]|$)|\d{1,9}[.)](?=[ \t\r\n]|$))[ \t]*/y
  for (let at = 0; at < text.length; ) {
    const eol = text.indexOf('\n', at)
    const end = eol < 0 ? text.length : eol
    start.lastIndex = at
    let spaces = columns(start.exec(text)![0])
    let markers = 0
    for (marker.lastIndex = start.lastIndex; ; ) {
      const m = marker.exec(text)
      if (!m) break
      markers++
      spaces += columns(m[0])
      // The space after each marker is no indentation; what is left is, at two columns or more a level.
      if (markers + Math.max(0, spaces - markers) / 2 > MAX_NESTING) {
        // Only "- - -" or "* * *" is a dividing line, not a list.
        if (/^(?:-+|\*+)$/.test(text.slice(at, end).replace(/[ \t\r]/g, ''))) break
        return true
      }
    }
    at = end + 1
  }
  return false
}

function columns(s: string): number {
  let n = 0
  for (const c of s) n += c === '\t' ? 4 : c === ' ' ? 1 : 0
  return n
}

const SPACE = /\s/
const SIGN = /[\p{P}\p{S}]/u

/** How far back an end looks for its start, so that marks without an end can't make the check itself slow. */
const LOOK_BACK = 200

/** A run of marks. `left`: how many are not used yet. `pair`: the start or end of a link, picture or strikethrough. */
interface Run {
  mark: string
  left: number
  starts: boolean
  ends: boolean
  pair?: 'start' | 'end'
}

/** The last run this fits, not further back than LOOK_BACK, or -1. */
function lastOf<T>(list: T[], fits: (item: T) => boolean): number {
  for (let i = list.length - 1; i >= Math.max(0, list.length - LOOK_BACK); i--) if (fits(list[i])) return i
  return -1
}

/**
 * How deep bold, italics, strikethrough, links and pictures go inside each other ("*a *a *a b* b* b*"), with the rules
 * of the Markdown parser (micromark), but code and web addresses are read as text, so it can be a little off. Only
 * closed ones count: a mark without its end is shown as it is written and costs next to nothing.
 */
export function spanDepth(text: string): number {
  // An escaped character, an empty line (no span goes on past it), a run of marks, or a bracket.
  const token = /\\[^\n]|\n[ \t\r]*(?=\n)|\*+|_+|~+|[[\]]/g
  let deepest = 0
  let runs: Run[] = []
  for (let m = token.exec(text); m; m = token.exec(text)) {
    const mark = m[0][0]
    if (mark === '\\') continue
    if (mark === '\n') {
      deepest = Math.max(deepest, depth(runs))
      runs = []
      continue
    }
    const left = m[0].length
    const before = text[m.index - 1] ?? ' '
    const after = text[token.lastIndex] ?? ' '
    if (mark === '[') runs.push({ mark, left, starts: true, ends: false })
    else if (mark === ']') runs.push({ mark, left, starts: false, ends: after === '(' || after === '[' })
    // ~~~ starts a code block.
    else if (mark !== '~' || left < 3) {
      // "**_a" starts two spans, my_file_name none. Next to a ~, a * or _ can always do both.
      const starts = (mark !== '~' && after === '~') || (!SPACE.test(after) && (!SIGN.test(after) || SPACE.test(before) || SIGN.test(before)))
      const ends = (mark !== '~' && before === '~') || (!SPACE.test(before) && (!SIGN.test(before) || SPACE.test(after) || SIGN.test(after)))
      const inWord = mark === '_' && starts && ends
      runs.push({ mark, left, starts: inWord ? SIGN.test(before) : starts, ends: inWord ? SIGN.test(after) : ends })
    }
  }
  return Math.max(deepest, depth(runs))
}

/**
 * The depth in one paragraph. The parser matches strikethrough before or after bold and italics, whichever comes first
 * in the text, and the first can cut through the second: the deeper of the two counts.
 */
function depth(runs: Run[]): number {
  return runs.length ? Math.max(depthOf(runs), depthOf(runs.filter((r) => r.mark !== '~'))) : 0
}

function depthOf(all: Run[]): number {
  const runs = all.map((r) => ({ ...r }))
  // Links, pictures and strikethrough come first: bold and italics can't cross their edges.
  const waiting: Run[] = []
  for (const run of runs) {
    if (run.mark === '*' || run.mark === '_') continue
    const at = run.mark === ']' || run.ends ? lastOf(waiting, (o) => (run.mark === ']' ? o.mark === '[' : o.mark === '~' && o.left === run.left)) : -1
    if (at >= 0) {
      if (run.ends) [waiting[at].pair, run.pair] = ['start', 'end']
      waiting.length = at
    } else if (run.starts) waiting.push(run)
  }

  let deepest = 0
  /** What is still open, each with the depth of what it holds so far. */
  const open: { run: Run; inside: number }[] = []
  /** Closes the last span that starts at open[at]; what was opened after it has no end. */
  const close = (at: number, used: number): void => {
    const inside = 1 + open.slice(at).reduce((most, o) => Math.max(most, o.inside), 0)
    deepest = Math.max(deepest, inside)
    open[at].run.left -= used
    open.length = open[at].run.left ? at + 1 : at
    const around = open[open.length - 1]
    if (around) around.inside = Math.max(around.inside, inside)
  }
  for (const run of runs) {
    if (run.pair === 'end') {
      let at = open.length - 1
      while (open[at].run.pair !== 'start') at--
      close(at, open[at].run.left)
      continue
    }
    if (run.pair || run.mark === '*' || run.mark === '_') {
      while (!run.pair && run.ends && run.left) {
        // Bold and italics next to each other: runs that add up to a multiple of three don't match (Markdown's rule).
        const at = lastOf(open, (o) => !!o.run.pair || (o.run.mark === run.mark && !((o.run.ends || run.starts) && run.left % 3 && (o.run.left + run.left) % 3 === 0)))
        if (at < 0 || open[at].run.pair) break
        const used = Math.min(2, run.left, open[at].run.left)
        run.left -= used
        close(at, used)
      }
      if (run.pair || (run.starts && run.left)) open.push({ run, inside: 0 })
    }
  }
  return deepest
}
