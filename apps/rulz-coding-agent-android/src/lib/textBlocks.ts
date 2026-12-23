// Long texts are shown in blocks: when text is added at the end, only the last block is laid out again.

/** About how long one block of plain text is, in characters. */
const BLOCK_CHARS = 4000

/**
 * Cuts text after line breaks into blocks of at least `size` characters. Joined they are the text again, and adding
 * text at the end changes only the last one. A line is never cut. Each block keeps its last line break: at the end
 * of a block element that adds no empty line, so the blocks look exactly like the whole text.
 */
export function textBlocks(text: string, size = BLOCK_CHARS): string[] {
  const out: string[] = []
  let from = 0
  while (text.length - from > size) {
    const end = text.indexOf('\n', from + size - 1) + 1
    if (!end || end === text.length) break
    out.push(text.slice(from, end))
    from = end
  }
  out.push(text.slice(from))
  return out
}

/** Cuts highlight.js HTML into blocks of `lines` lines. A colour that goes on over a cut is closed there and opened again. */
export function htmlBlocks(html: string, lines: number): string[] {
  const out: string[] = []
  const open: string[] = []
  let start = ''
  let from = 0
  let n = 0
  for (const m of html.matchAll(/\n|<\/span>|<span[^>]*>/g)) {
    if (m[0] === '</span>') open.pop()
    else if (m[0] !== '\n') open.push(m[0])
    else if (++n === lines) {
      const end = m.index + 1
      out.push(start + html.slice(from, end) + '</span>'.repeat(open.length))
      start = open.join('')
      from = end
      n = 0
    }
  }
  if (from < html.length || !out.length) out.push(start + html.slice(from))
  return out
}

/**
 * The last `max` characters, cut only once a quarter more than that has gathered: cutting on every added piece would
 * move the start of the text, and with it every block, each time.
 */
export const keepTail = (text: string, max: number): string => (text.length > max * 1.25 ? text.slice(-max) : text)
