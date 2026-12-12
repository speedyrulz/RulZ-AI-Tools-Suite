// A small, safe Markdown reader for the help texts: headings, paragraphs, lists, bold, italic, inline code, code blocks,
// tables and links. It produces a tree of plain data; the renderer builds React elements from it, so nothing is ever put
// into the page as HTML: "<script>" in a text is shown as text. A link is kept only when it is topic:<id>, setting:<key>
// or an https address; any other link (javascript:, http:, a relative path) shows its words without a link.

export type Inline =
  | { t: 'text'; v: string }
  | { t: 'code'; v: string }
  | { t: 'bold'; c: Inline[] }
  | { t: 'em'; c: Inline[] }
  | { t: 'topic'; id: string; c: Inline[] }
  | { t: 'setting'; key: string; c: Inline[] }
  | { t: 'url'; href: string; c: Inline[] }

export interface ListItem {
  c: Inline[]
  sub?: Block
}
export type Block =
  | { t: 'h'; level: number; c: Inline[] }
  | { t: 'p'; c: Inline[] }
  | { t: 'ul' | 'ol'; items: ListItem[] }
  | { t: 'code'; v: string }
  | { t: 'table'; head: Inline[][]; rows: Inline[][][] }

const ID = /^[A-Za-z0-9][A-Za-z0-9_.:-]*$/

/** The target of a link: a kind and its value, or null when the link is not allowed. */
export function linkTarget(href: string): { kind: 'topic' | 'setting' | 'url'; value: string } | null {
  const h = href.trim()
  if (h.startsWith('topic:')) {
    const id = h.slice(6)
    return ID.test(id) ? { kind: 'topic', value: id } : null
  }
  if (h.startsWith('setting:')) {
    const key = h.slice(8)
    return ID.test(key) ? { kind: 'setting', value: key } : null
  }
  if (/^https:\/\/[^\s<>"']+$/i.test(h)) {
    try {
      const u = new URL(h)
      return u.protocol === 'https:' ? { kind: 'url', value: u.href } : null
    } catch {
      return null
    }
  }
  return null
}

function pushText(out: Inline[], v: string): void {
  if (!v) return
  const last = out[out.length - 1]
  if (last && last.t === 'text') last.v += v
  else out.push({ t: 'text', v })
}

/** Inline text -> inlines. A marker with no partner is plain text. */
export function parseInline(src: string, depth = 0): Inline[] {
  const out: Inline[] = []
  let i = 0
  while (i < src.length) {
    const ch = src[i]
    if (ch === '\\' && i + 1 < src.length && /[\\`*_[\]()#|<>]/.test(src[i + 1])) {
      pushText(out, src[i + 1])
      i += 2
      continue
    }
    if (ch === '`') {
      const end = src.indexOf('`', i + 1)
      if (end > i + 1) {
        out.push({ t: 'code', v: src.slice(i + 1, end) })
        i = end + 1
        continue
      }
    }
    if (ch === '[' && depth < 3) {
      const close = src.indexOf('](', i + 1)
      const end = close < 0 ? -1 : src.indexOf(')', close + 2)
      if (close > i && end > close) {
        const words = src.slice(i + 1, close)
        const target = linkTarget(src.slice(close + 2, end))
        const inner = parseInline(words, depth + 1)
        if (target?.kind === 'topic') out.push({ t: 'topic', id: target.value, c: inner })
        else if (target?.kind === 'setting') out.push({ t: 'setting', key: target.value, c: inner })
        else if (target?.kind === 'url') out.push({ t: 'url', href: target.value, c: inner })
        else for (const x of inner) out.push(x)
        i = end + 1
        continue
      }
    }
    if ((ch === '*' || ch === '_') && depth < 4) {
      const strong = src[i + 1] === ch
      const mark = strong ? ch + ch : ch
      const from = i + mark.length
      // an underscore inside a word (snake_case) is not emphasis
      const wordy = ch === '_' && i > 0 && /[A-Za-z0-9]/.test(src[i - 1])
      const end = wordy ? -1 : src.indexOf(mark, from)
      if (end > from && !/^\s/.test(src.slice(from, from + 1)) && !(ch === '_' && /[A-Za-z0-9]/.test(src[end + mark.length] ?? ''))) {
        const inner = parseInline(src.slice(from, end), depth + 1)
        out.push(strong ? { t: 'bold', c: inner } : { t: 'em', c: inner })
        i = end + mark.length
        continue
      }
    }
    pushText(out, ch)
    i++
  }
  return out
}

const splitRow = (line: string): string[] => {
  let s = line.trim()
  if (s.startsWith('|')) s = s.slice(1)
  if (s.endsWith('|') && !s.endsWith('\\|')) s = s.slice(0, -1)
  return s.split(/(?<!\\)\|/).map((c) => c.replace(/\\\|/g, '|').trim())
}
const isSep = (line: string): boolean => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(line) && line.includes('-')
const BULLET = /^(\s*)([-*+])\s+(.*)$/
const NUMBER = /^(\s*)(\d+)[.)]\s+(.*)$/

function parseList(lines: string[], at: number, indent: number): [Block, number] {
  const first = lines[at]
  const ordered = NUMBER.test(first)
  const items: ListItem[] = []
  let i = at
  while (i < lines.length) {
    const m = (ordered ? NUMBER : BULLET).exec(lines[i])
    if (!m || m[1].length !== indent) break
    const item: ListItem = { c: [] }
    let text = m[3]
    i++
    // a wrapped line of the same item (indented more, not a marker)
    while (i < lines.length && lines[i].trim() !== '' && !BULLET.test(lines[i]) && !NUMBER.test(lines[i]) && /^\s+/.test(lines[i])) {
      text += ` ${lines[i].trim()}`
      i++
    }
    item.c = parseInline(text)
    const next = lines[i]
    const nm = next == null ? null : BULLET.exec(next) ?? NUMBER.exec(next)
    if (nm && nm[1].length > indent) {
      const [sub, to] = parseList(lines, i, nm[1].length)
      item.sub = sub
      i = to
    }
    items.push(item)
  }
  return [{ t: ordered ? 'ol' : 'ul', items }, i]
}

export function parseMarkdown(src: string): Block[] {
  const lines = src.replace(/\r\n?/g, '\n').split('\n')
  const out: Block[] = []
  let i = 0
  while (i < lines.length) {
    const line = lines[i]
    if (line.trim() === '') {
      i++
      continue
    }
    const fence = /^\s*(```|~~~)/.exec(line)
    if (fence) {
      const body: string[] = []
      i++
      while (i < lines.length && !lines[i].trim().startsWith(fence[1])) body.push(lines[i++])
      i++
      out.push({ t: 'code', v: body.join('\n') })
      continue
    }
    const h = /^(#{1,6})\s+(.*?)\s*#*\s*$/.exec(line)
    if (h) {
      out.push({ t: 'h', level: h[1].length, c: parseInline(h[2]) })
      i++
      continue
    }
    if (line.includes('|') && i + 1 < lines.length && isSep(lines[i + 1])) {
      const head = splitRow(line).map((c) => parseInline(c))
      const rows: Inline[][][] = []
      i += 2
      while (i < lines.length && lines[i].trim() !== '' && lines[i].includes('|')) rows.push(splitRow(lines[i++]).map((c) => parseInline(c)))
      out.push({ t: 'table', head, rows })
      continue
    }
    const b = BULLET.exec(line) ?? NUMBER.exec(line)
    if (b) {
      const [block, to] = parseList(lines, i, b[1].length)
      out.push(block)
      i = to
      continue
    }
    // a paragraph: lines up to a blank line or the start of another block
    const para: string[] = []
    while (
      i < lines.length &&
      lines[i].trim() !== '' &&
      !/^\s*(```|~~~)/.test(lines[i]) &&
      !/^#{1,6}\s/.test(lines[i]) &&
      !BULLET.test(lines[i]) &&
      !NUMBER.test(lines[i]) &&
      !(lines[i].includes('|') && i + 1 < lines.length && isSep(lines[i + 1]))
    ) {
      para.push(lines[i].replace(/^\s*>\s?/, '').trim())
      i++
    }
    if (!para.length) para.push(lines[i++].trim()) // never stand still
    out.push({ t: 'p', c: parseInline(para.join(' ')) })
  }
  return out
}

/** The plain words of inlines (for a heading's id or a search). */
export function inlineText(c: Inline[]): string {
  return c.map((x) => (x.t === 'text' || x.t === 'code' ? x.v : inlineText(x.c))).join('')
}
