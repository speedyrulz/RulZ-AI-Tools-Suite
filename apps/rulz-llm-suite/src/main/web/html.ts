// Web page text for fetch_url: HTML to readable plain text without a DOM. Scripts, styles and page chrome go; headings,
// paragraphs, list items and table rows keep their line breaks; links keep their text.

import { wellFormed } from '@shared/tools'

const NAMED: Record<string, string> = {
  amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', ndash: '–', mdash: '—', hellip: '…', copy: '©', reg: '®',
  trade: '™', laquo: '«', raquo: '»', lsquo: '‘', rsquo: '’', ldquo: '“', rdquo: '”', bull: '•', middot: '·', deg: '°',
  times: '×', euro: '€', pound: '£', yen: '¥', cent: '¢', sect: '§', para: '¶'
}

export function decodeEntities(s: string): string {
  // Two entities can make one character, so halves are looked for only once all are decoded.
  return wellFormed(s.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (m, e: string) => {
    if (e[0] === '#') {
      const code = e[1] === 'x' || e[1] === 'X' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10)
      return Number.isFinite(code) && code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : m
    }
    return NAMED[e.toLowerCase()] ?? m
  }))
}

// The page is a stranger's, and this runs in the main process: every step below takes time in proportion to the page's
// length. An expression such as /<!--[\s\S]*?-->/g looks to the end of the page again for each opening without a close.

/** The page without its comments, each one a space. One that never ends is left as it is. */
function dropComments(html: string): string {
  let out = ''
  let at = 0
  for (let open = html.indexOf('<!--'); open !== -1; open = html.indexOf('<!--', at)) {
    const close = html.indexOf('-->', open + 4)
    if (close === -1) break
    out += `${html.slice(at, open)} `
    at = close + 3
  }
  return out + html.slice(at)
}

/** The page without the elements of these names (up to the first closing tag of the same name), each one a space. */
function dropElements(html: string, names: string[]): string {
  const opening = new RegExp(`<(${names.join('|')})\\b`, 'gi')
  // Names with no closing tag in the rest of the page: looked for once.
  const unclosed = new Set<string>()
  let out = ''
  let at = 0
  for (let open = opening.exec(html); open; open = opening.exec(html)) {
    const name = open[1].toLowerCase()
    if (unclosed.has(name)) continue
    const closing = new RegExp(`</${name}\\s*>`, 'gi')
    closing.lastIndex = opening.lastIndex
    if (!closing.test(html)) {
      unclosed.add(name)
      continue
    }
    out += `${html.slice(at, open.index)} `
    at = closing.lastIndex
    opening.lastIndex = at
  }
  return out + html.slice(at)
}

/** Replaces tags. No tag ends after the last ">", so an expression that needs one never looks for it there in vain. */
function replaceTags(html: string, tag: RegExp, by: string | ((match: string, name: string) => string)): string {
  const end = html.lastIndexOf('>') + 1
  const body = html.slice(0, end)
  return (typeof by === 'string' ? body.replace(tag, by) : body.replace(tag, by)) + html.slice(end)
}

/** The page's <title>, decoded; '' when none. */
export function htmlTitle(html: string): string {
  const open = html.search(/<title/i)
  const from = open === -1 ? 0 : html.indexOf('>', open) + 1
  if (!from) return ''
  const length = html.slice(from).search(/<\/title>/i)
  return length === -1 ? '' : decodeEntities(html.slice(from, from + length)).replace(/\s+/g, ' ').trim()
}

/** Readable text of an HTML page. */
export function htmlToText(html: string): string {
  // Whole elements whose content is never text to read. Not <form>: ASP.NET pages put their whole body in one.
  let s = dropComments(html)
  s = dropElements(s, ['script', 'style', 'noscript', 'svg', 'template', 'head', 'iframe', 'canvas', 'select', 'button', 'textarea'])
  // Page chrome: navigation, headers and footers of the page (not of an article's sections, which rarely use these tags).
  s = dropElements(s, ['nav', 'footer', 'aside'])
  s = replaceTags(s, /<h([1-6])\b[^>]*>/gi, (_m, n: string) => `\n\n${'#'.repeat(Number(n))} `)
  s = replaceTags(s, /<\/h[1-6]\s*>/gi, '\n\n')
  s = replaceTags(s, /<li\b[^>]*>/gi, '\n- ')
  s = replaceTags(s, /<(br|hr)\b[^>]*>/gi, '\n')
  s = replaceTags(s, /<\/(p|div|section|article|header|main|ul|ol|table|tr|blockquote|pre|figure|dl|dt|dd)\s*>/gi, '\n')
  s = replaceTags(s, /<(p|div|section|article|tr|blockquote|pre|figure|dt|dd)\b[^>]*>/gi, '\n')
  s = replaceTags(s, /<\/t[dh]\s*>/gi, ' | ')
  s = replaceTags(s, /<[^>]+>/g, '')
  s = decodeEntities(s)
  return s
    .split('\n')
    .map((l) => l.replace(/[ \t\f\v\u00a0]+/g, ' ').trim())
    .join('\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
}
