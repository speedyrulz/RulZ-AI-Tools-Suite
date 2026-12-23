// Web page text for fetch_url: HTML to readable plain text without a DOM. Scripts, styles and page chrome go; headings,
// paragraphs, list items and table rows keep their line breaks; links keep their text.

const NAMED: Record<string, string> = {
  amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', ndash: '–', mdash: '—', hellip: '…', copy: '©', reg: '®',
  trade: '™', laquo: '«', raquo: '»', lsquo: '‘', rsquo: '’', ldquo: '“', rdquo: '”', bull: '•', middot: '·', deg: '°',
  times: '×', euro: '€', pound: '£', yen: '¥', cent: '¢', sect: '§', para: '¶'
}

export function decodeEntities(s: string): string {
  return s.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (m, e: string) => {
    if (e[0] === '#') {
      const code = e[1] === 'x' || e[1] === 'X' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10)
      return Number.isFinite(code) && code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : m
    }
    return NAMED[e.toLowerCase()] ?? m
  })
}

/** The page's <title>, decoded; '' when none. */
export function htmlTitle(html: string): string {
  const m = html.match(/<title[^>]*>([\s\S]*?)<\/title>/i)
  return m ? decodeEntities(m[1]).replace(/\s+/g, ' ').trim() : ''
}

/** Readable text of an HTML page. */
export function htmlToText(html: string): string {
  let s = html
  // Whole elements whose content is never text to read. Not <form>: ASP.NET pages put their whole body in one.
  s = s.replace(/<!--[\s\S]*?-->/g, ' ')
  s = s.replace(/<(script|style|noscript|svg|template|head|iframe|canvas|select|button|textarea)\b[\s\S]*?<\/\1\s*>/gi, ' ')
  // Page chrome: navigation, headers and footers of the page (not of an article's sections, which rarely use these tags).
  s = s.replace(/<(nav|footer|aside)\b[\s\S]*?<\/\1\s*>/gi, ' ')
  s = s.replace(/<h([1-6])\b[^>]*>/gi, (_m, n: string) => `\n\n${'#'.repeat(Number(n))} `)
  s = s.replace(/<\/h[1-6]\s*>/gi, '\n\n')
  s = s.replace(/<li\b[^>]*>/gi, '\n- ')
  s = s.replace(/<(br|hr)\b[^>]*>/gi, '\n')
  s = s.replace(/<\/(p|div|section|article|header|main|ul|ol|table|tr|blockquote|pre|figure|dl|dt|dd)\s*>/gi, '\n')
  s = s.replace(/<(p|div|section|article|tr|blockquote|pre|figure|dt|dd)\b[^>]*>/gi, '\n')
  s = s.replace(/<\/t[dh]\s*>/gi, ' | ')
  s = s.replace(/<[^>]+>/g, '')
  s = decodeEntities(s)
  return s
    .split('\n')
    .map((l) => l.replace(/[ \t\f\v\u00a0]+/g, ' ').trim())
    .join('\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
}
