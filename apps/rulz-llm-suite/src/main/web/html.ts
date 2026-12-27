// Web page text for fetch_url: HTML to readable plain text without a DOM. Scripts, styles and page chrome go; headings,
// paragraphs, list items and table rows keep their line breaks; links keep their text.

import { wellFormed } from '@shared/tools'

/** The common ones, also found when a page writes them in capitals. */
const NAMED = new Map(Object.entries({
  amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', ndash: '–', mdash: '—', hellip: '…', copy: '©', reg: '®',
  trade: '™', laquo: '«', raquo: '»', lsquo: '‘', rsquo: '’', ldquo: '“', rdquo: '”', bull: '•', middot: '·', deg: '°',
  times: '×', euro: '€', pound: '£', yen: '¥', cent: '¢', sect: '§', para: '¶'
}))

/** HTML 4's names of the characters U+00A0 to U+00FF, in order. */
const LATIN1 = `
  nbsp iexcl cent pound curren yen brvbar sect uml copy ordf laquo not shy reg macr deg plusmn sup2 sup3 acute micro
  para middot cedil sup1 ordm raquo frac14 frac12 frac34 iquest Agrave Aacute Acirc Atilde Auml Aring AElig Ccedil
  Egrave Eacute Ecirc Euml Igrave Iacute Icirc Iuml ETH Ntilde Ograve Oacute Ocirc Otilde Ouml times Oslash Ugrave
  Uacute Ucirc Uuml Yacute THORN szlig agrave aacute acirc atilde auml aring aelig ccedil egrave eacute ecirc euml
  igrave iacute icirc iuml eth ntilde ograve oacute ocirc otilde ouml divide oslash ugrave uacute ucirc uuml yacute
  thorn yuml`

/** HTML 4's other names (more Latin letters, Greek, punctuation, arrows, maths), each with its character code in hex. */
const OTHER = `
  OElig 152 oelig 153 Scaron 160 scaron 161 Yuml 178 fnof 192 circ 2c6 tilde 2dc Alpha 391 Beta 392 Gamma 393
  Delta 394 Epsilon 395 Zeta 396 Eta 397 Theta 398 Iota 399 Kappa 39a Lambda 39b Mu 39c Nu 39d Xi 39e Omicron 39f
  Pi 3a0 Rho 3a1 Sigma 3a3 Tau 3a4 Upsilon 3a5 Phi 3a6 Chi 3a7 Psi 3a8 Omega 3a9 alpha 3b1 beta 3b2 gamma 3b3
  delta 3b4 epsilon 3b5 zeta 3b6 eta 3b7 theta 3b8 iota 3b9 kappa 3ba lambda 3bb mu 3bc nu 3bd xi 3be omicron 3bf
  pi 3c0 rho 3c1 sigmaf 3c2 sigma 3c3 tau 3c4 upsilon 3c5 phi 3c6 chi 3c7 psi 3c8 omega 3c9 thetasym 3d1 upsih 3d2
  piv 3d6 ensp 2002 emsp 2003 thinsp 2009 zwnj 200c zwj 200d lrm 200e rlm 200f sbquo 201a bdquo 201e dagger 2020
  Dagger 2021 permil 2030 prime 2032 Prime 2033 lsaquo 2039 rsaquo 203a oline 203e frasl 2044 image 2111 weierp 2118
  real 211c alefsym 2135 larr 2190 uarr 2191 rarr 2192 darr 2193 harr 2194 crarr 21b5 lArr 21d0 uArr 21d1 rArr 21d2
  dArr 21d3 hArr 21d4 forall 2200 part 2202 exist 2203 empty 2205 nabla 2207 isin 2208 notin 2209 ni 220b prod 220f
  sum 2211 minus 2212 lowast 2217 radic 221a prop 221d infin 221e ang 2220 and 2227 or 2228 cap 2229 cup 222a int 222b
  there4 2234 sim 223c cong 2245 asymp 2248 ne 2260 equiv 2261 le 2264 ge 2265 sub 2282 sup 2283 nsub 2284 sube 2286
  supe 2287 oplus 2295 otimes 2297 perp 22a5 sdot 22c5 lceil 2308 rceil 2309 lfloor 230a rfloor 230b lang 27e8
  rang 27e9 loz 25ca spades 2660 clubs 2663 hearts 2665 diams 2666`

/** By exact name: &Uuml; and &uuml; are two letters. */
const LETTERS = new Map<string, string>([
  ...LATIN1.trim().split(/\s+/).map((name, i): [string, string] => [name, String.fromCharCode(0xa0 + i)]),
  ...[...OTHER.matchAll(/(\w+) (\w+)/g)].map((m): [string, string] => [m[1], String.fromCharCode(parseInt(m[2], 16))]),
  // Only a place where a word may break; the character itself would split the word for a search.
  ['shy', '']
])

export function decodeEntities(s: string): string {
  // Two entities can make one character, so halves are looked for only once all are decoded.
  return wellFormed(s.replace(/&(#x[0-9a-f]+|#\d+|[a-z][a-z0-9]*);/gi, (m, e: string) => {
    if (e[0] === '#') {
      const code = e[1] === 'x' || e[1] === 'X' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10)
      return Number.isFinite(code) && code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : m
    }
    return NAMED.get(e) ?? LETTERS.get(e) ?? NAMED.get(e.toLowerCase()) ?? m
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
  const opening = new RegExp(`<(${names.join('|')})\\b(-[^\\s/>]*)?`, 'gi')
  // <nav-bar> is an element of the page's own, not a <nav>: dropped up to the next </nav>, it would take the article with
  // it. Such an element always has a closing tag of its own.
  const own = new Set(Array.from(html.matchAll(new RegExp(`</((?:${names.join('|')})-[^\\s/>]*)`, 'gi')), (m) => m[1].toLowerCase()))
  // Names with no closing tag in the rest of the page: looked for once.
  const unclosed = new Set<string>()
  let out = ''
  let at = 0
  for (let open = opening.exec(html); open; open = opening.exec(html)) {
    const name = open[1].toLowerCase()
    if (unclosed.has(name) || (open[2] && own.has(name + open[2].toLowerCase()))) continue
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
