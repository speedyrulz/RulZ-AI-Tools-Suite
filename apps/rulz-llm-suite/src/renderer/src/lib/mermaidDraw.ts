// Turns the text of a Mermaid diagram into an SVG that is safe and quick to show as an image. Runs in mermaid.worker.ts: Mermaid 13 needs no page.
import mermaid, { MermaidError } from 'mermaid'

export interface DrawRequest {
  code: string
  dark: boolean
  /** What the diagram is shown on: the labels on its lines get it too. */
  background: string
}

export interface DrawnSvg {
  svg: string
  width: number
  height: number
  /** What Mermaid calls this kind of diagram, such as "sequence". */
  kind: string
}

export type DrawReply = DrawnSvg | { error: string }

export const MAX_SOURCE_CHARS = 20_000
export const MAX_EDGES = 300
// The image is painted by the app's own window, and nothing can stop that. Measured in a window of 1500 x 1000 at a pixel ratio
// of 2, painted without a GPU: the worst diagrams found within all of these limits stop it for 0.5 s, everyday ones not at all.
// Without MAX_DASHES that was 1.8 s, and without the last four limits 4 s to over 20 s.
export const MAX_SVG_CHARS = 500_000
export const MAX_ELEMENTS = 5_000
/** Longest side. A larger diagram could not be read at the size it is shown either. */
export const MAX_SIDE = 5_000
/** Not for a Sankey diagram, whose bands are lines as wide as what flows through them; its text cannot set a style. */
export const MAX_STROKE = 10
export const MAX_FONT = 100
/** Shortest dash and gap together. "2", the dotted line of Mermaid itself, makes 4. */
export const MIN_DASH = 4
/** Dashes in all lines together: what the time to paint grows with most. Everyday diagrams have some hundreds, 300 dotted lines of 1,000 pixels 75,000. */
export const MAX_DASHES = 100_000

const TOO_BIG = 'This diagram is too big to draw here.'

/** What Mermaid draws with, without images and animations: what is in an image is not bounded by the size of the text, and an animation is painted again and again. */
const TAGS = new Set('svg g path rect circle ellipse polygon polyline line text tspan a title desc defs linearGradient stop'.split(' '))
const TAG = /<(?:\/([A-Za-z]+)|([A-Za-z]+)((?:\s+[\w:.-]+="[^"<]*")*)\s*\/?)>/g
const ATTRIBUTE = /([\w:.-]+)="([^"]*)"/g
/** The root's width. */
const STYLE = /^max-width:[\d.]+px;?$/
/** How overlapping bands of a Sankey diagram mix. Slow to paint, so not for others, whose text can ask for it on every line. */
const BLEND = /^mix-blend-mode:(?:normal|multiply);?$/

/** A length in pixels, about: NaN for one that depends on something else, such as "50vw". */
const pixels = (value: string): number => {
  const m = /^([\d.]+)(px|pt|em|rem)?$/.exec(value)
  return m ? Number(m[1]) * (m[2] === 'pt' ? 4 / 3 : m[2]?.endsWith('em') ? 16 : 1) : NaN
}

/** Length of one dash with its gap, on average: 0 for a solid line. */
function dashPeriod(value: string): number {
  if (value === 'none') return 0
  const parts = value.split(/[\s,]+/).map(pixels)
  return (parts.reduce((a, b) => a + b, 0) / parts.length) * 2
}

/** Length of a path, at least about: curves as the lines between their points. NaN when it has a command Mermaid does not write. */
function pathLength(d: string): number {
  let [x, y, startX, startY, length] = [0, 0, 0, 0, 0]
  const to = (a: number, b: number): void => {
    length += Math.hypot(a - x, b - y)
    x = a
    y = b
  }
  for (const [, command, rest] of d.matchAll(/([A-Za-z])([^A-Za-z]*)/g)) {
    const n = rest.match(/-?[\d.]+/g)?.map(Number) ?? []
    if (command === 'Z') to(startX, startY)
    else if (command === 'H') n.forEach((a) => to(a, y))
    else if (command === 'V') n.forEach((b) => to(x, b))
    else if (command === 'A') {
      for (let i = 0; i + 6 < n.length; i += 7) {
        // A large arc is most of the circle, another at most half of one.
        length += n[i + 3] ? 2 * Math.PI * Math.max(n[i], n[i + 1]) : 0.6 * Math.hypot(n[i + 5] - x, n[i + 6] - y)
        to(n[i + 5], n[i + 6])
      }
    } else if ('MLCQ'.includes(command)) {
      if (command === 'M') [x, y, startX, startY] = [n[0], n[1], n[0], n[1]]
      for (let i = 0; i + 1 < n.length; i += 2) to(n[i], n[i + 1])
    } else return NaN
  }
  return length
}

function outlineLength(tag: string, a: Record<string, string>): number {
  const n = (name: string): number => Number(a[name] ?? 0)
  if (tag === 'path') return pathLength(a.d ?? '')
  if (tag === 'polygon' || tag === 'polyline') return pathLength(`M${a.points ?? ''}Z`)
  if (tag === 'line') return Math.hypot(n('x2') - n('x1'), n('y2') - n('y1'))
  if (tag === 'rect') return 2 * (n('width') + n('height'))
  if (tag === 'circle') return 2 * Math.PI * n('r')
  if (tag === 'ellipse') return 2 * Math.PI * Math.max(n('rx'), n('ry'))
  return NaN
}

function attributeProblem(name: string, value: string, sankey: boolean): boolean {
  switch (name) {
    case 'filter':
      return true
    case 'style':
      return !(STYLE.test(value) || (sankey && BLEND.test(value)))
    case 'stroke-width':
      return !(pixels(value) <= (sankey ? MAX_SIDE : MAX_STROKE))
    case 'font-size':
      return !/^[a-z-]+$/.test(value) && !(pixels(value) <= MAX_FONT)
    case 'stroke-dasharray': {
      const period = dashPeriod(value)
      return period !== 0 && !(period >= MIN_DASH)
    }
    default:
      // Names out of the text are in these, and they do nothing.
      if (/^(?:data|aria)-/.test(name)) return false
      // Its own gradients are the only thing Mermaid refers to.
      return name.startsWith('on') || (value.includes('url(') && !/^url\(#[\w-]+\)$/.test(value))
  }
}

/** Why an SVG of Mermaid is not shown, or null when it can be. */
export function svgProblem(svg: string, width: number, height: number): string | null {
  if (svg.length > MAX_SVG_CHARS || !(Math.max(width, height) <= MAX_SIDE)) return TOO_BIG
  const sankey = /^<svg [^>]*aria-roledescription="sankey"/.test(svg)
  let elements = 0
  let dashes = 0
  let end = 0
  for (const m of svg.matchAll(TAG)) {
    // A "<" that starts no plain tag.
    if (svg.slice(end, m.index).includes('<')) break
    end = m.index + m[0].length
    const tag = m[1] ?? m[2]
    if (!TAGS.has(tag)) return `This diagram uses something that is not drawn here (${tag}).`
    if (m[1]) continue
    if (++elements > MAX_ELEMENTS) return TOO_BIG
    const attributes: Record<string, string> = {}
    for (const [, name, value] of m[3].matchAll(ATTRIBUTE)) {
      if (attributeProblem(name, value, sankey)) return `This diagram uses a style that is not drawn here (${name}: ${value.slice(0, 40)}).`
      attributes[name] = value
    }
    const period = dashPeriod(attributes['stroke-dasharray'] ?? 'none')
    if (period && !((dashes += outlineLength(tag, attributes) / period) <= MAX_DASHES)) return TOO_BIG
  }
  return elements && !svg.includes('<', end) ? null : 'This diagram could not be drawn.'
}

function errorText(e: unknown): string {
  if (!(e instanceof MermaidError)) return 'This diagram could not be drawn.'
  if (e.code === 'LIMIT') return TOO_BIG
  if (e.code === 'UNSUPPORTED_DIAGRAM') return 'This is not a kind of diagram that Mermaid knows.'
  return e.line === undefined ? e.shortMessage : `Line ${e.line}, column ${e.column}: ${e.shortMessage}`
}

export async function draw({ code, dark, background }: DrawRequest): Promise<DrawReply> {
  if (code.length > MAX_SOURCE_CHARS) return { error: TOO_BIG }
  try {
    mermaid.initialize({
      startOnLoad: false,
      // Also refuses pictures and links from the internet.
      securityLevel: 'stricter',
      maxTextSize: MAX_SOURCE_CHARS,
      maxEdges: MAX_EDGES,
      limits: { maxOutputLength: MAX_SVG_CHARS },
      theme: dark ? 'dark' : 'default',
      // Every shape has a shadow otherwise, and those are slow to paint.
      themeVariables: { background, dropShadow: 'none' },
      // Colours as they are, which svgProblem can check, and not as references to the page's.
      output: { cssVariables: false },
      // The app's theme and not the one in the text, or a light diagram's dark words are lost on a dark page. The other limits are always closed to the text.
      secure: ['theme', 'themeVariables', 'fontFamily']
    })
    const { svg, width, height } = await mermaid.render('diagram', code)
    const problem = svgProblem(svg, width, height)
    if (problem) return { error: problem }
    // Its width is "100%", which gives an image no size of its own.
    return { svg: svg.replace(' width="100%"', ` width="${width}" height="${height}"`), width, height, kind: /aria-roledescription="([^"]*)"/.exec(svg)?.[1] ?? '' }
  } catch (e) {
    return { error: errorText(e) }
  }
}
