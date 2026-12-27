/// <reference lib="dom" />
// Mermaid diagrams in chat: what is drawn, what is refused, the worker that draws, and the Draw button.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement, type ComponentType } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { draw, type DrawnSvg, type DrawRequest, MAX_DASHES, MAX_EDGES, MAX_ELEMENTS, MAX_SIDE, MAX_SOURCE_CHARS, MAX_SVG_CHARS, svgProblem } from '../src/renderer/src/lib/mermaidDraw'
import { DRAW_LIMIT_MS, IDLE_MS, MIN_SCALE, shownWidth } from '../src/renderer/src/lib/mermaidRender'

const APP = join(import.meta.dirname, '..')
const ask = (code: string, dark = true): DrawRequest => ({ code, dark, background: dark ? '#0a0a0c' : '#f5f5f7' })
async function drawn(code: string, dark = true): Promise<DrawnSvg> {
  const r = await draw(ask(code, dark))
  if ('error' in r) throw new Error(r.error)
  return r
}
async function refused(code: string): Promise<string> {
  const r = await draw(ask(code))
  return 'error' in r ? r.error : 'drawn'
}

const DIAGRAMS: Record<string, string> = {
  flowchart: 'flowchart TD\n  A[Start] --> B{Ok?}\n  B -.->|no| C[(Data)]\n  subgraph S[Group]\n    C ==> D((End))\n  end',
  sequence: 'sequenceDiagram\n  Alice->>+Bob: Hello\n  Note right of Bob: thinks\n  Bob-->>-Alice: Hi',
  classDiagram: 'classDiagram\n  Animal <|-- Dog\n  class Animal {\n    +int age\n    +eat()\n  }',
  er: 'erDiagram\n  CUSTOMER ||--o{ ORDER : places\n  CUSTOMER {\n    string name PK\n  }',
  pie: 'pie title Pets\n  "Dogs" : 386\n  "Cats" : 85',
  stateDiagram: 'stateDiagram-v2\n  [*] --> Idle\n  Idle --> [*]',
  gantt: 'gantt\n  dateFormat YYYY-MM-DD\n  section A\n  One :a1, 2026-01-01, 30d',
  // Its bands are lines hundreds of pixels wide.
  sankey: 'sankey-beta\nA,B,10\nA,C,5'
}

describe('drawing a diagram', () => {
  it('gives an SVG with a size of its own for each kind, in both themes', async () => {
    for (const [kind, code] of Object.entries(DIAGRAMS)) {
      const [dark, light] = [await drawn(code), await drawn(code, false)]
      expect(dark.kind).toBe(kind)
      expect(dark.svg, kind).toMatch(/^<svg xmlns="http:\/\/www\.w3\.org\/2000\/svg"/)
      expect(dark.svg, kind).toContain(` width="${dark.width}" height="${dark.height}"`)
      expect(dark.width, kind).toBeGreaterThan(20)
      expect(light.svg, kind).not.toBe(dark.svg)
      expect(dark.svg, kind).not.toMatch(/filter=|var\(/)
    }
  })

  it('says where a mistake is, also in a block that was cut off', async () => {
    expect(await refused('flowchart TD\n  A --> ')).toMatch(/^Line 2, column \d+: Expected a node id/)
    expect(await refused('')).toBe('This is not a kind of diagram that Mermaid knows.')
    expect(await refused('hello')).toBe('This is not a kind of diagram that Mermaid knows.')
  })

  it('refuses a diagram that is too big', async () => {
    // Every a to every b: many lines in a small drawing.
    const edges = (a: number, b: number): string => `flowchart TD\n${[a, b].map((n, k) => Array.from({ length: n }, (_, i) => 'ab'[k] + i).join(' & ')).join(' --> ')}`
    const tooBig = 'This diagram is too big to draw here.'
    await drawn(edges(15, MAX_EDGES / 15))
    expect(await refused(edges(MAX_EDGES + 1, 1))).toBe(tooBig)
    expect(await refused(`flowchart TD\n${'%'.repeat(MAX_SOURCE_CHARS)}`)).toBe(tooBig)
    // A chain of 300 is some 27,000 pixels high.
    expect(await refused(`flowchart TD\n${Array.from({ length: 300 }, (_, i) => `a${i} --> a${i + 1}`).join('\n')}`)).toBe(tooBig)
  })

  it('leaves out what is on the internet', async () => {
    const { svg } = await drawn('flowchart TD\n  A@{ img: "https://example.com/a.png", label: "A" } --> B\n  click B "https://example.com/b"')
    expect(svg).not.toMatch(/example\.com|<image|href=/)
  })

  it('refuses a picture in the text, and an animated line', async () => {
    expect(await refused('flowchart TD\n  A@{ img: "data:image/png;base64,iVBORw0KGgo=", label: "A" } --> B')).toBe('This diagram uses something that is not drawn here (image).')
    expect(await refused('flowchart TD\n  A e1@--> B\n  e1@{ animate: true }')).toMatch(/^This diagram uses something that is not drawn here \((?:animate|style)\)\.$/)
  })

  it('writes the words of a label as text', async () => {
    const { svg } = await drawn('flowchart TD\n  A["<script>alert(1)</script><img src=x onerror=alert(1)>"] --> B')
    expect(svg).not.toMatch(/<(?:script|img|foreignObject)/i)
  })

  it('does not let the text of a diagram change the settings', async () => {
    const code = DIAGRAMS.flowchart
    const plain = (await drawn(code)).svg
    const loose = {
      securityLevel: 'loose',
      secure: [],
      maxEdges: 100000,
      maxTextSize: 1e9,
      limits: { maxNodes: 1e9 },
      theme: 'forest',
      fontFamily: 'Papyrus',
      themeVariables: { dropShadow: 'drop-shadow(0px 0px 90px red)', background: '#ffffff' },
      themeCSS: '@import url(https://example.com/a.css);',
      output: { cssVariables: true },
      imageLabels: true
    }
    expect((await drawn(`%%{init: ${JSON.stringify(loose)}}%%\n${code}`)).svg).toBe(plain)
    expect((await drawn(`---\nconfig:\n  securityLevel: loose\n  theme: forest\n  themeCSS: "@import url(https://example.com/a.css);"\n---\n${code}`)).svg).toBe(plain)
    const many = Array.from({ length: MAX_EDGES + 1 }, () => 'a --> b').join('\n')
    expect(await refused(`%%{init: {"maxEdges": 100000}}%%\nflowchart TD\n${many}`)).toBe('This diagram is too big to draw here.')
  })

  it('refuses styles that take seconds to paint, and keeps everyday ones', async () => {
    const styled = (css: string): string => `flowchart TD\n  A --> B\n  linkStyle 0 ${css}`
    for (const css of ['stroke-dasharray:0.01', 'stroke-dasharray:0.01 0.01', 'stroke-dasharray:1 1', 'stroke-dasharray:4 0 0 0.01', 'stroke-width:9999px', 'stroke-width:50vw']) {
      expect(await refused(styled(css)), css).toMatch(/^This diagram uses a style that is not drawn here \(stroke-/)
    }
    expect(await refused('flowchart TD\n  A --> B\n  style A font-size:9999px')).toContain('(font-size: 9999px)')
    for (const css of ['stroke-dasharray:5 5', 'stroke-dasharray:2', 'stroke-dasharray:0', 'stroke:#f66,stroke-width:4px,color:red', 'stroke-width:3,opacity:0.5']) await drawn(styled(css))
    await drawn('flowchart TD\n  A --> B\n  classDef big font-size:24px,fill:#f9f\n  class A big')
  })

  it('refuses many long dashed lines, which its own settings can stretch', async () => {
    const all = (n: string): string => Array.from({ length: 17 }, (_, i) => `${n}${i}[W]`).join(' & ')
    const stretched = (css: string): string => `---\nconfig:\n  flowchart:\n    rankSpacing: 4500\n    nodeSpacing: 250\n---\nflowchart LR\n${all('n')} --> ${all('m')}\nlinkStyle default ${css}`
    expect(await refused(stretched('stroke-dasharray:2 2,stroke-width:10px'))).toBe('This diagram is too big to draw here.')
    await drawn(stretched('stroke-width:10px'))
    // Mixing colours is slow too, and only a Sankey diagram does it by itself.
    expect(await refused('flowchart TD\n  A --> B\n  linkStyle 0 mix-blend-mode:multiply')).toBe('This diagram uses a style that is not drawn here (style: mix-blend-mode:multiply).')
  })

  it('takes any words in a name', async () => {
    for (const code of ['pie showData\n  "url(a)" : 42\n  "b" : 50', 'sankey-beta\n"url(x)",B,10', 'gitGraph\n  commit id:"url(x)"\n  commit', 'flowchart TD\n  accTitle: url(x)\n  A["url(x)"] --> B']) await drawn(code)
  })

  it('draws every kind of dashed outline', async () => {
    const shapes = ['rect', 'rounded', 'stadium', 'cyl', 'circle', 'dbl-circ', 'diam', 'hex', 'doc', 'cloud', 'delay', 'flag']
    for (const look of ['classic', 'handDrawn']) {
      const { svg } = await drawn(`---\nconfig:\n  look: ${look}\n---\nflowchart TD\n${shapes.map((s, i) => `  a${i}@{ shape: ${s}, label: "x" }`).join('\n')}\n  classDef x stroke-dasharray:5 5\n  class ${shapes.map((_, i) => `a${i}`).join(',')} x`)
      expect(svg.match(/stroke-dasharray/g)!.length, look).toBeGreaterThanOrEqual(shapes.length)
    }
  })
})

describe('checking an SVG', () => {
  const svg = (inside: string): string => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9">${inside}</svg>`
  const ok = (inside: string): string | null => svgProblem(svg(inside), 9, 9)

  it('takes only the elements Mermaid draws with', () => {
    expect(ok('<g class="a &gt; b"><rect x="1" fill="url(#m-g-1)"/><text>a &lt; b</text></g>')).toBeNull()
    for (const tag of ['use', 'image', 'filter', 'feGaussianBlur', 'pattern', 'mask', 'clipPath', 'foreignObject', 'script', 'style', 'animate', 'set', 'marker', 'symbol']) {
      expect(ok(`<${tag} id="a"/>`), tag).toBe(`This diagram uses something that is not drawn here (${tag}).`)
    }
  })

  it('refuses filters, references and other styles', () => {
    for (const a of ['filter="url(#a)"', 'filter="drop-shadow(4px 4px 0 red)"', 'style="filter:blur(9px)"', 'style="max-width:9px;filter:blur(9px)"', 'fill="url(https://example.com/a)"', 'mask="url(a.svg#b)"', 'onload="x()"']) {
      expect(ok(`<g ${a}/>`), a).toMatch(/^This diagram uses a style that is not drawn here/)
    }
    const band = '<path style="mix-blend-mode:multiply"/>'
    expect(svgProblem(svg(band).replace('<svg ', '<svg aria-roledescription="sankey" '), 9, 9)).toBeNull()
    expect(ok(band)).toMatch(/^This diagram uses a style/)
    expect(ok('<g data-id="url(a)" aria-label="url(b)"/>')).toBeNull()
  })

  it('has a limit for the dashes of all lines together', () => {
    // Each is 400 pixels around or along, or a little more for a curve: 100 dashes of 2 and their gaps.
    const outlines = {
      line: '<line x1="0" x2="240" y2="320"/>',
      rect: '<rect width="150" height="50"/>',
      circle: '<circle r="63.7"/>',
      ellipse: '<ellipse rx="63.7" ry="9"/>',
      polygon: '<polygon points="0,0 100,0 100,100 0,100"/>',
      lines: '<path d="M10,10L110,10 110,110H10V10"/>',
      closed: '<path d="M10 10L110 10L110 110L10 110Z"/>',
      curves: '<path d="M0,0C0,100,100,100,100,0Q100,-100,200,0"/>',
      arcs: '<path d="M0,0A63.7,63.7,0,0,1,127.4,0A63.7,63.7,0,0,1,0,0"/>',
      largeArc: '<path d="M0,0A63.7,63.7,0,1,1,1,0"/>'
    }
    const dashed = (shape: string, n: number, dash = '2'): string | null => ok(shape.replace('/>', ` stroke-dasharray="${dash}"/>`).repeat(n))
    for (const [name, shape] of Object.entries(outlines)) {
      expect(dashed(shape, MAX_DASHES / 160), name).toBeNull()
      expect(dashed(shape, MAX_DASHES / 100 + 10), name).toBe('This diagram is too big to draw here.')
      expect(dashed(shape, MAX_DASHES / 100 + 10, '4 4'), name).toBeNull()
      expect(dashed(shape, MAX_DASHES / 100 + 10, 'none'), name).toBeNull()
    }
    // Not something it can measure.
    for (const shape of ['<path d="m0,0l9,9"/>', '<g/>', '<rect width="50%" height="1"/>']) expect(dashed(shape, 1), shape).not.toBeNull()
  })

  it('refuses what it cannot read', () => {
    for (const inside of ['<!-- a -->', '<!DOCTYPE svg>', '<![CDATA[a]]>', '<g a=1/>', "<g a='1'/>", '<ns:use/>', '<g', '<g a="<use/>"/>']) expect(ok(inside), inside).not.toBeNull()
    expect(svgProblem('', 9, 9)).not.toBeNull()
    expect(svgProblem('hello', 9, 9)).not.toBeNull()
  })

  it('has a limit for the size, the elements and each side', () => {
    expect(ok('<g/>'.repeat(MAX_ELEMENTS - 1))).toBeNull()
    expect(ok('<g/>'.repeat(MAX_ELEMENTS))).not.toBeNull()
    expect(ok(`<text>${'a'.repeat(MAX_SVG_CHARS)}</text>`)).not.toBeNull()
    expect(svgProblem(svg(''), MAX_SIDE, 9)).toBeNull()
    expect(svgProblem(svg(''), MAX_SIDE + 1, 9)).not.toBeNull()
    expect(svgProblem(svg(''), 9, NaN)).not.toBeNull()
  })

  it('stays quick on text that almost fits', () => {
    const start = performance.now()
    for (const inside of [`<g ${'a="b" '.repeat(80_000)}`, `<g ${' '.repeat(400_000)}`, '<'.repeat(400_000), `<g a="${'b'.repeat(400_000)}`]) expect(ok(inside)).not.toBeNull()
    expect(performance.now() - start).toBeLessThan(2000)
  })
})

describe('the worker', () => {
  class FakeWorker {
    static all: FakeWorker[] = []
    onmessage: ((e: { data: unknown }) => void) | null = null
    onerror: (() => void) | null = null
    asked: DrawRequest[] = []
    stopped = false
    constructor() {
      FakeWorker.all.push(this)
    }
    postMessage(r: DrawRequest): void {
      this.asked.push(r)
    }
    terminate(): void {
      this.stopped = true
    }
    answer(): void {
      this.onmessage?.({ data: { svg: this.asked.at(-1)!.code, width: 1, height: 1, kind: '' } })
    }
  }
  let drawMermaid: typeof import('../src/renderer/src/lib/mermaidRender').drawMermaid
  const start = (code: string, abort = new AbortController()) => ({ abort, result: drawMermaid(ask(code), abort.signal).then((d) => d.svg, (e: Error) => `${e.name}: ${e.message}`) })
  const tick = (ms = 0) => vi.advanceTimersByTimeAsync(ms)

  beforeEach(async () => {
    vi.useFakeTimers()
    vi.stubGlobal('Worker', FakeWorker)
    FakeWorker.all = []
    vi.resetModules()
    ;({ drawMermaid } = await import('../src/renderer/src/lib/mermaidRender'))
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    vi.useRealTimers()
  })

  it('starts with the first diagram, draws one at a time and is used again', async () => {
    expect(FakeWorker.all).toHaveLength(0)
    const [a, b] = [start('a'), start('b')]
    await tick()
    const [w] = FakeWorker.all
    expect(w.asked.map((r) => r.code)).toEqual(['a'])
    w.answer()
    await tick()
    expect(w.asked.map((r) => r.code)).toEqual(['a', 'b'])
    w.answer()
    expect(await Promise.all([a.result, b.result])).toEqual(['a', 'b'])
    expect(FakeWorker.all).toHaveLength(1)
  })

  it('is stopped when a diagram takes too long, and the next one gets a new one with its own time', async () => {
    const [slow, next] = [start('slow'), start('next')]
    await tick(DRAW_LIMIT_MS - 1)
    expect(FakeWorker.all[0].stopped).toBe(false)
    await tick(1)
    expect(FakeWorker.all[0].stopped).toBe(true)
    expect(await slow.result).toBe('Error: This diagram took too long to draw.')
    await tick(DRAW_LIMIT_MS - 1)
    expect(FakeWorker.all).toHaveLength(2)
    FakeWorker.all[1].answer()
    expect(await next.result).toBe('next')
  })

  it('is stopped when it has nothing to do', async () => {
    const a = start('a')
    await tick()
    FakeWorker.all[0].answer()
    await a.result
    await tick(IDLE_MS - 1)
    const b = start('b')
    await tick(2)
    expect(FakeWorker.all[0].stopped).toBe(false)
    FakeWorker.all[0].answer()
    await b.result
    await tick(IDLE_MS)
    expect(FakeWorker.all[0].stopped).toBe(true)
    start('c')
    await tick()
    expect(FakeWorker.all).toHaveLength(2)
  })

  it('stops for a diagram nobody waits for any more, and skips one that has not begun', async () => {
    const [a, b, c] = [start('a'), start('b'), start('c')]
    await tick()
    b.abort.abort()
    a.abort.abort()
    expect(FakeWorker.all[0].stopped).toBe(true)
    await tick()
    expect(FakeWorker.all[1].asked.map((r) => r.code)).toEqual(['c'])
    FakeWorker.all[1].answer()
    expect(await c.result).toBe('c')
    expect(await a.result).toMatch(/^AbortError/)
    expect(await b.result).toMatch(/^AbortError/)
  })

  it('says so when it breaks, or when a diagram has a mistake', async () => {
    const a = start('a')
    await tick()
    FakeWorker.all[0].onerror!()
    expect(await a.result).toBe('Error: This diagram could not be drawn.')
    const b = start('b')
    await tick()
    FakeWorker.all[1].onmessage!({ data: { error: 'Line 2' } })
    expect(await b.result).toBe('Error: Line 2')
    expect(FakeWorker.all[1].stopped).toBe(false)
  })
})

describe('the size a diagram is shown at', () => {
  /** In a block 670 wide, in a window 1000 high. */
  const scale = (width: number, height: number): number => {
    const css = shownWidth(width, height).replaceAll('100%', '670').replaceAll('px', '').replaceAll('vh', ' * 10').replace(/m(?:ax|in)\(/g, 'Math.$&')
    return (new Function(`return ${css}`)() as number) / width
  }

  it('fits in the block and the window, but does not get too small to read', () => {
    expect(scale(200, 100)).toBe(1)
    expect(scale(800, 100)).toBeCloseTo(670 / 800)
    expect(scale(100, 800)).toBeCloseTo(700 / 800)
    expect(scale(1784, 57)).toBeCloseTo(MIN_SCALE)
    expect(scale(300, 4000)).toBeCloseTo(MIN_SCALE)
  })
})

describe('the Draw button', () => {
  let Markdown: ComponentType<{ text: string; live?: boolean }>
  const page = globalThis as unknown as { window: unknown; localStorage: unknown }
  const before = { window: page.window, localStorage: page.localStorage }
  const html = (text: string, live = false): string => renderToStaticMarkup(createElement(Markdown, { text, live }))
  const block = (lang: string, code = 'flowchart TD\n  A --> B'): string => `Look:\n\n\`\`\`${lang}\n${code}\n\`\`\`\n`

  beforeEach(async () => {
    page.window = { rulz: { invoke: async () => undefined, on: () => () => undefined }, addEventListener: () => undefined, matchMedia: () => ({ matches: true, addEventListener: () => undefined }) }
    page.localStorage = { getItem: () => null, setItem: () => undefined, removeItem: () => undefined }
    // Loaded by a computed path: the node tsconfig has no JSX setting, so it cannot type-check a .tsx import.
    const path = '../src/renderer/src/components/chat/Markdown.tsx'
    ;({ Markdown } = (await import(/* @vite-ignore */ path)) as { Markdown: typeof Markdown })
  })
  afterEach(() => void Object.assign(page, before))

  it('is on a finished Mermaid block, which shows its code until it is pressed', () => {
    for (const lang of ['mermaid', 'mmd', 'Mermaid']) {
      const out = html(block(lang))
      expect(out, lang).toMatch(/<button[^>]*>.*?Draw<\/button><button[^>]*>.*?Copy<\/button>/)
      expect(out.replace(/<[^>]*>/g, ''), lang).toContain('flowchart TD\n  A --&gt; B')
      expect(out, lang).not.toContain('<img')
    }
  })

  it('is not there while the reply is written', () => {
    expect(html(block('mermaid'), true)).not.toContain('Draw')
    expect(html('```mermaid\nflowchart TD\n  A --', true)).not.toContain('Draw')
  })

  it('is not on other blocks', () => {
    for (const lang of ['svg', 'xml', 'html', 'js', '', 'mermaidx']) {
      const out = html(block(lang, '<svg xmlns="http://www.w3.org/2000/svg"></svg>'))
      expect(out, lang).toContain('Copy')
      expect(out, lang).not.toContain('Draw')
    }
  })
})

describe('the app around it', () => {
  it('keeps its content security policy', () => {
    const config = readFileSync(join(APP, 'electron.vite.config.ts'), 'utf8')
    expect(/const PROD_CSP = \[([\s\S]*?)\]/.exec(config)![1].match(/"[^"]*"/g)).toEqual([
      '"default-src \'self\'"',
      '"script-src \'self\'"',
      '"style-src \'self\' \'unsafe-inline\'"',
      '"img-src \'self\' data: blob:"',
      '"media-src \'self\' blob:"',
      '"font-src \'self\' data:"',
      '"connect-src \'self\'"'
    ])
  })

  it('takes exactly the Mermaid that was tested', () => {
    expect((JSON.parse(readFileSync(join(APP, 'package.json'), 'utf8')) as { devDependencies: Record<string, string> }).devDependencies.mermaid).toBe('13.0.0')
  })
})
