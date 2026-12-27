// Web tools (0.77.0): addresses fetch_url refuses, page text, search providers with a fake fetch, a local server for
// fetch_url, and the switch that hides the tools. No internet.
import http from 'node:http'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { isStaticReTool, PRACTICE_HIDDEN_TOOLS } from '../src/shared/re'
import { availableToolsOf } from '../src/shared/toolSession'
import type { McpServerStatus } from '../src/shared/types'
import { DEFAULT_WEB_SETTINGS, FETCH_URL_TOOL, WEB_SEARCH_TOOL, type WebToolSettings } from '../src/shared/web'
import { decodeEntities, htmlTitle, htmlToText } from '../src/main/web/html'
import { fetchUrlTool, isPrivateAddress, parseDuckDuckGo, runWebTool, searchWeb, type WebToolDeps } from '../src/main/web/tools'
import { settingsSchema } from '../src/main/settings/schema'

const on = (over: Partial<WebToolSettings> = {}): WebToolSettings => ({ ...DEFAULT_WEB_SETTINGS, enabled: true, ...over })

describe('addresses', () => {
  it('knows which ones are on this computer or the local network', () => {
    for (const ip of ['127.0.0.1', '10.1.2.3', '192.168.1.10', '172.16.0.1', '169.254.1.1', '100.64.0.1', '0.0.0.0', '::1', 'fd00::1', 'fe80::1', '::ffff:127.0.0.1', '224.0.0.1']) expect(isPrivateAddress(ip), ip).toBe(true)
    for (const ip of ['8.8.8.8', '1.1.1.1', '172.32.0.1', '2606:4700::1111']) expect(isPrivateAddress(ip), ip).toBe(false)
  })
})

describe('page text', () => {
  it('keeps headings, paragraphs and list items, drops scripts, styles and navigation', () => {
    const html = '<html><head><title>A &amp; B</title><style>x{}</style></head><body><nav>Menu</nav><h1>Hello</h1><p>One&nbsp;two <b>three</b>.</p><script>evil()</script><ul><li>a</li><li>b</li></ul><table><tr><td>x</td><td>y</td></tr></table><footer>foot</footer></body></html>'
    expect(htmlTitle(html)).toBe('A & B')
    const text = htmlToText(html)
    expect(text).toContain('# Hello')
    expect(text).toContain('One two three.')
    expect(text).toContain('- a\n- b')
    expect(text).toContain('x | y')
    expect(text).not.toMatch(/evil|Menu|foot|x\{\}/)
    expect(decodeEntities('&#65;&#x42;&lt;&unknown;')).toBe('AB<&unknown;')
    expect(decodeEntities('M&uuml;nchen &Uuml;ber caf&eacute; &szlig; &rarr; &le; &minus; &alpha;&Omega; &frac12; &yuml;')).toBe('München Über café ß → ≤ − αΩ ½ ÿ')
    expect(decodeEntities('&AMP;&NBSP;&constructor; Donau&shy;dampf')).toBe('& &constructor; Donaudampf')
  })
})

describe('searching', () => {
  const fakeFetch = (handler: (url: string, init?: RequestInit) => Response) => (async (url: string | URL | Request, init?: RequestInit) => handler(String(url), init)) as typeof fetch

  it('reads DuckDuckGo results, unwrapping its redirect links and skipping ads', () => {
    const html =
      '<div class="result results_links result--ad"><a class="result__a" href="https://ad.example">Ad</a></div>' +
      '<div class="result results_links"><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa&amp;rut=x">Example <b>A</b></a><a class="result__snippet" href="#">Snippet &amp; more</a></div>' +
      '<div class="result results_links"><a class="result__a" href="https://b.example/">B</a></div>'
    expect(parseDuckDuckGo(html, 10)).toEqual([
      { title: 'Example A', url: 'https://example.com/a', snippet: 'Snippet & more' },
      { title: 'B', url: 'https://b.example/', snippet: '' }
    ])
    // A page that starts with a result keeps it.
    expect(parseDuckDuckGo('<div class="result"><a class="result__a" href="https://c.example/">C</a></div>', 5)).toHaveLength(1)
  })

  it('uses the Brave key, and says plainly when there is none', async () => {
    let seen: Headers | undefined
    const deps: WebToolDeps = {
      settings: () => on({ provider: 'brave' }),
      braveKey: () => 'k123',
      fetch: fakeFetch((url, init) => {
        seen = new Headers(init?.headers)
        expect(url).toContain('q=rulz%20suite')
        return Response.json({ web: { results: [{ title: '<strong>R</strong>', url: 'https://r.example', description: 'd' }] } })
      })
    }
    expect(await searchWeb('rulz suite', 5, deps)).toEqual([{ title: 'R', url: 'https://r.example', snippet: 'd' }])
    expect(seen?.get('x-subscription-token')).toBe('k123')
    await expect(searchWeb('x', 5, { ...deps, braveKey: () => null })).rejects.toThrow(/No Brave Search key/)
  })

  it('asks SearXNG for JSON and explains a refusal', async () => {
    const deps: WebToolDeps = { settings: () => on({ provider: 'searxng', searxngUrl: 'http://localhost:8888/' }), braveKey: () => null, fetch: fakeFetch((url) => (url.includes('format=json') ? Response.json({ results: [{ title: 't', url: 'https://t.example', content: 'c' }] }) : new Response('', { status: 500 }))) }
    expect(await searchWeb('x', 3, deps)).toHaveLength(1)
    const refused: WebToolDeps = { ...deps, fetch: fakeFetch(() => new Response('', { status: 403 })) }
    await expect(searchWeb('x', 3, refused)).rejects.toThrow(/search.formats/)
  })

  it('is off until switched on', async () => {
    expect(await runWebTool('web_search', { query: 'x' }, { settings: () => DEFAULT_WEB_SETTINGS, braveKey: () => null })).toMatchObject({ isError: true, text: expect.stringMatching(/off/) })
    expect(runWebTool('grep', {}, undefined)).toBeNull()
  })
})

describe('fetch_url', () => {
  let server: http.Server
  let port: number
  beforeEach(async () => {
    server = http.createServer((req, res) => {
      if (req.url === '/redirect') return void res.writeHead(302, { location: '/page' }).end()
      if (req.url === '/image') return void res.writeHead(200, { 'content-type': 'image/png' }).end('png')
      if (req.url === '/long') return void res.writeHead(200, { 'content-type': 'text/plain' }).end('x'.repeat(3000))
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' }).end('<title>Page</title><p>Hello from the page</p>')
    })
    await new Promise<void>((r) => server.listen(0, '127.0.0.1', () => r()))
    port = (server.address() as { port: number }).port
  })
  afterEach(async () => {
    server.closeAllConnections()
    await new Promise<void>((r) => server.close(() => r()))
  })
  // A name that "resolves" to this computer, like a public name pointed at 127.0.0.1.
  const lookup: WebToolDeps['lookup'] = (_h, _o, cb) => cb(null, [{ address: '127.0.0.1', family: 4 }])

  it('refuses this computer, also behind a name, unless local addresses are allowed', async () => {
    const off: WebToolDeps = { settings: () => on(), braveKey: () => null, lookup }
    expect((await fetchUrlTool({ url: `http://127.0.0.1:${port}/` }, off)).text).toMatch(/local network/)
    expect((await fetchUrlTool({ url: `http://looks-public.test:${port}/` }, off)).text).toMatch(/local network/)
    expect((await fetchUrlTool({ url: 'file:///etc/passwd' }, off)).text).toMatch(/Only http/)
    const allowed: WebToolDeps = { settings: () => on({ allowLocal: true }), braveKey: () => null, lookup }
    const r = await fetchUrlTool({ url: `http://looks-public.test:${port}/redirect` }, allowed)
    expect(r.isError).toBe(false)
    expect(r.text).toMatch(/^Page\nhttp:\/\/looks-public\.test:\d+\/page/)
    expect(r.text).toContain('Hello from the page')
  })

  it('reads long text in parts and refuses what is not text', async () => {
    const deps: WebToolDeps = { settings: () => on({ allowLocal: true }), braveKey: () => null }
    const first = await fetchUrlTool({ url: `http://127.0.0.1:${port}/long`, max_chars: 1000 }, deps)
    expect(first.text).toContain('Characters 0–1,000 of 3,000.')
    expect(first.text).toContain('offset 1000')
    const last = await fetchUrlTool({ url: `http://127.0.0.1:${port}/long`, offset: 2500, max_chars: 1000 }, deps)
    expect(last.text).not.toContain('[More:')
    expect((await fetchUrlTool({ url: `http://127.0.0.1:${port}/image` }, deps)).text).toMatch(/not text/)
  })
})

describe('where the tools show up', () => {
  const servers = [{ name: 'rulz', transport: 'builtin', state: 'connected', log: [], tools: [WEB_SEARCH_TOOL, FETCH_URL_TOOL, 'rulz__grep'].map((q) => ({ qualifiedName: q, server: 'rulz', name: q.slice(6) })) }] as unknown as McpServerStatus[]

  it('only once switched on, never in practice sessions, and always asking', () => {
    expect(availableToolsOf(servers, { disabledTools: [] }).map((t) => t.qualifiedName)).toEqual(['rulz__grep'])
    expect(availableToolsOf(servers, { disabledTools: [], web: { enabled: true } }).map((t) => t.qualifiedName)).toEqual([WEB_SEARCH_TOOL, FETCH_URL_TOOL, 'rulz__grep'])
    expect(PRACTICE_HIDDEN_TOOLS).toEqual(expect.arrayContaining([WEB_SEARCH_TOOL, FETCH_URL_TOOL]))
    expect(isStaticReTool('rulz', 'web_search')).toBe(false)
    expect(isStaticReTool('rulz', 'fetch_url')).toBe(false)
    expect(isStaticReTool('rulz', 'list_directory')).toBe(true)
  })

  it('keeps the settings through the schema, with off as the default', () => {
    expect(settingsSchema.parse({}).web).toEqual(DEFAULT_WEB_SETTINGS)
    expect(settingsSchema.parse({ web: { enabled: true, provider: 'bad', searxngUrl: 5 } }).web).toEqual({ ...DEFAULT_WEB_SETTINGS, enabled: true })
  })
})
