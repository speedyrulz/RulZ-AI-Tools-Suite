// fetch_url downloads a long page once for all its parts, and the shared handling of MCP arguments and results.
import http from 'node:http'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_WEB_SETTINGS } from '../src/shared/web'
import { fetchUrlTool, type WebToolDeps } from '../src/main/web/tools'
import { parseToolArgs, toolResultText, truncateResult } from '../src/main/mcp/config'

describe('fetch_url on a page in parts', () => {
  let server: http.Server
  let port: number
  let requests: string[]
  let allowLocal: boolean
  let status: number
  const newDeps = (): WebToolDeps => ({ settings: () => ({ ...DEFAULT_WEB_SETTINGS, enabled: true, allowLocal }), braveKey: () => null })
  let deps: WebToolDeps
  const read = (path: string, offset?: number, signal?: AbortSignal) => fetchUrlTool({ url: `http://127.0.0.1:${port}${path}`, offset, max_chars: 1000 }, deps, signal)
  beforeEach(async () => {
    requests = []
    allowLocal = true
    status = 200
    deps = newDeps()
    server = http.createServer((req, res) => {
      requests.push(req.url!)
      if (req.url === '/moved') return void res.writeHead(302, { location: '/page' }).end()
      // The text differs at each download.
      const n = requests.length
      res.writeHead(status, { 'content-type': 'text/html' }).end(`<title>Page ${n}</title><p>${`w${n} `.repeat(1000)}</p>`)
    })
    await new Promise<void>((r) => server.listen(0, '127.0.0.1', () => r()))
    port = (server.address() as { port: number }).port
  })
  afterEach(async () => {
    vi.restoreAllMocks()
    server.closeAllConnections()
    await new Promise<void>((r) => server.close(() => r()))
  })

  it('downloads it once, and reads the parts from that text', async () => {
    const first = await read('/moved')
    expect(first.text).toContain('offset 1000')
    const second = await read('/moved', 1000)
    expect(requests).toEqual(['/moved', '/page'])
    expect(second.text).toMatch(/^Page 2\nhttp:\/\/127\.0\.0\.1:\d+\/page\nCharacters 1,000–2,000 of 3,006\./)
    expect(second.text).toContain('w2 w2')
    expect((await read('/moved', 2500)).text).not.toContain('[More:')
    expect(requests).toHaveLength(2)
  })

  it('downloads it again from the start, after some minutes, and for other users of the tool', async () => {
    await read('/a')
    await read('/a')
    expect(requests).toHaveLength(2)
    expect((await read('/a', 1000)).text).toContain('w2 ')
    expect(requests).toHaveLength(2)
    const t = Date.now()
    vi.spyOn(Date, 'now').mockReturnValue(t + 6 * 60_000)
    await read('/a', 1000)
    expect(requests).toHaveLength(3)
    deps = newDeps()
    await read('/a', 1000)
    expect(requests).toHaveLength(4)
  })

  it('still refuses a local address once Settings do not allow it, and a stopped call', async () => {
    await read('/a')
    const stop = new AbortController()
    stop.abort()
    expect((await read('/a', 1000, stop.signal)).isError).toBe(true)
    allowLocal = false
    expect((await read('/a', 1000)).text).toMatch(/local network/)
  })

  it('keeps no error page and only a few pages', async () => {
    status = 500
    await read('/err')
    status = 200
    expect(await read('/err', 1000)).toMatchObject({ isError: false })
    expect(requests).toHaveLength(2)
    for (const p of ['/1', '/2', '/3', '/4', '/5']) await read(p)
    requests = []
    await read('/5', 1000)
    await read('/2', 1000)
    expect(requests).toEqual([])
    await read('/1', 1000)
    expect(requests).toEqual(['/1'])
  })
})

describe('MCP arguments and results', () => {
  it('reads arguments, none as an empty object, and says what was not JSON', () => {
    expect(parseToolArgs('{"a":1}')).toEqual({ args: { a: 1 } })
    expect(parseToolArgs('  ')).toEqual({ args: {} })
    expect(parseToolArgs(' {a')).toEqual({ error: { text: 'The tool arguments were not valid JSON:  {a', isError: true } })
  })

  it('takes null as no arguments, and says that other values are not arguments', () => {
    expect(parseToolArgs('null')).toEqual({ args: {} })
    for (const t of ['[1]', '"x"', '5', 'true']) expect(parseToolArgs(t), t).toEqual({ error: { text: expect.stringContaining(`must be a JSON object such as {"name": "value"}, not: ${t}`), isError: true } })
  })

  it('cuts a long result without splitting a character, and falls back to structured content', () => {
    expect(truncateResult('x'.repeat(24000))).toHaveLength(24000)
    expect(truncateResult(`${'x'.repeat(23999)}\u{1F600}yy`)).toBe(`${'x'.repeat(23999)}\n…[truncated 3 characters]`)
    expect(toolResultText({ content: [{ type: 'text', text: 'hi' }], structuredContent: { a: 1 } })).toBe('hi')
    expect(toolResultText({ content: [], structuredContent: { a: 1 } })).toBe('{"a":1}')
  })
})
