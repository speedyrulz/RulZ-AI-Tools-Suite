// Text cut for a request must not end in half an emoji: JSON.stringify writes the half as "\ud83d", which llama-server's
// JSON parser refuses, so the whole request fails.
import http from 'node:http'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { McpManager } from '../src/main/mcp/manager'
import { truncateResult } from '../src/main/mcp/config'
import { matchesOnPage, renderPages } from '../src/main/pdf/text'
import { chunkText } from '../src/main/rag/chunk'
import { htmlToText } from '../src/main/web/html'
import { fetchUrlTool } from '../src/main/web/tools'
import { withinBudget } from '../src/shared/rag'
import { compactToolResult } from '../src/shared/tools'
import { DEFAULT_WEB_SETTINGS } from '../src/shared/web'

/** Whether every surrogate has its other half (String.isWellFormed, not in the TS lib used here). */
const whole = (s: string): boolean => !/[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/.test(s)
// An odd first character puts every even cut inside an emoji.
const emoji = (n: number): string => 'x' + '😀'.repeat(n)

describe('text cut inside an emoji', () => {
  it('stays valid when an older tool result is shortened', () => {
    expect(whole(compactToolResult(emoji(1000)))).toBe(true)
    expect(whole(compactToolResult('😀'.repeat(1000) + 'x'))).toBe(true)
  })

  it('stays valid when a long line is split for a document index', () => {
    expect(chunkText(emoji(2000), 'txt').every((c) => whole(c.text))).toBe(true)
  })

  it('stays valid when an excerpt is cut to the token budget', () => {
    expect(whole(withinBudget([{ folderId: 'f', folder: 'n', file: 'a.md', score: 1, text: emoji(1000) }], 200)[0].text)).toBe(true)
  })

  it('stays valid when a web page is read in parts, and no character is lost between them', async () => {
    const text = emoji(1000)
    const server = http.createServer((_q, res) => void res.writeHead(200, { 'content-type': 'text/plain; charset=utf-8' }).end(text))
    await new Promise<void>((r) => server.listen(0, '127.0.0.1', () => r()))
    try {
      const url = `http://127.0.0.1:${(server.address() as { port: number }).port}/`
      const r = await fetchUrlTool({ url, max_chars: 1000 }, { settings: () => ({ ...DEFAULT_WEB_SETTINGS, enabled: true, allowLocal: true }), braveKey: () => null })
      expect(r.isError).toBe(false)
      expect(whole(r.text)).toBe(true)
      let read = ''
      for (let offset: number | undefined = 0; offset !== undefined; ) {
        const part: string = (await fetchUrlTool({ url, max_chars: 1000, offset }, { settings: () => ({ ...DEFAULT_WEB_SETTINGS, enabled: true, allowLocal: true }), braveKey: () => null })).text
        const more: RegExpMatchArray | null = part.match(/\n\n\[More: call fetch_url with offset (\d+)\.\]$/)
        read += part.slice(part.indexOf('\n\n') + 2, more ? more.index : undefined)
        offset = more ? Number(more[1]) : undefined
      }
      expect(read).toBe(text)
    } finally {
      server.closeAllConnections()
      await new Promise<void>((r) => server.close(() => r()))
    }
  })

  it('stays valid when a tool result is cut to its limit', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rulz-cut-'))
    const file = join(dir, 'mcp.json')
    writeFileSync(file, '{"mcpServers":{}}')
    // The skills tool stands in for any built-in tool with a long answer.
    const mgr = new McpManager(file, () => undefined)
    try {
      await mgr.init()
      const m = mgr as unknown as { skills: unknown }
      m.skills = { load: async () => ({ text: emoji(200_000), isError: false }), list: () => [] }
      const r = await mgr.callTool({ name: 'rulz__load_skill', arguments: '{"name":"a"}' })
      expect(r.text).toContain('[truncated')
      expect(whole(r.text)).toBe(true)
    } finally {
      await mgr.dispose()
      rmSync(dir, { recursive: true, force: true })
    }
  })

  it('stays valid in the snippets of a PDF search', () => {
    // Letters of a formula are two units each: one of the two texts has a cut inside one, wherever the snippet ends.
    for (const pad of ['', 'x']) {
      const m = matchesOnPage(1, `${'𝑥'.repeat(300)}${pad}energy${pad}${'𝑥'.repeat(300)}`, 'energy')!
      expect(m.snippets[0]).toContain('energy')
      expect(whole(m.snippets[0])).toBe(true)
    }
  })

  it('stays valid when a long PDF page is read in parts, and no character is lost between them', () => {
    for (const pad of ['', 'x']) {
      const text = pad + '😀'.repeat(3000)
      let read = ''
      for (let offset: number | undefined = 0; offset !== undefined; ) {
        const r = renderPages({ name: 'a.pdf', pageCount: 1 }, [1], [{ page: 1, text }], { offset, budget: 2001 })
        expect(whole(r.text)).toBe(true)
        read += r.text.match(/[x😀]+$|[x😀]+(?=\n\n\()/u)![0]
        offset = r.next?.offset
      }
      expect(read).toBe(text)
    }
  })

  it('stays valid when a web page or a tool gives half a character itself', () => {
    expect(htmlToText('<p>a &#55357; b &#xD83D;&#xDE00;</p>')).toBe('a \uFFFD b 😀')
    expect(truncateResult('a \ud83d b 😀')).toBe('a \uFFFD b 😀')
  })
})
