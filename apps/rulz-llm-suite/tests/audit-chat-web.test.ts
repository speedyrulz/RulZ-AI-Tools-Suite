// fetch_url: pages inside a form, page character sets, IPv4-mapped IPv6 addresses and pages over the size limit.
import http from 'node:http'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { DEFAULT_WEB_SETTINGS } from '../src/shared/web'
import { fetchUrlTool, isPrivateAddress, type WebToolDeps } from '../src/main/web/tools'

// "Привет" in windows-1251.
const CP1251 = Buffer.from([0xcf, 0xf0, 0xe8, 0xe2, 0xe5, 0xf2])

describe('fetch_url', () => {
  let server: http.Server
  let port: number
  const deps = (allowLocal: boolean): WebToolDeps => ({ settings: () => ({ ...DEFAULT_WEB_SETTINGS, enabled: true, allowLocal }), braveKey: () => null })
  const read = (path: string) => fetchUrlTool({ url: `http://127.0.0.1:${port}${path}` }, deps(true))

  beforeEach(async () => {
    server = http.createServer((req, res) => {
      if (req.url === '/form') return void res.writeHead(200, { 'content-type': 'text/html' }).end('<html><body><form id="aspnetForm" method="post" action="./"><input type="hidden" name="__VIEWSTATE" value="x"><div><h1>News</h1><p>The whole article.</p></div></form></body></html>')
      if (req.url === '/quoted') return void res.writeHead(200, { 'content-type': 'text/html; charset="windows-1251"' }).end(CP1251)
      if (req.url === '/meta') return void res.writeHead(200, { 'content-type': 'text/html' }).end(Buffer.concat([Buffer.from('<html><head><meta charset="windows-1251"></head><body><p>'), CP1251, Buffer.from('</p></body></html>')]))
      if (req.url === '/bom') return void res.writeHead(200, { 'content-type': 'text/html' }).end('\uFEFF<html><head><meta charset="windows-1251"></head><body><p>Привет</p></body></html>')
      if (req.url === '/huge') return void res.writeHead(200, { 'content-type': 'text/plain' }).end('start of page ' + 'y'.repeat(5 * 1024 * 1024))
      res.writeHead(200, { 'content-type': 'text/html' }).end('<p>secret local page</p>')
    })
    await new Promise<void>((r) => server.listen(0, '127.0.0.1', () => r()))
    port = (server.address() as { port: number }).port
  })
  afterEach(async () => {
    server.closeAllConnections()
    await new Promise<void>((r) => server.close(() => r()))
  })

  it('reads a page whose whole content sits in one form (ASP.NET Web Forms)', async () => {
    expect((await read('/form')).text).toContain('The whole article.')
  })
  it('reads a quoted charset', async () => {
    expect((await read('/quoted')).text).toContain('Привет')
  })
  it('reads the charset the page itself names', async () => {
    expect((await read('/meta')).text).toContain('Привет')
  })
  it('trusts a byte order mark more than the charset the page names', async () => {
    expect((await read('/bom')).text).toContain('Привет')
  })
  it('reads the start of a page over the size limit', async () => {
    const r = await read('/huge')
    expect(r.text).toContain('start of page')
    expect(r.isError).toBe(false)
  })
  it('knows a local IPv4 address written as IPv6', async () => {
    // new URL() writes [::ffff:127.0.0.1] as [::ffff:7f00:1].
    expect(isPrivateAddress('::ffff:7f00:1')).toBe(true)
    expect(isPrivateAddress('::ffff:808:808')).toBe(false)
    // Translated, compatible, NAT64, 6to4 and site-local forms.
    for (const ip of ['::ffff:0:7f00:1', '::7f00:1', '::127.0.0.1', '64:ff9b::a00:1', '64:ff9b::192.168.1.1', '2002:7f00:1::', '2002:a00::1', 'fec0::1', '::1', '::']) expect(isPrivateAddress(ip), ip).toBe(true)
    for (const ip of ['64:ff9b::808:808', '2002:808:808::1', '2001:4860:4860::8888']) expect(isPrivateAddress(ip), ip).toBe(false)
    const r = await fetchUrlTool({ url: `http://[::ffff:127.0.0.1]:${port}/` }, deps(false))
    expect(r.text).toMatch(/local network/)
    expect(r.text).not.toContain('secret local page')
  })
})
