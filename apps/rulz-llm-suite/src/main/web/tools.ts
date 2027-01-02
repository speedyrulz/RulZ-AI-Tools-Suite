// Web tools (0.77.0): web_search (DuckDuckGo, Brave Search or your SearXNG) and fetch_url (a page as text). fetch_url
// opens only public addresses unless Settings allow local ones: every address a host name resolves to is checked, at
// connect time, on each redirect too, so a page cannot send the model to this computer or the local network.
import { lookup as dnsLookup, type LookupAddress } from 'node:dns'
import http from 'node:http'
import https from 'node:https'
import { isIP } from 'node:net'
import { cutAt } from '@shared/tools'
import { formatResults, type WebSearchResult, type WebToolSettings } from '@shared/web'
import { decodeEntities, htmlTitle, htmlToText } from './html'

export const WEB_TOOL_DEFS = [
  {
    name: 'web_search',
    description:
      'Search the web. Returns titles, addresses and short snippets; read a page with fetch_url. ' +
      'Write a short query of key words, as you would type it into a search engine.',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'What to search for.' },
        count: { type: 'integer', description: 'How many results (default 8, at most 20).' }
      },
      required: ['query']
    }
  },
  {
    name: 'fetch_url',
    description:
      'Read a web page (or a plain text or JSON address) as text. Long pages come in parts: the result says the offset to ask for next.',
    inputSchema: {
      type: 'object',
      properties: {
        url: { type: 'string', description: 'The full http:// or https:// address.' },
        offset: { type: 'integer', description: 'Character to start from, for the next part of a long page (default 0).' },
        max_chars: { type: 'integer', description: 'How many characters to return (default 12000, at most 20000).' }
      },
      required: ['url']
    }
  }
]

const MAX_BYTES = 3 * 1024 * 1024
const TIMEOUT_MS = 20_000
/** The longest one page may take in all: the limit above starts again with every byte a page sends. */
const PAGE_MS = 60_000
const MAX_REDIRECTS = 5
const USER_AGENT = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) RulZ-LLM-Suite'

/** Loopback, private, link-local, carrier-grade NAT, multicast and other non-public addresses. */
export function isPrivateAddress(ip: string): boolean {
  const v = isIP(ip)
  if (v === 4) {
    const [a, b] = ip.split('.').map(Number)
    return a === 0 || a === 10 || a === 127 || (a === 100 && b >= 64 && b <= 127) || (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168) || (a === 198 && (b === 18 || b === 19)) || a >= 224
  }
  if (v === 6) {
    const x = ip.toLowerCase()
    // An IPv4 address inside an IPv6 one: mapped, translated, compatible (::1 too) or NAT64.
    const mapped = x.match(/^(?:::(?:ffff:(?:0:)?)?|64:ff9b::)(\d+\.\d+\.\d+\.\d+)$/)
    if (mapped) return isPrivateAddress(mapped[1])
    // The same address as new URL() writes it: ::ffff:7f00:1 is 127.0.0.1. 6to4 (2002:) has it at the start.
    const hex = x.match(/^(?:::(?:ffff:(?:0:)?)?|64:ff9b::)(?:([0-9a-f]{1,4}):)?([0-9a-f]{1,4})$/) ?? x.match(/^2002:([0-9a-f]{0,4}):([0-9a-f]{0,4})/)
    if (hex) {
      const [hi, lo] = [parseInt(hex[1] || '0', 16), parseInt(hex[2] || '0', 16)]
      return isPrivateAddress(`${hi >> 8}.${hi & 255}.${lo >> 8}.${lo & 255}`)
    }
    return x === '::' || x === '::1' || /^f[cd]/.test(x) || /^fe[89a-f]/.test(x) || /^ff/.test(x)
  }
  return true
}

type Lookup = (host: string, opts: { all: true }, cb: (err: NodeJS.ErrnoException | null, addresses: LookupAddress[]) => void) => void

export interface WebToolDeps {
  settings: () => WebToolSettings
  braveKey: () => string | null
  /** For search requests (tests pass a fake). */
  fetch?: typeof fetch
  /** For fetch_url's name resolution (tests pass a fake). */
  lookup?: Lookup
  /** For fetch_url (tests point it at a local server). */
  request?: typeof http.request
  /** Instead of PAGE_MS (tests lower it). */
  pageMs?: number
}

export interface FetchedPage {
  url: string
  status: number
  contentType: string
  body: string
  /** Why `body` is only the start of the page: it was still sending when its time was up, or it is larger than MAX_BYTES. */
  cut?: 'time' | 'size'
}

class WebError extends Error {}

const seconds = (ms: number): string => `${Math.round(ms / 1000)} seconds`

/** The character set a page names in its header, or in a <meta> tag at its start; undefined when neither does. */
function pageCharset(contentType: string, body: Buffer): string | undefined {
  // A byte order mark counts more than any name.
  if (body[0] === 0xef && body[1] === 0xbb && body[2] === 0xbf) return 'utf-8'
  const header = /charset=\s*["']?([\w-]+)/i.exec(contentType)?.[1]?.toLowerCase()
  if (header || (contentType && !/html/i.test(contentType))) return header
  const meta = /<meta\b[^>]*?charset=\s*["']?([\w-]+)/i.exec(body.subarray(0, 2048).toString('latin1'))?.[1]?.toLowerCase()
  // A tag that could be read as single bytes is not in UTF-16, whatever it says.
  return meta?.startsWith('utf-16') ? 'utf-8' : meta
}

/** One GET with redirects followed, every address checked unless local ones are allowed. */
export function fetchPage(url: string, deps: WebToolDeps, signal?: AbortSignal, redirects = 0, until = Date.now() + (deps.pageMs ?? PAGE_MS)): Promise<FetchedPage> {
  let u: URL
  try {
    u = new URL(url)
  } catch {
    return Promise.reject(new WebError(`"${url}" is not a web address.`))
  }
  if (u.protocol !== 'http:' && u.protocol !== 'https:') return Promise.reject(new WebError('Only http:// and https:// addresses can be read.'))
  if (u.username || u.password) return Promise.reject(new WebError('Addresses with a user name or password are not read.'))
  const allowLocal = deps.settings().allowLocal
  const baseLookup: Lookup = deps.lookup ?? ((h, o, cb) => dnsLookup(h, o, cb))
  const guarded = (host: string, opts: unknown, cb: (err: NodeJS.ErrnoException | null, address: string | LookupAddress[], family?: number) => void): void => {
    const all = !!(opts as { all?: boolean } | undefined)?.all
    baseLookup(host, { all: true }, (err, addresses) => {
      if (err) return cb(err, all ? [] : '', 0)
      const bad = addresses.find((a) => isPrivateAddress(a.address))
      if (!allowLocal && (bad || !addresses.length)) {
        return cb(Object.assign(new WebError(`${host} is on this computer or the local network, which fetch_url does not open (Settings > Web tools can allow it).`), { code: 'EBLOCKED' }), all ? [] : '', 0)
      }
      if (all) cb(null, addresses)
      else cb(null, addresses[0].address, addresses[0].family)
    })
  }
  // A literal IP address skips name resolution: check it here.
  const literal = u.hostname.replace(/^\[|\]$/g, '')
  if (isIP(literal) && !allowLocal && isPrivateAddress(literal)) {
    return Promise.reject(new WebError(`${u.hostname} is on this computer or the local network, which fetch_url does not open (Settings > Web tools can allow it).`))
  }
  const request = deps.request ?? (u.protocol === 'https:' ? https.request : http.request)
  return new Promise<FetchedPage>((resolve, reject) => {
    const noAnswer = new WebError(`The page did not answer in ${seconds(deps.pageMs ?? PAGE_MS)}.`)
    let timeUp = (): void => {
      req.destroy(noAnswer)
    }
    const req = request(
      u,
      { method: 'GET', lookup: guarded as never, headers: { 'User-Agent': USER_AGENT, Accept: 'text/html,application/xhtml+xml,text/plain,application/json;q=0.9,*/*;q=0.5' }, signal, timeout: TIMEOUT_MS },
      (res) => {
        const status = res.statusCode ?? 0
        const location = res.headers.location
        if (status >= 300 && status < 400 && location) {
          res.resume()
          if (redirects >= MAX_REDIRECTS) return reject(new WebError('The page redirected too many times.'))
          let next: string
          try {
            next = new URL(location, u).toString()
          } catch {
            return reject(new WebError('The page redirected to an address that is not valid.'))
          }
          fetchPage(next, deps, signal, redirects + 1, until).then(resolve, reject)
          return
        }
        const chunks: Buffer[] = []
        let size = 0
        let cut: FetchedPage['cut']
        timeUp = () => {
          cut ??= 'time'
          // Keep what came, as for a huge page.
          if (!size) reject(noAnswer)
          res.destroy()
        }
        res.on('data', (c: Buffer) => {
          if (cut) return
          size += c.length
          if (size > MAX_BYTES) {
            // Keep what came: a huge page is read from its start.
            cut = 'size'
            chunks.push(c.subarray(0, c.length - (size - MAX_BYTES)))
            res.destroy()
            return
          }
          chunks.push(c)
        })
        res.on('close', () => {
          const buf = Buffer.concat(chunks)
          const contentType = String(res.headers['content-type'] ?? '')
          const charset = pageCharset(contentType, buf)
          let body: string
          try {
            // `stream` leaves out the half letter a cut can end on.
            body = new TextDecoder(charset && charset !== 'utf8' ? charset : 'utf-8').decode(buf, { stream: !!cut })
          } catch {
            body = buf.toString('utf8')
          }
          resolve({ url: u.toString(), status, contentType, body, ...(cut ? { cut } : {}) })
        })
        res.on('error', reject)
      }
    )
    req.on('timeout', () => req.destroy(new WebError('The page did not answer in 20 seconds.')))
    req.on('error', reject)
    const timer = setTimeout(() => timeUp(), Math.max(0, until - Date.now()))
    req.on('close', () => clearTimeout(timer))
    req.end()
  })
}

interface PageText {
  url: string
  status: number
  title: string
  text: string
  at: number
  cut?: FetchedPage['cut']
}

/** The last long pages of each user of the tool, so their next parts need no new download. */
const longPages = new WeakMap<WebToolDeps, Map<string, PageText>>()
const KEEP_PAGES = 4
const KEEP_PAGE_CHARS = 6 * 1024 * 1024
const KEEP_PAGE_MS = 5 * 60_000

/** Makes `page` the newest of the kept ones and drops the oldest over the limits. */
function keepPage(pages: Map<string, PageText>, key: string, page: PageText): void {
  pages.set(key, page)
  let chars = [...pages.values()].reduce((n, p) => n + p.text.length, 0)
  for (const [k, p] of pages) {
    if (pages.size <= KEEP_PAGES && chars <= KEEP_PAGE_CHARS) break
    pages.delete(k)
    chars -= p.text.length
  }
}

const clampInt = (v: unknown, def: number, min: number, max: number): number => (typeof v === 'number' && Number.isFinite(v) ? Math.max(min, Math.min(max, Math.floor(v))) : def)

/** fetch_url: the page's text, one part of it. */
export async function fetchUrlTool(args: Record<string, unknown>, deps: WebToolDeps, signal?: AbortSignal): Promise<{ text: string; isError: boolean }> {
  const url = typeof args.url === 'string' ? args.url.trim() : ''
  if (!url) return { text: 'Give the address to read in url.', isError: true }
  const pages = longPages.get(deps) ?? new Map<string, PageText>()
  longPages.set(deps, pages)
  // With the switch in the key, a page read while local addresses were allowed is checked again once they are not.
  const key = `${deps.settings().allowLocal} ${url}`
  const kept = pages.get(key)
  // From the start a page is always read anew.
  let page = kept && !signal?.aborted && clampInt(args.offset, 0, 0, Infinity) > 0 && Date.now() - kept.at < KEEP_PAGE_MS ? kept : null
  if (!page) {
    pages.delete(key)
    let got: FetchedPage
    try {
      got = await fetchPage(url, deps, signal)
    } catch (e) {
      return { text: `Could not read ${url}: ${(e as Error).message}`, isError: true }
    }
    const ct = got.contentType.toLowerCase()
    if (ct && !/text\/|json|xml|javascript/.test(ct)) return { text: `${got.url} is ${got.contentType.split(';')[0]}, not text, so it was not read.`, isError: true }
    const isHtml = /html/.test(ct) || (!ct && /<html|<body/i.test(got.body.slice(0, 2000)))
    page = { url: got.url, status: got.status, title: isHtml ? htmlTitle(got.body) : '', text: isHtml ? htmlToText(got.body) : got.body, at: Date.now(), cut: got.cut }
  }
  const { title, text } = page
  const offset = cutAt(text, clampInt(args.offset, 0, 0, Math.max(0, text.length)))
  const max = clampInt(args.max_chars, 12000, 500, 20000)
  const part = text.slice(offset, cutAt(text, offset + max))
  const end = offset + part.length
  if (page !== kept && page.status < 400 && part.length < text.length) keepPage(pages, key, page)
  const head = [`${title ? `${title}\n` : ''}${page.url}${page.status >= 400 ? ` (HTTP ${page.status})` : ''}`, `Characters ${offset.toLocaleString('en-US')}–${end.toLocaleString('en-US')} of ${text.length.toLocaleString('en-US')}.`]
  const tail = end < text.length ? `\n\n[More: call fetch_url with offset ${end}.]` : page.cut ? `\n\n[${page.cut === 'size' ? `The page is larger than ${MAX_BYTES / (1024 * 1024)} MB` : `The page was still sending after ${seconds(deps.pageMs ?? PAGE_MS)}`}, so it was cut off here.]` : ''
  return { text: `${head.join('\n')}\n\n${part || '(no text)'}${tail}`, isError: page.status >= 400 }
}

/** DuckDuckGo's HTML results page, read without a key. */
export function parseDuckDuckGo(html: string, count: number): WebSearchResult[] {
  const out: WebSearchResult[] = []
  const blocks = html.split(/(?=<div[^>]+class="[^"]*\bresult\b[^"]*")/i).filter((b) => /^<div/i.test(b))
  for (const b of blocks) {
    if (/^<div[^>]+class="[^"]*result--ad\b/i.test(b)) continue
    const a = b.match(/<a[^>]+class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/i)
    if (!a) continue
    let href = decodeEntities(a[1])
    const uddg = href.match(/[?&]uddg=([^&]+)/)
    if (uddg) href = decodeURIComponent(uddg[1])
    if (href.startsWith('//')) href = `https:${href}`
    if (!/^https?:\/\//.test(href)) continue
    const snip = b.match(/class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)<\/(a|div|td)>/i)
    const clean = (s: string): string => decodeEntities(s.replace(/<[^>]+>/g, '')).replace(/\s+/g, ' ').trim()
    out.push({ title: clean(a[2]), url: href, snippet: snip ? clean(snip[1]) : '' })
    if (out.length >= count) break
  }
  return out
}

export async function searchWeb(query: string, count: number, deps: WebToolDeps, signal?: AbortSignal): Promise<WebSearchResult[]> {
  const s = deps.settings()
  const f = deps.fetch ?? fetch
  const timeout = AbortSignal.timeout(TIMEOUT_MS)
  const sig = signal ? AbortSignal.any([signal, timeout]) : timeout
  if (s.provider === 'brave') {
    const key = deps.braveKey()
    if (!key) throw new WebError('No Brave Search key is saved (Settings > Web tools).')
    const res = await f(`https://api.search.brave.com/res/v1/web/search?q=${encodeURIComponent(query)}&count=${count}`, { headers: { Accept: 'application/json', 'X-Subscription-Token': key }, signal: sig })
    if (!res.ok) throw new WebError(res.status === 401 || res.status === 403 ? 'Brave Search refused the key.' : `Brave Search answered HTTP ${res.status}.`)
    const j = (await res.json()) as { web?: { results?: { title?: string; url?: string; description?: string }[] } }
    return (j.web?.results ?? []).slice(0, count).map((r) => ({ title: decodeEntities((r.title ?? '').replace(/<[^>]+>/g, '')), url: r.url ?? '', snippet: decodeEntities((r.description ?? '').replace(/<[^>]+>/g, '')) })).filter((r) => r.url)
  }
  if (s.provider === 'searxng') {
    const base = s.searxngUrl.trim().replace(/\/+$/, '')
    if (!/^https?:\/\//.test(base)) throw new WebError('Set the address of your SearXNG instance (Settings > Web tools).')
    const res = await f(`${base}/search?q=${encodeURIComponent(query)}&format=json`, { headers: { Accept: 'application/json' }, signal: sig })
    if (!res.ok) throw new WebError(res.status === 403 ? 'SearXNG refused JSON output: add "json" to search.formats in its settings.yml.' : `SearXNG answered HTTP ${res.status}.`)
    const j = (await res.json()) as { results?: { title?: string; url?: string; content?: string }[] }
    return (j.results ?? []).slice(0, count).map((r) => ({ title: r.title ?? '', url: r.url ?? '', snippet: r.content ?? '' })).filter((r) => r.url)
  }
  const res = await f('https://html.duckduckgo.com/html/', {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded', 'User-Agent': USER_AGENT },
    body: `q=${encodeURIComponent(query)}`,
    signal: sig
  })
  if (!res.ok) throw new WebError(`DuckDuckGo answered HTTP ${res.status}. If it keeps refusing, use Brave Search or SearXNG (Settings > Web tools).`)
  const html = await res.text()
  const results = parseDuckDuckGo(html, count)
  if (!results.length && /anomaly|captcha|challenge/i.test(html)) throw new WebError('DuckDuckGo asked for a check that a program cannot pass. Try again later, or use Brave Search or SearXNG (Settings > Web tools).')
  return results
}

/** web_search: the results as text. */
export async function webSearchTool(args: Record<string, unknown>, deps: WebToolDeps, signal?: AbortSignal): Promise<{ text: string; isError: boolean }> {
  const query = typeof args.query === 'string' ? args.query.trim() : ''
  if (!query) return { text: 'Give what to search for in query.', isError: true }
  const count = clampInt(args.count, 8, 1, 20)
  try {
    return { text: formatResults(query, await searchWeb(query, count, deps, signal)), isError: false }
  } catch (e) {
    return { text: `The search failed: ${(e as Error).message}`, isError: true }
  }
}

/** Runs a web tool, or null when `name` is not one. */
export function runWebTool(name: string, args: Record<string, unknown>, deps: WebToolDeps | undefined, signal?: AbortSignal): Promise<{ text: string; isError: boolean }> | null {
  if (name !== 'web_search' && name !== 'fetch_url') return null
  if (!deps || !deps.settings().enabled) return Promise.resolve({ text: 'The web tools are off (Settings > Web tools).', isError: true })
  return name === 'web_search' ? webSearchTool(args, deps, signal) : fetchUrlTool(args, deps, signal)
}
