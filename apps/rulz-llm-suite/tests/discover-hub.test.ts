// Discover: Hub search and tree parsing from recorded replies, choice grouping (shards, folders, extras), the paging of
// a repository's files, and the rule that the token only goes to huggingface.co.
import { describe, expect, it } from 'vitest'
import search from './fixtures/discover/hub-search.json'
import page1 from './fixtures/discover/hub-tree-page1.json'
import page2 from './fixtures/discover/hub-tree-page2.json'
import { groupRepoFiles } from '../src/main/discover/choices'
import {
  cleanSearch,
  hubFailure,
  hubGet,
  listRepoFiles,
  nextLink,
  parseSearch,
  parseTree,
  resolveUrl,
  searchRepos,
  searchUrl,
  type HubDeps
} from '../src/main/discover/hub'
import { bytesOf, CDN_HOST, fakeHub } from './helpers/discoverFakes'

describe('search', () => {
  it('builds the Hub address with the filter, sort and trimmed fields', () => {
    const u = new URL(searchUrl(cleanSearch({ query: '  qwen 4  ', sort: 'likes', limit: 500 })))
    expect(u.origin + u.pathname).toBe('https://huggingface.co/api/models')
    expect(u.searchParams.get('filter')).toBe('gguf')
    expect(u.searchParams.get('search')).toBe('qwen 4')
    expect(u.searchParams.get('sort')).toBe('likes')
    expect(u.searchParams.get('direction')).toBe('-1')
    expect(u.searchParams.get('limit')).toBe('100')
    expect(u.searchParams.getAll('expand[]')).toEqual(['author', 'downloads', 'likes', 'lastModified', 'gated', 'private'])
    expect(u.searchParams.has('cursor')).toBe(false)
  })

  it('falls back to downloads sort and omits an empty query', () => {
    const r = cleanSearch({ query: '', sort: 'nonsense' })
    expect(r).toMatchObject({ query: '', sort: 'downloads', limit: 30, cursor: null })
    expect(new URL(searchUrl(r)).searchParams.has('search')).toBe(false)
  })

  it('refuses a text that is too long or a page marker with odd characters', () => {
    expect(() => cleanSearch({ query: 'x'.repeat(201) })).toThrow(/too long/)
    expect(() => cleanSearch({ query: 'a', cursor: 'a b<script>' })).toThrow(/not valid/)
  })

  it('parses a recorded reply: ids, gated flag, dates, and drops entries without owner/name', () => {
    const link = '<https://huggingface.co/api/models?filter=gguf&limit=2&cursor=eyJhIjoxfQ%3D%3D>; rel="next"'
    const res = parseSearch(search, link)
    expect(res.repos.map((r) => r.id)).toEqual(['unsloth/Qwen4-35B-A3B-GGUF', 'acme/Gated-8B-GGUF', 'ggml-org/gemma-3-270m-GGUF'])
    expect(res.repos[0]).toEqual({
      id: 'unsloth/Qwen4-35B-A3B-GGUF',
      author: 'unsloth',
      name: 'Qwen4-35B-A3B-GGUF',
      downloads: 28462711,
      likes: 3813,
      lastModified: '2026-12-09T11:43:14.000Z',
      gated: false,
      private: false
    })
    expect(res.repos[1].gated).toBe(true)
    expect(res.repos[2]).toMatchObject({ author: 'ggml-org', downloads: null, likes: null, lastModified: null })
    // The cursor goes back out encoded, and the request decodes it once.
    expect(res.nextCursor).toBe('eyJhIjoxfQ%3D%3D')
    expect(new URL(searchUrl(cleanSearch({ query: 'a', cursor: res.nextCursor }))).searchParams.get('cursor')).toBe('eyJhIjoxfQ==')
  })

  it('has no next page without a Link header', () => {
    expect(parseSearch([], null).nextCursor).toBeNull()
    expect(nextLink('<https://x/y>; rel="prev"')).toBeNull()
    expect(nextLink('<https://a/b>; rel="xet-auth", <https://c/d?cursor=1>; rel="next"')).toBe('https://c/d?cursor=1')
  })

  it('asks the Hub through the injected fetch', async () => {
    const calls: string[] = []
    const deps: HubDeps = {
      token: async () => null,
      fetch: (async (url: string) => {
        calls.push(url)
        return new Response(JSON.stringify(search), { headers: { link: '<https://huggingface.co/api/models?cursor=zz>; rel="next"' } })
      }) as unknown as typeof fetch
    }
    const res = await searchRepos(deps, { query: 'gemma' })
    expect(res.repos).toHaveLength(3)
    expect(res.nextCursor).toBe('zz')
    expect(calls).toHaveLength(1)
    expect(calls[0]).toContain('search=gemma')
  })
})

describe('repository tree', () => {
  it('keeps files only, takes the size and sha256 from LFS, and lowers the hash', () => {
    const files = parseTree([...page1, ...page2])
    expect(files.map((f) => f.path)).toEqual([
      '.gitattributes',
      'README.md',
      'gemma-3-270m-Q8_0.gguf',
      'tiny-no-lfs-Q2_K.gguf',
      'UD-Q4_K_M/Big-UD-Q4_K_M-00001-of-00002.gguf',
      'no-size-is-kept-when-lfs-lacks.gguf'
    ])
    const gemma = files.find((f) => f.path === 'gemma-3-270m-Q8_0.gguf')
    expect(gemma).toEqual({ path: 'gemma-3-270m-Q8_0.gguf', size: 291543744, sha256: 'e00cf79514204dfe2f4d6943f277ffea7fd8a4c8e955b4b7a869cfc157694881' })
    expect(files.find((f) => f.path === 'tiny-no-lfs-Q2_K.gguf')).toMatchObject({ size: 4000, sha256: null })
    // The real size is the LFS one, not the pointer file's.
    expect(files.find((f) => f.path.startsWith('UD-Q4_K_M/'))?.size).toBe(8_000_000_000)
  })

  it('follows the Link header of the tree and stops at a next page on another host', async () => {
    const urls: string[] = []
    const deps: HubDeps = {
      token: async () => null,
      fetch: (async (url: string) => {
        urls.push(url)
        if (!url.includes('cursor=')) return new Response(JSON.stringify(page1), { headers: { link: '<https://huggingface.co/api/models/a/b/tree/main?recursive=true&cursor=p2>; rel="next"' } })
        if (url.includes('cursor=p2')) return new Response(JSON.stringify(page2), { headers: { link: '<https://evil.example/api?cursor=p3>; rel="next"' } })
        throw new Error('unexpected ' + url)
      }) as unknown as typeof fetch
    }
    const files = await listRepoFiles(deps, 'a/b', 'main')
    expect(files).toHaveLength(6)
    expect(urls).toHaveLength(2)
    expect(urls.every((u) => u.startsWith('https://huggingface.co/'))).toBe(true)
  })

  it('encodes each part of a path in the resolve address', () => {
    expect(resolveUrl('o/r', 'abc', 'UD Q4/a b+c.gguf')).toBe('https://huggingface.co/o/r/resolve/abc/UD%20Q4/a%20b%2Bc.gguf')
  })
})

describe('choices', () => {
  const f = (path: string, size: number): { path: string; size: number; sha256: string | null } => ({ path, size, sha256: null })

  it('makes one choice per quantization, groups shards, and offers mmproj and MTP files as extras', () => {
    const { choices, extras } = groupRepoFiles([
      f('README.md', 10),
      f('M-Q8_0.gguf', 800),
      f('M-Q4_K_M.gguf', 400),
      f('mmproj-F16.gguf', 50),
      f('mmproj-BF16.gguf', 60),
      f('MTP/mtp-M-Q8_0.gguf', 20),
      f('MTP/dflash-M-Q4_K_M.gguf', 30),
      f('BF16/M-BF16-00001-of-00003.gguf', 1000),
      f('BF16/M-BF16-00002-of-00003.gguf', 1000),
      f('BF16/M-BF16-00003-of-00003.gguf', 500),
      f('imatrix.gguf_file', 5)
    ])
    expect(choices.map((c) => [c.label, c.sizeBytes, c.files.length])).toEqual([
      ['Q4_K_M', 400, 1],
      ['Q8_0', 800, 1],
      ['BF16', 2500, 3]
    ])
    const bf16 = choices[2]
    expect(bf16.id).toBe('BF16/M-BF16-00001-of-00003.gguf')
    expect(bf16.folder).toBe('BF16')
    expect(bf16.complete).toBe(true)
    expect(bf16.files.map((x) => x.name)).toEqual(['M-BF16-00001-of-00003.gguf', 'M-BF16-00002-of-00003.gguf', 'M-BF16-00003-of-00003.gguf'])
    expect(extras.map((e) => [e.path, e.kind, e.draftKind ?? null])).toEqual([
      ['mmproj-BF16.gguf', 'mmproj', null],
      ['mmproj-F16.gguf', 'mmproj', null],
      ['MTP/dflash-M-Q4_K_M.gguf', 'draft', 'dflash'],
      ['MTP/mtp-M-Q8_0.gguf', 'draft', 'mtp']
    ])
    // The top-level choices are offered the top-level projectors only; the MTP folder's files are not "beside" them.
    expect(choices[0].suggestedExtras).toEqual(['mmproj-BF16.gguf', 'mmproj-F16.gguf'])
  })

  it('works for repositories that keep each quantization in its own folder', () => {
    const { choices } = groupRepoFiles([
      f('UD-Q4_K_M/Big-UD-Q4_K_M-00001-of-00002.gguf', 600),
      f('UD-Q4_K_M/Big-UD-Q4_K_M-00002-of-00002.gguf', 400),
      f('Q8_0/Big-Q8_0.gguf', 2000),
      f('mmproj-Big-F16.gguf', 70)
    ])
    expect(choices.map((c) => [c.label, c.folder, c.sizeBytes])).toEqual([
      ['UD-Q4_K_M', 'UD-Q4_K_M', 1000],
      ['Q8_0', 'Q8_0', 2000]
    ])
    expect(choices.every((c) => c.suggestedExtras.includes('mmproj-Big-F16.gguf'))).toBe(true)
  })

  it('marks a split choice with a missing shard as incomplete', () => {
    const { choices } = groupRepoFiles([f('M-Q4_K_M-00001-of-00003.gguf', 10), f('M-Q4_K_M-00003-of-00003.gguf', 10)])
    expect(choices).toHaveLength(1)
    expect(choices[0].complete).toBe(false)
    expect(choices[0].missing).toEqual(['M-Q4_K_M-00002-of-00003.gguf'])
    expect(choices[0].sizeBytes).toBe(20)
  })

  it('tells apart two files with the same quantization by their names, and names a file without one', () => {
    const { choices } = groupRepoFiles([f('a-Q4_K_M.gguf', 1), f('b-Q4_K_M.gguf', 2), f('plain-model.gguf', 3)])
    expect(choices.map((c) => c.label)).toEqual(['a-Q4_K_M', 'b-Q4_K_M', 'plain-model'])
    expect(choices[2].quantization).toBeNull()
  })
})

describe('the token', () => {
  it('is sent to huggingface.co only after an anonymous try is refused, and never to the storage host', async () => {
    const hub = fakeHub({ files: { 'm-Q4_K_M.gguf': bytesOf(1000) }, gated: true, token: 'hf_secret_token' })
    const deps: HubDeps = { fetch: hub.fetch, token: async () => 'hf_secret_token' }
    const { res, withToken } = await hubGet(deps, resolveUrl('acme/model-GGUF', 'a'.repeat(40), 'm-Q4_K_M.gguf'), { headers: { Range: 'bytes=0-99' } })
    expect(res.status).toBe(206)
    expect(withToken).toBe(true)
    expect((await res.arrayBuffer()).byteLength).toBe(100)
    const onHf = hub.seen.filter((s) => s.host === 'huggingface.co')
    expect(onHf.map((s) => s.authorization)).toEqual([null, 'Bearer hf_secret_token'])
    const onCdn = hub.seen.filter((s) => s.host === CDN_HOST)
    expect(onCdn).toHaveLength(1)
    expect(onCdn[0].authorization).toBeNull()
    // The range reaches the storage host.
    expect(onCdn[0].range).toBe('bytes=0-99')
  })

  it('is not sent for a public repository', async () => {
    const hub = fakeHub({ files: { 'm.gguf': bytesOf(100) } })
    const deps: HubDeps = { fetch: hub.fetch, token: async () => 'hf_secret_token' }
    const { res, withToken } = await hubGet(deps, resolveUrl('acme/model-GGUF', 'a'.repeat(40), 'm.gguf'))
    expect(res.status).toBe(200)
    expect(withToken).toBe(false)
    expect(hub.seen.every((s) => s.authorization === null)).toBe(true)
  })

  it('is dropped when a redirect leads to another host, even if the first hop carried it', async () => {
    const seen: { host: string; auth: string | null }[] = []
    const fetchFn = (async (url: string, init: RequestInit) => {
      const u = new URL(url)
      seen.push({ host: u.hostname, auth: new Headers(init.headers).get('authorization') })
      if (u.hostname === 'huggingface.co' && u.pathname === '/x') return new Response(null, { status: 307, headers: { location: 'https://other.example/f' } })
      if (u.hostname === 'other.example') return new Response(null, { status: 302, headers: { location: 'https://huggingface.co/back' } })
      return new Response('ok')
    }) as unknown as typeof fetch
    const deps: HubDeps = { fetch: fetchFn, token: async () => 'tok' }
    const { res } = await hubGet(deps, 'https://huggingface.co/x', {}, true)
    expect(res.status).toBe(200)
    expect(seen).toEqual([
      { host: 'huggingface.co', auth: 'Bearer tok' },
      { host: 'other.example', auth: null },
      { host: 'huggingface.co', auth: 'Bearer tok' }
    ])
  })

  it('refuses a redirect to an address that is not https', async () => {
    const fetchFn = (async () => new Response(null, { status: 302, headers: { location: 'http://huggingface.co/x' } })) as unknown as typeof fetch
    await expect(hubGet({ fetch: fetchFn, token: async () => 'tok' }, 'https://huggingface.co/x', {}, true)).rejects.toThrow(/not secure/)
  })

  it('says a gated repository needs access, without the token value', async () => {
    const hub = fakeHub({ files: { 'm.gguf': bytesOf(10) }, gated: true, token: 'right' })
    await expect(listRepoFiles({ fetch: hub.fetch, token: async () => null }, 'acme/model-GGUF', 'a'.repeat(40))).resolves.toHaveLength(1)
    const deps: HubDeps = { fetch: hub.fetch, token: async () => 'hf_wrong_token_value' }
    const { res } = await hubGet(deps, resolveUrl('acme/model-GGUF', 'a'.repeat(40), 'm.gguf'))
    expect(res.status).toBe(401)
    const err = hubFailure(res, true)
    expect(err.refused).toBe(true)
    expect(err.message).toMatch(/refused access/)
    expect(err.message).not.toContain('hf_wrong_token_value')
    expect(hubFailure(res, false).message).toMatch(/gated or private/)
  })
})
