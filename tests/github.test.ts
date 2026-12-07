import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  checkToken,
  clearEtags,
  commitsSince,
  dropSharedLists,
  etagSnapshot,
  getFetch,
  GitHubError,
  headCommit,
  latestRelease,
  loadEtags,
  rateLimitStatus,
  rawBytes,
  releaseVersion,
  setFetch,
  setToken,
  tokenState
} from '../src/main/github'

const original = getFetch()
afterEach(() => setFetch(original))

function raw(tag: string, extra: Partial<{ draft: boolean; prerelease: boolean; body: string | null }> = {}): object {
  return { tag_name: tag, name: tag, published_at: null, prerelease: false, draft: false, html_url: '', assets: [], ...extra }
}

/** Serves `pages` (100 releases a page means "more follow") and counts the requests. */
function serve(pages: object[][]): { calls: string[] } {
  const calls: string[] = []
  setFetch(async (url) => {
    calls.push(url)
    const page = Number(new URL(url).searchParams.get('page') ?? 1)
    return new Response(JSON.stringify(pages[page - 1] ?? []), { status: 200 })
  })
  return { calls }
}

describe('latestRelease', () => {
  it("picks the newest release with the app's tag prefix", async () => {
    serve([[raw('v1.5.0'), raw('llm-suite-v0.4.0', { prerelease: true }), raw('image-organizer-v1.3.0'), raw('llm-suite-v0.3.9')]])
    expect((await latestRelease('o/r1', 'llm-suite-v'))?.tag).toBe('llm-suite-v0.3.9')
    expect((await latestRelease('o/r1', 'image-organizer-v'))?.tag).toBe('image-organizer-v1.3.0')
  })

  it('picks the highest version when GitHub lists one day by tag text (0.9.0 before 0.11.1)', async () => {
    // The order GitHub returned on 2026-12-01: one day's releases sorted by tag name, descending, as text.
    serve([[raw('music-trainer-v0.10.0'), raw('model-merger-v0.9.0'), raw('model-merger-v0.11.1'), raw('model-merger-v0.11.0'), raw('model-merger-v0.10.0'), raw('model-merger-v0.8.0')]])
    expect((await latestRelease('o/r4', 'model-merger-v'))?.tag).toBe('model-merger-v0.11.1')
  })

  it('looks at the next page too, because a day of releases can straddle pages', async () => {
    const full = [...Array.from({ length: 99 }, (_, i) => raw(`rulz-trainer-v3.${200 - i}.0`)), raw('model-merger-v0.9.0')]
    const { calls } = serve([full, [raw('model-merger-v0.10.0'), raw('model-merger-v0.8.0')]])
    expect((await latestRelease('o/r5', 'model-merger-v'))?.tag).toBe('model-merger-v0.10.0')
    expect(calls).toHaveLength(2)
  })

  it("keeps the launcher's own v1.2.3 releases apart from the apps'", async () => {
    serve([[raw('rulz-trainer-v2.14.0'), raw('vnext'), raw('v1.5.0')]])
    expect((await latestRelease('o/r2'))?.tag).toBe('v1.5.0')
  })

  it('reads further pages only when needed, and shares them between apps', async () => {
    const full = Array.from({ length: 100 }, (_, i) => raw(`rulz-trainer-v2.${100 - i}.0`))
    const { calls } = serve([full, [raw('image-tournament-v1.1.0')]])
    expect((await latestRelease('o/r3', 'rulz-trainer-v'))?.tag).toBe('rulz-trainer-v2.100.0')
    expect((await latestRelease('o/r3', 'image-tournament-v'))?.tag).toBe('image-tournament-v1.1.0')
    expect(await latestRelease('o/r3', 'clip-extractor-v')).toBeNull()
    expect(calls).toHaveLength(2)
  })
})

describe('ETags', () => {
  afterEach(() => clearEtags())

  it('asks with If-None-Match and reuses the remembered answer on a 304', async () => {
    const seen: (string | undefined)[] = []
    setFetch(async (_url, init) => {
      const tag = (init?.headers as Record<string, string>)['If-None-Match']
      seen.push(tag)
      if (tag === '"abc"') return new Response(null, { status: 304 })
      const body = [{ sha: 'f00', commit: { message: 'Fix it\n\nmore', committer: { date: '2026-10-01' } }, extra: ['big'] }]
      return new Response(JSON.stringify(body), { status: 200, headers: { etag: '"abc"' } })
    })
    const first = await headCommit('o/e1', 'app/x')
    const second = await headCommit('o/e1', 'app/x')
    expect(seen).toEqual([undefined, '"abc"'])
    expect(second).toEqual(first)
    expect(first).toEqual({ sha: 'f00', date: '2026-10-01', message: 'Fix it' })
  })

  it('survives a restart through the snapshot, kept slim', async () => {
    setFetch(async () => new Response(JSON.stringify([{ sha: 's', commit: { message: 'm', committer: null } }]), { status: 200, headers: { etag: 'W/"1"' } }))
    await headCommit('o/e2', 'main')
    const saved = JSON.parse(JSON.stringify(etagSnapshot()))
    clearEtags()
    loadEtags(saved)
    let asked: string | undefined
    setFetch(async (_url, init) => {
      asked = (init?.headers as Record<string, string>)['If-None-Match']
      return new Response(null, { status: 304 })
    })
    expect((await headCommit('o/e2', 'main')).sha).toBe('s')
    expect(asked).toBe('W/"1"')
  })
})

describe('releaseVersion', () => {
  it('strips the app prefix to the form installs keep', () => {
    expect(releaseVersion('image-organizer-v1.2.0', 'image-organizer-v')).toBe('v1.2.0')
    expect(releaseVersion('v1.2.0', 'image-organizer-v')).toBe('v1.2.0')
  })
})

describe('release notes', () => {
  afterEach(() => clearEtags())

  it('keeps the trimmed text of each release and lists the app\'s releases found', async () => {
    const long = Array.from({ length: 9 }, (_, i) => `line ${i}`).join('\n')
    serve([
      [
        raw('app-v1.3.0', { body: '## Faster\n- one' }),
        raw('other-v9.0.0', { body: 'not ours' }),
        raw('app-v1.2.0', { body: long }),
        raw('app-v1.1.5', { prerelease: true, body: 'beta' }),
        raw('app-v1.1.0', { draft: true, body: 'draft' }),
        raw('app-v1.0.0', { body: null }),
        raw('app-v0.9.0')
      ]
    ])
    const r = await latestRelease('o/n1', 'app-v')
    expect(r?.tag).toBe('app-v1.3.0')
    expect(r?.notes).toBe('## Faster\n- one')
    expect(r?.found?.map((f) => f.tag)).toEqual(['app-v1.3.0', 'app-v1.2.0', 'app-v1.0.0', 'app-v0.9.0'])
    // At most five lines are kept, and an empty or missing body is an empty text.
    expect(r?.found?.[1].notes).toBe('line 0\nline 1\nline 2\nline 3\nline 4')
    expect(r?.found?.[2].notes).toBe('')
    expect(r?.found?.[3].notes).toBe('')
  })

  it('keeps no more than 400 characters of a release', async () => {
    serve([[raw('app-v1.0.0', { body: 'z'.repeat(5000) })]])
    expect((await latestRelease('o/n2', 'app-v'))?.notes).toHaveLength(400)
  })

  it('reads the notes of the newest release found by its tag', async () => {
    const full = Array.from({ length: 100 }, (_, i) => raw(`rulz-trainer-v2.${100 - i}.0`))
    setFetch(async (url) => {
      if (url.includes('/releases?')) return new Response(JSON.stringify(Number(new URL(url).searchParams.get('page')) <= 5 ? full : []), { status: 200 })
      if (url.includes('/git/matching-refs/tags/')) return new Response(JSON.stringify([{ ref: 'refs/tags/old-v1.0.0' }, { ref: 'refs/tags/old-v1.1.0' }]), { status: 200 })
      if (url.endsWith('/releases/tags/old-v1.1.0')) return new Response(JSON.stringify(raw('old-v1.1.0', { body: '# Old news\nmore' })), { status: 200 })
      return new Response('{}', { status: 404 })
    })
    const r = await latestRelease('o/n3', 'old-v')
    expect(r?.tag).toBe('old-v1.1.0')
    expect(r?.notes).toBe('# Old news\nmore')
    expect(r?.found).toBeUndefined()
  })

  it('does not reuse release answers saved before the notes were kept, once', async () => {
    const path = '/repos/o/n4/releases?per_page=100&page=1'
    const oldBody = [{ tag_name: 'app-v1.0.0', name: 'x', published_at: null, prerelease: false, draft: false, html_url: '', assets: [] }]
    loadEtags({
      [path]: { etag: '"old"', body: oldBody },
      '/repos/o/n4/releases/tags/app-v1.0.0': { etag: '"old2"', body: oldBody[0] },
      '/repos/o/n4/commits?sha=main&per_page=1': { etag: '"keep"', body: null }
    })
    // Kept: answers that aren't release lists or tags.
    expect(Object.keys(etagSnapshot())).toEqual(['/repos/o/n4/commits?sha=main&per_page=1'])

    const asked: (string | undefined)[] = []
    setFetch(async (_url, init) => {
      asked.push((init?.headers as Record<string, string>)['If-None-Match'])
      if ((init?.headers as Record<string, string>)['If-None-Match'] === '"new"') return new Response(null, { status: 304 })
      return new Response(JSON.stringify([raw('app-v1.0.0', { body: 'Hello' })]), { status: 200, headers: { etag: '"new"' } })
    })
    expect((await latestRelease('o/n4', 'app-v'))?.notes).toBe('Hello')
    expect(asked).toEqual([undefined])
    // Saved now with the marker, so it survives a restart and a 304 gives the notes back.
    const saved = JSON.parse(JSON.stringify(etagSnapshot()))
    clearEtags()
    loadEtags(saved)
    dropSharedLists()
    expect((await latestRelease('o/n4', 'app-v'))?.notes).toBe('Hello')
    expect(asked).toEqual([undefined, '"new"'])
  })

  it('shows a release answer without a body (an old one) as having no notes', async () => {
    serve([[{ tag_name: 'app-v1.0.0', name: 'x', published_at: null, prerelease: false, draft: false, html_url: '', assets: [] }]])
    expect((await latestRelease('o/n5', 'app-v'))?.notes).toBe('')
  })
  it('finds the releases between on a later page another app already loaded', async () => {
    const full = [raw('app-v1.5.0'), ...Array.from({ length: 99 }, (_, i) => raw(`rulz-trainer-v3.${200 - i}.0`))]
    const page2 = Array.from({ length: 100 }, (_, i) => raw(`rulz-trainer-v3.${100 - i}.0`))
    const page3 = [raw('app-v1.4.0', { body: 'four' }), raw('app-v1.3.0', { body: 'three' }), raw('app-v1.2.0')]
    const { calls } = serve([full, page2, page3])
    // Another app's check reads the three pages first.
    expect((await latestRelease('o/n6', 'rulz-trainer-v'))?.tag).toBe('rulz-trainer-v3.200.0')
    await latestRelease('o/n6', 'zzz-v')
    const n = calls.length
    const r = await latestRelease('o/n6', 'app-v')
    expect(r?.tag).toBe('app-v1.5.0')
    expect(r?.found?.map((f) => f.tag)).toEqual(['app-v1.5.0', 'app-v1.4.0', 'app-v1.3.0', 'app-v1.2.0'])
    expect(calls.length).toBe(n)
  })

  it('keeps the tags of an app found by tag', async () => {
    const full = Array.from({ length: 100 }, (_, i) => raw(`rulz-trainer-v2.${100 - i}.0`))
    setFetch(async (url) => {
      if (url.includes('/releases?')) return new Response(JSON.stringify(full), { status: 200 })
      if (url.includes('/git/matching-refs/tags/')) return new Response(JSON.stringify(['1.0.0', '1.2.0', '1.1.0'].map((v) => ({ ref: `refs/tags/old-v${v}` }))), { status: 200 })
      return new Response(JSON.stringify(raw('old-v1.2.0')), { status: 200 })
    })
    expect((await latestRelease('o/n7', 'old-v'))?.tags).toEqual(['old-v1.2.0', 'old-v1.1.0', 'old-v1.0.0'])
  })
})

describe('GitHub token', () => {
  const TOKEN = 'tok_SECRET_123'

  afterEach(() => {
    setToken(null)
    clearEtags()
    dropSharedLists()
  })

  type Call = { url: string; headers: Record<string, string>; redirect: RequestInit['redirect'] }

  /** Answers each request with `answer` (which may throw, as a failed fetch does) and records its URL, headers and redirect mode. */
  function record(answer: (url: string, auth: string | undefined) => Response | Promise<Response>): Call[] {
    const calls: Call[] = []
    setFetch(async (url, init) => {
      const headers = { ...((init?.headers as Record<string, string> | undefined) ?? {}) }
      calls.push({ url, headers, redirect: init?.redirect })
      return answer(url, headers.Authorization)
    })
    return calls
  }

  const commits = (): Response => new Response(JSON.stringify([{ sha: 's1', commit: { message: 'm', committer: null } }]), { status: 200 })

  const limits = (limit: number, remaining: number): Response =>
    new Response(JSON.stringify({ resources: { core: { limit, remaining, reset: 1_800_000_000, used: limit - remaining } } }), {
      status: 200,
      headers: { etag: '"rl"' }
    })

  /** The GitHubError `p` fails with. */
  async function failure(p: Promise<unknown>): Promise<GitHubError> {
    try {
      await p
    } catch (e) {
      expect(e).toBeInstanceOf(GitHubError)
      return e as GitHubError
    }
    throw new Error('expected the call to fail')
  }

  it('sends no Authorization header without a token', async () => {
    const calls = record(() => commits())
    await headCommit('o/tok1', 'main')
    expect(calls).toHaveLength(1)
    expect(calls[0].headers).not.toHaveProperty('Authorization')
    // Unchanged without a token: redirects are followed as before.
    expect(calls[0].redirect).toBeUndefined()
    expect(tokenState()).toEqual({ active: false, rejected: false })
  })

  it('sends the token to api.github.com only, never with raw files', async () => {
    setToken(TOKEN)
    const calls = record((url) => (url.startsWith('https://raw.githubusercontent.com/') ? new Response('file') : commits()))
    await headCommit('o/tok2', 'main')
    await commitsSince('o/tok2', 'main', 'apps/x', '2026-01-01')
    await rawBytes('o/tok2', 'abc123', 'catalog/x.json')
    expect(calls).toHaveLength(3)
    for (const c of calls.slice(0, 2)) {
      expect(c.url.startsWith('https://api.github.com/')).toBe(true)
      expect(c.headers.Authorization).toBe(`Bearer ${TOKEN}`)
      // A redirect could take the token to another host.
      expect(c.redirect).toBe('error')
    }
    expect(calls[2].url.startsWith('https://raw.githubusercontent.com/')).toBe(true)
    expect(calls[2].headers).not.toHaveProperty('Authorization')
    expect(JSON.stringify(calls[2].headers)).not.toContain(TOKEN)
    expect(tokenState()).toEqual({ active: true, rejected: false })
  })

  it('asks once more without a token GitHub rejects (401), and carries on without it until a new one is set', async () => {
    setToken(TOKEN)
    const calls = record((_url, auth) => (auth ? new Response('{"message":"Bad credentials"}', { status: 401 }) : commits()))
    expect((await headCommit('o/tok3', 'main')).sha).toBe('s1')
    expect(calls).toHaveLength(2)
    expect(calls[0].headers.Authorization).toBe(`Bearer ${TOKEN}`)
    expect(calls[1].headers).not.toHaveProperty('Authorization')
    expect(tokenState()).toEqual({ active: false, rejected: true })

    await headCommit('o/tok3', 'next')
    expect(calls).toHaveLength(3)
    expect(calls[2].headers).not.toHaveProperty('Authorization')

    setToken(TOKEN)
    expect(tokenState()).toEqual({ active: true, rejected: false })
    await headCommit('o/tok3', 'other')
    expect(calls[3].headers.Authorization).toBe(`Bearer ${TOKEN}`)
  })

  it('a 401 to a request does not reject a token set while it was on its way, even the same one', async () => {
    setToken(TOKEN)
    let first = true
    const calls = record((_url, auth) => {
      if (auth && first) {
        first = false
        // Settings saves a token (here the same one again) while this request is out.
        setToken(TOKEN)
      }
      return auth ? new Response('{}', { status: 401 }) : commits()
    })
    expect((await headCommit('o/tok3b', 'main')).sha).toBe('s1')
    expect(calls).toHaveLength(2)
    expect(tokenState()).toEqual({ active: true, rejected: false })

    // The next request carries it, and a 401 to that one does reject it.
    await headCommit('o/tok3b', 'next')
    expect(calls[2].headers.Authorization).toBe(`Bearer ${TOKEN}`)
    expect(tokenState()).toEqual({ active: false, rejected: true })
  })

  it('asks once more without the token, redirects allowed, when a request with it was redirected', async () => {
    const redirectErrors = [
      // Node's fetch with redirect: 'error'.
      () => new TypeError('fetch failed', { cause: new Error('unexpected redirect') }),
      // Electron's net.fetch with redirect: 'error'.
      () => new Error("Attempted to redirect, but redirect policy was 'error'")
    ]
    for (const [i, make] of redirectErrors.entries()) {
      setToken(TOKEN)
      const calls = record((_url, auth) => {
        if (auth) throw make()
        return commits()
      })
      expect((await headCommit(`o/tok-redirect${i}`, 'main')).sha).toBe('s1')
      expect(calls).toHaveLength(2)
      expect(calls[0].headers.Authorization).toBe(`Bearer ${TOKEN}`)
      expect(calls[0].redirect).toBe('error')
      expect(calls[1].headers).not.toHaveProperty('Authorization')
      expect(calls[1].redirect).toBeUndefined()
      expect(tokenState()).toEqual({ active: true, rejected: false })
    }
  })

  it('any other failed request with the token is not asked again', async () => {
    setToken(TOKEN)
    const calls = record(() => {
      throw new TypeError('fetch failed', { cause: new Error('getaddrinfo ENOTFOUND api.github.com') })
    })
    await expect(headCommit('o/tok-offline', 'main')).rejects.toThrow('fetch failed')
    expect(calls).toHaveLength(1)
  })

  it('a 401 without a token is an error, asked once; with a token it is asked again only once', async () => {
    const calls = record(() => new Response('{}', { status: 401, statusText: 'Unauthorized' }))
    const plain = await failure(headCommit('o/tok4', 'main'))
    expect(plain.status).toBe(401)
    expect(calls).toHaveLength(1)

    setToken(TOKEN)
    const withToken = await failure(headCommit('o/tok4', 'next'))
    expect(withToken.status).toBe(401)
    expect(calls).toHaveLength(3)
    expect(calls[1].headers.Authorization).toBe(`Bearer ${TOKEN}`)
    expect(calls[2].headers).not.toHaveProperty('Authorization')
    expect(withToken.message).not.toContain(TOKEN)
  })

  it('tells the request limit from a refusal, and never puts the token in a message', async () => {
    const reset = String(Math.floor(Date.now() / 1000) + 600)
    const resetTime = new Date(Number(reset) * 1000).toLocaleTimeString()
    const errors: GitHubError[] = []

    setToken(TOKEN)
    record(() => new Response('{}', { status: 403, headers: { 'x-ratelimit-remaining': '0', 'x-ratelimit-reset': reset } }))
    const noneLeft = await failure(headCommit('o/tok5', 'a'))
    expect(noneLeft.message).toBe(`GitHub's request limit was reached. Try again after ${resetTime}.`)
    expect(noneLeft.status).toBe(403)

    record(() => new Response('{}', { status: 403, headers: { 'retry-after': '60' } }))
    const retryAfter = await failure(headCommit('o/tok5', 'b'))
    expect(retryAfter.message).toMatch(/^GitHub's request limit was reached\. Try again after .+\.$/)

    record(() => new Response('{}', { status: 403 }))
    const refused = await failure(headCommit('o/tok5', 'c'))
    expect(refused.message).toBe('GitHub refused the request (403 Forbidden).')
    expect(refused.status).toBe(403)

    record(() => new Response('{}', { status: 429 }))
    const tooMany = await failure(headCommit('o/tok5', 'd'))
    expect(tooMany.message).toBe("GitHub's request limit was reached. Try again later.")
    expect(tooMany.status).toBe(429)

    // The retry after a 401 goes without the token, so its 403 is the 60-an-hour limit.
    record((_url, auth) => new Response('{}', { status: auth ? 401 : 403 }))
    const afterReject = await failure(headCommit('o/tok5', 'e'))
    expect(afterReject.message).toMatch(/\(60 an hour without a token\)/)

    setToken(null)
    record(() => new Response('{}', { status: 403, headers: { 'x-ratelimit-remaining': '0', 'x-ratelimit-reset': reset } }))
    const anonymous = await failure(headCommit('o/tok5', 'f'))
    expect(anonymous.message).toBe(
      `GitHub's request limit was reached (60 an hour without a token). Try again after ${resetTime}, or add a GitHub token in Settings to raise the limit to 5,000 an hour.`
    )
    expect(anonymous.status).toBe(403)

    record(() => new Response('{}', { status: 403 }))
    const anonymousLater = await failure(headCommit('o/tok5', 'g'))
    expect(anonymousLater.message).toBe(
      "GitHub's request limit was reached (60 an hour without a token). Try again later, or add a GitHub token in Settings to raise the limit to 5,000 an hour."
    )

    errors.push(noneLeft, retryAfter, refused, tooMany, afterReject, anonymous, anonymousLater)
    for (const e of errors) expect(e.message).not.toContain(TOKEN)
  })

  it('a short-term limit gives the time from retry-after, not the hourly reset GitHub always sends', async () => {
    vi.useFakeTimers({ toFake: ['Date'] })
    try {
      const now = new Date(2026, 5, 1, 12, 0, 0)
      vi.setSystemTime(now)
      const hourly = String(now.getTime() / 1000 + 50 * 60)
      const hourlyTime = new Date(Number(hourly) * 1000).toLocaleTimeString()
      setToken(TOKEN)
      record(
        () =>
          new Response('{}', { status: 403, headers: { 'retry-after': '60', 'x-ratelimit-remaining': '4900', 'x-ratelimit-reset': hourly } })
      )
      const secondary = await failure(headCommit('o/tok-secondary', 'a'))
      expect(secondary.message).toBe(`GitHub's request limit was reached. Try again after ${new Date(now.getTime() + 60_000).toLocaleTimeString()}.`)
      expect(secondary.message).not.toContain(hourlyTime)

      // The hourly reset only when no requests are left; otherwise "later".
      record(() => new Response('{}', { status: 429, headers: { 'x-ratelimit-remaining': '4900', 'x-ratelimit-reset': hourly } }))
      expect((await failure(headCommit('o/tok-secondary', 'b'))).message).toBe("GitHub's request limit was reached. Try again later.")
    } finally {
      vi.useRealTimers()
    }
  })

  it('checkToken sends only the candidate, only to /rate_limit, once, redirects refused, and leaves the token in use alone', async () => {
    setToken(TOKEN)
    let answer = (): Response => limits(5000, 5000)
    const calls = record(() => answer())
    expect(await checkToken('cand_1')).toBe('ok')
    answer = () => new Response('{}', { status: 401 })
    expect(await checkToken('cand_1')).toBe('rejected')
    answer = () => new Response('{}', { status: 403 })
    expect(await checkToken('cand_1')).toBe('rejected')
    answer = () => new Response('{}', { status: 500 })
    expect(await checkToken('cand_1')).toBe('unreachable')
    // A 200 that isn't GitHub's answer (a proxy's sign-in page, say) doesn't pass the token.
    answer = () => new Response('<html><body>Sign in to the network</body></html>', { status: 200, headers: { 'content-type': 'text/html' } })
    expect(await checkToken('cand_1')).toBe('unreachable')
    answer = () => new Response('{"resources":{}}', { status: 200 })
    expect(await checkToken('cand_1')).toBe('unreachable')
    // Not asked again without a token (that would pass a rejected token as ok).
    expect(calls).toHaveLength(6)
    for (const c of calls) {
      expect(c.url).toBe('https://api.github.com/rate_limit')
      expect(c.headers.Authorization).toBe('Bearer cand_1')
      expect(c.redirect).toBe('error')
    }
    setFetch(async () => {
      throw new Error('offline')
    })
    expect(await checkToken('cand_1')).toBe('unreachable')
    setFetch(async () => {
      throw new Error("Attempted to redirect, but redirect policy was 'error'")
    })
    expect(await checkToken('cand_1')).toBe('unreachable')
    expect(tokenState()).toEqual({ active: true, rejected: false })
  })

  it('rateLimitStatus reads the core limit and, with a token, whose it is', async () => {
    setToken(TOKEN)
    const calls = record((url) => (url.endsWith('/user') ? new Response(JSON.stringify({ login: 'octo' }), { status: 200 }) : limits(5000, 4990)))
    expect(await rateLimitStatus()).toEqual({ authenticated: true, login: 'octo', limit: 5000, remaining: 4990, resetAt: 1_800_000_000_000 })
    expect(calls.map((c) => c.url)).toEqual(['https://api.github.com/rate_limit', 'https://api.github.com/user'])
    for (const c of calls) expect(c.headers.Authorization).toBe(`Bearer ${TOKEN}`)
    // Not kept for an ETag: every Check asks again.
    expect(etagSnapshot()).toEqual({})
  })

  it('rateLimitStatus without a token asks nothing about the account', async () => {
    const calls = record(() => limits(60, 42))
    expect(await rateLimitStatus()).toEqual({ authenticated: false, login: null, limit: 60, remaining: 42, resetAt: 1_800_000_000_000 })
    expect(calls).toHaveLength(1)
    expect(calls[0].headers).not.toHaveProperty('Authorization')
  })

  it('rateLimitStatus: no login when GitHub gives none; not authenticated when the token is rejected', async () => {
    setToken(TOKEN)
    let calls = record((url) => (url.endsWith('/user') ? new Response('{}', { status: 500 }) : limits(5000, 5000)))
    expect(await rateLimitStatus()).toMatchObject({ authenticated: true, login: null })
    expect(calls).toHaveLength(2)

    calls = record((_url, auth) => (auth ? new Response('{}', { status: 401 }) : limits(60, 59)))
    expect(await rateLimitStatus()).toEqual({ authenticated: false, login: null, limit: 60, remaining: 59, resetAt: 1_800_000_000_000 })
    expect(calls.map((c) => c.url)).toEqual(['https://api.github.com/rate_limit', 'https://api.github.com/rate_limit'])
    expect(calls[1].headers).not.toHaveProperty('Authorization')
    expect(tokenState().rejected).toBe(true)
  })

  it('rateLimitStatus: a 401 to /user rejects the token and gives the figures without it; /user is never asked without it', async () => {
    setToken(TOKEN)
    const calls = record((url, auth) => {
      if (url.endsWith('/user')) return new Response('{}', { status: 401 })
      return auth ? limits(5000, 4999) : limits(60, 59)
    })
    expect(await rateLimitStatus()).toEqual({ authenticated: false, login: null, limit: 60, remaining: 59, resetAt: 1_800_000_000_000 })
    const user = calls.filter((c) => c.url === 'https://api.github.com/user')
    expect(user).toHaveLength(1)
    expect(user[0].headers.Authorization).toBe(`Bearer ${TOKEN}`)
    expect(user[0].redirect).toBe('error')
    expect(calls.map((c) => [c.url, c.headers.Authorization])).toEqual([
      ['https://api.github.com/rate_limit', `Bearer ${TOKEN}`],
      ['https://api.github.com/user', `Bearer ${TOKEN}`],
      ['https://api.github.com/rate_limit', undefined]
    ])
    expect(tokenState()).toEqual({ active: false, rejected: true })
  })

  it('rateLimitStatus: a token another request gets a 401 to during the Check is not sent to /user', async () => {
    setToken(TOKEN)
    let raced = false
    const calls = record(async (url, auth) => {
      if (url.endsWith('/rate_limit') && auth && !raced) {
        raced = true
        // An update check's 401 lands while the figures are on their way.
        await headCommit('o/tok-race', 'main')
        return limits(5000, 4000)
      }
      if (url.includes('/commits')) return auth ? new Response('{}', { status: 401 }) : commits()
      if (url.endsWith('/rate_limit')) return limits(60, 55)
      return new Response(JSON.stringify({ login: 'octo' }), { status: 200 })
    })
    expect(await rateLimitStatus()).toEqual({ authenticated: false, login: null, limit: 60, remaining: 55, resetAt: 1_800_000_000_000 })
    expect(calls.filter((c) => c.url.endsWith('/user'))).toHaveLength(0)
    expect(calls.at(-1)?.url).toBe('https://api.github.com/rate_limit')
    expect(calls.at(-1)?.headers).not.toHaveProperty('Authorization')
    expect(tokenState()).toEqual({ active: false, rejected: true })
  })

  it('rateLimitStatus never mixes two tokens: a token set during the Check leaves the account unasked', async () => {
    setToken(TOKEN)
    let calls = record((url) => {
      if (url.endsWith('/user')) return new Response(JSON.stringify({ login: 'octo' }), { status: 200 })
      // Settings saves another token while the figures are on their way.
      setToken('tok_OTHER_456')
      return limits(5000, 4000)
    })
    expect(await rateLimitStatus()).toEqual({ authenticated: true, login: null, limit: 5000, remaining: 4000, resetAt: 1_800_000_000_000 })
    expect(calls.map((c) => [c.url, c.headers.Authorization])).toEqual([['https://api.github.com/rate_limit', `Bearer ${TOKEN}`]])

    // Set while /user is on its way: that answer is still the first token's, like the figures.
    setToken(TOKEN)
    calls = record((url) => {
      if (!url.endsWith('/user')) return limits(5000, 3000)
      setToken('tok_OTHER_456')
      return new Response(JSON.stringify({ login: 'octo' }), { status: 200 })
    })
    expect(await rateLimitStatus()).toEqual({ authenticated: true, login: 'octo', limit: 5000, remaining: 3000, resetAt: 1_800_000_000_000 })
    expect(calls.map((c) => c.headers.Authorization)).toEqual([`Bearer ${TOKEN}`, `Bearer ${TOKEN}`])
  })
})
