import { afterEach, describe, expect, it } from 'vitest'
import {
  clearEtags,
  dropSharedLists,
  etagSnapshot,
  getFetch,
  headCommit,
  latestRelease,
  loadEtags,
  releaseVersion,
  setFetch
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
