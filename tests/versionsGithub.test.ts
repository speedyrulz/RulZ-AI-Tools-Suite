import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { appReleases, clearEtags, dropSharedLists, getFetch, matchingTags, setFetch } from '../src/main/github'

const original = getFetch()
beforeEach(() => {
  clearEtags()
  dropSharedLists()
})
afterEach(() => setFetch(original))

function raw(tag: string, extra: Partial<{ draft: boolean; prerelease: boolean }> = {}): object {
  return { tag_name: tag, name: tag, published_at: null, prerelease: false, draft: false, html_url: '', assets: [{ name: 'a.zip', size: 1, browser_download_url: 'u' }], body: null, ...extra }
}

function serve(handler: (url: URL) => object): string[] {
  const calls: string[] = []
  setFetch(async (url) => {
    calls.push(url)
    return new Response(JSON.stringify(handler(new URL(url))), { status: 200 })
  })
  return calls
}

describe('appReleases', () => {
  it("lists the app's full releases from the shared pages, leaving out drafts, pre-releases and other apps", async () => {
    serve(() => [raw('app-v1.2.0'), raw('other-v9.0.0'), raw('app-v1.1.0', { draft: true }), raw('app-v1.0.0', { prerelease: true }), raw('app-v0.9.0')])
    expect((await appReleases('o/va', 'app-v')).releases.map((r) => r.tag)).toEqual(['app-v1.2.0', 'app-v0.9.0'])
  })

  it('passes over a release the caller cannot use', async () => {
    serve(() => [raw('app-v1.2.0'), raw('app-v1.1.0')])
    expect((await appReleases('o/vb', 'app-v', (r) => r.tag !== 'app-v1.2.0')).releases.map((r) => r.tag)).toEqual(['app-v1.1.0'])
  })

  it('reads one page more once it has enough, and no more', async () => {
    const page = (n: number): object[] => Array.from({ length: 100 }, (_, i) => raw(`app-v${n}.${i}.0`))
    const calls = serve((url) => (url.searchParams.get('page') === '1' ? page(1) : url.searchParams.get('page') === '2' ? page(2) : page(3)))
    const { releases: found } = await appReleases('o/vc', 'app-v', () => true, 40)
    expect(found).toHaveLength(200)
    expect(calls).toHaveLength(2)
  })

  it('does not stop early on releases the caller cannot use: only usable ones count towards the amount wanted', async () => {
    const page = (n: number): object[] => (n > 2 ? [] : Array.from({ length: 100 }, (_, i) => raw(`app-v${n}.${i}.0`)))
    const calls = serve((url) => page(Number(url.searchParams.get('page'))))
    // 200 releases are on the pages, but only 3 are usable: two pages would have stopped a count of all of them.
    const { releases } = await appReleases('o/ve', 'app-v', () => true, 40, (r) => ['app-v1.1.0', 'app-v1.2.0', 'app-v2.3.0'].includes(r.tag))
    expect(releases).toHaveLength(200)
    expect(calls).toHaveLength(3)
  })

  it("leaves out tags that aren't a dotted version, like the list does", async () => {
    serve(() => [raw('app-v1.2.0'), raw('app-v1abc'), raw('app-v2'), raw('app-v1.1')])
    expect((await appReleases('o/vf', 'app-v')).releases.map((r) => r.tag)).toEqual(['app-v1.2.0', 'app-v1.1'])
  })

  it('finds an app buried under other releases through its tags', async () => {
    const filler = Array.from({ length: 100 }, (_, i) => raw(`other-v1.${i}.0`))
    const calls = serve((url) => {
      if (url.pathname.endsWith('/releases')) return filler
      if (url.pathname.includes('/matching-refs/')) return [{ ref: 'refs/tags/app-v1.0.0' }, { ref: 'refs/tags/app-v1.10.0' }, { ref: 'refs/tags/app-v1.9.0' }]
      return raw(decodeURIComponent(url.pathname.split('/').pop()!))
    })
    const { releases: found, truncated } = await appReleases('o/vd', 'app-v', () => true, 40)
    expect(truncated).toBe(false)
    expect(found.map((r) => r.tag)).toEqual(['app-v1.10.0', 'app-v1.9.0', 'app-v1.0.0'])
    // Five pages of other apps' releases, one tag list and a request per tag.
    expect(calls).toHaveLength(5 + 1 + 3)
  })
})

describe('appReleases through the tags, with a budget', () => {
  const filler = Array.from({ length: 100 }, (_, i) => raw(`other-v1.${i}.0`))

  /** 60 tags app-v1.1.0 .. app-v1.60.0; `missing` have no release. */
  function tags(missing: (n: number) => boolean): string[] {
    const calls: string[] = []
    setFetch(async (url) => {
      calls.push(url)
      const u = new URL(url)
      let body: object
      if (u.pathname.endsWith('/releases')) body = filler
      else if (u.pathname.includes('/matching-refs/')) body = Array.from({ length: 60 }, (_, i) => ({ ref: `refs/tags/app-v1.${i + 1}.0` }))
      else {
        const tag = decodeURIComponent(u.pathname.split('/').pop()!)
        if (missing(Number(tag.split('.')[1]))) return new Response('{}', { status: 404 })
        body = raw(tag)
      }
      return new Response(JSON.stringify(body), { status: 200 })
    })
    return calls
  }

  it('keeps going past tags without a release until it has ten, then stops', async () => {
    // Every other tag has no release: ten usable ones take 20 tags.
    const calls = tags((n) => n % 2 === 0)
    dropSharedLists()
    const { releases, truncated } = await appReleases('o/vg', 'app-v')
    expect(releases).toHaveLength(10)
    expect(truncated).toBe(false)
    expect(calls.filter((c) => c.includes('/releases/tags/'))).toHaveLength(20)
  })

  it('stops at the budget of 30 tags and says older ones may exist', async () => {
    const calls = tags((n) => n % 4 !== 0)
    const { releases, truncated } = await appReleases('o/vh', 'app-v')
    expect(releases.length).toBeLessThan(10)
    expect(truncated).toBe(true)
    expect(calls.filter((c) => c.includes('/releases/tags/'))).toHaveLength(30)
  })

  it('does not count releases the caller cannot use towards the ten', async () => {
    tags(() => false)
    const { releases } = await appReleases('o/vi', 'app-v', () => true, 40, (r) => Number(r.tag.split('.')[1]) % 2 === 0)
    expect(releases.filter((r) => Number(r.tag.split('.')[1]) % 2 === 0)).toHaveLength(10)
    expect(releases).toHaveLength(19)
  })
})

describe('matchingTags', () => {
  it('maps the tags with a prefix to the commits they name', async () => {
    const calls = serve(() => [
      { ref: 'refs/tags/app-src-v1.0.0', object: { sha: 'a1' } },
      { ref: 'refs/tags/app-src-v1.1.0', object: { sha: 'b2' } }
    ])
    const tags = await matchingTags('o/ve', 'app-src-v')
    expect([...tags]).toEqual([
      ['app-src-v1.0.0', 'a1'],
      ['app-src-v1.1.0', 'b2']
    ])
    expect(calls).toHaveLength(1)
    expect(calls[0]).toContain('/git/matching-refs/tags/app-src-v')
  })

  it('reads on while a page is full', async () => {
    const full = Array.from({ length: 100 }, (_, i) => ({ ref: `refs/tags/app-src-v1.${i}.0`, object: { sha: `s${i}` } }))
    const calls = serve((url) => (url.searchParams.get('page') === '1' ? full : [{ ref: 'refs/tags/app-src-v2.0.0', object: { sha: 'last' } }]))
    const tags = await matchingTags('o/vf', 'app-src-v')
    expect(tags.size).toBe(101)
    expect(tags.get('app-src-v2.0.0')).toBe('last')
    expect(calls).toHaveLength(2)
  })
})
