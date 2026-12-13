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
    expect((await appReleases('o/va', 'app-v')).map((r) => r.tag)).toEqual(['app-v1.2.0', 'app-v0.9.0'])
  })

  it('passes over a release the caller cannot use', async () => {
    serve(() => [raw('app-v1.2.0'), raw('app-v1.1.0')])
    expect((await appReleases('o/vb', 'app-v', (r) => r.tag !== 'app-v1.2.0')).map((r) => r.tag)).toEqual(['app-v1.1.0'])
  })

  it('reads one page more once it has enough, and no more', async () => {
    const page = (n: number): object[] => Array.from({ length: 100 }, (_, i) => raw(`app-v${n}.${i}.0`))
    const calls = serve((url) => (url.searchParams.get('page') === '1' ? page(1) : url.searchParams.get('page') === '2' ? page(2) : page(3)))
    const found = await appReleases('o/vc', 'app-v', () => true, 40)
    expect(found).toHaveLength(200)
    expect(calls).toHaveLength(2)
  })

  it('finds an app buried under other releases through its tags', async () => {
    const filler = Array.from({ length: 100 }, (_, i) => raw(`other-v1.${i}.0`))
    const calls = serve((url) => {
      if (url.pathname.endsWith('/releases')) return filler
      if (url.pathname.includes('/matching-refs/')) return [{ ref: 'refs/tags/app-v1.0.0' }, { ref: 'refs/tags/app-v1.10.0' }, { ref: 'refs/tags/app-v1.9.0' }]
      return raw(decodeURIComponent(url.pathname.split('/').pop()!))
    })
    const found = await appReleases('o/vd', 'app-v', () => true, 40)
    expect(found.map((r) => r.tag)).toEqual(['app-v1.10.0', 'app-v1.9.0', 'app-v1.0.0'])
    // Five pages of other apps' releases, one tag list and a request per tag.
    expect(calls).toHaveLength(5 + 1 + 3)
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
