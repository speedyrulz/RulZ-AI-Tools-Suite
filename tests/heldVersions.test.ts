import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { CATALOG } from '@shared/catalog'
import { clearEtags, dropSharedLists, getFetch, setFetch } from '../src/main/github'
import { Store } from '../src/main/store'

vi.mock('electron', () => ({ shell: {}, app: { getPath: () => tmpdir() } }))

const { AppManager } = await import('../src/main/apps')

// The lookup of a backup's held versions. Nothing is installed here, and every answer of GitHub is made up.

const original = getFetch()
let dir: string
beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'rulz-held-'))
  clearEtags()
  dropSharedLists()
})
afterEach(async () => {
  setFetch(original)
  await rm(dir, { recursive: true, force: true })
})

const ZIP = CATALOG.find((a) => a.id === 'image-organizer')!
const SOURCE = CATALOG.find((a) => a.id === 'rulz-trainer')!
const sha = (c: string): string => c.repeat(40)

function release(prefix: string, version: string): object {
  return {
    tag_name: `${prefix}${version}`,
    name: `${prefix}${version}`,
    published_at: '2026-12-01T00:00:00Z',
    prerelease: false,
    draft: false,
    html_url: 'https://example.test/r',
    body: '',
    assets: [{ name: `RulZ-Image-Organizer-v${version}-win64.zip`, size: 5, browser_download_url: 'https://example.test/a.zip' }]
  }
}

/** `tags`: the source tags there are, version -> commit. */
function serve(releases: object[], tags: Record<string, string> = {}): string[] {
  const calls: string[] = []
  setFetch(async (url) => {
    calls.push(url)
    let body: unknown = []
    if (url.includes('/releases?')) body = releases
    else if (url.includes('/matching-refs/tags/')) body = Object.entries(tags).map(([v, c]) => ({ ref: `refs/tags/${SOURCE.tagPrefix.slice(0, -1)}src-v${v}`, object: { sha: c } }))
    return new Response(JSON.stringify(body), { status: 200 })
  })
  return calls
}

async function manager(): Promise<InstanceType<typeof AppManager>> {
  const store = new Store(join(dir, 'data'))
  await store.init()
  return new AppManager({
    store,
    catalogDir: join(dir, 'catalog'),
    downloadsDir: join(dir, 'downloads'),
    iconsDir: join(dir, 'icons'),
    emitApps: () => undefined,
    emitJob: () => undefined,
    emitLog: () => undefined
  })
}

const zips = (): object[] => ['1.3.0', '1.2.0', '1.0.0'].map((v) => release(ZIP.tagPrefix, v))
const ask = (version: string | null, label?: string) => [{ appId: ZIP.id, version, ...(label ? { label } : {}) }]

describe('the lookup of a held version', () => {
  it('finds the release itself, also the newest, for an app that is not installed', async () => {
    serve(zips())
    const m = await manager()
    expect(await m.heldVersions(ask('v1.2.0'))).toEqual([
      { appId: ZIP.id, found: 'exact', tag: `${ZIP.tagPrefix}1.2.0`, version: 'v1.2.0', sha: null, onlyHold: false, commitsAfter: false }
    ])
    expect(await m.heldVersions(ask('v1.3.0'))).toMatchObject([{ found: 'exact', version: 'v1.3.0', onlyHold: true }])
  })
  it('offers the nearest older release, or says there is none', async () => {
    serve(zips())
    const m = await manager()
    expect(await m.heldVersions(ask('v1.1.0'))).toMatchObject([{ found: 'older', version: 'v1.0.0', onlyHold: false, commitsAfter: false }])
    // The saved one is newer than all there is: the newest is the nearest older one.
    expect(await m.heldVersions(ask('v2.0.0'))).toMatchObject([{ found: 'older', version: 'v1.3.0', onlyHold: true }])
    for (const version of ['v0.9.0', null, 'b4567']) expect(await m.heldVersions(ask(version)), String(version)).toEqual([{ appId: ZIP.id, found: 'none' }])
  })
  it('says that it could not be looked up, and asks again the next time', async () => {
    setFetch(async () => {
      throw new TypeError('offline')
    })
    const m = await manager()
    expect(await m.heldVersions(ask('v1.2.0'))).toEqual([{ appId: ZIP.id, found: 'unknown' }])
    serve(zips())
    expect(await m.heldVersions(ask('v1.2.0'))).toMatchObject([{ found: 'exact' }])
  })
  it('takes the release a source install was labelled with, and the commit a source tag names', async () => {
    serve(['1.3.0', '1.2.0'].map((v) => release(SOURCE.tagPrefix, v)), { '1.3.0': sha('c'), '1.2.0': sha('b') })
    const m = await manager()
    const one = (version: string, label?: string) => m.heldVersions([{ appId: SOURCE.id, version, ...(label ? { label } : {}) }])
    expect(await one(sha('a'), 'v1.2.0 + 3 commits')).toEqual([
      { appId: SOURCE.id, found: 'exact', tag: `${SOURCE.tagPrefix}1.2.0`, version: 'v1.2.0', sha: sha('b'), onlyHold: false, commitsAfter: true }
    ])
    expect(await one(sha('b'), `${SOURCE.branch} @ ${sha('b').slice(0, 7)}`)).toMatchObject([{ found: 'exact', version: 'v1.2.0', commitsAfter: false }])
    expect(await one(sha('a'), `${SOURCE.branch} @ ${sha('a').slice(0, 7)}`)).toEqual([{ appId: SOURCE.id, found: 'none' }])
    // A source app's newest is its branch, which may be past the newest release: unless the last check saw that it isn't.
    expect(await one(sha('c'), 'v1.3.0')).toMatchObject([{ found: 'exact', version: 'v1.3.0', onlyHold: false }])
  })
  it('asks for a version by its tag when the list does not go back that far', async () => {
    // Full pages of the app's releases: the list stops at two of them, though there are more.
    const asked: string[] = []
    setFetch(async (url) => {
      const u = new URL(url)
      if (u.pathname.includes('/releases/tags/')) {
        const tag = decodeURIComponent(u.pathname.split('/').pop()!)
        asked.push(tag)
        return tag.endsWith('v0.5.0') ? new Response(JSON.stringify(release(ZIP.tagPrefix, '0.5.0'))) : new Response('{}', { status: 404 })
      }
      const page = Number(u.searchParams.get('page') ?? 1)
      const size = Number(u.searchParams.get('per_page') ?? 100)
      return new Response(JSON.stringify(Array.from({ length: size }, (_, i) => release(ZIP.tagPrefix, `9.${10000 - page * size - i}.0`))))
    })
    const m = await manager()
    expect(await m.heldVersions(ask('v0.5.0'))).toMatchObject([{ found: 'exact', version: 'v0.5.0', onlyHold: false }])
    // Gone, and older ones were not looked at: never "not found".
    expect(await m.heldVersions(ask('v0.4.0'))).toEqual([{ appId: ZIP.id, found: 'unknown' }])
    expect(asked).toEqual([`${ZIP.tagPrefix}0.5.0`, `${ZIP.tagPrefix}0.4.0`])
  })
  it('drops what is not an ask of an app of the catalog', async () => {
    const calls = serve(zips())
    const m = await manager()
    const junk = [null, 5, {}, { appId: 'nobody', version: 'v1.0.0' }, { appId: 7 }] as never
    expect(await m.heldVersions(junk)).toEqual([])
    expect(await m.heldVersions('x' as never)).toEqual([])
    expect(await m.heldVersions(Array.from({ length: 201 }, () => ask('v1.0.0')[0]))).toEqual([])
    expect(calls).toEqual([])
    // Values of another form are as if the backup didn't say.
    expect(await m.heldVersions([{ appId: ZIP.id, version: 'v'.repeat(61), label: 3 as never }])).toEqual([{ appId: ZIP.id, found: 'none' }])
  })
})
