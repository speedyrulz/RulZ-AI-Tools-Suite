import { readFileSync } from 'node:fs'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { CATALOG } from '@shared/catalog'
import type { InstalledInfo, JobState } from '@shared/types'
import { clearEtags, dropSharedLists, getFetch, setFetch } from '../src/main/github'
import { Store } from '../src/main/store'

vi.mock('electron', () => ({ shell: {}, app: { getPath: () => tmpdir() } }))

const { AppManager } = await import('../src/main/apps')

const root = join(__dirname, '..')
const original = getFetch()
let dir: string
beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'rulz-versions-'))
  clearEtags()
  dropSharedLists()
})
afterEach(async () => {
  setFetch(original)
  await rm(dir, { recursive: true, force: true })
})

function installed(appDir: string, extra: Partial<InstalledInfo> = {}): InstalledInfo {
  return {
    dir: appDir,
    launchPath: join(appDir, 'RulZ Image Organizer.exe'),
    launchArgs: [],
    version: 'v1.2.0',
    method: 'zip',
    managed: true,
    installedAt: '2026-11-13T00:00:00.000Z',
    shortcuts: { desktop: null, startMenu: null },
    components: [],
    needsSetup: false,
    ...extra
  }
}

function release(tag: string, assets = true): object {
  const version = tag.replace(/^.*-v/, '')
  return {
    tag_name: tag,
    name: tag,
    published_at: '2026-12-01T00:00:00Z',
    prerelease: false,
    draft: false,
    html_url: `https://example.test/${tag}`,
    body: `## Changes\n- Something new in ${version}`,
    assets: assets ? [{ name: `RulZ-Image-Organizer-v${version}-win64.zip`, size: 5, browser_download_url: `https://example.test/${tag}.zip` }] : []
  }
}

/** Answers the release pages with `list`, and counts the requests. */
function serve(list: object[]): { calls: string[] } {
  const calls: string[] = []
  setFetch(async (url) => {
    calls.push(url)
    return new Response(JSON.stringify(url.includes('/releases?') ? list : []), { status: 200 })
  })
  return { calls }
}

async function manager(): Promise<{ m: InstanceType<typeof AppManager>; store: Store; jobs: JobState[] }> {
  const store = new Store(join(dir, 'data'))
  await store.init()
  const jobs: JobState[] = []
  const m = new AppManager({
    store,
    catalogDir: join(dir, 'catalog'),
    downloadsDir: join(dir, 'downloads'),
    iconsDir: join(dir, 'icons'),
    emitApps: () => undefined,
    emitJob: (j) => jobs.push(j),
    emitLog: () => undefined
  })
  return { m, store, jobs }
}

describe('Hold', () => {
  it('is kept in the install record, survives a restart, and is gone with the record', async () => {
    const { m, store } = await manager()
    await store.setInstalled('image-organizer', installed(join(dir, 'a')))
    expect(m.views().find((v) => v.app.id === 'image-organizer')?.held).toBe(false)
    await m.setHold('image-organizer', true)
    expect(m.views().find((v) => v.app.id === 'image-organizer')?.held).toBe(true)
    const again = new Store(join(dir, 'data'))
    await again.init()
    expect(again.getInstalled('image-organizer')?.held).toBe(true)
    await m.setHold('image-organizer', false)
    expect(store.getInstalled('image-organizer')).not.toHaveProperty('held')
    await m.setHold('image-organizer', true)
    // Uninstalling replaces the record with nothing, the hold with it.
    await store.setInstalled('image-organizer', null)
    await store.setInstalled('image-organizer', installed(join(dir, 'a')))
    expect(store.getInstalled('image-organizer')?.held).toBeUndefined()
  })

  it('reads an installed.json from before the flag existed as not held', async () => {
    await mkdir(join(dir, 'data'), { recursive: true })
    await writeFile(join(dir, 'data', 'installed.json'), JSON.stringify({ 'image-organizer': installed(join(dir, 'a')) }), 'utf8')
    const { m } = await manager()
    const view = m.views().find((v) => v.app.id === 'image-organizer')!
    expect(view.held).toBe(false)
    expect(view.installed?.held).toBeUndefined()
  })

  it('reads anything but true as not held', async () => {
    await mkdir(join(dir, 'data'), { recursive: true })
    await writeFile(join(dir, 'data', 'installed.json'), JSON.stringify({ 'image-organizer': { ...installed(join(dir, 'a')), held: 'yes' } }), 'utf8')
    const { m } = await manager()
    expect(m.views().find((v) => v.app.id === 'image-organizer')?.held).toBe(false)
  })

  it('keeps the update check going: the view says a newer version exists, but offers no update', async () => {
    serve([release('image-organizer-v1.3.0'), release('image-organizer-v1.2.0')])
    const { m, store } = await manager()
    await store.setInstalled('image-organizer', installed(join(dir, 'a')))
    await m.refreshLatest(true)
    let view = m.views().find((v) => v.app.id === 'image-organizer')!
    expect(view).toMatchObject({ updateAvailable: true, newerAvailable: true, held: false })
    await m.setHold('image-organizer', true)
    view = m.views().find((v) => v.app.id === 'image-organizer')!
    expect(view).toMatchObject({ updateAvailable: false, newerAvailable: true, held: true })
    expect(view.latest?.version).toBe('v1.3.0')
  })

  it('refuses an update or a reinstall of a held app', async () => {
    const { m, store } = await manager()
    await store.setInstalled('image-organizer', installed(join(dir, 'a'), { held: true }))
    await expect(m.update('image-organizer')).rejects.toThrow(/held at v1\.2\.0/)
    await expect(m.repair('image-organizer')).rejects.toThrow(/Release the hold/)
  })

  it('applies only to apps the launcher installed, and not while a job runs', async () => {
    serve([])
    const { m, store, jobs } = await manager()
    await expect(m.setHold('image-organizer', true)).rejects.toThrow(/wasn't installed by the launcher/)
    await store.setInstalled('image-organizer', installed(join(dir, 'a'), { managed: false, method: 'external' }))
    await expect(m.setHold('image-organizer', true)).rejects.toThrow(/wasn't installed by the launcher/)
    await store.setInstalled('image-organizer', installed(join(dir, 'a')))
    // A job running (here: held from its first check) would write the record back as it was.
    const reserved = m.update('image-organizer')
    await expect(m.setHold('image-organizer', true)).rejects.toThrow(/Wait for/)
    const started = await reserved.then(
      () => true,
      () => false
    )
    // On Windows the job goes on by itself. It must end here: left running, it sent its later requests to the next tests' answers.
    if (started) {
      await vi.waitFor(() => expect(['done', 'error', 'cancelled']).toContain(jobs.filter((j) => j.appId === 'image-organizer').at(-1)?.phase), {
        timeout: 20_000,
        interval: 20
      })
    }
  })
})

describe.runIf(process.platform === 'win32')('Other versions', () => {
  it('lists the app\'s newest releases, marks the installed one, and asks GitHub only when called', async () => {
    const { calls } = serve([
      release('llm-suite-v0.3.0'),
      release('image-organizer-v1.3.0'),
      release('image-organizer-v1.2.0'),
      release('image-organizer-v1.1.0'),
      release('image-organizer-v1.0.0', false)
    ])
    const { m, store } = await manager()
    await store.setInstalled('image-organizer', installed(join(dir, 'a')))
    expect(calls).toHaveLength(0)
    const { rows, truncated } = await m.versions('image-organizer')
    expect(truncated).toBe(false)
    expect(rows.map((r) => [r.version, r.installed, r.newest, r.direction])).toEqual([
      ['v1.3.0', false, true, 'newer'],
      ['v1.2.0', true, false, 'same'],
      ['v1.1.0', false, false, 'older']
    ])
    expect(rows[0].line).toBe('Something new in 1.3.0')
    // Opened again within a few minutes: the same rows, no new request.
    const before = calls.length
    await m.versions('image-organizer')
    expect(calls.length).toBe(before)
  })

  it('shows a failure as plain text, and asks again next time', async () => {
    setFetch(async () => {
      throw new TypeError('offline')
    })
    const { m, store } = await manager()
    await store.setInstalled('image-organizer', installed(join(dir, 'a')))
    await expect(m.versions('image-organizer')).rejects.toThrow('offline')
    serve([release('image-organizer-v1.2.0')])
    expect((await m.versions('image-organizer')).rows.map((r) => r.version)).toEqual(['v1.2.0'])
  })

  it('is for apps the launcher installed', async () => {
    const { m, store } = await manager()
    await expect(m.versions('image-organizer')).rejects.toThrow(/wasn't installed by the launcher/)
    await store.setInstalled('image-organizer', installed(join(dir, 'a'), { managed: false, method: 'external' }))
    await expect(m.versions('image-organizer')).rejects.toThrow(/wasn't installed by the launcher/)
  })

  it('refuses the installed version, and a version that is not in the list', async () => {
    serve([release('image-organizer-v1.3.0'), release('image-organizer-v1.2.0')])
    const { m, store } = await manager()
    await store.setInstalled('image-organizer', installed(join(dir, 'a')))
    await expect(m.installVersion('image-organizer', 'image-organizer-v1.2.0')).rejects.toThrow(/already installed/)
    await expect(m.installVersion('image-organizer', 'image-organizer-v0.9.0')).rejects.toThrow(/not in the list/)
  })

  it('starts the job with its own action, and the record keeps its folder when the download fails', async () => {
    serve([release('image-organizer-v1.3.0'), release('image-organizer-v1.2.0'), release('image-organizer-v1.1.0')])
    const { m, store, jobs } = await manager()
    const appDir = join(dir, 'a')
    await mkdir(appDir)
    await store.setInstalled('image-organizer', installed(appDir))
    await m.installVersion('image-organizer', 'image-organizer-v1.1.0')
    const job = await vi.waitFor(
      () => {
        const last = jobs.filter((j) => j.appId === 'image-organizer').at(-1)
        if (!last || !['done', 'error', 'cancelled'].includes(last.phase)) throw new Error('running')
        return last
      },
      { timeout: 20_000, interval: 50 }
    )
    expect(jobs.find((j) => j.appId === 'image-organizer')?.action).toBe('install-version')
    expect(jobs.some((j) => j.label === 'Installing v1.1.0…')).toBe(true)
    // The download (example.test) is answered with an empty list, which is no zip: the job fails and nothing is replaced.
    expect(job.phase).toBe('error')
    expect(store.getInstalled('image-organizer')).toMatchObject({ dir: appDir, version: 'v1.2.0' })
    expect(store.getInstalled('image-organizer')?.held).toBeUndefined()
  }, 30_000)
})

describe('the App branches workflow', () => {
  const yml = readFileSync(join(root, '.github', 'workflows', 'app-branches.yml'), 'utf8').replace(/\r\n/g, '\n')
  const sourceApps = CATALOG.filter((a) => a.install.kind === 'source')

  it('lists every source app of the catalog with its folder, branch id and tag prefix', () => {
    const block = /APPS: >-\n((?: +[^\s:]+:[^\s:]+:[^\s:]+\n)+)/.exec(yml)?.[1] ?? ''
    const listed = block.trim().split(/\s+/)
    const expected = sourceApps.map((a) => `${a.path.replace(/^apps\//, '')}:${a.branch.replace(/^app\//, '')}:${a.tagPrefix}`)
    expect(listed.sort()).toEqual(expected.sort())
  })

  it('is started by the release tags of the source apps (and of no other app)', () => {
    const tags = [...(/ {4}tags:\n((?: {6}- '.+'\n)+)/.exec(yml)?.[1] ?? '').matchAll(/'(.+)'/g)].map((m) => m[1])
    expect(tags.sort()).toEqual(sourceApps.map((a) => `${a.tagPrefix}*`).sort())
  })

  it('is started by auto-tag.yml too, for the tags of the source apps only (its tags start no push run)', () => {
    const auto = readFileSync(join(root, '.github', 'workflows', 'auto-tag.yml'), 'utf8').replace(/\r\n/g, '\n')
    expect(auto).toContain('grep -qE ":${tag%-v*}-v\\s*$" .github/workflows/app-branches.yml')
    const loopEnd = auto.indexOf('done < "$RUNNER_TEMP/new.txt"')
    expect(loopEnd).toBeGreaterThan(0)
    expect(auto.indexOf('gh workflow run app-branches.yml --ref main')).toBeGreaterThan(loopEnd)
    // that grep, for a tag of every app in the catalog
    const found = CATALOG.filter((a) => new RegExp(`:${`${a.tagPrefix}1.2.3`.replace(/-v[^-]*$/, '')}-v\\s*$`, 'm').test(yml))
    expect(found.map((a) => a.id).sort()).toEqual(sourceApps.map((a) => a.id).sort())
  })

  it('comes from an auto-tag.yml run no other merge can cancel (its queue is per merge)', () => {
    const auto = readFileSync(join(root, '.github', 'workflows', 'auto-tag.yml'), 'utf8').replace(/\r\n/g, '\n')
    expect(auto).toContain('\nconcurrency:\n  group: auto-tag-${{ inputs.after || github.sha }}\n  cancel-in-progress: false\n')
  })

  it('always splits main\'s latest commit, also on a tag run (never the tag\'s own commit)', () => {
    expect(yml).not.toContain('ref_type')
    expect(yml).toContain('git fetch --no-tags origin +refs/heads/main:refs/remotes/origin/main')
    expect(yml).toContain('git subtree split $joins --prefix="apps/$dir" refs/remotes/origin/main')
    expect(yml).not.toMatch(/subtree split[^\n]*HEAD/)
  })

  it('splits the squashed quantization-optimizer import without following its join, and only that app', () => {
    // its squash commit names a commit of the private repository, which a split that follows joins can't find
    expect(yml).toContain('if [ "$id" = quantization-optimizer ]; then joins=--ignore-joins; fi')
    expect(yml.match(/--ignore-joins/g)).toHaveLength(1)
  })

  it('names source tags as the app does: the final v of the prefix becomes src-v', () => {
    expect(yml).toContain('src="${prefix%v}src-v"')
  })

  it("makes tags that no other workflow's tag filter matches", () => {
    const filters = ['apps.yml', 'release.yml', 'trainer-linux.yml', 'ci.yml'].flatMap((f) => {
      const text = readFileSync(join(root, '.github', 'workflows', f), 'utf8')
      return [...text.matchAll(/^\s*(?:tags:\s*\[(.+)\]|- '([^']+)')\s*$/gm)].flatMap((m) =>
        m[1] ? [...m[1].matchAll(/'([^']+)'/g)].map((x) => x[1]) : [m[2]]
      )
    })
    expect(filters.length).toBeGreaterThan(10)
    const matches = (glob: string, tag: string): boolean => new RegExp(`^${glob.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*')}$`).test(tag)
    for (const app of sourceApps) {
      const src = `${app.tagPrefix.slice(0, -1)}src-v1.0.0`
      for (const glob of filters) expect(matches(glob, src), `${src} vs ${glob}`).toBe(false)
    }
  })
})

describe('The release notes of an update to a source app', () => {
  const APP = CATALOG.find((a) => a.install.kind === 'source' && a.id === 'rulz-trainer')!
  const OLD = 'a'.repeat(40)
  const HEAD = 'b'.repeat(40)
  const tag = (v: string): string => `${APP.tagPrefix}${v}`

  /** Answers the release pages, the branch heads and the commit lists, and keeps the requested addresses. */
  function serveSource(list: object[], tags: string[] = []): string[] {
    const calls: string[] = []
    setFetch(async (url) => {
      calls.push(url)
      let body: unknown = []
      if (url.includes('/releases/tags/')) body = release(decodeURIComponent(url.split('/releases/tags/')[1]), false)
      else if (url.includes('/releases?')) body = list
      else if (url.includes('/matching-refs/heads/')) body = [{ ref: `refs/heads/${APP.branch}`, object: { sha: HEAD } }]
      else if (url.includes('/matching-refs/tags/')) body = tags.map((t) => ({ ref: `refs/tags/${t}` }))
      else if (url.includes('/commits?') && !url.includes('since=')) body = [{ sha: HEAD, commit: { message: 'x', committer: { date: '2026-12-02T00:00:00Z' } } }]
      return new Response(JSON.stringify(body), { status: 200 })
    })
    return calls
  }

  async function check(versionLabel: string | undefined, list: object[], tags?: string[]) {
    const calls = serveSource(list, tags)
    const { m, store } = await manager()
    const copy = installed(join(dir, 'src'), { version: OLD, versionLabel, method: 'git' })
    await store.setInstalled(APP.id, copy)
    await m.refreshLatest(true)
    return { calls, store, copy, view: () => m.views().find((v) => v.app.id === APP.id)! }
  }
  const upTo = (n: number): object[] => Array.from({ length: n + 1 }, (_, i) => release(tag(`1.${n - i}.0`), false))

  it('lists the releases after the one the copy was built from, kept for the installed commit', async () => {
    const { view } = await check('v1.0.0 + 2 commits', upTo(2))
    expect(view().updateAvailable).toBe(true)
    expect(view().latest).toMatchObject({
      version: HEAD,
      notesFor: OLD,
      notes: [
        { version: 'v1.2.0', line: 'Something new in 1.2.0' },
        { version: 'v1.1.0', line: 'Something new in 1.1.0' }
      ]
    })
    expect(view().latest?.moreNotes).toBeUndefined()
  })

  it('lists five and counts the rest', async () => {
    const { view } = await check('v1.0.0', upTo(7))
    expect(view().latest?.notes?.map((n) => n.version)).toEqual(['v1.7.0', 'v1.6.0', 'v1.5.0', 'v1.4.0', 'v1.3.0'])
    expect(view().latest?.moreNotes).toBe(2)
  })

  it.each([
    ['the release of the copy is not known', `${APP.branch} @ aaaaaaa`],
    ['the copy has no label', undefined],
    ['only commits after the newest release are new', 'v1.2.0 + 1 commit']
  ])('has no notes when %s', async (_why, label) => {
    const { view } = await check(label, upTo(2))
    expect(view().updateAvailable).toBe(true)
    expect(view().latest).not.toHaveProperty('notes')
    expect(view().latest).not.toHaveProperty('notesFor')
  })

  it('drops the notes once another commit is installed', async () => {
    const { view, store, copy } = await check('v1.0.0', upTo(2))
    expect(view().latest?.notes).toHaveLength(2)
    await store.setInstalled(APP.id, { ...copy, version: 'c'.repeat(40), versionLabel: 'v1.1.0' })
    expect(view().latest?.notes).toBeUndefined()
  })

  it('shows the newest and counts the others when the app was found by its tags', async () => {
    // A full first page of other apps' releases makes the lookup go on to the tags.
    const others = Array.from({ length: 100 }, (_, i) => release(`other-v1.${i}.0`, false))
    const { view } = await check('v1.0.0', others, ['1.0.0', '1.1.0', '1.2.0', '1.3.0'].map(tag))
    expect(view().latest).toMatchObject({ notes: [{ version: 'v1.3.0', line: 'Something new in 1.3.0' }], moreNotes: 2, notesFor: OLD })
  })

  it('asks GitHub for nothing more than a check without notes', async () => {
    const withNotes = (await check('v1.0.0', upTo(2))).calls
    clearEtags()
    dropSharedLists()
    const without = (await check(undefined, upTo(2))).calls
    expect([...withNotes].sort()).toEqual([...without].sort())
  })
})
