import { describe, expect, it } from 'vitest'
import { arrangeHome, homeCounts, updateCount } from '@shared/arrange'
import { CATALOG } from '@shared/catalog'
import { firstNoteLine } from '@shared/releaseNotes'
import { tileMenu } from '@shared/tileMenu'
import { trayTooltip } from '@shared/tray'
import type { AppView, InstalledInfo } from '@shared/types'
import {
  chooseVersions,
  filesOnlyInInstalled,
  heldAfterInstall,
  installedRelease,
  isVersion,
  sourceTagFor,
  sourceTagPrefix,
  updatable,
  updateOffered,
  versionConfirm,
  VERSIONS_LISTED
} from '@shared/versions'
import { compareVersions } from '../src/main/github'

const PREFIX = 'rulz-trainer-v'
const tag = (v: string): string => `${PREFIX}${v}`
const none = { version: null, base: null, sha: null }

function releases(...versions: string[]): { tag: string; date: string | null; notes?: string }[] {
  return versions.map((v) => ({ tag: tag(v), date: `2026-12-${String(Number(v.split('.')[1]) % 28 + 1).padStart(2, '0')}T00:00:00Z`, notes: `## Changes\n- change in ${v}` }))
}

function choose(o: Partial<Parameters<typeof chooseVersions>[0]> & { releases: ReturnType<typeof releases> }): ReturnType<typeof chooseVersions> {
  return chooseVersions({ prefix: PREFIX, installed: none, sourceTags: null, compare: compareVersions, line: firstNoteLine, ...o })
}

describe('source tags', () => {
  it('turn the final v of the tag prefix into src-v', () => {
    expect(sourceTagPrefix('rulz-trainer-v')).toBe('rulz-trainer-src-v')
    expect(sourceTagFor('rulz-trainer-v', 'rulz-trainer-v4.110.0')).toBe('rulz-trainer-src-v4.110.0')
    expect(sourceTagFor('hf-manager-v', 'hf-manager-v1.8.0')).toBe('hf-manager-src-v1.8.0')
  })

  it('refuse a prefix without a final v, and a tag that is not a release of the prefix', () => {
    expect(sourceTagPrefix('rulz-trainer-')).toBeNull()
    expect(sourceTagPrefix('v')).toBeNull()
    expect(sourceTagFor('rulz-trainer-v', 'llm-suite-v0.4.0')).toBeNull()
    expect(sourceTagFor('rulz-trainer-v', 'rulz-trainer-vnext')).toBeNull()
  })

  it('exist for every source app of the catalog, and never match a release tag pattern of any app', () => {
    for (const app of CATALOG.filter((a) => a.install.kind === 'source')) {
      const src = sourceTagFor(app.tagPrefix, `${app.tagPrefix}1.2.3`)
      expect(src, app.id).toBe(`${app.tagPrefix.slice(0, -1)}src-v1.2.3`)
      // apps.yml and release.yml start on `<prefix>*` / `v*`: a source tag must not start a build or a release.
      for (const other of CATALOG) expect(src!.startsWith(other.tagPrefix), `${app.id} vs ${other.id}`).toBe(false)
      expect(src!.startsWith('v')).toBe(false)
    }
  })
})

describe('installedRelease', () => {
  it('reads a release app by its version', () => {
    expect(installedRelease(false, { version: 'v1.2.0' })).toEqual({ version: 'v1.2.0', base: 'v1.2.0', sha: null })
    expect(installedRelease(false, null)).toEqual(none)
  })

  it('reads a source install by its label: exact only at the release itself', () => {
    const sha = 'a'.repeat(40)
    expect(installedRelease(true, { version: sha, versionLabel: 'v4.110.0' })).toEqual({ version: 'v4.110.0', base: 'v4.110.0', sha })
    expect(installedRelease(true, { version: sha, versionLabel: 'v4.110.0 + 3 commits' })).toEqual({ version: null, base: 'v4.110.0', sha })
    expect(installedRelease(true, { version: sha, versionLabel: 'app/rulz-trainer @ aaaaaaa' })).toEqual({ version: null, base: null, sha })
  })

  it('does not take a commit for a version', () => {
    expect(isVersion('9abc1234')).toBe(false)
    expect(isVersion('v4.110.0')).toBe(true)
  })
})

describe('chooseVersions', () => {
  it('lists at most 10 releases, newest first, however the list came', () => {
    const rows = choose({ releases: releases('4.2.0', '4.15.0', '4.9.0', ...Array.from({ length: 14 }, (_, i) => `4.${20 + i}.0`)) })
    expect(rows).toHaveLength(VERSIONS_LISTED)
    expect(rows[0].version).toBe('v4.33.0')
    expect(rows.map((r) => r.version)).toEqual(Array.from({ length: 10 }, (_, i) => `v4.${33 - i}.0`))
    expect(rows.filter((r) => r.newest).map((r) => r.version)).toEqual(['v4.33.0'])
  })

  it('marks the installed release, which has no Install button to give (installed true, direction same)', () => {
    const rows = choose({ releases: releases('4.1.0', '4.2.0', '4.3.0'), installed: { version: 'v4.2.0', base: 'v4.2.0', sha: null } })
    expect(rows.map((r) => [r.version, r.installed, r.direction])).toEqual([
      ['v4.3.0', false, 'newer'],
      ['v4.2.0', true, 'same'],
      ['v4.1.0', false, 'older']
    ])
  })

  it('skips drafts of the list that are not the prefix, repeats, and tags without a version', () => {
    const rows = choose({ releases: [...releases('4.1.0', '4.1.0'), { tag: 'llm-suite-v0.4.0', date: null }, { tag: `${PREFIX}next`, date: null }] })
    expect(rows.map((r) => r.version)).toEqual(['v4.1.0'])
  })

  it('offers a source app only the releases that have a source tag', () => {
    const sourceTags = new Map([
      ['rulz-trainer-src-v4.1.0', 'c1'],
      ['rulz-trainer-src-v4.3.0', 'c3']
    ])
    const rows = choose({ releases: releases('4.1.0', '4.2.0', '4.3.0', '4.4.0'), sourceTags })
    expect(rows.map((r) => r.version)).toEqual(['v4.3.0', 'v4.1.0'])
    // The newest release is still v4.4.0, which has no source tag yet: the offered v4.3.0 is not the newest.
    expect(rows.map((r) => r.newest)).toEqual([false, false])
  })

  it('offers nothing to a source app without source tags', () => {
    expect(choose({ releases: releases('4.1.0'), sourceTags: new Map() })).toEqual([])
  })

  it('marks a source install as the release whose source tag names its commit', () => {
    const sha = 'b'.repeat(40)
    const sourceTags = new Map([
      ['rulz-trainer-src-v4.1.0', 'a'.repeat(40)],
      ['rulz-trainer-src-v4.2.0', sha]
    ])
    const rows = choose({ releases: releases('4.1.0', '4.2.0'), sourceTags, installed: { version: null, base: null, sha } })
    expect(rows.map((r) => [r.version, r.installed])).toEqual([
      ['v4.2.0', true],
      ['v4.1.0', false]
    ])
  })

  it('says older for the release a source install is a few commits past', () => {
    const sourceTags = new Map([
      ['rulz-trainer-src-v4.1.0', 'a'.repeat(40)],
      ['rulz-trainer-src-v4.2.0', 'b'.repeat(40)]
    ])
    const rows = choose({ releases: releases('4.1.0', '4.2.0'), sourceTags, installed: { version: null, base: 'v4.2.0', sha: 'c'.repeat(40) } })
    expect(rows.map((r) => [r.version, r.installed, r.direction])).toEqual([
      ['v4.2.0', false, 'older'],
      ['v4.1.0', false, 'older']
    ])
  })

  it("says unknown when the installed version isn't a release", () => {
    expect(choose({ releases: releases('4.1.0') })[0].direction).toBe('unknown')
  })

  it('carries the date and the first line of the notes, not the heading', () => {
    const [row] = choose({ releases: releases('4.1.0') })
    expect(row.line).toBe('change in 4.1.0')
    expect(row.date).toBe('2026-12-02T00:00:00Z')
  })
})

describe('files an archive rollback removes', () => {
  it('lists only files of the installed archive that the chosen one lacks', () => {
    expect(filesOnlyInInstalled(['a.py', 'new/b.py', 'c.txt'], ['a.py', 'c.txt', 'old.py'])).toEqual(['new/b.py'])
    expect(filesOnlyInInstalled([], ['a'])).toEqual([])
  })

  it('treats names that differ only in case or slash direction as the same file (the file system does)', () => {
    expect(filesOnlyInInstalled(['Config.py', 'Sub\\Mod.py', 'only.py'], ['config.py', 'sub/mod.py'])).toEqual(['only.py'])
  })
})

describe('hold after an install', () => {
  it('turns on for any release but the newest, and keeps what it was for the newest', () => {
    expect(heldAfterInstall(undefined, false)).toBe(true)
    expect(heldAfterInstall(false, false)).toBe(true)
    expect(heldAfterInstall(undefined, true)).toBe(false)
    expect(heldAfterInstall(true, true)).toBe(true)
  })
})

describe('the question before installing', () => {
  const offer = { version: 'v4.1.0', direction: 'older' as const, newest: false }
  it('says older, warns about settings, and says the app will be held', () => {
    const lines = versionConfirm('RulZ AI Trainer', offer, 'v4.3.0')
    expect(lines[0]).toBe('This is an older version than the one installed (v4.3.0).')
    expect(lines).toContain('Settings saved by a newer version may not load in an older one.')
    expect(lines.at(-1)).toBe('RulZ AI Trainer will be held at v4.1.0 so updates are not offered until you release the hold.')
  })

  it('says newer without the settings warning, and no hold for the newest release', () => {
    const lines = versionConfirm('RulZ AI Trainer', { version: 'v4.3.0', direction: 'newer', newest: true }, 'v4.1.0')
    expect(lines).toEqual(['This is a newer version than the one installed (v4.1.0).'])
  })

  it('keeps the warning when it cannot tell which way it goes', () => {
    expect(versionConfirm('X', { version: 'v1.0.0', direction: 'unknown', newest: true }, null)).toEqual([
      'Settings saved by a newer version may not load in an older one.'
    ])
  })
})

// ---------- The hold filter: Updates list, tray count, Update all ----------

const INSTALLED: InstalledInfo = {
  dir: 'C:\\x',
  launchPath: 'C:\\x\\a.exe',
  launchArgs: [],
  version: 'v1.0.0',
  method: 'zip',
  managed: true,
  installedAt: '2026-12-01T00:00:00.000Z',
  shortcuts: { desktop: null, startMenu: null },
  components: [],
  needsSetup: false
}

/** The catalog with the named apps installed and behind their latest release; the `held` ones are held. */
function views(behind: string[], held: string[] = []): AppView[] {
  return CATALOG.map((app) => ({
    app,
    icon: '',
    screenshots: [],
    installed: behind.includes(app.id) || held.includes(app.id) ? INSTALLED : null,
    missing: false,
    latest: null,
    latestError: null,
    updateAvailable: behind.includes(app.id),
    held: held.includes(app.id),
    running: false,
    job: null,
    isNew: false,
    lastUsed: null
  }))
}

describe('a held app', () => {
  it('is not offered an update', () => {
    const [a, b] = [views(['image-grid'])[0], views(['image-grid'], ['image-grid']).find((v) => v.app.id === 'image-grid')!]
    expect(updateOffered(views(['image-grid']).find((v) => v.app.id === 'image-grid')!)).toBe(true)
    expect(updateOffered(b)).toBe(false)
    expect(updateOffered(a)).toBe(false) // not installed
  })

  it('is not in the Updates chip, the Updates list or the tray count, even if its view says an update exists', () => {
    const all = views(['image-grid', 'rulz-trainer'], ['image-grid'])
    expect(homeCounts(all).updates).toBe(1)
    expect(updateCount(all)).toBe(1)
    const listed = arrangeHome(all, 'updates', '').flatMap((s) => s.views.map((v) => v.app.id))
    expect(listed).toEqual(['rulz-trainer'])
    expect(trayTooltip(updateCount(all))).toBe('RulZ AI Tools Suite: 1 update')
    expect(trayTooltip(updateCount(views(['image-grid'], ['image-grid'])))).toBe('RulZ AI Tools Suite')
  })

  it('has no Update in its tile menu', () => {
    const [view] = views(['image-grid'], ['image-grid']).filter((v) => v.app.id === 'image-grid')
    expect(tileMenu(view, null, true)).not.toContain('update')
    expect(tileMenu({ ...view, held: false }, null, true)).toContain('update')
  })
})

describe('Update all', () => {
  it('updates the apps that are behind and not held, and nothing else', () => {
    const all = views(['image-grid', 'rulz-trainer', 'llm-suite'], ['image-grid', 'llm-suite'])
    // llm-suite is behind in this list too (a view can say so) but is held.
    expect(all.filter(updatable).map((v) => v.app.id)).toEqual(['rulz-trainer'])
    // Without the hold all three would be updated.
    expect(all.filter((v) => updatable({ ...v, held: false }))).toHaveLength(3)
  })

  it('does not update an app whose setup has not finished', () => {
    const [view] = views(['image-grid']).filter((v) => v.app.id === 'image-grid')
    expect(updatable({ ...view, installed: { ...INSTALLED, needsSetup: true } })).toBe(false)
  })
})
