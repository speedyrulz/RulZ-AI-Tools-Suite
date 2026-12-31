import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { findApp } from '@shared/catalog'
import { isJobApp } from '@shared/jobNews'

const ROOT = join(__dirname, '..')
const read = (rel: string): string => readFileSync(join(ROOT, rel), 'utf8').replace(/\r\n/g, '\n')
const SCREENSHOTS = ['01-upscale.png', '02-compare.png', '03-engine.png', '04-real-skin.jpg']

describe('RulZ Video Upscaler', () => {
  const app = findApp('rulz-video-upscaler')!
  const appDir = join(ROOT, 'apps', 'rulz-video-upscaler')

  it('is in the catalog as an installer in the Video category', () => {
    expect(app).toBeDefined()
    expect(app.name).toBe('RulZ Video Upscaler')
    expect(app.path).toBe('apps/rulz-video-upscaler')
    expect(app.category).toBe('Video')
    if (app.install.kind !== 'installer') throw new Error('not an installer')
    const re = new RegExp(app.install.asset)
    expect(re.test('RulZ-Video-Upscaler-Setup-0.1.0.exe')).toBe(true)
    expect(re.test('RulZ-Video-Upscaler-Setup-0.1.0.exe.blockmap')).toBe(false)
    expect(app.install.uninstallName).toBe('RulZ Video Upscaler')
    expect(app.install.shortcutName).toBe('RulZ Video Upscaler')
    expect(app.launch.target).toBe('RulZ Video Upscaler.exe')
    expect(app.folderName).toBe('RulZ Video Upscaler')
    expect(app.tagline.length).toBeLessThanOrEqual(72)
  })

  it('has a release tag that is not taken for the launcher’s, which are v and the version', () => {
    expect(app.tagPrefix).toBe('rulz-video-upscaler-v')
    expect(read('.github/workflows/auto-tag.yml')).toContain('if [[ "$tag" == v* ]]')
    expect(app.tagPrefix.startsWith('v')).toBe(false)
  })

  it('asks for an NVIDIA card, and the launcher treats it as a long job on that card', () => {
    expect(app.requirements).toEqual([{ id: 'nvidia', note: expect.stringMatching(/RTX.*580/) }])
    expect(app.gpuHeavy).toBe(true)
    expect(app.longJob).toBe(true)
    // It looks after its own PyTorch, in a folder the launcher does not know.
    expect(app.needsTorch).toBeFalsy()
    expect(isJobApp(app.id)).toBe(true)
  })

  it('says before the install how much is downloaded later, by whom and under which license', () => {
    const notes = (app.notes ?? []).join('\n')
    expect(notes).toContain('43 GB')
    expect(notes).toContain('10 GB')
    expect(notes).toContain('WanGP')
    expect(notes).toMatch(/license/)
    expect(notes).toContain('$10 million')
  })

  it('says the same everywhere about whether a real render was tested', () => {
    const untested = 'checked without a graphics card: no real render was tested yet'
    const places = {
      catalog: (app.notes ?? []).join('\n'),
      README: read('apps/rulz-video-upscaler/README.md'),
      wiki: read('wiki/Video-Upscaler.md')
    }
    const said = Object.values(places).map((text) => text.includes(untested))
    expect(new Set(said).size, JSON.stringify(Object.keys(places).map((p, i) => [p, said[i]]))).toBe(1)
  })

  it('names its installer the way electron-builder writes it, and ships the engine and the notices', () => {
    const cfg = read('apps/rulz-video-upscaler/electron-builder.yml')
    expect(cfg).toContain('artifactName: RulZ-Video-Upscaler-Setup-${version}.${ext}')
    expect(cfg).toContain('productName: RulZ Video Upscaler')
    expect(cfg).toContain('shortcutName: RulZ Video Upscaler')
    expect(cfg).toContain('uninstallDisplayName: RulZ Video Upscaler')
    expect(cfg).toContain('from: engine\n')
    expect(cfg).toContain('from: THIRD_PARTY_NOTICES.md\n')
  })

  it('is built by the release workflow, which runs the engine’s Python tests too, and described in ship.json', () => {
    const workflow = read('.github/workflows/apps.yml')
    expect(workflow).toContain("- 'rulz-video-upscaler-v*'")
    expect(workflow).toContain('[rulz-video-upscaler]=rulz-video-upscaler')
    expect(workflow).toMatch(/'rulz-video-upscaler'\s+= @\{ dir = 'rulz-video-upscaler'; name = 'RulZ Video Upscaler'; kind = 'electron' \}/)
    expect(workflow).toMatch(/\$_ -in [^}]*'rulz-video-upscaler'[^}]*\} \{ \(Get-Content/)
    const step = workflow.split(/\n(?= {6}- )/).find((s) => s.includes('name: Run the Video Upscaler engine tests'))!
    expect(step).toContain("if: env.APP == 'rulz-video-upscaler' && env.TESTED_BEFORE != 'true'")
    expect(step).toContain("CUDA_VISIBLE_DEVICES: '-1'")
    expect(step).toContain('engine/tests/requirements.txt')
    const ship = JSON.parse(read('.claude/ship.json')) as { components: { id: string; paths: string[]; release: { expectAssets: string[] } }[] }
    const c = ship.components.find((x) => x.id === 'rulz-video-upscaler')!
    expect(c.paths).toEqual(['apps/rulz-video-upscaler/**'])
    expect(c.release.expectAssets).toContain('RulZ-Video-Upscaler-Setup-*.exe')
    const pkg = JSON.parse(read('apps/rulz-video-upscaler/package.json')) as { version: string }
    expect(pkg.version).toMatch(/^\d+\.\d+\.\d+$/)
    const lock = JSON.parse(read('apps/rulz-video-upscaler/package-lock.json')) as { version: string; packages: { '': { version: string } } }
    expect(lock.version).toBe(pkg.version)
    expect(lock.packages[''].version).toBe(pkg.version)
  })

  it('carries the icon, a license, its README and the catalog copy, and the tools sync it', () => {
    for (const f of ['LICENSE', 'LOGO-NOTICE.md', 'README.md', 'THIRD_PARTY_NOTICES.md', 'build/icon.png', 'build/icon.ico']) {
      expect(existsSync(join(appDir, f)), f).toBe(true)
    }
    for (const f of ['README.md', 'icon.png', 'icon.ico']) {
      expect(existsSync(join(ROOT, 'catalog', 'rulz-video-upscaler', f)), f).toBe(true)
    }
    expect(read('tools/sync_catalog.py')).toContain('"rulz-video-upscaler"')
    expect(read('tools/make_app_icons.py')).toContain('"rulz-video-upscaler"')
  })

  it('credits the engine it took over, WanGP and the models, with the full MIT text of the first', () => {
    const notices = read('apps/rulz-video-upscaler/THIRD_PARTY_NOTICES.md')
    expect(notices).toContain('Copyright (c) 2026 Crisálida Pictures')
    expect(notices).toContain('The above copyright notice and this permission notice shall be included in all')
    for (const text of [notices, read('apps/rulz-video-upscaler/README.md'), read('wiki/Video-Upscaler.md')]) {
      expect(text).toContain('https://github.com/Arturogpj/crisalida-studio')
      expect(text).toContain('https://github.com/deepbeepmeep/Wan2GP/blob/main/LICENSE.txt')
      expect(text).toContain('https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x')
    }
  })

  it('has the screenshots the catalog page shows, the first one being the card thumbnail', () => {
    for (const f of SCREENSHOTS) expect(existsSync(join(ROOT, 'catalog', 'rulz-video-upscaler', 'screenshots', f)), f).toBe(true)
  })

  it('has every picture its README shows', () => {
    const shown = [...read('apps/rulz-video-upscaler/README.md').matchAll(/!\[[^\]]*\]\(([^)]+)\)/g)].map((m) => m[1])
    expect(shown).toHaveLength(SCREENSHOTS.length)
    for (const f of shown) expect(existsSync(join(appDir, f)), f).toBe(true)
  })

  it('is listed in the suite README with its tag, and its README links the wiki', () => {
    expect(read('README.md')).toContain('[RulZ Video Upscaler](apps/rulz-video-upscaler)')
    expect(read('README.md')).toContain('`rulz-video-upscaler-v`')
    expect(read('apps/rulz-video-upscaler/README.md')).toContain('/wiki/Video-Upscaler')
  })

  it('has its wiki page, a sidebar section and a row on the home page', () => {
    expect(existsSync(join(ROOT, 'wiki', 'Video-Upscaler.md'))).toBe(true)
    const sidebar = read('wiki/_Sidebar.md')
    expect(sidebar).toContain('<summary>RulZ Video Upscaler</summary>')
    expect(sidebar).toContain('[[Overview|Video-Upscaler]]')
    expect(read('wiki/Home.md')).toContain('| [RulZ Video Upscaler](Video-Upscaler) |')
  })
})
