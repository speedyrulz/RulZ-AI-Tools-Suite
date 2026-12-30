import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { CATALOG, CATEGORIES, findApp, launchEnv } from '@shared/catalog'

const CATALOG_DIR = join(__dirname, '..', 'catalog')

describe('categories', () => {
  const idsIn = (name: string): string[] => CATALOG.filter((a) => a.category === name).map((a) => a.id)

  it('lists the eight categories in this order', () => {
    expect(CATEGORIES.map((c) => c.name)).toEqual(['Training', 'Datasets', 'Models', 'Images', 'Video', 'LLM', 'ComfyUI', 'Files'])
  })

  it.each([
    ['Training', ['rulz-trainer', 'music-trainer', 'llm-trainer', 'trainer-optimizer']],
    ['Datasets', ['training-captioner', 'image-preparer']],
    ['Models', ['model-library', 'hf-manager', 'quantization-optimizer']],
    ['Images', ['image-organizer', 'image-tournament', 'rulz-image-crawler', 'image-grid', 'pose-match']],
    ['Video', ['clip-extractor', 'rulz-video-upscaler']],
    ['LLM', ['llm-suite', 'coding-agent']],
    ['ComfyUI', ['comfyui-launcher', 'model-merger', 'rulz-studio', 'workflow-to-bucket']],
    ['Files', ['file-manager']]
  ])('%s holds exactly these apps', (name, ids) => {
    expect(idsIn(name).sort()).toEqual([...ids].sort())
    expect(idsIn(name)).toHaveLength(ids.length)
  })

  it('puts every app in a listed category, and every category has apps', () => {
    const names = CATEGORIES.map((c) => c.name)
    for (const app of CATALOG) expect(names, app.id).toContain(app.category)
    for (const name of names) expect(idsIn(name).length, name).toBeGreaterThan(0)
  })
})

describe('catalog', () => {
  it('has unique ids and folder names', () => {
    expect(new Set(CATALOG.map((a) => a.id)).size).toBe(CATALOG.length)
    expect(new Set(CATALOG.map((a) => a.folderName.toLowerCase())).size).toBe(CATALOG.length)
  })

  it.each(CATALOG.map((a) => [a.id, a] as const))('%s ships its README, icons and a screenshot folder', (id) => {
    for (const f of ['README.md', 'icon.png', 'icon.ico']) expect(existsSync(join(CATALOG_DIR, id, f)), f).toBe(true)
    expect(existsSync(join(CATALOG_DIR, id, 'screenshots'))).toBe(true)
  })

  // The launcher shows catalog/<id>/README.md as the app's guide (bundled, or fetched from main), so a README change
  // in apps/ needs `npm run sync-catalog <id>` too. Four guides had fallen behind their apps when this was added.
  it.each(CATALOG.map((a) => [a.id, a] as const))('%s has the same README as its app', (id, app) => {
    // Line endings aside: a Windows checkout gives some apps' READMEs LF (their own .gitattributes) and these CRLF.
    const read = (p: string): string => readFileSync(p, 'utf8').replace(/\r\n/g, '\n')
    const own = read(join(CATALOG_DIR, '..', app.path, 'README.md'))
    expect(read(join(CATALOG_DIR, id, 'README.md')) === own, `run: npm run sync-catalog ${id}`).toBe(true)
  })

  // Trainer Optimizer, Model Library, LLM Trainer and Pose Match said 3.10 while they need more, so their setup went on
  // with a Python the app does not run on.
  it.each(CATALOG.filter((a) => existsSync(join(CATALOG_DIR, '..', a.path, 'pyproject.toml'))).map((a) => [a.id, a] as const))('%s asks for the Python it needs', (_id, app) => {
    const project = readFileSync(join(CATALOG_DIR, '..', app.path, 'pyproject.toml'), 'utf8')
    const needed = /^requires-python\s*=\s*">=([\d.]+)/m.exec(project)?.[1]
    // (3.10 is what the launcher asks of every Python)
    expect(app.requirements.find((r) => r.id === 'python')?.minVersion).toBe(needed === '3.10' ? undefined : needed)
  })

  it.each(CATALOG.map((a) => [a.id, a] as const))('%s has valid install patterns', (_id, app) => {
    const spec = app.install
    if (spec.kind !== 'source') {
      // A file name built from the pattern ("[\\d.]+" -> "1.2.3") must match it; a lost backslash breaks this.
      const sample = spec.asset.replace('[\\d.]+', '1.2.3').replace(/\(\?:([^|)]+)[^)]*\)/g, '$1').replace(/\\./g, '.').replace(/^\^|\$$/g, '')
      expect(new RegExp(spec.asset, 'i').test(sample), sample).toBe(true)
    }
    for (const c of app.components ?? []) for (const p of c.assets) expect(() => new RegExp(p)).not.toThrow()
    expect(app.launch.target).not.toMatch(/^[\\/]|^[a-z]:/i)
  })

  it.each(CATALOG.map((a) => [a.id, a] as const))('%s has clean search keywords', (_id, app) => {
    if (app.keywords === undefined) return
    expect(app.keywords.length).toBeGreaterThan(0)
    for (const k of app.keywords) {
      expect(k).toBeTruthy()
      expect(k).toBe(k.trim())
      expect(k).toBe(k.toLowerCase())
    }
    expect(new Set(app.keywords).size).toBe(app.keywords.length)
  })

  it('lists screenshots as images only', () => {
    for (const app of CATALOG) {
      const dir = join(CATALOG_DIR, app.id, 'screenshots')
      for (const f of readdirSync(dir)) expect(f).toMatch(/\.(png|jpe?g|webp|gif|md)$/i)
    }
  })

  it.each(CATALOG.map((a) => [a.id, a] as const))('%s has valid launch options', (_id, app) => {
    const options = app.launch.options ?? []
    expect(new Set(options.map((o) => o.id)).size).toBe(options.length)
    for (const o of options) {
      expect(o.label).toBeTruthy()
      for (const [k, v] of Object.entries(o.env)) {
        expect(k).toMatch(/^[A-Z_][A-Z0-9_]*$/)
        expect(typeof v).toBe('string')
      }
    }
  })

  it('starts RulZ AI Trainer with RULZ_TAILSCALE=1 only while its Tailscale option is on', () => {
    const trainer = findApp('rulz-trainer')!
    expect(launchEnv(trainer, ['tailscale'])).toEqual({ RULZ_TAILSCALE: '1' })
    expect(launchEnv(trainer, [])).toEqual({})
    expect(launchEnv(trainer, undefined)).toEqual({})
    expect(launchEnv(trainer, ['gone'])).toEqual({})
    // A hand-edited string in settings.json must not match by substring.
    expect(launchEnv(trainer, 'tailscale' as unknown as string[])).toEqual({})
    // Another app's option ids do nothing.
    expect(launchEnv(findApp('image-organizer')!, ['tailscale'])).toEqual({})
  })

  it('gives the seven tray apps a console option, and both options of RulZ AI Trainer apply together', () => {
    const ids = ['rulz-trainer', 'music-trainer', 'llm-trainer', 'trainer-optimizer', 'model-library', 'hf-manager', 'rulz-image-crawler']
    for (const id of ids) {
      const app = findApp(id)!
      expect(launchEnv(app, ['console']), id).toEqual({ RULZ_CONSOLE: '1' })
      expect(app.launch.icon, id).toBe('assets\\icon.ico')
    }
    expect(launchEnv(findApp('rulz-trainer')!, ['tailscale', 'console'])).toEqual({ RULZ_TAILSCALE: '1', RULZ_CONSOLE: '1' })
  })
})
