// The field table of the settings backup: its shape, that nothing in it looks like a key or a command, and that every name in it
// is still in the source of the app it belongs to, so that a renamed setting is noticed here and not by a lost backup.
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { CATALOG } from '@shared/catalog'
import type { AppSpec, CollectionSpec, FieldKind, FieldSpec, StoreSpec } from '@shared/settingsBackup'
import { SETTINGS_SPEC } from '@shared/settingsSpec'

const ROOT = join(__dirname, '..')

// ---------- What is where ----------

/** The folder of each app under apps/. */
const APP_DIRS: Record<string, string> = {
  'rulz-trainer': 'RulzTrainer',
  'music-trainer': 'rulz-music-trainer',
  'llm-trainer': 'rulz-llm-trainer',
  'trainer-optimizer': 'RulZ-AI-Trainer-Optimizer',
  'model-library': 'RulZ-Model-Library',
  'hf-manager': 'RulZ-Huggingface-Manager',
  'training-captioner': 'Rulz-Training-Captioner',
  'image-preparer': 'RulZ-Image-Preparer',
  'rulz-image-crawler': 'rulz-image-crawler',
  'pose-match': 'RulZ-Pose-and-Body-Match',
  'quantization-optimizer': 'RulZ-Model-Quantization-Optimizer',
  'rulz-studio': 'rulz-studio',
  'model-merger': 'rulz-model-merger',
  'llm-suite': 'rulz-llm-suite',
  'coding-agent': 'rulz-coding-agent',
  'image-organizer': 'RulZ-Image-Organizer',
  'image-tournament': 'RulZ-Image-Tournament',
  'image-grid': 'RulZ-Image-Grid',
  'clip-extractor': 'rulz-simple-video-clip-extractor',
  'comfyui-launcher': 'RulZ-ComfyUI-Launcher'
}

/** The source files of each store, where its names are written down (the loader, the schema or the form). */
const SOURCES: Record<string, string[]> = {
  'rulz-trainer/settings': ['rulztrainer/comfycopy.py', 'rulztrainer/ledger.py', 'rulztrainer/modelstore.py', 'rulztrainer/notify.py', 'rulztrainer/power.py'],
  'rulz-trainer/market': ['scripts/vast/rulz_market.py'],
  'music-trainer/settings': ['rulzmusic/webui/settings.py'],
  'music-trainer/ledger': ['rulzmusic/ledger.py'],
  'llm-trainer/settings': ['rulzllm/webui/settings.py'],
  'trainer-optimizer/settings': ['rulz_optimizer/settings.py'],
  'model-library/settings': ['rulz_model_library/config.py'],
  'hf-manager/settings': ['rulz_hf_manager/config.py'],
  'training-captioner/settings': ['captioner/config.py'],
  'training-captioner/prompts': ['captioner/config.py'],
  'image-preparer/settings': ['rulz/ui/main_window.py', 'rulz/ui/editor_page.py', 'rulz/ui/theme.py', 'rulz/ui/auto_crop.py', 'rulz/filters.py'],
  'rulz-image-crawler/export': ['crawler_app/dataset_export.py'],
  'pose-match/settings': ['posematch/ui/settings.py'],
  'quantization-optimizer/settings': ['mqo/app/jobs.py'],
  'rulz-studio/settings': ['src/main/settings.ts'],
  'model-merger/settings': ['src/main/settings.ts'],
  'llm-suite/settings': ['src/main/settings/schema.ts'],
  'llm-suite/presets': ['src/main/settings/schema.ts'],
  'llm-suite/model-defaults': ['src/main/settings/schema.ts'],
  'coding-agent/settings': ['src/main/settings.ts'],
  'image-organizer/look': ['rulz/ui/theme.py'],
  'image-organizer/ai': ['rulz/ai/settings.py'],
  'image-tournament/settings': ['src/MainForm.cs'],
  'image-grid/settings': ['src/MainWindow.cs'],
  'clip-extractor/settings': ['simplecut/defaults.py', 'simplecut/app.py', 'simplecut/colormatch.py', 'simplecut/repair/window.py'],
  'comfyui-launcher/config': ['rulz_comfy_launcher/model.py']
}

/** Stores whose source shows that a file holding only some fields loads without loss (the reason is in settingsSpec.ts). */
const CREATE_OK = new Set([
  'rulz-trainer/settings', 'rulz-trainer/market', 'music-trainer/settings', 'music-trainer/ledger', 'llm-trainer/settings',
  'trainer-optimizer/settings', 'hf-manager/settings', 'training-captioner/settings', 'rulz-image-crawler/export', 'pose-match/settings',
  'llm-suite/settings', 'llm-suite/presets', 'llm-suite/model-defaults', 'coding-agent/settings',
  'image-organizer/look', 'image-organizer/ai', 'image-tournament/settings', 'image-grid/settings', 'comfyui-launcher/config',
  'quantization-optimizer/settings'
])

/** Stores whose missing file means "never started", where a created file would change what the first start does. */
const START_ONCE = new Set(['model-merger/settings', 'model-library/settings', 'training-captioner/prompts', 'rulz-studio/settings', 'image-preparer/settings', 'clip-extractor/settings'])

/** The secret fields each app has in a store: the table must name at least these. */
const MUST_BE_SECRET: Record<string, string[]> = {
  'rulz-trainer/settings': ['notify.channels.*.url', 'after_queue.command'],
  'hf-manager/settings': ['token', 'vast_api_key', 'ssh_key'],
  'training-captioner/settings': ['api_key', 'vast_api_key', 'hf_token', 'extra_args'],
  'rulz-studio/settings': ['phoneToken'],
  'llm-suite/settings': ['apiServer.apiKey', 'phoneToken'],
  'coding-agent/settings': ['apiKey', 'remoteToken'],
  'image-organizer/ai': ['api_key'],
  'model-merger/settings': ['ownServer.extraArgs']
}

// ---------- Walking the table ----------

interface Row {
  appId: string
  store: StoreSpec
  storeKey: string
  collection: CollectionSpec | null
  field: FieldSpec
}

const stores = SETTINGS_SPEC.flatMap((app) => app.stores.map((store) => ({ app, store, key: `${app.appId}/${store.id}` })))

const rows: Row[] = stores.flatMap(({ app, store, key }) => [
  ...store.fields.map((field) => ({ appId: app.appId, store, storeKey: key, collection: null, field })),
  ...(store.collections ?? []).flatMap((c) => c.fields.map((field) => ({ appId: app.appId, store, storeKey: key, collection: c, field })))
])

const dotted = (path: readonly string[]): string => path.join('.')
const where = (r: Row): string => `${r.storeKey}: ${r.collection ? `${dotted(r.collection.path) || '(whole file)'} / ` : ''}${dotted(r.field.path)}`

function kindsOf(kind: FieldKind): FieldKind[] {
  return kind.t === 'list' ? [kind, ...kindsOf(kind.of)] : [kind]
}

function countOf(app: AppSpec): number {
  return app.stores.reduce((n, s) => n + s.fields.length + (s.collections ?? []).reduce((m, c) => m + c.fields.length, 0), 0)
}

// ---------- (a) The shape ----------

describe('the field table: shape', () => {
  it('names only apps that are in the catalog, once each', () => {
    const ids = new Set(CATALOG.map((a) => a.id))
    const seen = new Set<string>()
    for (const app of SETTINGS_SPEC) {
      expect(ids.has(app.appId), `${app.appId} is not in the catalog`).toBe(true)
      expect(seen.has(app.appId), `${app.appId} twice`).toBe(false)
      seen.add(app.appId)
      expect(APP_DIRS[app.appId], `${app.appId} has no source folder in this test`).toBeTruthy()
    }
    expect(SETTINGS_SPEC.length).toBe(Object.keys(APP_DIRS).length)
  })

  it('has an app for every catalog app that keeps settings, and only workflow-to-bucket, rulz-video-upscaler and file-manager (not yet) have none', () => {
    const left = CATALOG.map((a) => a.id).filter((id) => !SETTINGS_SPEC.some((a) => a.appId === id))
    expect(left).toEqual(['rulz-video-upscaler', 'workflow-to-bucket', 'file-manager'])
  })

  it('gives each store a unique id, something to save, and a place that fits its format', () => {
    for (const { app, store } of stores) {
      const here = `${app.appId}/${store.id}`
      expect(store.id, here).toMatch(/^[a-z][a-z0-9-]*$/)
      expect(store.label.length, here).toBeGreaterThan(0)
      expect(store.fields.length + (store.collections ?? []).length, `${here} saves nothing`).toBeGreaterThan(0)
      if (store.format === 'registry') {
        expect(store.place, here).toBeUndefined()
        expect(store.key, here).toMatch(/^Software\\[^\\]+\\[^\\]+$/)
        expect(store.recoverySibling, here).toBeUndefined()
      } else {
        expect(store.key, here).toBeUndefined()
        expect(store.place, here).toBeDefined()
        const place = store.place!
        expect(place.rel, here).toMatch(/^[^\\/:*?"<>|][^\\:*?"<>|]*$/)
        expect(place.rel.split('/').every((p) => p !== '' && p !== '..' && p !== '.'), `${here} rel`).toBe(true)
        if (place.env) {
          expect(place.env.name, here).toMatch(/^[A-Z][A-Z0-9_]+$/)
          if (place.env.is === 'dir') expect(place.env.rel, `${here} env rel`).toMatch(/^[^\\/:*?"<>|][^\\:*?"<>|]*$/)
          else expect(place.env.rel, `${here} env rel`).toBeUndefined()
        }
      }
    }
  })

  it('knows each store id once per app, and each place once', () => {
    for (const app of SETTINGS_SPEC) {
      const ids = app.stores.map((s) => s.id)
      expect(new Set(ids).size, app.appId).toBe(ids.length)
      const places = app.stores.map((s) => `${s.format}:${s.key ?? s.place?.rel}`)
      expect(new Set(places).size, `${app.appId} places`).toBe(places.length)
    }
  })

  it('leaves a missing file alone unless the source shows that a file with only these fields loads without loss', () => {
    for (const { store, key } of stores) {
      expect(['startOnce', 'create']).toContain(store.missing)
      if (store.missing === 'create') expect(CREATE_OK.has(key), `${key} is "create" without a reason in this test`).toBe(true)
      else expect(START_ONCE.has(key), `${key} is "startOnce" without a reason in this test`).toBe(true)
    }
    expect(CREATE_OK.size + START_ONCE.size).toBe(stores.length)
  })

  it('has well-formed field paths, none twice in a store or collection', () => {
    for (const { store, key } of stores) {
      const lists: { name: string; fields: readonly FieldSpec[] }[] = [
        { name: key, fields: store.fields },
        ...(store.collections ?? []).map((c) => ({ name: `${key} ${dotted(c.path)}`, fields: c.fields }))
      ]
      for (const list of lists) {
        const seen = new Set<string>()
        for (const f of list.fields) {
          const name = `${list.name}: ${dotted(f.path)}`
          expect(f.path.length, name).toBeGreaterThan(0)
          for (const part of f.path) {
            expect(part, name).toMatch(/^[A-Za-z_][A-Za-z0-9_-]*$/)
            expect(['__proto__', 'constructor', 'prototype'], name).not.toContain(part)
          }
          expect(seen.has(dotted(f.path)), `${name} twice`).toBe(false)
          seen.add(dotted(f.path))
        }
      }
    }
  })

  it('does not name a field that is inside another field or inside a secret', () => {
    for (const { store, key } of stores) {
      const top = store.fields.map((f) => dotted(f.path))
      for (const p of top) {
        for (const q of top) expect(p !== q && p.startsWith(`${q}.`), `${key}: ${p} is inside ${q}`).toBe(false)
        for (const s of store.secrets) {
          const sp = dotted(s)
          expect(p === sp || p.startsWith(`${sp}.`), `${key}: field ${p} is a secret`).toBe(false)
        }
      }
    }
  })

  it('gives every field a plain label, and every question a label that is not blank', () => {
    for (const r of rows) {
      expect(r.field.label.trim().length, where(r)).toBeGreaterThan(0)
      expect(r.field.label.length, where(r)).toBeLessThanOrEqual(90)
      expect(r.field.label, where(r)).not.toMatch(/[—;]/)
      if (r.field.warn !== undefined) {
        expect(r.field.warn, where(r)).toMatch(/\.$/)
        expect(r.field.warn, where(r)).not.toMatch(/—/)
      }
    }
  })

  it('writes one plain sentence for what an app leaves out', () => {
    for (const app of SETTINGS_SPEC) {
      expect(app.notIncluded, app.appId).toMatch(/^[A-Z][^\n]*\.$/)
      expect(app.notIncluded.match(/\.\s/g)?.length ?? 0, `${app.appId} is more than one sentence`).toBe(0)
      expect(app.notIncluded, app.appId).not.toMatch(/—/)
    }
  })

  it('has value ranges that make sense', () => {
    for (const r of rows) {
      for (const k of kindsOf(r.field.kind)) {
        if (k.t === 'int' || k.t === 'num') {
          expect(Number.isFinite(k.min) && Number.isFinite(k.max), where(r)).toBe(true)
          expect(k.min, where(r)).toBeLessThanOrEqual(k.max)
          if (k.t === 'int') expect(Number.isInteger(k.min) && Number.isInteger(k.max), where(r)).toBe(true)
        }
        if (k.t === 'enum') {
          expect(k.values.length, where(r)).toBeGreaterThan(0)
          expect(new Set(k.values).size, `${where(r)} repeats a value`).toBe(k.values.length)
        }
        if (k.t === 'text') expect(Number.isInteger(k.max) && k.max > 0 && k.max <= 20000, where(r)).toBe(true)
        if (k.t === 'list') {
          expect(Number.isInteger(k.max) && k.max > 0 && k.max <= 500, where(r)).toBe(true)
          expect(k.of.t, `${where(r)}: a list of lists`).not.toBe('list')
        }
      }
    }
  })

  it('uses emptyOk only on text and paths, and nullOk only where the app takes null', () => {
    for (const r of rows) {
      if (r.field.emptyOk) expect(['text', 'path', 'url'], where(r)).toContain(r.field.kind.t)
      if (r.field.nullOk) expect(['int', 'num', 'path', 'text'], where(r)).toContain(r.field.kind.t)
    }
  })

  it('asks about an address, a port, a program, a graphics card and a self-acting switch, and never in a collection without thought', () => {
    const questions = rows.filter((r) => r.field.cls === 'confirm')
    expect(questions.length).toBeGreaterThan(40)
    for (const r of rows) {
      const name = r.field.path[r.field.path.length - 1]
      // a port is always a question
      if (/^port|Port$|_port$/.test(name)) {
        expect(r.field.cls, where(r)).toBe('confirm')
      }
      // a host and a listen address always
      if (name === 'host' || name === 'listen') expect(r.field.cls, where(r)).toBe('confirm')
    }
    // the warn text is there where ticking can open the PC, send things elsewhere or run something
    const mustWarn = [
      'training-captioner/settings: external_urls', 'training-captioner/settings: llama_server', 'coding-agent/settings: approval',
      'coding-agent/settings: instructions', 'coding-agent/settings: remoteEnabled', 'llm-suite/settings: apiServer.autoStart',
      'llm-suite/settings: apiServer.bind', 'llm-suite/settings: phoneEnabled', 'model-merger/settings: ownServer.python',
      'rulz-studio/settings: phoneEnabled', 'image-organizer/ai: mode', 'image-organizer/ai: urls', 'model-library/settings: civitai_auto',
      'model-library/settings: host', 'hf-manager/settings: host', 'trainer-optimizer/settings: host', 'llm-suite/settings: toolsEnabled',
      'llm-suite/settings: confirmToolCalls', 'comfyui-launcher/config: settings.autostart_checked'
    ]
    for (const w of mustWarn) {
      const r = rows.find((x) => where(x) === w)
      expect(r, `${w} is not in the table`).toBeDefined()
      expect(r!.field.cls, w).toBe('confirm')
      expect(r!.field.warn, w).toBeTruthy()
    }
  })

  it('makes the Image Tournament never carry "Delete permanently" and the Model Library never carry the holding time', () => {
    const loser = rows.find((r) => r.storeKey === 'image-tournament/settings' && dotted(r.field.path) === 'loserAction')!
    expect(loser.field.kind).toEqual({ t: 'enum', values: [0, 1, 3] })
    expect(rows.some((r) => r.storeKey === 'model-library/settings' && /holding/.test(dotted(r.field.path)))).toBe(false)
    expect(rows.some((r) => r.appId === 'music-trainer' && /licen/.test(dotted(r.field.path)))).toBe(false)
  })

  it('carries every option the Image Tournament stores', () => {
    const source = readFileSync(join(ROOT, 'apps', 'RulZ-Image-Tournament', 'src', 'MainForm.cs'), 'utf8')
    const body = /void StoreOptions\(\)\s*\{([\s\S]*?)\n {8}\}/.exec(source)?.[1] ?? ''
    const stored = [...body.matchAll(/_settings\.Set\("(\w+)"/g)].map((m) => m[1])
    expect(stored).toContain('loserAction')
    const carried = rows.filter((r) => r.storeKey === 'image-tournament/settings').map((r) => dotted(r.field.path))
    expect(carried.sort()).toEqual(stored.sort())
  })

  it('never carries the after-queue action, the notification links or a key in any store', () => {
    for (const r of rows) {
      expect(dotted(r.field.path), where(r)).not.toMatch(/after_queue|^notify|channels/)
    }
    for (const { store, key } of stores) {
      const names = new Set(store.secrets.map(dotted))
      for (const must of MUST_BE_SECRET[key] ?? []) expect(names.has(must), `${key} must name the secret ${must}`).toBe(true)
      expect(store.secrets.every((s) => s.length > 0 && s.every((p) => p === '*' || /^[A-Za-z_][A-Za-z0-9_-]*$/.test(p))), key).toBe(true)
    }
  })

  it('checks the collections: their keys exist, an entry can be told apart, and the engine is told how to make a new one', () => {
    for (const { store, key } of stores) {
      for (const c of store.collections ?? []) {
        const name = `${key} ${dotted(c.path) || '(whole file)'}`
        const paths = new Set(c.fields.map((f) => dotted(f.path)))
        expect(c.fields.length, name).toBeGreaterThan(0)
        expect(c.maxItems, name).toBeGreaterThan(0)
        for (const req of c.required) expect(paths.has(dotted(req)), `${name} requires ${dotted(req)}`).toBe(true)
        if (c.shape === 'list') {
          expect(c.match?.length, `${name} needs a natural key`).toBeGreaterThan(0)
          for (const m of c.match ?? []) expect(paths.has(dotted(m)), `${name} matches on ${dotted(m)}`).toBe(true)
          expect(c.keyMax, name).toBeUndefined()
          expect(c.required.length, name).toBeGreaterThan(0)
        } else {
          expect(c.keyMax, `${name} needs a key length`).toBeGreaterThan(0)
          expect(c.match, name).toBeUndefined()
        }
        if (c.newId) expect(c.shape, name).toBe('list')
        expect(['add', 'confirm', 'skip']).toContain(c.onNew)
        // a collection that is the whole file must be the only thing in its store
        if (c.path.length === 0) expect(store.fields.length + (store.collections ?? []).length, name).toBe(1)
        // nothing a new entry needs is also a field
        for (const k of Object.keys(c.newDefaults ?? {})) expect(paths.has(k), `${name} newDefaults ${k}`).toBe(false)
      }
    }
  })

  it('has only one collection at a path in a store', () => {
    for (const { store, key } of stores) {
      const paths = (store.collections ?? []).map((c) => dotted(c.path))
      expect(new Set(paths).size, key).toBe(paths.length)
    }
  })

  it('has a "needs" only where the other field is not itself in the table as a value', () => {
    for (const r of rows) {
      if (!r.field.needs) continue
      expect(r.field.cls, where(r)).toBe('confirm')
      expect(r.field.needs.why, where(r)).toMatch(/\.$/)
      const needed = dotted(r.field.needs.path)
      expect(r.store.secrets.some((s) => dotted(s) === needed), `${where(r)} needs ${needed}, which must be a named secret`).toBe(true)
    }
  })
})

// ---------- (b) Nothing that looks like a key, a command or an argument ----------

// A name is cut into words (camelCase and snake_case) and a word is judged, so that "tokens" (a count) is not "token".
const BAD_WORDS = new Set([
  'token', 'secret', 'password', 'passwd', 'passphrase', 'credential', 'credentials', 'auth', 'authorization', 'bearer', 'cookie',
  'webhook', 'webhooks', 'key', 'keys', 'apikey', 'sshkey', 'command', 'commands', 'cmd', 'args', 'arg', 'argv', 'env', 'environ',
  'environment', 'headers', 'header', 'shell', 'exec', 'script', 'scripts', 'cmake'
])

/** Fields that have one of those words on purpose, with the reason. */
const NAMED_EXCEPTIONS: Record<string, string> = {
  // "python" is not a bad word, but it is a program: a question with a warn text (checked above), named here so it stays seen.
  'model-merger/settings: ownServer.python': 'the Python that runs the server, a question with a warning',
  'quantization-optimizer/settings: python': 'the Python that runs the jobs, a question with a warning',
  // a number of minutes, not a command
  'coding-agent/settings: commandTimeoutMin': 'a time limit for commands the agent runs'
}

function words(name: string): string[] {
  return name
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .split(/[^A-Za-z0-9]+/)
    .filter(Boolean)
    .map((w) => w.toLowerCase())
}

const PROGRAM_NAMES = new Set(['python'])

describe('the field table: nothing that looks like a key, a command or an argument', () => {
  it('has no such word in a field path, a label or a collection field', () => {
    for (const r of rows) {
      const here = where(r)
      if (NAMED_EXCEPTIONS[here]) continue
      for (const part of r.field.path) {
        const bad = words(part).filter((w) => BAD_WORDS.has(w))
        expect(bad, `${here}: the name has ${bad.join(', ')}`).toEqual([])
      }
      const bad = words(r.field.label).filter((w) => BAD_WORDS.has(w))
      expect(bad, `${here}: the label has ${bad.join(', ')}`).toEqual([])
    }
  })

  it('has no such word in a collection path either', () => {
    for (const { store, key } of stores) {
      for (const c of store.collections ?? []) {
        for (const part of c.path) expect(words(part).filter((w) => BAD_WORDS.has(w)), `${key}: ${part}`).toEqual([])
        expect(words(c.label).filter((w) => BAD_WORDS.has(w)), `${key}: ${c.label}`).toEqual([])
      }
    }
  })

  it('has a program name only in the named places', () => {
    for (const r of rows) {
      for (const part of r.field.path) {
        if (words(part).some((w) => PROGRAM_NAMES.has(w))) expect(NAMED_EXCEPTIONS[where(r)], `${where(r)} names a program`).toBeDefined()
      }
    }
  })

  it('does not put a webhook or a user-and-password address in any field: addresses are plain "url" kinds, which refuse user info', () => {
    for (const r of rows) {
      for (const k of kindsOf(r.field.kind)) {
        if (k.t === 'text') expect(dotted(r.field.path), where(r)).not.toMatch(/url|uri|link|address/i)
      }
    }
  })

  it('has no text field that is long enough to hold a whole file', () => {
    for (const r of rows) {
      for (const k of kindsOf(r.field.kind)) if (k.t === 'text') expect(k.max, where(r)).toBeLessThanOrEqual(20000)
    }
  })
})

// ---------- (c) Every name is in the app's source ----------

const textCache = new Map<string, string>()

function sourceText(appId: string, rel: string): string {
  const path = join(ROOT, 'apps', APP_DIRS[appId], rel)
  if (!textCache.has(path)) {
    expect(existsSync(path), `${path} is not there`).toBe(true)
    textCache.set(path, readFileSync(path, 'utf8'))
  }
  return textCache.get(path)!
}

const escapeRe = (s: string): string => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

function occurs(name: string, text: string): boolean {
  return new RegExp(`(?<![A-Za-z0-9_])${escapeRe(name)}(?![A-Za-z0-9_])`).test(text)
}

describe('the field table: every name is in the source of its app', () => {
  it('has the source files it relies on', () => {
    for (const { app, store, key } of stores) {
      expect(SOURCES[key], `${key} has no source files in this test`).toBeDefined()
      for (const rel of SOURCES[key]) expect(existsSync(join(ROOT, 'apps', APP_DIRS[app.appId], rel)), `${key}: ${rel}`).toBe(true)
      expect(store.id.length).toBeGreaterThan(0)
    }
    expect(Object.keys(SOURCES).length).toBe(stores.length)
  })

  it('finds every part of every field path in the source of its store', () => {
    for (const r of rows) {
      const texts = SOURCES[r.storeKey].map((rel) => sourceText(r.appId, rel))
      const parts = [...(r.collection?.path ?? []), ...r.field.path]
      for (const part of parts) {
        expect(
          texts.some((t) => occurs(part, t)),
          `${where(r)}: "${part}" is not in ${SOURCES[r.storeKey].join(', ')}`
        ).toBe(true)
      }
    }
  })

  it('finds every secret in the source of its store', () => {
    for (const { app, store, key } of stores) {
      const texts = SOURCES[key].map((rel) => sourceText(app.appId, rel))
      for (const s of store.secrets) {
        for (const part of s.filter((p) => p !== '*')) {
          expect(texts.some((t) => occurs(part, t)), `${key}: secret "${part}" is not in ${SOURCES[key].join(', ')}`).toBe(true)
        }
      }
    }
  })

  it('finds the path of each collection in the source', () => {
    for (const { app, store, key } of stores) {
      const texts = SOURCES[key].map((rel) => sourceText(app.appId, rel))
      for (const c of store.collections ?? []) for (const part of c.path) expect(texts.some((t) => occurs(part, t)), `${key}: ${part}`).toBe(true)
    }
  })

  it('finds the environment variable of each place in the app, so a renamed override is noticed', () => {
    const where: Record<string, string[]> = {
      RULZ_VAST_HOME: ['RulzTrainer/scripts/vast/rulz_market.py'],
      RULZMUSIC_APP_DIR: ['rulz-music-trainer/rulzmusic/webui/settings.py'],
      RULZMUSIC_VAST_HOME: ['rulz-music-trainer/scripts/vast/music_identity.py'],
      RULZLLM_APP_DIR: ['rulz-llm-trainer/rulzllm/webui/settings.py'],
      RULZ_OPT_CONFIG_DIR: ['RulZ-AI-Trainer-Optimizer/rulz_optimizer/settings.py'],
      RULZ_ML_HOME: ['RulZ-Model-Library/rulz_model_library/config.py'],
      RULZ_HF_CONFIG_DIR: ['RulZ-Huggingface-Manager/rulz_hf_manager/platform_utils.py'],
      RULZ_CAPTIONER_DIR: ['Rulz-Training-Captioner/captioner/config.py'],
      CRAWLER_EXPORT_SETTINGS: ['rulz-image-crawler/crawler_app/config.py'],
      RULZ_AGENT_USER_DATA: ['rulz-coding-agent/src/main/index.ts'],
      RULZ_DATA_DIR: ['RulZ-Image-Organizer/rulz/config.py'],
      RULZ_TOURNAMENT_DATA: ['RulZ-Image-Tournament/src/Support.cs'],
      RULZ_IMAGEGRID_DATA: ['RulZ-Image-Grid/src/Theme.cs']
    }
    const used = new Set<string>()
    for (const { store } of stores) if (store.place?.env) used.add(store.place.env.name)
    expect([...used].sort()).toEqual(Object.keys(where).sort())
    for (const name of used) {
      const files = where[name].map((rel) => readFileSync(join(ROOT, 'apps', rel), 'utf8'))
      expect(files.some((t) => t.includes(name)), `${name} is not in ${where[name].join(', ')}`).toBe(true)
    }
  })

  it('puts the registry keys where the app names its organisation and product', () => {
    const prep = readFileSync(join(ROOT, 'apps', 'RulZ-Image-Preparer', 'rulz', 'config.py'), 'utf8')
    expect(prep).toContain('QSettings("RulZ", APP_NAME)')
    expect(prep).toContain('APP_NAME = "RulZ Image Preparer"')
    const clip = readFileSync(join(ROOT, 'apps', 'rulz-simple-video-clip-extractor', 'simplecut', 'defaults.py'), 'utf8')
    expect(clip).toContain('QSettings("SimpleCut", "SimpleCut")')
    const keys = stores.filter((s) => s.store.format === 'registry').map((s) => s.store.key)
    expect(keys.sort()).toEqual(['Software\\RulZ\\RulZ Image Preparer', 'Software\\SimpleCut\\SimpleCut'])
  })

  it('puts each app data folder where the app names it', () => {
    const wanted: [string, string, string][] = [
      ['trainer-optimizer', 'RulZ-AI-Trainer-Optimizer/rulz_optimizer/settings.py', 'RulZ-AI-Trainer-Optimizer'],
      ['model-library', 'RulZ-Model-Library/rulz_model_library/config.py', 'RulZ-Model-Library'],
      ['hf-manager', 'RulZ-Huggingface-Manager/rulz_hf_manager/platform_utils.py', 'RulZ-HF-Manager'],
      ['training-captioner', 'Rulz-Training-Captioner/captioner/config.py', 'RulzCaptioner'],
      ['pose-match', 'RulZ-Pose-and-Body-Match/posematch/library/datadir.py', 'RulZ Pose and Body Match'],
      ['image-organizer', 'RulZ-Image-Organizer/rulz/config.py', 'RulZ Image Organizer'],
      ['image-tournament', 'RulZ-Image-Tournament/src/Support.cs', 'RulZ Image Tournament'],
      ['image-grid', 'RulZ-Image-Grid/src/Theme.cs', 'RulZ Image Grid'],
      ['comfyui-launcher', 'RulZ-ComfyUI-Launcher/rulz_comfy_launcher/__init__.py', 'RulZ ComfyUI Launcher']
    ]
    for (const [appId, rel, folder] of wanted) {
      const src = readFileSync(join(ROOT, 'apps', rel), 'utf8')
      expect(src.includes(folder), `${appId}: ${folder} is not in ${rel}`).toBe(true)
      const app = SETTINGS_SPEC.find((a) => a.appId === appId)!
      for (const s of app.stores) expect(s.place!.rel.startsWith(`${folder}/`), `${appId}/${s.id}: ${s.place!.rel}`).toBe(true)
    }
    // the Electron apps use their product name for the userData folder
    const products: [string, string, string][] = [
      ['rulz-studio', 'rulz-studio/package.json', 'RulZ Render'],
      ['model-merger', 'rulz-model-merger/package.json', 'RulZ Model Merger'],
      ['llm-suite', 'rulz-llm-suite/package.json', 'RulZ LLM Suite'],
      ['coding-agent', 'rulz-coding-agent/package.json', 'RulZ Coding Agent']
    ]
    // RulZ Render (called RulZ Studio up to 0.14.0) keeps its data folder under the old name, so that updates find it.
    const dataFolder: Record<string, string> = { 'rulz-studio': 'RulZ Studio' }
    for (const [appId, rel, product] of products) {
      const pkg = JSON.parse(readFileSync(join(ROOT, 'apps', rel), 'utf8')) as { build?: { productName?: string }; productName?: string }
      expect(pkg.productName ?? pkg.build?.productName, appId).toBe(product)
      const app = SETTINGS_SPEC.find((a) => a.appId === appId)!
      for (const s of app.stores) expect(s.place!.rel.startsWith(`${dataFolder[appId] ?? product}/`), `${appId}/${s.id}`).toBe(true)
    }
  })
})

// ---------- Counts, for the report ----------

describe('the field table: counts', () => {
  it('counts the fields of every app', () => {
    const counts = SETTINGS_SPEC.map((a) => `${a.appId}: ${countOf(a)} fields in ${a.stores.length} store(s), ${rows.filter((r) => r.appId === a.appId && r.field.cls === 'confirm').length} questions`)
    expect(counts.length).toBe(SETTINGS_SPEC.length)
    // eslint-disable-next-line no-console
    if (process.env.RULZ_SPEC_COUNTS) console.log(counts.join('\n'))
    expect(rows.length).toBeGreaterThan(250)
  })
})
