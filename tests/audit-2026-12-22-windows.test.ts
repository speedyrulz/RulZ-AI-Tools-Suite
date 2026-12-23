// Tests for the fixes in the Workflows window, the settings table and the health check from the launcher audit of 2026-12-22.
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { checkField } from '@shared/settingsCheck'
import { SETTINGS_SPEC } from '@shared/settingsSpec'
import { WSL_APPS } from '@shared/maintenance'
import type { RunRow } from '@shared/flow/window'
import { isLegacySettings } from '../apps/rulz-model-merger/src/main/settings'
import { FlowSettingsStore } from '../src/main/flowSettings'
import { ResultCache } from '../src/main/flowFiles'
import { FlowWatch, type Change } from '../src/main/flowWatch'
import { rowBadge, unscoredNote } from '../src/renderer/src/flow/model'
import { buildWorkflow, defaultAnswers, fillDefaults, listsLoading, type Lists, type Saved } from '../src/renderer/src/flow/workflow'
import { tempDir } from './flowMainRun'

let dir = ''
beforeEach(() => (dir = tempDir('rulz-audit-')))
afterEach(() => rmSync(dir, { recursive: true, force: true }))

describe('the saved choices of the set-up', () => {
  const lists = (...train: Saved[]): Lists => ({ ...listsLoading(), train: { state: 'ready', data: train } })
  const old = { name: 'A', value: { steps: 2000 } }
  const now = { name: 'A', value: { steps: 4000 } }

  it('follow a config that was saved again in its app', () => {
    const first = fillDefaults(defaultAnswers(), null, lists(old))
    expect(first.config).toEqual(old)
    expect(fillDefaults(first, null, lists(now), lists(old)).config).toEqual(now)
    const same = fillDefaults(first, null, lists({ ...old }), lists(old))
    expect(same).toBe(first)
  })

  it('keep what an older run had', () => {
    const a = { ...defaultAnswers(), config: { name: 'A', value: { steps: 1 } } }
    expect(fillDefaults(a, null, lists(now), lists(old)).config).toEqual({ name: 'A', value: { steps: 1 } })
    const gone = { ...defaultAnswers(), config: { name: 'Mine', value: {} } }
    expect(fillDefaults(gone, null, lists(now)).config?.name).toBe('Mine')
  })
})

describe('a run', () => {
  it('that never started says so in the list', () => {
    expect(rowBadge({ shown: 'stopped', startedAt: null } as RunRow).label).toBe('Not started')
    expect(rowBadge({ shown: 'stopped', startedAt: 5 } as RunRow).label).toBe('Stopped')
  })

  it('without scores says why', () => {
    const w = buildWorkflow(defaultAnswers())
    expect(unscoredNote(w)).toMatch(/^No reference photos/)
    expect(unscoredNote(buildWorkflow({ ...defaultAnswers(), references: [{ token: 't', label: 'x' }] }))).toMatch(/^The pictures were not scored/)
  })
})

describe('a file that cannot be read for a moment', () => {
  // (a folder in the file's place: there, and not readable as a file)
  it('never costs the chosen folder for runs', async () => {
    const file = join(dir, 'flow', 'settings.json')
    mkdirSync(file, { recursive: true })
    const s = new FlowSettingsStore({ userData: dir, documents: dir })
    expect((await s.view()).theme).toBe('dark')
    await expect(s.change({ theme: 'light' })).rejects.toThrow('cannot be read right now')
    rmSync(file, { recursive: true })
    writeFileSync(file, JSON.stringify({ version: 1, keepAwake: true, theme: 'dark', runsFolder: join(dir, 'mine') }))
    await s.change({ theme: 'light' })
    expect(JSON.parse(readFileSync(file, 'utf8')).runsFolder).toBe(join(dir, 'mine'))
  })

  it('is not kept as a result that is not there', async () => {
    writeFileSync(join(dir, 'result.json'), 'half')
    const c = new ResultCache()
    expect(await c.get(dir)).toBeNull()
    expect((c as unknown as { kept: Map<string, unknown> }).kept.size).toBe(0)
  })

  it('still tells the window that the list changed', async () => {
    const list = join(dir, 'flow', 'runs.json')
    mkdirSync(join(dir, 'flow'))
    writeFileSync(list, '{}')
    let fail = false
    const told: Change[] = []
    const watch = new FlowWatch({
      userData: dir,
      runs: async () => {
        if (fail) throw new Error('EBUSY')
        return []
      },
      alive: async () => null,
      emit: (c) => void told.push(c),
      watchDir: () => null,
      everyMs: 1e9
    })
    watch.start()
    await watch.tick()
    writeFileSync(list, '{"changed": 1}')
    fail = true
    await watch.tick()
    fail = false
    await watch.tick()
    watch.stop()
    expect(told).toEqual([{ overview: true, run: null }])
  })
})

describe('the settings table', () => {
  const store = (app: string, id: string): (typeof SETTINGS_SPEC)[number]['stores'][number] =>
    SETTINGS_SPEC.find((a) => a.appId === app)!.stores.find((s) => s.id === id)!

  it('never makes a settings file that the Model Merger takes for one from the WSL days', () => {
    // Without settingsVersion the app puts its folders back to the defaults, so only the app may make the file.
    expect(isLegacySettings({ theme: 'dark' })).toBe(true)
    expect(store('model-merger', 'settings').missing).toBe('startOnce')
  })

  it('refuses the Linux paths that make the Model Merger reset all its folders', () => {
    for (const name of ['comfyDir', 'python', 'baseDir', 'modelsDir']) {
      const f = store('model-merger', 'settings').fields.find((x) => x.path.join('.') === `ownServer.${name}`)!
      for (const bad of ['/home/u/ComfyUI', '~/ComfyUI', 'venv/bin/python']) {
        expect(isLegacySettings({ settingsVersion: 2, ownServer: { [name]: bad } })).toBe(true)
        expect(checkField(f, bad), `${name} ${bad}`).toEqual({ ok: false, why: 'path' })
      }
      for (const good of ['C:\\ai\\ComfyUI', 'venv\\Scripts\\python.exe']) expect(checkField(f, good).ok).toBe(true)
    }
  })

  it('carries where a ComfyUI profile runs, and the fill split of the LLM Suite', () => {
    const profile = store('comfyui-launcher', 'config').collections!.find((c) => c.path.join('.') === 'profiles')!
    const backend = profile.fields.find((f) => f.path.join('.') === 'backend')!
    expect(checkField(backend, 'windows').ok).toBe(true)
    const splits = SETTINGS_SPEC.find((a) => a.appId === 'llm-suite')!
      .stores.flatMap((s) => [...s.fields, ...(s.collections ?? []).flatMap((c) => c.fields)])
      .filter((f) => f.path.at(-1) === 'splitMode')
    expect(splits.length).toBeGreaterThan(0)
    for (const f of splits) expect(checkField(f, 'fill').ok).toBe(true)
  })

  it('has no WSL check for the Model Merger, which runs on Windows', () => {
    expect(WSL_APPS.has('model-merger')).toBe(false)
  })
})
