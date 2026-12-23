// Clean up of old llama.cpp builds: the list measures the folders, the clean-up itself does not measure them again.
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '../src/shared/defaults'
import type { AppSettings } from '../src/shared/types'
import { CheckoutLock } from '../src/main/engine/checkoutLock'
import { EngineUpdater, type UpdaterDeps } from '../src/main/engine/updater'
import { ModelGate } from '../src/main/modelGate'

const dirs: string[] = []
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
})

it('sizes each folder for the list, and none for the clean-up', async () => {
  const root = mkdtempSync(join(tmpdir(), 'rulz-opt-clean-'))
  dirs.push(root)
  // Clean up only offers folders inside a llama.cpp checkout.
  mkdirSync(join(root, '.git'))
  writeFileSync(join(root, 'CMakeLists.txt'), '')
  const builds = [1, 2, 3].map((n) => join(root, `build-cuda-b${n}`))
  for (const d of builds.slice(0, 2)) mkdirSync(d)
  const record = (dir: string, i: number) => ({ dir, exeDir: join(dir, 'bin', 'Release'), build: i + 1, state: 'ready' as const, createdAt: i })
  let settings = { ...DEFAULT_SETTINGS, enginePath: '', engineBuilds: builds.map(record) } as unknown as AppSettings
  const dirSize = vi.fn(async () => 7)
  const trash = vi.fn(async (_p: string) => undefined)
  const updater = new EngineUpdater({
    engine: { getInfo: async () => ({ ok: false, exePath: null, devices: [], searched: [], error: 'none' }), setSwitching: () => undefined },
    settings: { get: () => settings, update: async (p: Partial<AppSettings>) => (settings = { ...settings, ...p }) },
    gate: new ModelGate(),
    instances: { localActivity: () => [], unloadAllLocal: async () => undefined },
    checkoutLock: new CheckoutLock(),
    trash,
    onStatus: () => undefined,
    onLog: () => undefined,
    fs: { exists: existsSync, readText: async () => '', dirSize, realpath: (p: string) => p, mkdir: async () => undefined }
  } as unknown as UpdaterDeps)
  const list = await updater.cleanupList()
  expect(list.map((i) => [i.dir, i.exists, i.bytes])).toEqual([[builds[0], true, 7], [builds[1], true, 7], [builds[2], false, 0]])
  expect(dirSize).toHaveBeenCalledTimes(2)
  dirSize.mockClear()
  const r = await updater.cleanup([builds[0], builds[2], join(root, 'mine')])
  expect(r).toEqual({ removed: [builds[0], builds[2]], failed: [{ dir: join(root, 'mine'), error: 'Not a folder Clean up offers.' }] })
  // A folder that is gone already only loses its record.
  expect(trash.mock.calls).toEqual([[builds[0]]])
  expect(settings.engineBuilds.map((b) => b.dir)).toEqual([builds[1]])
  expect(dirSize).toHaveBeenCalledTimes(0)
})
