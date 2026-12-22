// Model update notices: a download that finishes while the check is still reading the repository.
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterEach, expect, it } from 'vitest'
import { ModelUpdates } from '../src/main/discover/updates'
import type { ModelEntry } from '../src/shared/types'
import { bytesOf, fakeHub, sha256 } from './helpers/discoverFakes'

const dirs: string[] = []
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

it.each(['its own', 'another'])('does not report an update that finished downloading while the check waits for %s repository', async (which) => {
  const root = mkdtempSync(join(tmpdir(), 'rulz-audit-upd-'))
  dirs.push(root)
  const models = join(root, 'models')
  const id = 'acme/model-GGUF/m.gguf'
  const target = join(models, 'acme', 'model-GGUF', 'm.gguf')
  mkdirSync(dirname(target), { recursive: true })
  const old = bytesOf(100)
  const fresh = bytesOf(140, 5)
  writeFileSync(target, old)
  const hub = fakeHub({ files: { 'm.gguf': fresh } })
  let reach!: () => void
  const reached = new Promise<void>((r) => (reach = r))
  let open!: () => void
  const gate = new Promise<void>((r) => (open = r))
  const held: typeof fetch = async (input, init) => {
    if (String(input).includes('/tree/') && String(input).includes(which === 'another' ? 'acme/other-GGUF' : 'acme/model-GGUF')) {
      reach()
      await gate
    }
    // The fake hub knows one repository; the other one has the same file.
    return hub.fetch(String(input).replace('other-GGUF', 'model-GGUF'), init)
  }
  const entry: ModelEntry = { id, name: 'm', folder: 'acme/model-GGUF', path: target, files: [target], sizeBytes: 100, info: null, modifiedAt: 0 }
  const otherId = 'acme/other-GGUF/m.gguf'
  const otherPath = join(models, 'acme', 'other-GGUF', 'm.gguf')
  mkdirSync(dirname(otherPath), { recursive: true })
  writeFileSync(otherPath, fresh)
  const entries = which === 'another' ? [entry, { ...entry, id: otherId, folder: 'acme/other-GGUF', path: otherPath, files: [otherPath], sizeBytes: 140 }] : [entry]
  const u = new ModelUpdates({ hub: { fetch: held, token: async () => null }, userData: root, modelsDir: () => models, models: () => entries, onChange: () => undefined })
  const rev = 'a'.repeat(40)
  u.record({ repo: 'acme/model-GGUF', revision: 'c'.repeat(40), path: 'm.gguf', target, size: 100, sha256: sha256(old) })
  const check = u.check()
  await reached
  writeFileSync(target, fresh)
  u.record({ repo: 'acme/model-GGUF', revision: rev, path: 'm.gguf', target, size: 140, sha256: sha256(fresh) })
  open()
  const report = await check
  await u.flush()
  expect(report.models.map((m) => m.state)).toEqual(entries.map(() => 'current'))
})
