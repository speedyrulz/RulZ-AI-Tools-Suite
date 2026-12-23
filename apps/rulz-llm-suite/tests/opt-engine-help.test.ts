// llama-server --help is started once per build, whoever asks: the load options and fast resume read the same text.
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { EngineOptions } from '../src/main/engine/engineOptions'
import { HelpProbe } from '../src/main/engine/helpProbe'
import { PromptCache } from '../src/main/engine/promptCache'

const HELP = ['--moe-cache-fit', '--moe-cache-cpu-share N', '--endpoint-moe-cache', '--cache-disk DIR', '--cache-disk-max-size N', '--cache-disk-min-tokens N'].join('\n')
let dir: string
let exe: string
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-opt-help-'))
  exe = join(dir, 'llama-server.exe')
  writeFileSync(exe, 'a build')
})
afterEach(() => {
  vi.useRealTimers()
  rmSync(dir, { recursive: true, force: true })
})

type Answer = { code: number | null; output: string }
function setup(answer: () => Promise<Answer>) {
  const capture = vi.fn(answer)
  const help = new HelpProbe(capture)
  return { capture, options: new EngineOptions({ help }), cache: new PromptCache({ root: join(dir, 'cache'), settings: () => ({ enabled: true, maxGB: 50 }), help }) }
}

it('starts the build once for both, one after the other or at the same time', async () => {
  const w = setup(async () => ({ code: 0, output: HELP }))
  expect((await w.options.support(exe)).moeCache).toBe('yes')
  expect(await w.cache.supports(exe)).toBe('yes')
  expect(w.capture).toHaveBeenCalledTimes(1)
  // A rebuilt exe is another build.
  writeFileSync(exe, 'a newer build')
  const [o, c] = await Promise.all([w.options.support(exe), w.cache.supports(exe)])
  expect([o.moeCache, c]).toEqual(['yes', 'yes'])
  expect(w.capture).toHaveBeenCalledTimes(2)
})

it('a failed answer holds for both, and is asked for again ten minutes later', async () => {
  vi.useFakeTimers({ toFake: ['Date'] })
  let ok = false
  const w = setup(async () => (ok ? { code: 0, output: HELP } : { code: null, output: `${HELP}\n[timed out]` }))
  expect(await w.cache.supports(exe)).toBe('failed')
  ok = true
  expect((await w.options.support(exe)).moeCache).toBe('failed')
  expect(w.options.known()?.moeCache).toBe('failed')
  expect(w.capture).toHaveBeenCalledTimes(1)
  vi.setSystemTime(Date.now() + 10 * 60_000)
  expect((await w.options.support(exe)).moeCache).toBe('yes')
  expect(await w.cache.supports(exe)).toBe('yes')
  expect(w.capture).toHaveBeenCalledTimes(2)
})

it('a build that cannot be found is not remembered, and replaces the last answer', async () => {
  const w = setup(async () => ({ code: 0, output: HELP }))
  await w.options.support(exe)
  rmSync(exe)
  expect((await w.options.support(exe)).moeCache).toBe('failed')
  expect(w.options.known()?.moeCache).toBe('failed')
  expect(await w.cache.supports(exe)).toBe('failed')
  writeFileSync(exe, 'back again')
  expect(await w.cache.supports(exe)).toBe('yes')
})
