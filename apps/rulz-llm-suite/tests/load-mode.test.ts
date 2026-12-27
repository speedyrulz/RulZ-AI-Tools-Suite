// "Memory-map the model file" and "Keep model in RAM": the arguments each llama.cpp build understands.
import { mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import type { ModelEntry } from '@shared/types'
import { buildServerArgs } from '../src/main/engine/args'
import { EngineOptions } from '../src/main/engine/engineOptions'
import { loadModeArgs, loadModeFromHelp, loadModeFromTag, loadModeNote } from '../src/main/engine/loadMode'
import { buildRemoteArgs } from '../src/main/remote/remoteArgs'

const NEW_HELP = `-lm,   --load-mode MODE                 model loading mode (default: auto)
                                        - mmap: memory-map model (if mmap disabled, slower load but may reduce
                                        pageouts if not using mlock)
`
const OLD_HELP = `--mlock                                 force system to keep model in RAM rather than swapping or compressing
--mmap, --no-mmap                       whether to memory-map model
`
const BOTH_HELP = OLD_HELP + NEW_HELP
/** The option is only named in another one's text. */
const MENTION = `--moe-cache-fit                         size the cache; ignores
                                        --moe-cache-split, --load-mode, --threads, --mlock, --no-mmap
`
const model = { id: 'a/m.gguf', name: 'm', path: 'C:\\m\\m.gguf', files: ['C:\\m\\m.gguf'], info: null } as unknown as ModelEntry

describe('what a build understands', () => {
  it('reads it from the help text', () => {
    expect(loadModeFromHelp(NEW_HELP)).toBe('mode')
    expect(loadModeFromHelp(BOTH_HELP)).toBe('mode')
    expect(loadModeFromHelp(OLD_HELP)).toBe('flags')
    expect(loadModeFromHelp(MENTION)).toBe('none')
    expect(loadModeFromHelp(NEW_HELP.replace(/\n/g, '\r\n'))).toBe('mode')
    expect(loadModeFromHelp(null)).toBe('failed')
  })

  it('knows it from a release tag', () => {
    expect(loadModeFromTag('b10104')).toBe('flags')
    expect(loadModeFromTag('b10105')).toBe('mode')
    expect(loadModeFromTag('b12407')).toBe('mode')
  })

  it('asks the build once, and says so when it cannot be asked', async () => {
    const exe = join(mkdtempSync(join(tmpdir(), 'load-mode-')), 'llama-server.exe')
    writeFileSync(exe, 'x')
    const capture = vi.fn(async () => ({ code: 0, output: OLD_HELP }))
    const eo = new EngineOptions({ capture: capture as never })
    expect(await eo.loadMode(exe)).toBe('flags')
    expect(await eo.loadMode(exe)).toBe('flags')
    expect(capture).toHaveBeenCalledTimes(1)
    expect(await new EngineOptions({ capture: capture as never }).loadMode(exe + '.missing')).toBe('failed')
  })
})

describe('the arguments', () => {
  const both = [
    [true, false, [], []],
    [false, false, ['--load-mode', 'none'], ['--no-mmap']],
    [true, true, ['--load-mode', 'mmap+mlock'], ['--mlock']],
    [false, true, ['--load-mode', 'mlock'], ['--no-mmap', '--mlock']]
  ] as const
  it.each(both)('mmap %s, mlock %s', (useMmap, useMlock, mode, flags) => {
    const c = { useMmap, useMlock }
    expect(loadModeArgs(c, 'mode')).toEqual(mode)
    expect(loadModeArgs(c, 'flags')).toEqual(flags)
    expect(loadModeArgs(c, 'none')).toEqual([])
    expect(loadModeArgs(c, 'failed')).toEqual([])
    expect(loadModeNote(c, 'mode')).toBeNull()
    expect(loadModeNote(c, 'flags')).toBeNull()
    if (mode.length) expect(loadModeNote(c, 'failed')).toMatch(/^\[option skipped\]/)
    else expect(loadModeNote(c, 'failed')).toBeNull()
  })

  it('reaches llama-server in the form the build takes, before the extra arguments', () => {
    const config = { ...DEFAULT_LOAD_CONFIG, useMmap: false, extraArgs: '--load-mode dio' }
    expect(buildServerArgs({ model, config, port: 1, alias: 'm' }).join(' ')).toMatch(/--load-mode none .*--load-mode dio$/)
    const old = buildServerArgs({ model, config: { ...config, extraArgs: '' }, port: 1, alias: 'm', loadMode: 'flags' })
    expect(old).toContain('--no-mmap')
    expect(old).not.toContain('--load-mode')
  })

  it('follows the release on a rental', () => {
    const build = (engineTag?: string): string[] =>
      buildRemoteArgs({ model, config: { ...DEFAULT_LOAD_CONFIG, useMmap: false, useMlock: true }, port: 1, alias: 'm', paths: { main: '/w/m.gguf', adapters: [] }, engineTag })
    expect(build('b12407').join(' ')).toContain('--load-mode none')
    expect(build().join(' ')).toContain('--load-mode none')
    expect(build('b9000')).toContain('--no-mmap')
    expect(build('b9000')).not.toContain('--mlock')
  })
})
