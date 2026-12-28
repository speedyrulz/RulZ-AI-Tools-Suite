// Which options an installed Basalt knows (src/main/basalt/flags.ts), read from its data/flags.toml.
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { parseFlags, readFlags } from '../src/main/basalt/flags'

// Lines of the table of v0.11.0, shortened.
const TABLE = [
  '# An entry is `<name>.<key>`.',
  '#   flag     the facts. No `value`: a switch.',
  '',
  '[engine]',
  'help.flag = {short = "-h"}',
  'kv.flag = {value = "FORMAT", type = "string", models = ["qwen4exp", "deepseek41"]}',
  'kv.help = [',
  '  {usage = "--kv fp16|int8", text = "KV storage: int8 codes + fp16 scale per 64 values, half the\\nVRAM; default fp16"},',
  ']',
  'stop-eos.help = "stop when the model emits an end-of-turn token"',
  'stop-eos.doc = {binary = "CLI", default = "off", text = "Stop at an end-of-turn token."}',
  '',
  '[server]',
  'kv-pool.flag = {value = "on|full|N", type = "kv-pool", default = "on", scope = "entry"}',
  'health-loading.flag = {choices = ["200", "503"], default = "200"}',
  '',
  '[bench]',
  '"-t".flag = {value = "LIST", type = "custom", section = "run"}',
  'repeat-count.flag = {value = "N", type = "int"}',
  '',
  '[launcher]',
  'python.flag = {value = "PY", type = "string"}'
]

let dir = ''
afterEach(() => {
  if (dir) rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 })
  dir = ''
})

describe('the options of a Basalt version', () => {
  it('are those of the engine, the server and the launcher, not of basalt-bench', () => {
    const names = [...parseFlags(TABLE.join('\n'))!].sort()
    expect(names).toEqual(['health-loading', 'help', 'kv', 'kv-pool', 'python', 'stop-eos'])
  })

  it('reads a table with Windows line endings the same way', () => {
    expect(parseFlags(TABLE.join('\r\n'))).toEqual(parseFlags(TABLE.join('\n')))
  })

  it('are unknown (null) without a table, or with a file that is something else', async () => {
    expect(parseFlags('')).toBeNull()
    expect(parseFlags('[tool.uv]\npackage = false\n')).toBeNull()
    dir = mkdtempSync(join(tmpdir(), 'rulz-basalt-flags-'))
    expect(await readFlags(dir)).toBeNull()
    mkdirSync(join(dir, 'data'))
    writeFileSync(join(dir, 'data', 'flags.toml'), TABLE.join('\n'))
    expect((await readFlags(dir))?.has('health-loading')).toBe(true)
  })
})
