import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { KINDS, LINE_MAX, REQUEST_MAX } from '@shared/flow/contract'

// rulz_job.py, the shared part of the apps' job commands (docs/workflow-steps.md). Its tests are each app's own: the
// contract's cases in all four, the command as a real program in RulZ AI Trainer's tests/test_rulz_job.py.
const COPIES = [
  'apps/RulzTrainer/rulztrainer/rulz_job.py',
  'apps/rulz-image-crawler/crawler_app/rulz_job.py',
  'apps/RulZ-Image-Preparer/rulz/rulz_job.py',
  'apps/Rulz-Training-Captioner/captioner/rulz_job.py'
]
const read = async (f: string): Promise<string> => (await readFile(join(__dirname, '..', f), 'utf8')).replace(/\r\n/g, '\n')

describe("the apps' job commands", () => {
  it('have the same shared module in every app, but for line endings', async () => {
    const [first, ...rest] = await Promise.all(COPIES.map(read))
    expect(first.length).toBeGreaterThan(5000)
    for (const other of rest) expect(other).toBe(first)
  })

  it('know the same kinds and limits as the runner', async () => {
    const py = await read(COPIES[0])
    const kinds = /^KINDS = \(([^)]*)\)/m.exec(py)?.[1].split(',').map((k) => k.trim().replace(/"/g, ''))
    expect(kinds).toEqual([...KINDS])
    expect(py).toMatch(/^LINE_MAX = 64 \* 1024\b/m)
    expect(py).toMatch(/^REQUEST_MAX = 8 \* 1024 \* 1024\b/m)
    expect([LINE_MAX, REQUEST_MAX]).toEqual([64 * 1024, 8 * 1024 * 1024])
  })

  it('import nothing but the standard library and the path rule', async () => {
    const py = await read(COPIES[0])
    const imports = [...py.matchAll(/^(?:from (\S+) import|import (\S+))/gm)].map((m) => m[1] ?? m[2])
    const allowed = ['__future__', 'hashlib', 'json', 'os', 're', 'secrets', 'shutil', 'socket', 'subprocess', 'sys', 'threading', 'time',
      'traceback', 'dataclasses', 'pathlib', 'typing', 'urllib.parse', '.rulz_sendto', 'ctypes', 'msvcrt']
    expect(imports.filter((m) => !allowed.includes(m))).toEqual([])
  })
})
