// Real Windows file locks: another program holds the file open without sharing it, as antivirus and backup programs do
// for a moment. The other lock tests make the call fail; these take the lock. Windows only.
import { spawn } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { rename } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { readJournal, writeJournal } from '../src/main/novel/journal'
import { retryTransient } from '../src/main/novel/files'
import { PromptStore } from '../src/main/prompts/store'
import { readJson } from '../src/main/util/jsonFile'

let dir = ''
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-lock-'))
})
afterEach(() => rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }))

/** Holds the file open for `ms` in another process. Resolves when the lock is there; `done` when it is gone. */
async function lock(path: string, ms: number): Promise<{ done: Promise<void> }> {
  const script = `$f=[IO.File]::Open($env:LOCK_PATH,'Open','ReadWrite','None');[Console]::Out.WriteLine('locked');[Console]::Out.Flush();Start-Sleep -Milliseconds ${ms};$f.Close()`
  const p = spawn('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', script], { env: { ...process.env, LOCK_PATH: path }, windowsHide: true })
  const done = new Promise<void>((r) => p.on('close', () => r()))
  await new Promise<void>((resolve, reject) => {
    let out = ''
    p.stdout.on('data', (c: Buffer) => (out += c).includes('locked') && resolve())
    p.on('close', () => reject(new Error(`no lock: ${out}`)))
    p.on('error', reject)
  })
  return { done }
}

describe.runIf(process.platform === 'win32')('a file another program holds open', () => {
  it('is really locked', async () => {
    const file = join(dir, 'a.txt')
    writeFileSync(file, 'text')
    const { done } = await lock(file, 1500)
    expect(() => readFileSync(file)).toThrow(/EBUSY|EPERM|EACCES/)
    await done
    expect(readFileSync(file, 'utf8')).toBe('text')
  })

  it('is read once the lock is gone, and is an error, not an empty file, while it stays', async () => {
    const file = join(dir, 'a.json')
    writeFileSync(file, '{"n":1}')
    const short = await lock(file, 250)
    expect(await readJson(file, {})).toEqual({ n: 1 })
    await short.done
    const long = await lock(file, 4000)
    await expect(readJson(file, {})).rejects.toThrow(/EBUSY|EPERM|EACCES/)
    await long.done
  })

  it('is renamed once the lock is gone', async () => {
    const file = join(dir, 'v.part')
    writeFileSync(file, 'draft')
    const { done } = await lock(file, 250)
    await retryTransient(() => rename(file, join(dir, 'v.md')))
    await done
    expect(readFileSync(join(dir, 'v.md'), 'utf8')).toBe('draft')
  })

  it('does not make unsaved edits look missing', async () => {
    await writeJournal(dir, 'manuscript/one.md', 'my edits', 'h')
    const file = join(dir, '.rulz', 'unsaved', 'manuscript__one.md.json')
    const short = await lock(file, 250)
    expect(await readJournal(dir, 'manuscript/one.md')).toMatchObject({ text: 'my edits' })
    await short.done
    const long = await lock(file, 4000)
    await expect(readJournal(dir, 'manuscript/one.md')).rejects.toThrow(/could not be read/)
    await long.done
  })

  it('does not double a prompt when saving is tried again', async () => {
    const file = join(dir, 'prompts.json')
    const store = new PromptStore(file)
    await store.save({ title: 'first', text: 'x' })
    const { done } = await lock(file, 4000)
    await expect(store.save({ title: 'A', text: 'x' })).rejects.toThrow()
    await done
    const list = await store.save({ title: 'A', text: 'x' })
    expect(list.map((p) => p.title).sort()).toEqual(['A', 'first'])
  })
})
