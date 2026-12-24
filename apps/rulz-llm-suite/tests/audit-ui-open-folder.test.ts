/// <reference lib="dom" />
// The "Open folder" buttons say why a folder could not be opened.
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { openFolderPath } from '../src/main/openFolder'
import { openFolder } from '../src/renderer/src/lib/openFolder'

const toastError = vi.hoisted(() => vi.fn())
vi.mock('sonner', () => ({ toast: { error: toastError } }))
const invoke = vi.fn()
vi.stubGlobal('window', { rulz: { invoke, on: () => () => undefined } })

const dir = mkdtempSync(join(tmpdir(), 'rulz-open-folder-'))
afterAll(() => rmSync(dir, { recursive: true, force: true }))

describe('the main process', () => {
  it('opens a folder, and passes on why Windows could not', async () => {
    const open = vi.fn(async () => '')
    await openFolderPath(dir, open)
    expect(open).toHaveBeenCalledWith(dir)
    await expect(openFolderPath(dir, async () => 'Access is denied.')).rejects.toThrow('Access is denied.')
  })

  it('names a folder that does not exist, and never opens a file', async () => {
    const open = vi.fn(async () => '')
    const gone = join(dir, 'gone')
    await expect(openFolderPath(gone, open)).rejects.toThrow(`This folder does not exist: ${gone}`)
    const file = join(dir, 'run.exe')
    writeFileSync(file, 'x')
    for (const bad of [file, '', undefined, 5]) await expect(openFolderPath(bad, open)).rejects.toThrow('Only folders can be opened this way.')
    expect(open).not.toHaveBeenCalled()
  })
})

describe('the button', () => {
  beforeEach(() => {
    toastError.mockClear()
    invoke.mockReset()
  })

  it('reports a failure instead of doing nothing', async () => {
    invoke.mockRejectedValue(new Error("Error invoking remote method 'shell:openPath': Error: This folder does not exist: D:\\models."))
    await openFolder('D:\\models')
    expect(toastError).toHaveBeenCalledWith('Could not open the folder: This folder does not exist: D:\\models.')
    await openFolder(Promise.reject(new Error('no root')))
    expect(toastError).toHaveBeenLastCalledWith('Could not open the folder: no root')
  })

  it('opens the folder a promise answers with, silently', async () => {
    invoke.mockResolvedValue(undefined)
    await openFolder(Promise.resolve('C:\\data'))
    expect(invoke).toHaveBeenCalledWith('shell:openPath', 'C:\\data')
    expect(toastError).not.toHaveBeenCalled()
  })
})
