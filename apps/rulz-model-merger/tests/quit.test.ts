// Quitting while the clean-up of the first quit still runs (menu Exit, then closing the window).
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import { quitGuard } from '../src/main/quit'

const settle = (): Promise<void> => new Promise((r) => setTimeout(r, 5))

/** app.quit() reduced to what matters here: before-quit runs, and the process exits unless it was prevented. */
function rig(cleanUp: () => Promise<unknown>) {
  const app = { exited: false, answer: (_now: boolean): void => undefined, fail: (_e: Error): void => undefined }
  const askQuitNow = vi.fn(
    (_signal: AbortSignal) =>
      new Promise<boolean>((resolve, reject) => {
        app.answer = resolve
        app.fail = reject
      })
  )
  const clean = vi.fn(cleanUp)
  const quit = (): void => {
    let prevented = false
    guard({ preventDefault: () => (prevented = true) }, clean)
    if (!prevented) app.exited = true
  }
  const guard = quitGuard({ quit, askQuitNow })
  return { app, quit, clean, askQuitNow }
}

describe('quitting during the clean-up', () => {
  it('a second quit neither exits nor starts the clean-up again; the app exits when it has ended', async () => {
    let done!: () => void
    const r = rig(() => new Promise<void>((resolve) => (done = resolve)))
    r.quit()
    expect(r.askQuitNow).not.toHaveBeenCalled()
    r.quit()
    r.quit()
    await settle()
    expect(r.app.exited).toBe(false)
    expect(r.clean).toHaveBeenCalledTimes(1)
    expect(r.askQuitNow).toHaveBeenCalledTimes(1)
    const signal = r.askQuitNow.mock.calls[0][0]
    expect(signal.aborted).toBe(false)
    done()
    await settle()
    expect(r.app.exited).toBe(true)
    expect(signal.aborted).toBe(true)
  })

  it('a clean-up that never ends can be left; keeping on waiting allows asking again', async () => {
    const r = rig(() => new Promise<void>(() => undefined))
    r.quit()
    r.quit()
    r.app.answer(false)
    await settle()
    expect(r.app.exited).toBe(false)
    r.quit()
    expect(r.askQuitNow).toHaveBeenCalledTimes(2)
    r.app.answer(true)
    await settle()
    expect(r.app.exited).toBe(true)
  })

  it('exits when the clean-up fails, also at once, and when the question cannot be shown', async () => {
    const rejects = rig(async () => Promise.reject(new Error('x')))
    const throws = rig(() => {
      throw new Error('x')
    })
    const noDialog = rig(() => new Promise<void>(() => undefined))
    rejects.quit()
    throws.quit()
    noDialog.quit()
    noDialog.quit()
    noDialog.app.fail(new Error('no dialog'))
    await settle()
    expect([rejects.app.exited, throws.app.exited, noDialog.app.exited]).toEqual([true, true, true])
  })

  it('index.ts quits through the guard', () => {
    const src = readFileSync(join(__dirname, '..', 'src', 'main', 'index.ts'), 'utf8')
    expect(src).toMatch(/app\.on\('before-quit', \(e\) =>\s+onQuit\(e, async \(\) => \{/)
    expect(src).not.toContain('if (quitting) return')
  })
})
