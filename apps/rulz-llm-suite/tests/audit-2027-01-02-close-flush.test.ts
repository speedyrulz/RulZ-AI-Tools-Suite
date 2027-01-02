// What the app does before it closes: the window is asked to save, and what it could not save is asked about.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { CloseFlush, unsavedQuestion } from '../src/main/closeFlush'

beforeEach(() => void vi.useFakeTimers())
afterEach(() => void vi.useRealTimers())

it('collects what each part of the window could not save', async () => {
  const asked: string[] = []
  const flush = new CloseFlush((part) => asked.push(part) > 0)
  const first = flush.run()
  // Closing twice asks once.
  expect(flush.run()).toBe(first)
  expect(asked).toEqual(['novel', 'chat'])
  flush.done('chat', ['My chat'])
  flush.done('novel', ['Scene 1'])
  expect(await first).toEqual(['Scene 1', 'My chat'])
  // After a cancelled close the next one asks again.
  void flush.run()
  expect(asked).toHaveLength(4)
})

it('waits neither for a part with nothing to save nor for a window that hangs', async () => {
  const flush = new CloseFlush((part) => part === 'chat')
  let result: string[] | null = null
  void flush.run().then((r) => (result = r))
  await vi.advanceTimersByTimeAsync(2900)
  expect(result).toBeNull()
  await vi.advanceTimersByTimeAsync(200)
  expect(result).toEqual([])
})

it('the question names what is unsaved and cancels by default', () => {
  const q = unsavedQuestion(Array.from({ length: 10 }, (_, i) => `Scene ${i}`))
  expect(q.detail).toContain('- Scene 7\n- and 2 more')
  expect(q.buttons[q.defaultId]).toBe('Cancel')
  expect(q.buttons[q.cancelId]).toBe('Cancel')
})

it('the app asks the window before the steps of a quit that cannot be undone, and never at a Windows shutdown', () => {
  const index = readFileSync(join(__dirname, '../src/main/index.ts'), 'utf8')
  const quit = index.slice(index.indexOf("app.on('before-quit'"))
  expect(quit.indexOf('settleWindow()')).toBeGreaterThan(0)
  expect(quit.indexOf('settleWindow()')).toBeLessThan(quit.indexOf('pool.dispose()'))
  expect(index).toContain('failed.length && !sessionEnding')
})
