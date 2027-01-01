// How the window comes and goes, with a stand-in for Electron's.
import { EventEmitter } from 'node:events'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { closeWindow } from '../../src/main/quit'
import { showFirst } from '../../src/main/windowBounds'

afterEach(() => void vi.useRealTimers())

class Win extends EventEmitter {
  did: string[] = []
  gone = false
  constructor(private readonly hangs = false) {
    super()
  }
  show = (): void => void this.did.push('show')
  minimize = (): void => void this.did.push('minimize')
  maximize = (): void => void this.did.push('maximize')
  destroy = (): void => void this.did.push('destroy')
  isDestroyed = (): boolean => this.gone
  close = (): void => {
    this.did.push('close')
    this.gone = !this.hangs
  }
}

describe('the window', () => {
  it('is closed like by the person, and only one that hangs is torn down', () => {
    vi.useFakeTimers()
    const [good, bad] = [new Win(), new Win(true)]
    closeWindow(good, 100)
    closeWindow(bad, 100)
    vi.advanceTimersByTime(99)
    expect([good.did, bad.did]).toEqual([['close'], ['close']])
    vi.advanceTimersByTime(2)
    expect([good.did, bad.did]).toEqual([['close'], ['close', 'destroy']])
  })

  it('that starts on the taskbar is as large as before when it comes up', () => {
    const start = (maximized: boolean, minimized: boolean): string[] => {
      const w = new Win()
      showFirst(w, maximized, minimized)
      const first = w.did.splice(0)
      w.emit('restore')
      w.emit('restore')
      return [...first, '|', ...w.did]
    }
    expect(start(true, true)).toEqual(['minimize', '|', 'maximize'])
    expect(start(false, true)).toEqual(['minimize', '|'])
    expect(start(true, false)).toEqual(['maximize', '|'])
    expect(start(false, false)).toEqual(['show', '|'])
  })
})
