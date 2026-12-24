// Keeping the computer awake while there is work: one blocker, held while wanted, and never an error out of sync().
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { KeepAwake } from '../src/main/keepAwake'

function fakeSleep() {
  const log: string[] = []
  let id = 0
  const s = { log, failStart: false, failStop: false, start: (): number => {
    if (s.failStart) throw new Error('no blocker')
    log.push(`start ${++id}`)
    return id
  }, stop: (n: number): void => {
    log.push(`stop ${n}`)
    if (s.failStop) throw new Error('gone')
  } }
  return s
}

afterEach(() => void vi.restoreAllMocks())

describe('keeping the computer awake', () => {
  it('holds one blocker while wanted, lets go of it once, and can take one again', () => {
    const sleep = fakeSleep()
    let want = false
    const awake = new KeepAwake(sleep, () => want)
    awake.sync()
    expect([sleep.log, awake.held]).toEqual([[], false])
    want = true
    for (let i = 0; i < 5; i++) awake.sync()
    expect([sleep.log, awake.held]).toEqual([['start 1'], true])
    want = false
    for (let i = 0; i < 5; i++) awake.sync()
    expect([sleep.log, awake.held]).toEqual([['start 1', 'stop 1'], false])
    want = true
    awake.sync()
    expect(sleep.log).toEqual(['start 1', 'stop 1', 'start 2'])
  })

  it('a start that fails is logged once and tried again at the next sync', () => {
    const logged = vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const sleep = fakeSleep()
    sleep.failStart = true
    const awake = new KeepAwake(sleep, () => true)
    for (let i = 0; i < 3; i++) expect(() => awake.sync()).not.toThrow()
    expect(awake.held).toBe(false)
    expect(logged).toHaveBeenCalledTimes(1)
    sleep.failStart = false
    awake.sync()
    expect([sleep.log, awake.held]).toEqual([['start 1'], true])
  })

  it('never throws: not when letting go fails, nor when it can\'t be told whether it is wanted', () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const sleep = fakeSleep()
    sleep.failStop = true
    let want: () => boolean = () => true
    const awake = new KeepAwake(sleep, () => want())
    awake.sync()
    want = () => {
      throw new Error('closing')
    }
    expect(() => awake.sync()).not.toThrow()
    expect(awake.held).toBe(true)
    want = () => false
    expect(() => awake.sync()).not.toThrow()
    expect(awake.held).toBe(false)
  })

  it('is looked at with every broadcast, after a settings change and at the start, and wanted for each kind of work', () => {
    const index = readFileSync(join(__dirname, '..', 'src', 'main', 'index.ts'), 'utf8').replaceAll('\r\n', '\n')
    expect(index).toContain('onBroadcast(() => awake.sync())')
    // Saving settings is a broadcast of its own.
    expect(index).toMatch(/broadcast\('settings:changed', next\)\n    return next\n/)
    expect(index).toMatch(/void phone\.start\(\)\n  awake\.sync\(\)/)
    // isRunning stays true while a task waits for the owner's answer.
    expect(index).toContain('return !!session?.isRunning || !!session?.isReviewing || batch.active || coding.active || (s.remoteEnabled && s.remoteStayAwake)')
  })
})
