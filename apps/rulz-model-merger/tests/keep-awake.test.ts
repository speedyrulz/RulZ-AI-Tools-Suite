// Windows is kept awake while a rental, a sweep, the queue or scoring goes, by one blocker (keepAwake.ts). index.ts needs
// Electron, so its wiring is read as source.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { keepAwake } from '../src/main/keepAwake'

function fake() {
  const calls: string[] = []
  const fail = { start: false, stop: false }
  let next = 0
  const awake = keepAwake(
    () => {
      if (fail.start) throw new Error('no')
      calls.push(`start ${next}`)
      return next++
    },
    (id) => {
      if (fail.stop) throw new Error('no')
      calls.push(`stop ${id}`)
    }
  )
  return { awake, calls, fail }
}

describe('keepAwake', () => {
  it('holds one blocker while any reason is left', () => {
    const { awake, calls } = fake()
    awake.set('sweep', false)
    expect(calls).toEqual([])
    awake.set('rental', true)
    awake.set('sweep', true)
    awake.set('sweep', true)
    awake.set('rental', false)
    expect(calls).toEqual(['start 0'])
    awake.set('sweep', false)
    awake.set('sweep', false)
    expect(calls).toEqual(['start 0', 'stop 0'])
    awake.set('queue', true)
    expect(calls).toEqual(['start 0', 'stop 0', 'start 1'])
  })

  it('a failing start or stop does not throw and is tried again', () => {
    const { awake, calls, fail } = fake()
    fail.start = true
    expect(() => awake.set('sweep', true)).not.toThrow()
    fail.start = false
    awake.set('sweep', true)
    fail.stop = true
    expect(() => awake.set('sweep', false)).not.toThrow()
    fail.stop = false
    awake.set('sweep', false)
    expect(calls).toEqual(['start 0', 'stop 0'])
  })

  it('release lets go and stays let go', () => {
    const { awake, calls } = fake()
    awake.set('rental', true)
    awake.release()
    awake.set('rental', true)
    expect(calls).toEqual(['start 0', 'stop 0'])
  })
})

describe('index.ts', () => {
  const index = readFileSync(join(__dirname, '..', 'src', 'main', 'index.ts'), 'utf8').replace(/\r\n/g, '\n')

  it('sets the reasons from the services every 5 seconds', () => {
    const at = index.indexOf('const awakeTimer = setInterval(')
    const block = index.slice(at, index.indexOf('}, 5000)', at))
    expect(at).toBeGreaterThan(-1)
    expect(block).toContain("awake.set('sweep', grids.isBusy())")
    expect(block).toContain("awake.set('queue', queue.isRunning())")
    expect(block).toContain("awake.set('scores', scores.isBusy())")
  })

  it('the quit clears the timer and lets go only after the services have stopped', () => {
    const quit = index.slice(index.indexOf("app.on('before-quit'"))
    expect(quit).toContain('clearInterval(awakeTimer)')
    expect(quit.indexOf('awake.release()')).toBeGreaterThan(quit.indexOf('quant.dispose()'))
  })

  it('a sweep that is not running is noted, without going into history.json', () => {
    expect(index).toContain("if (job.status !== 'running' && !quitting) noteFinal({ kind: 'grid', job })")
    // Set before the server is stopped, or the sweep the quit cuts off would be noted as failed.
    const quit = index.slice(index.indexOf("app.on('before-quit'"))
    expect(quit.indexOf('quitting = true')).toBeGreaterThan(-1)
    expect(quit.indexOf('quitting = true')).toBeLessThan(quit.indexOf('ownServer.dispose()'))
    expect(index).not.toContain("recordFinal({ kind: 'grid'")
  })
})
