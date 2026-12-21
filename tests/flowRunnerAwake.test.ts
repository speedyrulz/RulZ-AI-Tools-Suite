import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { ActItem } from '@shared/running'
import { AWAKE_SCRIPT, LET_GO_MS, readKeepAwake, Waker, type Helper, type WakerDeps } from '../src/runner/awake'
import type { Proc } from '../src/runner/processes'
import { only, World } from './flow/world'

// The runner keeps the PC awake while a workflow checks or works (docs/workflow-runner.md). No test starts PowerShell:
// the helper is a pretend one.

vi.setConfig({ testTimeout: 60_000 })

const T0 = 1_797_780_000_000
const PROGRAM = 'C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe'

interface Pretend extends Helper {
  inputClosed: boolean
  exit(): void
}

function helper(pid = 4242): Pretend {
  let exit = (): void => undefined
  const h: Pretend = {
    pid,
    startedAt: T0,
    startedBy: T0 + 5,
    program: PROGRAM,
    exited: new Promise<void>((r) => (exit = r)),
    inputClosed: false,
    closeInput: () => {
      h.inputClosed = true
    },
    exit: () => exit()
  }
  return h
}

function waker(over: Partial<WakerDeps> = {}) {
  const started: Pretend[] = []
  const logs: string[] = []
  const acted: ActItem[][] = []
  let setting = true
  let wake: (() => void) | null = null
  const deps: WakerDeps = {
    setting: () => setting,
    start: () => {
      const h = helper(4242 + started.length * 4)
      started.push(h)
      return h
    },
    list: async () => null,
    act: async (items) => {
      acted.push(items)
      return items.map((i) => ({ pid: i.pid, status: 'done' as const }))
    },
    // (time passes only when a test says so)
    sleep: () => new Promise<void>((r) => (wake = r)),
    log: (l) => void logs.push(l),
    ...over
  }
  const w = new Waker(deps)
  return {
    w,
    started,
    logs,
    acted,
    setSetting: (v: boolean) => (setting = v),
    timePasses: () => wake?.()
  }
}

const tick = (): Promise<void> => new Promise((r) => setImmediate(r))

describe('the keep-awake helper', () => {
  it('is started once while kept on, and let go by closing its input', async () => {
    const t = waker()
    t.w.set(true)
    t.w.set(true)
    expect(t.started).toHaveLength(1)
    expect(t.w.holding).toBe(true)
    t.w.set(false)
    expect(t.started[0].inputClosed).toBe(true)
    expect(t.w.holding).toBe(false)
    t.started[0].exit()
    await t.w.close()
    expect(t.acted).toEqual([])
    expect(t.logs).toEqual([])
  })

  it('reads the setting again each time, and starts nothing when it is off', () => {
    const t = waker()
    t.setSetting(false)
    t.w.set(true)
    expect(t.started).toHaveLength(0)
    t.setSetting(true)
    t.w.set(true)
    expect(t.started).toHaveLength(1)
    // turned off while it works: let go at the next change
    t.setSetting(false)
    t.w.set(true)
    expect(t.started[0].inputClosed).toBe(true)
    expect(t.w.holding).toBe(false)
  })

  it('keeps the PC awake when the setting cannot be read (the default)', () => {
    const t = waker({
      setting: () => {
        throw new Error('no file')
      }
    })
    t.w.set(true)
    expect(t.w.holding).toBe(true)
  })

  it('says it once in the log when the helper cannot be started, and never throws', () => {
    const t = waker({
      start: () => {
        throw new Error('spawn EPERM')
      }
    })
    expect(() => t.w.set(true)).not.toThrow()
    expect(t.w.holding).toBe(false)
    expect(t.logs).toEqual(['The PC cannot be kept awake: spawn EPERM'])
    const u = waker({ start: () => ({ ...helper(), pid: null }) })
    u.w.set(true)
    expect(u.w.holding).toBe(false)
    expect(u.logs).toHaveLength(1)
  })

  it('starts a new helper at the next change when the old one ended by itself', async () => {
    const t = waker()
    t.w.set(true)
    t.started[0].exit()
    await tick()
    expect(t.w.holding).toBe(false)
    expect(t.logs[0]).toMatch(/ended by itself/)
    t.w.set(true)
    expect(t.started).toHaveLength(2)
  })

  it('ends a helper that is still there after five seconds, by its id, program and start time', async () => {
    const row: Proc = { pid: 4242, ppid: 1, path: PROGRAM, created: new Date(T0 + 2).toISOString().replace('Z', '0000Z'), marked: false }
    const t = waker({ list: async () => [row, { ...row, pid: 99, path: 'C:\\other.exe' }] })
    t.w.set(true)
    t.w.set(false)
    const closing = t.w.close()
    t.timePasses()
    await closing
    expect(t.acted).toEqual([[{ pid: 4242, path: PROGRAM, created: row.created, mode: 'kill' }]])
    expect(LET_GO_MS).toBe(5000)
  })

  it('never ends a program that only has the helper\'s id', async () => {
    const other: Proc = { pid: 4242, ppid: 1, path: 'C:\\Games\\game.exe', created: new Date(T0 + 2).toISOString(), marked: false }
    const late: Proc = { pid: 4242, ppid: 1, path: PROGRAM, created: new Date(T0 + 60_000).toISOString(), marked: false }
    for (const row of [other, late]) {
      const t = waker({ list: async () => [row] })
      t.w.set(true)
      const closing = t.w.close()
      t.timePasses()
      await closing
      expect(t.acted).toEqual([])
    }
  })

  it('asks Windows to stay awake by itself, waits on its input, then takes the request back', () => {
    expect(AWAKE_SCRIPT).toContain('SetThreadExecutionState([uint32]2147483649)')
    expect(AWAKE_SCRIPT.indexOf('[Console]::In.ReadToEnd()')).toBeLessThan(AWAKE_SCRIPT.indexOf('[uint32]2147483648'))
    // (no ES_DISPLAY_REQUIRED: the screen may still go dark)
    expect(AWAKE_SCRIPT).not.toMatch(/2147483651|0x80000003/)
  })
})

describe('the setting as the runner reads it', () => {
  let dir = ''
  afterEach(() => rmSync(dir, { recursive: true, force: true }))

  it('is on when the file is missing or damaged, and as saved otherwise', () => {
    dir = mkdtempSync(join(tmpdir(), 'rulz-awake-'))
    expect(readKeepAwake(dir)).toBe(true)
    mkdirSync(join(dir, 'flow'))
    writeFileSync(join(dir, 'flow', 'settings.json'), '{ damaged')
    expect(readKeepAwake(dir)).toBe(true)
    writeFileSync(join(dir, 'flow', 'settings.json'), JSON.stringify({ version: 1, keepAwake: false }))
    expect(readKeepAwake(dir)).toBe(false)
    writeFileSync(join(dir, 'flow', 'settings.json'), JSON.stringify({ version: 1, keepAwake: 'no' }))
    expect(readKeepAwake(dir)).toBe(true)
  })
})

describe('the engine and the keep-awake helper', () => {
  let w: World
  afterEach(() => w.remove())

  it('holds it while checking or working, and lets go at every other status and at the end', async () => {
    w = new World(only('1-collect', '2-review', '3-prepare'))
    const calls: [boolean, string | undefined][] = []
    w.awake = { set: (on) => void calls.push([on, w.state()?.status]), close: async () => undefined }
    w.ask({ request: 'start' })
    const s = (await w.engine()).state!
    expect(s.status).toBe('waiting-for-you')
    expect(calls.some(([on]) => on)).toBe(true)
    for (const [on, status] of calls) expect(on).toBe(status === 'checking' || status === 'working')
    expect(calls.at(-1)?.[0]).toBe(false)
    calls.length = 0
    w.ask({ request: 'continue', step: '2-review', attempt: s.steps['2-review'].attempt, leaveOut: [], captions: {} })
    expect((await w.engine()).state!.status).toBe('done')
    expect(calls[0]).toEqual([true, 'working'])
    expect(calls.at(-1)?.[0]).toBe(false)
  })

  it('runs the workflow as before when the helper fails', async () => {
    w = new World(only('1-collect'))
    w.awake = {
      set: () => {
        throw new Error('no PowerShell')
      },
      close: async () => undefined
    }
    w.ask({ request: 'start' })
    expect((await w.engine()).state).toMatchObject({ status: 'done' })
  })
})
