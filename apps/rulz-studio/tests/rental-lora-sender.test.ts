import { describe, expect, it } from 'vitest'
import { LoraSender } from '../src/main/rental/loras'

describe('a LoRA for the rental', () => {
  it('that cannot be read right now makes the job wait, and is asked for again; one that is not there ends it', async () => {
    let t = 0
    let answer: () => Promise<string | null> = async () => {
      throw new Error('the network path was not found')
    }
    const running: Promise<void>[] = []
    const s = new LoraSender({
      now: () => t,
      local: () => answer(),
      root: () => null,
      upload: async () => ({ size: 0, sha256: '' }),
      sent: () => [],
      remember: () => {},
      say: (e) => (e as Error).message,
      note: () => {},
      changed: () => {},
      spawn: (run) => void running.push(run())
    })
    expect(s.ask('a.safetensors').state).toBe('wait')
    await Promise.all(running)
    expect(s.ask('a.safetensors')).toMatchObject({ state: 'wait', reason: expect.stringContaining('could not be read on this PC') })
    expect(running).toHaveLength(1)
    t += 16_000
    answer = async () => null
    s.ask('a.safetensors')
    await Promise.all(running)
    expect(running).toHaveLength(2)
    expect(s.ask('a.safetensors')).toMatchObject({ state: 'refuse', reason: expect.stringContaining('is not on this PC') })

    // one that stays unreadable ends the job after 5 minutes: the rental costs money meanwhile
    answer = async () => {
      throw new Error('unknown error')
    }
    const states: string[] = []
    for (let i = 0; i < 22; i++) {
      t += 16_000
      s.ask('a.safetensors')
      await Promise.all(running)
      states.push(s.ask('a.safetensors').state)
    }
    expect(states.slice(0, 18)).toEqual(Array(18).fill('wait'))
    expect(states).toContain('refuse')
  })
})
