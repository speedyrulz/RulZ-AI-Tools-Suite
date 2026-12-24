// The model gate: one holder at a time, an idempotent release, and a sentence that says who holds it.
import { describe, expect, it } from 'vitest'
import { ModelGate } from '../src/main/modelGate'

describe('ModelGate', () => {
  it('hands out one release function, then the sentence for everyone else until it is called', () => {
    const gate = new ModelGate()
    expect(gate.busyReason()).toBeNull()
    const release = gate.take('adventure:abc')
    expect(typeof release).toBe('function')
    expect(gate.heldBy()).toBe('adventure:abc')
    const refused = gate.take('writing:def')
    expect(typeof refused).toBe('string')
    expect(refused).toContain('an adventure')
    expect(gate.busyReason()).toBe(refused)
    ;(release as () => void)()
    expect(gate.heldBy()).toBeNull()
    expect(gate.busyReason()).toBeNull()
    expect(typeof gate.take('writing:def')).toBe('function')
  })

  it('names a Writing action from a phone', () => {
    const gate = new ModelGate()
    gate.take('writing:x')
    expect(gate.busyReason()).toContain('Writing action from a phone')
  })

  it('release is idempotent: a second call does not free the model for the next holder', () => {
    const gate = new ModelGate()
    const first = gate.take('a:1') as () => void
    first()
    const second = gate.take('a:2') as () => void
    first()
    first()
    expect(gate.heldBy()).toBe('a:2')
    expect(typeof gate.take('a:3')).toBe('string')
    second()
    expect(gate.heldBy()).toBeNull()
  })

  it('remembers that someone was refused until the gate is taken again', () => {
    const gate = new ModelGate()
    const release = gate.take('dataset-judge:1') as () => void
    expect(gate.wanted()).toBe(false)
    gate.take('chat:1')
    expect(gate.wanted()).toBe(true)
    release()
    expect(gate.wanted()).toBe(true)
    gate.take('chat:1')
    expect(gate.wanted()).toBe(false)
  })

  it('names every holder of the app-wide lock (docs/guided-writing-design.md, section 3)', () => {
    const cases: [string, string][] = [
      ['chat:1', 'a chat reply'],
      ['editor:1', 'a Writing action'],
      ['wbench:1', 'the writing benchmark'],
      ['bench:run', 'the hardware benchmark'],
      ['batch:run', 'a practice or batch run'],
      ['re:1', 'a Reverse Engineering session'],
      ['guided:1', 'a guided writing step'],
      ['adventure:1', 'an adventure'],
      ['writing:1', 'a Writing action from a phone'],
      ['dataset:1', 'the dataset generator'],
      ['judge:1', 'the judge model'],
      ['dataset-judge:1', 'suggestions for a dataset'],
      ['who:1', 'another job']
    ]
    for (const [holder, what] of cases) {
      const gate = new ModelGate()
      gate.take(holder)
      expect(gate.busyReason()).toBe(`LLM Suite is already writing ${what} on the computer.`)
    }
    const gate = new ModelGate()
    gate.take('reload:x')
    expect(gate.busyReason()).toBe('LLM Suite is loading a model.')
  })

  it('tells its subscribers each time the holder changes, and only then', () => {
    const gate = new ModelGate()
    const seen: (string | null)[] = []
    const off = gate.subscribe((h) => seen.push(h))
    const release = gate.take('chat:1') as () => void
    gate.take('editor:1')
    release()
    release()
    expect(seen).toEqual(['chat:1', null])
    off()
    gate.take('bench:run')
    expect(seen).toEqual(['chat:1', null])
  })
})
