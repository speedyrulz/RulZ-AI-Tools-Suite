import { describe, expect, it } from 'vitest'
import { emitTopic, onTopic, unionWants } from './liveBus'

describe('unionWants', () => {
  it('always has the frame topics, the union of the pages\' topics sorted, and the last run id', () => {
    expect(unionWants([])).toEqual({ topics: ['current', 'machine'], run: undefined })
    expect(unionWants([{ topics: ['runs', 'queue'] }, { topics: ['run.status', 'queue'], run: 'history:a' }])).toEqual({
      topics: ['current', 'machine', 'queue', 'run.status', 'runs'], run: 'history:a'
    })
  })
})

describe('the bus', () => {
  it('delivers to the handlers of a topic until they leave', () => {
    const got: unknown[] = []
    const off = onTopic('runs', (d) => got.push(d))
    emitTopic('runs', { rev: '1' })
    emitTopic('queue', { x: 1 })
    off()
    emitTopic('runs', { rev: '2' })
    expect(got).toEqual([{ rev: '1' }])
  })
})
