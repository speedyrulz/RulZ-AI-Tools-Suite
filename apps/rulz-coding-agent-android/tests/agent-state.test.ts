import { describe, expect, it } from 'vitest'
import { agentState } from '../src/lib/agentState'

const base = { link: 'connected' as const, project: 'Shop', running: false, prompt: null }

describe('agent state for the tile and widget', () => {
  it('maps each state', () => {
    expect(agentState(base)).toEqual({ state: 'idle', project: 'Shop' })
    expect(agentState({ ...base, running: true })).toEqual({ state: 'working', project: 'Shop' })
    expect(agentState({ ...base, running: true, prompt: { id: '1', kind: 'approval', action: 'x', why: '', detail: '' } }).state).toBe('waiting')
    expect(agentState({ ...base, prompt: { id: '2', kind: 'question', question: 'Which?' } }).state).toBe('waiting')
    expect(agentState({ ...base, prompt: { id: '3', kind: 'stuck', message: 'Stuck', reason: 'limit' } }).state).toBe('paused')
  })

  it('is offline unless connected, and keeps a missing project empty', () => {
    expect(agentState({ ...base, link: 'connecting', running: true }).state).toBe('offline')
    expect(agentState({ ...base, link: 'stopped', project: undefined })).toEqual({ state: 'offline', project: '' })
  })
})
