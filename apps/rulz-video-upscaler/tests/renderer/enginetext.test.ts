import { describe, expect, it } from 'vitest'
import { biggestGpu, engineSentence, gpuText, installLabel, modelsSentence } from '@renderer/lib/enginetext'
import { engine } from './make'

const gpu = (uuid: string, memoryMb: number) => ({ uuid, name: 'NVIDIA GeForce RTX 4090', memoryMb, driver: '591.12' })

describe('the state of the engine in one sentence', () => {
  it('says what is there and what to do', () => {
    expect(engineSentence(engine())).toMatchObject({ tone: 'ok', text: expect.stringContaining('WanGP 25.0') })
    expect(engineSentence(engine({ tested: false }))).toMatchObject({ tone: 'warn', text: expect.stringContaining('was not tested') })
    expect(engineSentence(engine({ status: 'missing' }))).toMatchObject({ tone: 'warn', text: expect.stringContaining('install') })
    expect(engineSentence(engine({ status: 'missing', source: 'own' })).text).toContain('Choose the folder')
    expect(engineSentence(engine({ status: 'broken', problem: 'Python is gone.' }))).toEqual({ tone: 'error', text: 'Python is gone.' })
    expect(engineSentence(engine({ status: 'installing', install: { text: '', step: 2, steps: 7, done: null, total: null } })).text).toContain('Step 2 of 7')
  })
  it('names the button that sets it up', () => {
    expect(installLabel(engine())).toBeNull()
    expect(installLabel(engine({ updateReady: true }))).toBe('Update the engine')
    expect(installLabel(engine({ status: 'missing' }))).toBe('Install the engine')
    expect(installLabel(engine({ status: 'broken' }))).toBe('Install it again')
    expect(installLabel(engine({ status: 'broken', source: 'own' }))).toBeNull()
    expect(installLabel(engine({ status: 'installing' }))).toBeNull()
  })
})

it('says which models are missing', () => {
  expect(modelsSentence({ models: 'ready', modelsMissing: [] }).tone).toBe('ok')
  expect(modelsSentence({ models: 'missing', modelsMissing: [{ name: 'a', bytes: 5e9 }] }).text).toContain('(5 GB)')
  expect(modelsSentence({ models: 'partial', modelsMissing: [{ name: 'a', bytes: null }] }).text).not.toContain('(')
  expect(modelsSentence({ models: 'checking', modelsMissing: [] }).tone).toBe('wait')
})

it('takes the card with the most memory', () => {
  const cards = [gpu('a', 12288), gpu('b', 24564), gpu('c', 24564)]
  expect(biggestGpu(cards)?.uuid).toBe('b')
  expect(biggestGpu([])).toBeNull()
  expect(gpuText(cards[1]!)).toBe('NVIDIA GeForce RTX 4090, 24 GB')
})
