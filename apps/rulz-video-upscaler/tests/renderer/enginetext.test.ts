import { describe, expect, it } from 'vitest'
import { biggestGpu, checkLink, engineSentence, gpuText, installLabel, modelsSentence } from '@renderer/lib/enginetext'
import { engine } from './make'

const gpu = (uuid: string, memoryMb: number) => ({ uuid, name: 'NVIDIA GeForce RTX 4090', memoryMb, driver: '591.12' })

describe('the state of the engine in one sentence', () => {
  it('says what is there and what to do', () => {
    expect(engineSentence(engine())).toMatchObject({ tone: 'ok', text: expect.stringContaining('WanGP 25.0') })
    expect(engineSentence(engine({ tested: false }))).toMatchObject({ tone: 'warn', text: expect.stringContaining('another version than WanGP 25.0') })
    expect(engineSentence(engine({ status: 'missing' }))).toMatchObject({ tone: 'warn', text: expect.stringContaining('install') })
    expect(engineSentence(engine({ status: 'missing', source: 'own' })).text).toContain('Choose the folder')
    expect(engineSentence(engine({ status: 'broken', problem: 'Python is gone.' }))).toEqual({ tone: 'error', text: 'Python is gone.' })
    expect(engineSentence(engine({ status: 'installing', install: { text: '', step: 2, steps: 7, done: null, total: null } })).text).toContain('Step 2 of 7')
  })
  it('names the button that sets it up', () => {
    expect(installLabel(engine())).toBe('Install it again')
    expect(installLabel(engine({ source: 'own' }))).toBeNull()
    expect(installLabel(engine({ updateReady: true }))).toBe('Update the engine')
    expect(installLabel(engine({ status: 'missing' }))).toBe('Install the engine')
    expect(installLabel(engine({ status: 'broken' }))).toBe('Install it again')
    expect(installLabel(engine({ status: 'broken', source: 'own' }))).toBeNull()
    expect(installLabel(engine({ status: 'installing' }))).toBeNull()
  })
})

it('says which models are missing', () => {
  expect(modelsSentence(engine())).toEqual({ tone: 'ok', text: 'All models are on this PC.' })
  expect(modelsSentence(engine({ hdrMissing: [{ name: 'h', bytes: 1.3e9 }] })).text).toBe('All models are on this PC, except one for HDR (1.3 GB). The first HDR render downloads it.')
  expect(modelsSentence(engine({ hdrMissing: null })).text).toBe('All models are on this PC. The first HDR render may download one more.')
  expect(modelsSentence(engine({ taomateMissing: null, taomateFits: false })).text).toContain('no TaoMate that fits')
  expect(modelsSentence(engine({ taomateMissing: [{ name: 't', bytes: 41.7e9 }] })).text).toBe('The LTX models are on this PC. TaoMate needs 41.7 GB more, which its first render downloads.')
  expect(modelsSentence(engine({ models: 'missing', modelsMissing: [{ name: 'a', bytes: 5e9 }] })).text).toContain('(5 GB)')
  expect(modelsSentence(engine({ models: 'partial', modelsMissing: [{ name: 'a', bytes: null }] })).text).not.toContain('(')
  expect(modelsSentence(engine({ models: 'checking' })).tone).toBe('wait')
})

it('links to what a check misses', () => {
  expect(checkLink({ id: 'driver', status: 'fail', text: 'Too old.' })?.link).toBe('driver')
  expect(checkLink({ id: 'gpu', status: 'fail', text: 'No NVIDIA driver was found.' })?.link).toBe('driver')
  expect(checkLink({ id: 'gpu', status: 'fail', text: 'This card is too old.' })).toBeNull()
  expect(checkLink({ id: 'vcredist', status: 'fail', text: 'Missing.' })?.link).toBe('vcredist')
  expect(checkLink({ id: 'vcredist', status: 'ok', text: 'There.' })).toBeNull()
})

it('takes the card with the most memory', () => {
  const cards = [gpu('a', 12288), gpu('b', 24564), gpu('c', 24564)]
  expect(biggestGpu(cards)?.uuid).toBe('b')
  expect(biggestGpu([])).toBeNull()
  expect(gpuText(cards[1]!)).toBe('NVIDIA GeForce RTX 4090, 24 GB')
})
